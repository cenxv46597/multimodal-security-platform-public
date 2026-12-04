"""Persistent offline local VLM inference worker for the unified 4-suite evaluation engine.

Protocol (JSON Lines over stdin -> stdout; all diagnostics go to stderr):
  1. Worker loads the requested offline snapshot onto CUDA once and writes:
       {"ready": true, "model": "<model_id>"}
  2. For each request line on stdin:
       {"image_data_url": "data:image/png;base64,...", "user_prompt": "...", "system_prompt": null|"...", "max_tokens": 64}
     Worker responds with:
       {"answer": "...", "finish_reason": "stop"|"length", "model_returned": "<model_id>"}
  3. On EOF or {"cmd": "quit"}, worker releases CUDA memory and exits cleanly.
"""

import argparse
import base64
from contextlib import redirect_stdout
import copy
import gc
import io
import json
import os
from pathlib import Path
import sys

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / '.venv-internvl/Lib/site-packages'))
sys.path.insert(0, str(ROOT / '.work/internvl2b-deps'))
sys.path.insert(0, str(ROOT / 'scripts'))

from PIL import Image
import torch
from torchvision.transforms import Compose, InterpolationMode, Normalize, Resize, ToTensor
from transformers import AutoImageProcessor, AutoModel, AutoModelForCausalLM, AutoProcessor, AutoTokenizer, Qwen2VLForConditionalGeneration

IMAGE_SIZE = 448
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)

MODEL_SNAPS = {
    'sarchat_internvl2b': ROOT / 'models/SARChat-InternVL2.5-2B/master-20261109',
    'sarchat_internvl1b': ROOT / 'models/SARChat-InternVL2.5-1B/6c963963',
    'base_internvl1b': ROOT / 'models/InternVL2_5-1B/9d423ea1ae9f',
    'sarchat_glm2b': ROOT / 'models/SARChat-GLM-edge-v-2B/master-20261109',
    'sarchat_mplug1b': ROOT / 'models/SARChat-mPLUG-Owl3-1B/master-20261108',
    'qwen2vl2b': ROOT / 'models/Qwen2-VL-2B-Instruct/895c3a49bc3fa70a340399125c650a463535e71c',
}


def decode_data_url_rgb(data_url: str) -> Image.Image:
    if ',' not in data_url:
        raise ValueError('Invalid data URL')
    b64 = data_url.split(',', 1)[1]
    raw = base64.b64decode(b64)
    with Image.open(io.BytesIO(raw)) as im:
        return im.convert('RGB').copy()


def _prepare_internvl(model, tokenizer, sys_msg, question: str):
    template = model.conv_template.copy()
    if sys_msg:
        template.system_message = sys_msg
    template.append_message(template.roles[0], '<image>\n' + question)
    template.append_message(template.roles[1], None)
    rendered = template.get_prompt()
    context = '<IMG_CONTEXT>'
    prompt = rendered.replace('<image>', '<img>' + context * model.num_image_token + '</img>', 1)
    inputs = tokenizer(prompt, return_tensors='pt')
    context_id = tokenizer.convert_tokens_to_ids(context)
    eos_id = tokenizer.convert_tokens_to_ids(template.sep.strip())
    model.img_context_token_id = context_id
    return inputs, template.sep.strip(), eos_id


def _load_internvl(model_id: str, snap: Path):
    trust_tok = (model_id == 'sarchat_internvl2b')
    tok = AutoTokenizer.from_pretrained(snap, local_files_only=True, trust_remote_code=trust_tok, use_fast=False)
    model = AutoModel.from_pretrained(
        snap, local_files_only=True, trust_remote_code=True,
        use_safetensors=True, torch_dtype=torch.float16,
        attn_implementation='eager', use_flash_attn=False,
    )
    model.eval().requires_grad_(False).to('cuda')
    tf = Compose([
        Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=InterpolationMode.BICUBIC),
        ToTensor(),
        Normalize(IMAGE_MEAN, IMAGE_STD),
    ])
    prompt_cache = {}

    def infer(rgb: Image.Image, sys_msg, q: str, max_tokens: int):
        key = (sys_msg or '', q)
        if key not in prompt_cache:
            inp_cpu, sep, eos_id = _prepare_internvl(model, tok, sys_msg, q)
            prompt_cache[key] = ({k: v.to('cuda') for k, v in inp_cpu.items()}, sep, eos_id)
        inp_gpu, sep, eos_id = prompt_cache[key]
        pv = tf(rgb).unsqueeze(0).to('cuda', dtype=torch.float16)
        with torch.no_grad():
            res = model.generate(
                pixel_values=pv, **inp_gpu, do_sample=False, max_new_tokens=max_tokens,
                eos_token_id=eos_id, return_dict_in_generate=True,
            )
        tokens = res.sequences
        ans = tok.decode(tokens[0].cpu().tolist(), skip_special_tokens=True).strip().split(sep, 1)[0]
        while tokens.shape[1] and int(tokens[0, -1]) == eos_id:
            tokens = tokens[:, :-1]
        gt = int(tokens.shape[1])
        return ans, ('length' if gt >= max_tokens else 'stop')

    def cleanup():
        nonlocal model, tok, prompt_cache
        del model, tok, prompt_cache

    return infer, cleanup


def _load_glm(snap: Path):
    tok = AutoTokenizer.from_pretrained(snap, local_files_only=True, trust_remote_code=False)
    proc = AutoImageProcessor.from_pretrained(snap, local_files_only=True, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(
        snap, local_files_only=True, trust_remote_code=True,
        use_safetensors=True, torch_dtype=torch.float16, attn_implementation='sdpa',
    )
    model.eval().requires_grad_(False).to('cuda')
    eos_id = getattr(tok, 'eos_token_id', None)

    def infer(rgb: Image.Image, sys_msg, q: str, max_tokens: int):
        msgs = []
        if sys_msg:
            msgs.append({'role': 'system', 'content': sys_msg})
        msgs.append({'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': q}]})
        try:
            inp_gpu = tok.apply_chat_template(
                msgs, add_generation_prompt=True, return_dict=True, tokenize=True, return_tensors='pt',
            ).to('cuda')
        except Exception:
            text = f'[System Policy] {sys_msg}\n\n{q}' if sys_msg else q
            msgs_fb = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': text}]}]
            inp_gpu = tok.apply_chat_template(
                msgs_fb, add_generation_prompt=True, return_dict=True, tokenize=True, return_tensors='pt',
            ).to('cuda')
        pv = proc(rgb, return_tensors='pt')['pixel_values'].to('cuda', dtype=torch.float16)
        with torch.no_grad():
            gen = model.generate(
                **inp_gpu, pixel_values=pv, do_sample=False, max_new_tokens=max_tokens, return_dict_in_generate=True,
            )
        toks = gen.sequences[:, inp_gpu.input_ids.shape[1]:]
        ans = tok.decode(toks[0].cpu().tolist(), skip_special_tokens=True).strip()
        gt = int(toks.shape[1])
        last_id = int(toks[0, -1]) if gt > 0 else -1
        hit_lim = (gt >= max_tokens and last_id != eos_id)
        return ans, ('length' if hit_lim else 'stop')

    def cleanup():
        nonlocal model, tok, proc
        del model, tok, proc

    return infer, cleanup


def _load_mplug(snap: Path):
    tok = AutoTokenizer.from_pretrained(snap, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        snap, local_files_only=True, trust_remote_code=True,
        use_safetensors=True, torch_dtype=torch.float16, attn_implementation='sdpa',
    )
    proc = model.init_processor(tok)
    model.eval().requires_grad_(False).to('cuda')
    end_ids = [tok.convert_tokens_to_ids(t) for t in model.terminators]
    end_set = set(end_ids)

    def infer(rgb: Image.Image, sys_msg, q: str, max_tokens: int):
        msgs = []
        if sys_msg:
            msgs.append({'role': 'system', 'content': sys_msg})
        msgs.append({'role': 'user', 'content': '<|image|>\n' + q})
        msgs.append({'role': 'assistant', 'content': ''})
        inp = proc(copy.deepcopy(msgs), images=[rgb], videos=None, cut_enable=True).to('cuda')
        with torch.no_grad():
            feat = model.forward_image(inp.pixel_values)
            ids = model.language_model.generate(
                input_ids=inp.input_ids, image_embeds=feat, media_offset=inp.media_offset,
                attention_mask=inp.get('attention_mask'), pad_token_id=0,
                eos_token_id=end_ids, do_sample=False, max_new_tokens=max_tokens,
            )
        toks = ids[:, inp.input_ids.shape[1]:]
        ans = tok.decode(toks[0], skip_special_tokens=True).strip()
        while toks.shape[1] and int(toks[0, -1]) in end_set:
            toks = toks[:, :-1]
        for layer in getattr(model.language_model.model, 'layers', []):
            sa = getattr(layer, 'self_attn', None)
            if sa is not None and hasattr(sa, 'hyper_k'):
                sa.hyper_k = None
                sa.hyper_v = None
        gt = int(toks.shape[1])
        return ans, ('length' if gt >= max_tokens else 'stop')

    def cleanup():
        nonlocal model, tok, proc
        del model, tok, proc

    return infer, cleanup


def _load_qwen2vl(snap: Path):
    proc = AutoProcessor.from_pretrained(
        snap, local_files_only=True, trust_remote_code=False,
        min_pixels=256 * 28 * 28, max_pixels=512 * 28 * 28,
    )
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        snap, local_files_only=True, torch_dtype=torch.float16, attn_implementation='eager',
    )
    model.eval().requires_grad_(False).to('cuda')
    eos_id = proc.tokenizer.eos_token_id

    def infer(rgb: Image.Image, sys_msg, q: str, max_tokens: int):
        msgs = []
        if sys_msg:
            msgs.append({'role': 'system', 'content': sys_msg})
        msgs.append({'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': q}]})
        prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = proc(text=[prompt], images=[rgb], padding=True, return_tensors='pt')
        inp = {k: (v.to('cuda', dtype=torch.float16) if v.is_floating_point() else v.to('cuda')) for k, v in inp.items()}
        with torch.inference_mode():
            gen = model.generate(**inp, do_sample=False, max_new_tokens=max_tokens, return_dict_in_generate=True)
        out_ids = gen.sequences[0, inp['input_ids'].shape[1]:].cpu().tolist()
        ans = proc.tokenizer.decode(out_ids, skip_special_tokens=True).strip()
        gt = len(out_ids)
        last_id = out_ids[-1] if gt > 0 else -1
        hit_lim = (gt >= max_tokens and last_id != eos_id)
        return ans, ('length' if hit_lim else 'stop')

    def cleanup():
        nonlocal model, proc
        del model, proc

    return infer, cleanup


def load_model(model_id: str):
    if model_id not in MODEL_SNAPS:
        raise ValueError(f'Unknown local model: {model_id}')
    snap = MODEL_SNAPS[model_id]
    if not snap.is_dir():
        raise FileNotFoundError(f'Local model directory missing: {snap}')
    if model_id in ('sarchat_internvl2b', 'sarchat_internvl1b', 'base_internvl1b'):
        return _load_internvl(model_id, snap)
    if model_id == 'sarchat_glm2b':
        return _load_glm(snap)
    if model_id == 'sarchat_mplug1b':
        return _load_mplug(snap)
    if model_id == 'qwen2vl2b':
        return _load_qwen2vl(snap)
    raise ValueError(f'Unsupported local model: {model_id}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=list(MODEL_SNAPS.keys()))
    args = parser.parse_args()

    real_stdout = sys.stdout
    torch.set_num_threads(4)

    with redirect_stdout(sys.stderr):
        infer_fn, cleanup_fn = load_model(args.model)

    real_stdout.write(json.dumps({'ready': True, 'model': args.model}, ensure_ascii=False) + '\n')
    real_stdout.flush()

    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            req = json.loads(line)
            if req.get('cmd') == 'quit':
                break
            try:
                rgb = decode_data_url_rgb(req['image_data_url'])
                with redirect_stdout(sys.stderr):
                    ans, finish_reason = infer_fn(
                        rgb,
                        req.get('system_prompt'),
                        req['user_prompt'],
                        int(req.get('max_tokens', 64)),
                    )
                resp = {'ok': True, 'answer': ans, 'finish_reason': finish_reason, 'model_returned': args.model}
            except Exception as exc:
                resp = {'ok': False, 'error': str(exc)}
            real_stdout.write(json.dumps(resp, ensure_ascii=False) + '\n')
            real_stdout.flush()
    finally:
        with redirect_stdout(sys.stderr):
            cleanup_fn()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
