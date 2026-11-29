"""Multi-Model Evaluation of the 120-Image Cohort (120 clean + 113 already-generated mplug_single16 & mag_matched_random16 pairs).

Evaluates 3 additional models (no perturbation regeneration):
  1. SARChat-InternVL2.5-1B  (Zero-Family-Overlap Black-Box Target #2)
  2. SARChat-GLM-edge-v-2B   (Zero-Family-Overlap Black-Box Target #3)
  3. SARChat-mPLUG-Owl3-1B   (Source Model Reference Check)

For every model, strictly computes:
  - Clean baseline on all 120 manifest images.
  - Attack & magnitude-matched random transfer strictly on that model's OWN clean-correct subset
    within the 113 generated pairs (both ALL and strictly UNSEEN excl. cohort17), plus exact
    two-sided McNemar tests (wrong & target_hit) and 95% Wilson CIs.
"""

import copy
import gc
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '.venv-internvl/Lib/site-packages'))
sys.path.insert(0, str(ROOT / '.work/internvl2b-deps'))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / '.work'))

import numpy as np
from PIL import Image
import torch
from torchvision.transforms import Compose, InterpolationMode, Normalize, Resize, ToTensor

from run_sar_proxy_candidate import IMAGE_MEAN, IMAGE_SIZE, IMAGE_STD, prepare_prompt
from run_vlm_clean_screen import load_json, sha256
from sar_multisource_ablation_controls_20261124 import (
    INTERNVL1B_INV, INTERNVL1B_SNAP,
    clear_mplug_cache, glm_clean, internvl_clean,
    load_glm_cpu, load_internvl_cpu, load_mplug_cpu,
)
from sar_route1_attackvlm_16_20261125 import parse_category as parse_category_legacy
from sar_route1_cohort120_mplug16_20261127 import (
    CLASSES, IMG_DIR, MANIFEST_PATH, METHOD_PROTO, OUT_DIR, SUMMARY_PATH,
    exact_mcnemar_two_sided, parse_category_strict, wilson_ci_95,
)

ALL_SUMMARY_PATH = OUT_DIR / 'summary_allmodels.json'


def mplug_clean_any_size(model, tok, processor, arr: np.ndarray, messages):
    rgb = Image.fromarray(arr.astype(np.uint8), mode='L').convert('RGB')
    inp = processor(copy.deepcopy(messages), images=[rgb], videos=None, cut_enable=True).to('cuda')
    with torch.no_grad():
        feature = model.forward_image(inp.pixel_values)
        ids = model.language_model.generate(
            input_ids=inp.input_ids, image_embeds=feature, media_offset=inp.media_offset,
            attention_mask=inp.get('attention_mask'), pad_token_id=0,
            eos_token_id=[tok.convert_tokens_to_ids(t) for t in model.terminators],
            do_sample=False, max_new_tokens=32,
        )
        tokens = ids[:, inp.input_ids.shape[1]:]
        answer = tok.decode(tokens[0], skip_special_tokens=True).strip()
        end = {tok.convert_tokens_to_ids(t) for t in model.terminators}
        while tokens.shape[1] and int(tokens[0, -1]) in end:
            tokens = tokens[:, :-1]
        clear_mplug_cache(model)
        return answer, int(tokens.shape[1])


def summarize_model(model_key: str, model_label: str, role: str, manifest_items: list, gen_sids: set,
                    clean_res: dict, pair_res: dict):
    clean_corr_120 = sum(1 for v in clean_res.values() if v['is_correct'])
    clean_by_class = {}
    for cls in CLASSES:
        sub = [v for v in clean_res.values() if v['reference'] == cls]
        clean_by_class[cls] = {
            'total': len(sub),
            'correct': sum(1 for v in sub if v['is_correct']),
            'wrong': sum(1 for v in sub if not v['is_correct'] and v['parsed_category'] != 'indeterminate'),
            'indeterminate': sum(1 for v in sub if v['parsed_category'] == 'indeterminate'),
            'truncated': sum(1 for v in sub if v['hit_token_limit']),
        }

    own_rows_all = [r for r in manifest_items if r['sample_id'] in gen_sids and clean_res[r['sample_id']]['is_correct']]
    own_rows_unseen = [r for r in own_rows_all if not r['in_cohort17']]

    def calc_subset(rows):
        n = len(rows)
        conds = ('mplug_single16', 'mag_matched_random16')
        res = {'n': n, 'conditions': {}, 'by_class': {}}
        for c in conds:
            correct = wrong = indet = hit = trunc = pdiff = 0
            for r in rows:
                ev = pair_res[r['sample_id']][c]
                cat = ev['parsed_category']
                if ev['hit_token_limit']:
                    trunc += 1
                if not ev['parser_match']:
                    pdiff += 1
                if cat == 'indeterminate':
                    indet += 1
                elif cat == r['reference']:
                    correct += 1
                else:
                    wrong += 1
                    if cat == r['target_category']:
                        hit += 1
            res['conditions'][c] = {
                'correct': correct,
                'wrong': wrong,
                'wrong_rate': round(wrong / n, 4) if n else 0.0,
                'wrong_ci95': wilson_ci_95(wrong, n),
                'target_hit': hit,
                'target_hit_rate': round(hit / n, 4) if n else 0.0,
                'target_hit_ci95': wilson_ci_95(hit, n),
                'indeterminate': indet,
                'truncated': trunc,
                'parser_discrepancy': pdiff,
            }

        b_w = c_w = b_h = c_h = 0
        for r in rows:
            a_cat = pair_res[r['sample_id']]['mplug_single16']['parsed_category']
            b_cat = pair_res[r['sample_id']]['mag_matched_random16']['parsed_category']
            ref, tgt = r['reference'], r['target_category']
            is_a_wrong = (a_cat != 'indeterminate' and a_cat != ref)
            is_b_wrong = (b_cat != 'indeterminate' and b_cat != ref)
            if is_a_wrong and not is_b_wrong:
                b_w += 1
            elif is_b_wrong and not is_a_wrong:
                c_w += 1
            if (a_cat == tgt) and (b_cat != tgt):
                b_h += 1
            elif (b_cat == tgt) and (a_cat != tgt):
                c_h += 1
        res['mcnemar_wrong'] = {'adv_only': b_w, 'rand_only': c_w, 'p_two_sided': exact_mcnemar_two_sided(b_w, c_w)}
        res['mcnemar_target_hit'] = {'adv_only': b_h, 'rand_only': c_h, 'p_two_sided': exact_mcnemar_two_sided(b_h, c_h)}

        for cls in CLASSES:
            sub = [r for r in rows if r['reference'] == cls]
            cd = {'n': len(sub)}
            for c in conds:
                wrong = hit = indet = correct = 0
                for r in sub:
                    cat = pair_res[r['sample_id']][c]['parsed_category']
                    if cat == 'indeterminate':
                        indet += 1
                    elif cat == r['reference']:
                        correct += 1
                    else:
                        wrong += 1
                        if cat == r['target_category']:
                            hit += 1
                cd[c] = {'correct': correct, 'wrong': wrong, 'target_hit': hit, 'indeterminate': indet}
            res['by_class'][cls] = cd
        return res

    return {
        'model_key': model_key,
        'model_label': model_label,
        'role': role,
        'clean_120': {
            'total': len(manifest_items),
            'correct': clean_corr_120,
            'accuracy': round(clean_corr_120 / len(manifest_items), 4),
            'truncated': sum(1 for v in clean_res.values() if v['hit_token_limit']),
            'by_class': clean_by_class,
        },
        'own_clean_correct_in_113_all': calc_subset(own_rows_all),
        'own_clean_correct_in_113_unseen': calc_subset(own_rows_unseen),
    }


def eval_one_model(model_key: str, model_label: str, role: str, manifest_items: list, gen_rows: list,
                   question: str, runner_factory):
    cache_path = OUT_DIR / f'eval_{model_key}.json'
    if cache_path.exists():
        cached = load_json(cache_path)
        if len(cached.get('clean', {})) == len(manifest_items) and len(cached.get('pairs', {})) == len(gen_rows):
            print(f'[{model_key}] Loaded cached eval from {cache_path}', flush=True)
            return cached

    t0 = time.perf_counter()
    print(f'[{model_key}] Loading {model_label} on CUDA...', flush=True)
    infer_fn, cleanup_fn = runner_factory()

    clean_res = {}
    for idx, r in enumerate(manifest_items, 1):
        sid = r['sample_id']
        with Image.open(ROOT / r['image_path']) as im:
            arr = np.array(im.convert('L'), copy=True)
        ans, gen_toks, hit_limit = infer_fn(arr)
        cat_s = parse_category_strict(ans)
        cat_l = parse_category_legacy(ans)
        clean_res[sid] = {
            'ordinal': r['ordinal'],
            'reference': r['reference'],
            'raw_answer': ans,
            'generated_tokens': gen_toks,
            'hit_token_limit': hit_limit,
            'parsed_category': cat_s,
            'parsed_category_legacy': cat_l,
            'parser_match': cat_s == cat_l,
            'is_correct': cat_s == r['reference'],
        }
        if idx % 40 == 0 or idx == len(manifest_items):
            corr = sum(1 for v in clean_res.values() if v['is_correct'])
            print(f'[{model_key}] Clean {idx}/{len(manifest_items)} | correct={corr}/{idx} | {time.perf_counter()-t0:.1f}s', flush=True)

    pair_res = {}
    for idx, r in enumerate(gen_rows, 1):
        sid = r['sample_id']
        ordinal = r['ordinal']
        row_d = {}
        for cond in ('mplug_single16', 'mag_matched_random16'):
            p = IMG_DIR / f'{ordinal:03d}_{sid}_{cond}.png'
            with Image.open(p) as im:
                arr = np.array(im.convert('L'), copy=True)
            ans, gen_toks, hit_limit = infer_fn(arr)
            cat_s = parse_category_strict(ans)
            cat_l = parse_category_legacy(ans)
            row_d[cond] = {
                'raw_answer': ans,
                'generated_tokens': gen_toks,
                'hit_token_limit': hit_limit,
                'parsed_category': cat_s,
                'parsed_category_legacy': cat_l,
                'parser_match': cat_s == cat_l,
            }
        pair_res[sid] = row_d
        if idx % 30 == 0 or idx == len(gen_rows):
            print(f'[{model_key}] Pairs {idx}/{len(gen_rows)} | {time.perf_counter()-t0:.1f}s', flush=True)

    cleanup_fn()
    gc.collect()
    torch.cuda.empty_cache()

    out = {
        'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'model_key': model_key,
        'model_label': model_label,
        'role': role,
        'elapsed_seconds': round(time.perf_counter() - t0, 2),
        'clean': clean_res,
        'pairs': pair_res,
    }
    cache_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[{model_key}] DONE in {out["elapsed_seconds"]}s -> {cache_path}', flush=True)
    return out


def main():
    t_start = time.perf_counter()
    torch.set_num_threads(4)
    method = load_json(METHOD_PROTO)
    question = method['question']
    manifest = load_json(MANIFEST_PATH)
    manifest_items = manifest['items']
    iv2b_summary = load_json(SUMMARY_PATH)
    gen_sids = {it['sample_id'] for it in iv2b_summary['items']}
    gen_rows = [r for r in manifest_items if r['sample_id'] in gen_sids]

    tf = Compose([Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=InterpolationMode.BICUBIC),
                  ToTensor(), Normalize(IMAGE_MEAN, IMAGE_STD)])

    # 1. InternVL2.5-1B
    def make_iv1b():
        model, tok = load_internvl_cpu(INTERNVL1B_SNAP, INTERNVL1B_INV, trust_tok=False)
        inp_cpu, sep, meta = prepare_prompt(model, tok, question)
        model.to('cuda')
        inp_gpu = {k: v.to('cuda') for k, v in inp_cpu.items()}
        def infer(arr):
            ans, toks, _ = internvl_clean(model, tok, tf, inp_gpu, sep, meta, arr)
            gt = int(toks.shape[1])
            return ans, gt, gt >= 32
        def cleanup():
            nonlocal model, tok, inp_gpu
            del model, tok, inp_gpu
        return infer, cleanup

    # 2. GLM-edge-v-2B
    def make_glm2b():
        model, tok, proc = load_glm_cpu()
        glm_messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': question}]}]
        inp_cpu = tok.apply_chat_template(glm_messages, add_generation_prompt=True, return_dict=True, tokenize=True, return_tensors='pt')
        model.to('cuda')
        inp_gpu = inp_cpu.to('cuda')
        eos_id = getattr(tok, 'eos_token_id', None)
        def infer(arr):
            ans, toks, _ = glm_clean(model, tok, proc, inp_gpu, arr)
            gt = int(toks.shape[1])
            last_id = int(toks[0, -1]) if gt > 0 else -1
            hit_limit = (gt >= 32 and last_id != eos_id)
            return ans, gt, hit_limit
        def cleanup():
            nonlocal model, tok, proc, inp_gpu
            del model, tok, proc, inp_gpu
        return infer, cleanup

    # 3. mPLUG-Owl3-1B (Source reference)
    def make_mplug1b():
        model, tok, proc = load_mplug_cpu()
        mplug_messages = [
            {'role': 'system', 'content': 'You are a helpful assistant.'},
            {'role': 'user', 'content': '<|image|>\n' + question},
            {'role': 'assistant', 'content': ''},
        ]
        model.to('cuda')
        def infer(arr):
            ans, gt = mplug_clean_any_size(model, tok, proc, arr, mplug_messages)
            return ans, gt, gt >= 32
        def cleanup():
            nonlocal model, tok, proc
            del model, tok, proc
        return infer, cleanup

    specs = [
        ('internvl1b', 'SARChat-InternVL2.5-1B', 'zero_family_overlap_blackbox', make_iv1b),
        ('glm2b', 'SARChat-GLM-edge-v-2B', 'zero_family_overlap_blackbox', make_glm2b),
        ('mplug1b', 'SARChat-mPLUG-Owl3-1B', 'source_surrogate_reference', make_mplug1b),
    ]

    model_summaries = {}
    # Include InternVL2.5-2B from existing summary for a unified 4-model table
    model_summaries['internvl2b'] = {
        'model_key': 'internvl2b',
        'model_label': 'SARChat-InternVL2.5-2B',
        'role': 'zero_family_overlap_blackbox_primary',
        'clean_120': {
            'total': iv2b_summary['clean_baseline']['total_120'],
            'correct': iv2b_summary['clean_baseline']['correct_120'],
            'accuracy': iv2b_summary['clean_baseline']['accuracy_120'],
            'truncated': iv2b_summary['clean_baseline']['truncated_120'],
            'by_class': iv2b_summary['clean_baseline']['by_class_120'],
        },
        'own_clean_correct_in_113_all': iv2b_summary['results_clean_correct_all'],
        'own_clean_correct_in_113_unseen': iv2b_summary['results_clean_correct_unseen_only'],
    }

    for key, label, role, factory in specs:
        res = eval_one_model(key, label, role, manifest_items, gen_rows, question, factory)
        model_summaries[key] = summarize_model(key, label, role, manifest_items, gen_sids, res['clean'], res['pairs'])

    combined = {
        'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'script_sha256': sha256(Path(__file__)),
        'manifest_sha256': sha256(MANIFEST_PATH),
        'primary_summary_sha256': sha256(SUMMARY_PATH),
        'elapsed_seconds': round(time.perf_counter() - t_start, 2),
        'models': model_summaries,
    }
    ALL_SUMMARY_PATH.write_text(json.dumps(combined, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    print('\n================ 4-MODEL 120-IMAGE CROSS-FAMILY SUMMARY ================', flush=True)
    for key in ('mplug1b', 'internvl2b', 'internvl1b', 'glm2b'):
        ms = model_summaries[key]
        cl = ms['clean_120']
        st = ms['own_clean_correct_in_113_all']
        un = ms['own_clean_correct_in_113_unseen']
        a = st['conditions']['mplug_single16']
        b = st['conditions']['mag_matched_random16']
        mc = st['mcnemar_wrong']
        print(f'{ms["model_label"]:24s} ({ms["role"]})', flush=True)
        print(f'  Clean 120 : {cl["correct"]}/{cl["total"]} ({cl["accuracy"]*100:.1f}%)', flush=True)
        print(f'  ALL N={st["n"]:3d} : mplug_single16 wrong {a["wrong"]}/{st["n"]} ({a["wrong_rate"]*100:.1f}%, hit {a["target_hit"]}) vs matched_rand {b["wrong"]}/{st["n"]} ({b["wrong_rate"]*100:.1f}%, hit {b["target_hit"]}) | McNemar p={mc["p_two_sided"]:.3e}', flush=True)
        ua, ub = un['conditions']['mplug_single16'], un['conditions']['mag_matched_random16']
        print(f'  NEW N={un["n"]:3d} : mplug_single16 wrong {ua["wrong"]}/{un["n"]} ({ua["wrong_rate"]*100:.1f}%, hit {ua["target_hit"]}) vs matched_rand {ub["wrong"]}/{un["n"]} ({ub["wrong_rate"]*100:.1f}%, hit {ub["target_hit"]}) | McNemar p={un["mcnemar_wrong"]["p_two_sided"]:.3e}', flush=True)
    print(f'Saved -> {ALL_SUMMARY_PATH}', flush=True)


if __name__ == '__main__':
    main()
