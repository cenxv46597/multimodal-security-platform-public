"""Vision-only offline GPU worker for real-time DI-TI-MI Visual Prototype Matching (VPM) attacks.

Strips the LLM decoder (`language_model`) on CPU before moving the vision encoder + projector
to CUDA, reducing VRAM footprint to < 1.5 GiB and enabling fast batched gradient optimization
on 6 GiB GPUs without colliding with subsequent target VLM inference.

Protocol (JSON Lines over stdin -> stdout; diagnostics go to stderr):
  1. Startup ready signal:
       {"ready": true, "surrogate_model": "<sarchat_mplug1b|sarchat_internvl1b>"}
  2. Per-image attack request:
       {
         "image_data_url": "data:image/png;base64,...",
         "reference": "ship" | null,
         "target": "tank",
         "eps": 16,
         "steps": 8,
         "seed": 20261208
       }
     Response:
       {
         "adv_png_b64": "...",
         "rnd_png_b64": "...",
         "linf_8bit": 16,
         "mad_8bit": 11.42,
         "initial_loss": -0.1234,
         "final_loss": 0.4567,
         "elapsed_seconds": 4.12
       }
  3. On EOF or {"cmd": "quit"}, frees CUDA memory and exits.
"""

import argparse
import base64
import gc
import io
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / '.venv-internvl/Lib/site-packages'))
sys.path.insert(0, str(ROOT / '.work/internvl2b-deps'))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers import AutoModel, AutoModelForCausalLM  # noqa: E402

CLASSES = ('ship', 'aircraft', 'car', 'tank', 'bridge', 'harbor')
IMAGE_SIZE = 448
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)
SCALE_POOL = (0, 384, 448, 512, 672)

SURROGATE_SNAPS = {
    'sarchat_mplug1b': ROOT / 'models/SARChat-mPLUG-Owl3-1B/master-20261108',
    'sarchat_internvl1b': ROOT / 'models/SARChat-InternVL2.5-1B/6c963963',
}
PROTOTYPES_PATH = Path(__file__).resolve().parent / 'vpm_prototypes.json'


def make_ti_kernel(size: int = 5, sigma: float = 1.0) -> torch.Tensor:
    coords = torch.arange(size, dtype=torch.float32, device='cuda') - (size - 1) / 2.0
    g1d = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g2d = torch.outer(g1d, g1d)
    g2d = g2d / g2d.sum()
    return g2d.view(1, 1, size, size)


def apply_input_diversity(x: torch.Tensor, scale_size: int, shift_y: int, shift_x: int) -> torch.Tensor:
    y = x
    if shift_y != 0 or shift_x != 0:
        y = torch.roll(y, shifts=(shift_y, shift_x), dims=(-2, -1))
    if scale_size > 0:
        h, w = y.shape[-2:]
        b = F.interpolate(y, size=(scale_size, scale_size), mode='bicubic', align_corners=False, antialias=True).clamp(0, 1)
        y = F.interpolate(b, size=(h, w), mode='bicubic', align_corners=False, antialias=True).clamp(0, 1)
    return y


def _clear_mplug_cache(model) -> None:
    for m in model.modules():
        if isinstance(getattr(m, 'visual_cache', None), dict):
            m.visual_cache.clear()


def _mplug_preprocess(x: torch.Tensor) -> torch.Tensor:
    image = x.repeat(1, 3, 1, 1)
    glob = F.interpolate(image, size=(384, 384), mode='bicubic', align_corners=False, antialias=True).clamp(0, 1)
    return (glob - 0.5) / 0.5


def _mplug_visual(model, tiles_fp16: torch.Tensor) -> torch.Tensor:
    hidden = model.vision_model(tiles_fp16, output_hidden_states=True).hidden_states[-2]
    return model.vision2text_model(hidden)


def _synthesize_fallback_chip(cls: str, variant: int) -> np.ndarray:
    """Procedural SAR scatterer fallback used only if precomputed prototype vectors are absent."""
    size = 256
    rng = np.random.default_rng(202612030 + CLASSES.index(cls) * 97 + variant * 13)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx, cy = 128.0 + (variant - 1) * 9.0, 128.0 - (variant - 1) * 7.0
    sigma = np.full((size, size), 0.14, dtype=np.float32)
    if cls == 'ship':
        sigma[:] = 0.045
        ang = 0.35 + 0.18 * variant
        u = (xx - cx) * math.cos(ang) + (yy - cy) * math.sin(ang)
        v = -(xx - cx) * math.sin(ang) + (yy - cy) * math.cos(ang)
        sigma[((u / 34.0) ** 2 + (v / 8.5) ** 2) <= 1.0] = 2.2
    elif cls == 'aircraft':
        sigma[:] = 0.18
        sigma[np.abs(xx - cx) <= 28.0] = 0.055
        fuselage = (np.abs(xx - cx) <= 3.5) & (np.abs(yy - cy) <= 22.0)
        wings = (np.abs(xx - cx) <= 24.0) & (np.abs((yy - cy) - 0.25 * np.abs(xx - cx)) <= 3.2)
        sigma[fuselage | wings] = 2.85
    elif cls == 'car':
        sigma[:] = 0.22
        sigma[np.abs(yy - cy) <= 14.0] = 0.07
        for dx in (-36.0, 0.0, 34.0):
            sigma[(np.abs(xx - (cx + dx)) <= 7.0) & (np.abs(yy - (cy - 4.0)) <= 3.8)] = 2.55
    elif cls == 'tank':
        sigma[:] = 0.20
        for ox in (-34.0, 34.0):
            for oy in (-34.0, 34.0):
                r = np.sqrt((xx - (cx + ox)) ** 2 + (yy - (cy + oy)) ** 2)
                sigma[(r >= 13.5) & (r <= 18.0)] = 2.95
    elif cls == 'bridge':
        sigma[:] = 0.28
        sigma[np.abs((xx - 128.0) + 0.22 * (yy - 128.0)) <= 46.0] = 0.04
        sigma[np.abs((yy - cy) - 0.18 * (xx - 128.0)) <= 4.5] = 2.75
    else:
        sigma[:, :132] = 0.045
        sigma[:, 132:] = 0.34
        jetty = ((np.abs(yy - 82.0) <= 3.5) & (xx >= 76.0) & (xx <= 136.0)) | (
            (np.abs(xx - 76.0) <= 3.5) & (yy >= 82.0) & (yy <= 156.0)
        )
        sigma[jetty] = 2.8
    speckle = rng.gamma(shape=6.0, scale=1.0 / 6.0, size=(size, size)).astype(np.float32)
    db = 10.0 * np.log10(sigma * speckle + 1e-4)
    norm = np.clip((db - (-16.0)) / (5.5 - (-16.0)), 0.0, 1.0)
    return np.round(norm * 255.0).astype(np.uint8)


def load_surrogate_backend(surrogate_id: str):
    if surrogate_id not in SURROGATE_SNAPS:
        raise ValueError(f'Unsupported surrogate model: {surrogate_id}')
    snap = SURROGATE_SNAPS[surrogate_id]
    if not snap.is_dir():
        raise FileNotFoundError(f'Surrogate snapshot missing: {snap}')
    ti_kernel = make_ti_kernel(5, 1.0)

    if surrogate_id == 'sarchat_mplug1b':
        model = AutoModelForCausalLM.from_pretrained(
            snap, local_files_only=True, trust_remote_code=True,
            use_safetensors=True, torch_dtype=torch.float16, attn_implementation='sdpa',
        )
        # Move ONLY vision submodules to CUDA and delete the LLM decoder from RAM/VRAM
        model.vision_model.eval().requires_grad_(False).to('cuda')
        model.vision2text_model.eval().requires_grad_(False).to('cuda')
        if hasattr(model, 'language_model'):
            del model.language_model
        if hasattr(model, 'lm_head'):
            del model.lm_head
        gc.collect()

        def embed_nograd(arr: np.ndarray) -> torch.Tensor:
            x = torch.tensor(arr, device='cuda', dtype=torch.float32).div(255.0).view(1, 1, *arr.shape)
            tile = _mplug_preprocess(x).to(torch.float16)
            with torch.no_grad():
                emb = _mplug_visual(model, tile).float().mean(dim=1)
                _clear_mplug_cache(model)
            return F.normalize(emb, dim=-1).detach().cpu()

        def step_grad(
            arr: np.ndarray,
            tgt_p_gpu: torch.Tensor,
            cln_e_gpu: torch.Tensor,
            src_p_gpu: torch.Tensor | None,
            scale_size: int,
            sy: int,
            sx: int,
        ) -> tuple[np.ndarray, float]:
            x = torch.tensor(arr, device='cuda', dtype=torch.float32).div(255.0).view(1, 1, *arr.shape).requires_grad_(True)
            x_div = apply_input_diversity(x, scale_size, sy, sx)
            tile = _mplug_preprocess(x_div)
            v = _mplug_visual(model, tile.to(torch.float16)).float().mean(dim=1)
            emb = F.normalize(v, dim=-1)
            if src_p_gpu is not None:
                loss = (emb * tgt_p_gpu).sum() - 0.5 * (emb * cln_e_gpu).sum() - 0.5 * (emb * src_p_gpu).sum()
            else:
                loss = (emb * tgt_p_gpu).sum() - 1.0 * (emb * cln_e_gpu).sum()
            raw_grad, = torch.autograd.grad(loss, x)
            _clear_mplug_cache(model)
            ti_grad = F.conv2d(raw_grad, ti_kernel, padding=2)
            return ti_grad.detach().cpu().numpy()[0, 0], float(loss.detach().cpu())

        def cleanup():
            nonlocal model
            del model
            gc.collect()
            torch.cuda.empty_cache()

        return embed_nograd, step_grad, cleanup

    # sarchat_internvl1b
    model = AutoModel.from_pretrained(
        snap, local_files_only=True, trust_remote_code=True,
        use_safetensors=True, torch_dtype=torch.float16,
        attn_implementation='eager', use_flash_attn=False,
    )
    model.vision_model.eval().requires_grad_(False).to('cuda')
    model.mlp1.eval().requires_grad_(False).to('cuda')
    if hasattr(model, 'language_model'):
        del model.language_model
    gc.collect()
    mean_t = torch.tensor(IMAGE_MEAN, device='cuda', dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGE_STD, device='cuda', dtype=torch.float32).view(1, 3, 1, 1)

    def embed_nograd(arr: np.ndarray) -> torch.Tensor:
        x = torch.tensor(arr, device='cuda', dtype=torch.float32).div(255.0).view(1, 1, *arr.shape)
        sur = F.interpolate(x.repeat(1, 3, 1, 1), size=(IMAGE_SIZE, IMAGE_SIZE), mode='bicubic', align_corners=False, antialias=True).clamp(0, 1)
        sur = (sur - mean_t) / std_t
        with torch.no_grad():
            emb = model.extract_feature(sur.to(torch.float16)).float().mean(dim=1)
        return F.normalize(emb, dim=-1).detach().cpu()

    def step_grad(
        arr: np.ndarray,
        tgt_p_gpu: torch.Tensor,
        cln_e_gpu: torch.Tensor,
        src_p_gpu: torch.Tensor | None,
        scale_size: int,
        sy: int,
        sx: int,
    ) -> tuple[np.ndarray, float]:
        x = torch.tensor(arr, device='cuda', dtype=torch.float32).div(255.0).view(1, 1, *arr.shape).requires_grad_(True)
        x_div = apply_input_diversity(x, scale_size, sy, sx)
        sur = F.interpolate(x_div.repeat(1, 3, 1, 1), size=(IMAGE_SIZE, IMAGE_SIZE), mode='bicubic', align_corners=False, antialias=True).clamp(0, 1)
        sur = (sur - mean_t) / std_t
        v = model.extract_feature(sur.to(torch.float16)).float().mean(dim=1)
        emb = F.normalize(v, dim=-1)
        if src_p_gpu is not None:
            loss = (emb * tgt_p_gpu).sum() - 0.5 * (emb * cln_e_gpu).sum() - 0.5 * (emb * src_p_gpu).sum()
        else:
            loss = (emb * tgt_p_gpu).sum() - 1.0 * (emb * cln_e_gpu).sum()
        raw_grad, = torch.autograd.grad(loss, x)
        ti_grad = F.conv2d(raw_grad, ti_kernel, padding=2)
        return ti_grad.detach().cpu().numpy()[0, 0], float(loss.detach().cpu())

    def cleanup():
        nonlocal model
        del model
        gc.collect()
        torch.cuda.empty_cache()

    return embed_nograd, step_grad, cleanup


def load_or_compute_prototypes(surrogate_id: str, embed_nograd) -> dict[str, torch.Tensor]:
    if PROTOTYPES_PATH.is_file():
        blob = json.loads(PROTOTYPES_PATH.read_text(encoding='utf-8'))
        entry = (blob.get('models') or {}).get(surrogate_id)
        if entry and all(c in entry.get('prototypes_f16_b64', {}) for c in CLASSES):
            dim = int(entry['dim'])
            out = {}
            for c in CLASSES:
                raw = base64.b64decode(entry['prototypes_f16_b64'][c])
                vec = np.frombuffer(raw, dtype=np.float16).astype(np.float32).copy()
                if vec.size != dim:
                    raise ValueError(f'Prototype dimension mismatch for {surrogate_id}/{c}')
                t = torch.from_numpy(vec).view(1, dim)
                out[c] = F.normalize(t, dim=-1)
            return out

    # Fallback: embed procedural SAR scatterer templates across 8 variants per class
    out = {}
    for c in CLASSES:
        embs = [embed_nograd(_synthesize_fallback_chip(c, k)) for k in range(8)]
        out[c] = F.normalize(torch.cat(embs, dim=0).mean(dim=0, keepdim=True), dim=-1)
    return out


def decode_gray_data_url(data_url: str) -> np.ndarray:
    if ',' not in data_url:
        raise ValueError('Invalid data URL')
    raw = base64.b64decode(data_url.split(',', 1)[1])
    with Image.open(io.BytesIO(raw)) as im:
        return np.array(im.convert('L'), copy=True, dtype=np.uint8)


def encode_png_b64(arr_u8: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr_u8.astype(np.uint8)).save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode('ascii')


def run_attack_request(req: dict, embed_nograd, step_grad, protos_gpu: dict[str, torch.Tensor]) -> dict:
    t0 = time.perf_counter()
    orig_u8 = decode_gray_data_url(req['image_data_url'])
    orig = orig_u8.astype(np.int16)
    target = req['target']
    if target not in CLASSES:
        raise ValueError(f'Unsupported target class: {target}')
    reference = req.get('reference')
    if reference not in CLASSES:
        reference = None
    eps = int(req.get('eps', 16))
    steps = int(req.get('steps', 8))
    seed = int(req.get('seed', 20261208))
    step_size = max(1, int(math.ceil(2.0 * eps / max(1, steps))))

    rng_div = np.random.default_rng(seed)
    di_schedule = [
        (SCALE_POOL[s % len(SCALE_POOL)], int(rng_div.integers(-8, 9)), int(rng_div.integers(-8, 9)))
        for s in range(steps)
    ]

    clean_emb_gpu = embed_nograd(orig_u8).to('cuda')
    tgt_p_gpu = protos_gpu[target]
    src_p_gpu = protos_gpu[reference] if (reference and reference != target) else None

    curr = orig.copy()
    mom = np.zeros_like(orig, dtype=np.float32)
    initial_loss = None
    final_loss = 0.0
    for step_idx, (scale_size, sy, sx) in enumerate(di_schedule):
        g, loss_val = step_grad(curr.astype(np.uint8), tgt_p_gpu, clean_emb_gpu, src_p_gpu, scale_size, sy, sx)
        if initial_loss is None:
            initial_loss = loss_val
        final_loss = loss_val
        norm = float(np.mean(np.abs(g)))
        if not np.isfinite(norm) or norm <= 1e-12:
            raise ValueError(f'Invalid surrogate gradient norm at step {step_idx}: {norm}')
        mom = mom + (g / norm)
        step_delta = step_size * np.sign(mom).astype(np.int16)
        curr = np.clip(np.clip(curr + step_delta, orig - eps, orig + eps), 0, 255).astype(np.int16)

    adv_u8 = curr.astype(np.uint8)
    magnitude = np.abs(curr - orig)
    if int(magnitude.max()) > eps:
        raise ValueError('L-infinity budget violated during VPM projection')

    # Exact pixel-wise magnitude-matched random-sign control
    rng_rnd = np.random.default_rng(seed + 9973)
    signs = rng_rnd.choice(np.array([-1, 1], dtype=np.int16), size=orig.shape)
    signs[(orig + magnitude > 255)] = -1
    signs[(orig - magnitude < 0)] = 1
    rnd_i16 = orig + signs * magnitude
    if not np.array_equal(np.abs(rnd_i16 - orig), magnitude):
        raise ValueError('Magnitude-matched random control mismatch')
    rnd_u8 = rnd_i16.astype(np.uint8)

    return {
        'adv_png_b64': encode_png_b64(adv_u8),
        'rnd_png_b64': encode_png_b64(rnd_u8),
        'linf_8bit': int(magnitude.max()),
        'mad_8bit': round(float(magnitude.mean()), 4),
        'initial_loss': round(float(initial_loss if initial_loss is not None else 0.0), 6),
        'final_loss': round(float(final_loss), 6),
        'elapsed_seconds': round(time.perf_counter() - t0, 3),
    }


def export_prototypes_cli(draft_pool_path: Path, out_path: Path) -> int:
    rows = json.loads(draft_pool_path.read_text(encoding='utf-8'))['rows']
    proto_imgs = {c: [] for c in CLASSES}
    for row in rows:
        c = row['reference']
        if c in proto_imgs and len(proto_imgs[c]) < 8:
            with Image.open(ROOT / row['image_path']) as im:
                proto_imgs[c].append(np.array(im.convert('L'), copy=True, dtype=np.uint8))
    for c in CLASSES:
        if len(proto_imgs[c]) != 8:
            raise ValueError(f'Expected 8 prototype images for {c}, got {len(proto_imgs[c])}')

    models_out = {}
    for sid in ('sarchat_mplug1b', 'sarchat_internvl1b'):
        embed_nograd, _, cleanup = load_surrogate_backend(sid)
        try:
            protos_b64 = {}
            dim = None
            for c in CLASSES:
                vec = F.normalize(
                    torch.cat([embed_nograd(a) for a in proto_imgs[c]], dim=0).mean(dim=0, keepdim=True),
                    dim=-1,
                )
                arr_f16 = vec.squeeze(0).numpy().astype(np.float16)
                dim = int(arr_f16.size)
                protos_b64[c] = base64.b64encode(arr_f16.tobytes()).decode('ascii')
            models_out[sid] = {
                'dim': dim,
                'prototypes_per_class': 8,
                'prototypes_f16_b64': protos_b64,
            }
        finally:
            cleanup()

    payload = {
        'version': 'sar-vpm-prototypes-v1',
        'description': 'L2-normalized 6-class SAR visual encoder prototype centroids (8 disjoint training images per class; zero raw pixels).',
        'classes': list(CLASSES),
        'models': models_out,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'Exported prototypes -> {out_path} ({out_path.stat().st_size} bytes)', flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=tuple(SURROGATE_SNAPS), default='sarchat_mplug1b')
    parser.add_argument('--export-prototypes', type=Path, default=None)
    parser.add_argument('--draft-pool', type=Path, default=ROOT / 'experiments/protocols/sar_mifgsm_expansion_draft_20261117.json')
    args = parser.parse_args()

    if args.export_prototypes is not None:
        return export_prototypes_cli(args.draft_pool, args.export_prototypes)

    real_out = sys.stdout
    sys.stdout = sys.stderr
    embed_nograd, step_grad, cleanup = load_surrogate_backend(args.model)
    try:
        protos_cpu = load_or_compute_prototypes(args.model, embed_nograd)
        protos_gpu = {c: v.to('cuda') for c, v in protos_cpu.items()}
        real_out.write(json.dumps({'ready': True, 'surrogate_model': args.model}) + '\n')
        real_out.flush()
        while True:
            line = sys.stdin.readline()
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            msg = json.loads(line)
            if msg.get('cmd') == 'quit':
                break
            try:
                res = run_attack_request(msg, embed_nograd, step_grad, protos_gpu)
            except Exception as exc:
                res = {'error': str(exc)}
            real_out.write(json.dumps(res, ensure_ascii=False) + '\n')
            real_out.flush()
    finally:
        cleanup()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
