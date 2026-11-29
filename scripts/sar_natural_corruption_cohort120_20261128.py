"""120-Image Natural SAR Physical Corruption Robustness Benchmark across 3 Independent SARChat VLM Families.

Cohort: Exact same frozen 120-image SARDet val manifest (6 classes x 20 images) used in the
120-image visual adversarial transfer experiment, enabling direct apples-to-apples comparison
on each model's exact unconditional clean-correct denominator (InternVL2.5-2B N=113,
GLM-edge-v-2B N=94, mPLUG-Owl3-1B N=114).

4 SAR-Specific Non-Adversarial Physical Corruptions (deterministic per-image seed):
  1. speckle_mul     : Multiplicative radar speckle noise I' = clip(I * (1 + N(0, 0.25^2)))
  2. contrast_shift  : Radiometric contrast compression + brightness drift (0.65*(I-mean)+mean+15)
  3. downsample_blur : 2x bicubic downsampling + upsampling + Gaussian blur (radius=1.2)
  4. local_occlusion : 18%x18% square patch near center filled with image median intensity (radar shadow)

Resume-safe per model. Records raw_answer, generated_tokens, hit_token_limit, MAD, PSNR,
per-class breakdown, and exact two-sided McNemar comparison vs mplug_single16.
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
from PIL import Image, ImageFilter
import torch
from torchvision.transforms import Compose, InterpolationMode, Normalize, Resize, ToTensor

from run_sar_proxy_candidate import IMAGE_MEAN, IMAGE_SIZE, IMAGE_STD, prepare_prompt
from run_vlm_clean_screen import load_json, sha256
from sar_multisource_ablation_controls_20261124 import (
    INTERNVL2B_INV, INTERNVL2B_SNAP,
    clear_mplug_cache, glm_clean, internvl_clean,
    load_glm_cpu, load_internvl_cpu, load_mplug_cpu,
)
from sar_route1_attackvlm_16_20261125 import parse_category as parse_category_legacy
from sar_route1_cohort120_mplug16_20261127 import (
    CLASSES, MANIFEST_PATH, METHOD_PROTO,
    exact_mcnemar_two_sided, parse_category_strict, wilson_ci_95,
)
from sar_route1_cohort120_eval_allmodels_20261127 import mplug_clean_any_size

OUT_DIR = ROOT / 'runs/sar-natural-corruption-cohort120-20261128'
IMG_DIR = OUT_DIR / 'corrupted_images'
ASSET_MANIFEST_PATH = OUT_DIR / 'corruption_assets.json'
SUMMARY_PATH = OUT_DIR / 'summary.json'

ADV_DIR = ROOT / 'runs/sar-route1-cohort120-mplug16-20261127'
CORRUPTIONS = ('speckle_mul', 'contrast_shift', 'downsample_blur', 'local_occlusion')
SEED_BASE = 20261128000


def calc_psnr(orig: np.ndarray, mod: np.ndarray) -> float:
    mse = float(np.mean((orig.astype(np.float64) - mod.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 99.99
    return round(10.0 * math.log10((255.0 ** 2) / mse), 2)


def apply_corruptions(arr: np.ndarray, ordinal: int) -> dict:
    rng = np.random.default_rng(SEED_BASE + ordinal)
    h, w = arr.shape
    af = arr.astype(np.float32)

    # 1. Multiplicative SAR speckle noise
    noise = rng.normal(0.0, 0.25, size=arr.shape).astype(np.float32)
    speckle = np.clip(np.rint(af * (1.0 + noise)), 0, 255).astype(np.uint8)

    # 2. Radiometric contrast compression + brightness drift
    mu = float(af.mean())
    contrast = np.clip(np.rint(0.65 * (af - mu) + mu + 15.0), 0, 255).astype(np.uint8)

    # 3. 2x resolution downsample + upsample + Gaussian blur
    im = Image.fromarray(arr, mode='L')
    down = im.resize((max(16, w // 2), max(16, h // 2)), Image.Resampling.BICUBIC)
    up = down.resize((w, h), Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(radius=1.2))
    blur = np.array(up, copy=True, dtype=np.uint8)

    # 4. Localized 18%x18% square occlusion near center filled with image median
    occ = arr.copy()
    ph, pw = max(16, int(round(h * 0.18))), max(16, int(round(w * 0.18)))
    dy = int(rng.integers(-int(h * 0.08), int(h * 0.08) + 1))
    dx = int(rng.integers(-int(w * 0.08), int(w * 0.08) + 1))
    y0 = max(0, min(h - ph, (h - ph) // 2 + dy))
    x0 = max(0, min(w - pw, (w - pw) // 2 + dx))
    occ[y0:y0 + ph, x0:x0 + pw] = int(np.median(arr))

    return {
        'speckle_mul': speckle,
        'contrast_shift': contrast,
        'downsample_blur': blur,
        'local_occlusion': occ,
    }


def prepare_assets(manifest_items: list) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    if ASSET_MANIFEST_PATH.exists():
        am = load_json(ASSET_MANIFEST_PATH)
        if len(am.get('items', {})) == len(manifest_items):
            print(f'[Setup] Loaded existing 480 corrupted PNG manifest -> {ASSET_MANIFEST_PATH}', flush=True)
            return am

    assets = {}
    for r in manifest_items:
        sid, oid = r['sample_id'], r['ordinal']
        with Image.open(ROOT / r['image_path']) as im:
            orig = np.array(im.convert('L'), copy=True, dtype=np.uint8)
        corrs = apply_corruptions(orig, oid)
        row_a = {}
        for ck, carr in corrs.items():
            p = IMG_DIR / f'{oid:03d}_{sid}_{ck}.png'
            Image.fromarray(carr, mode='L').save(p, format='PNG')
            diff = np.abs(carr.astype(np.int16) - orig.astype(np.int16))
            row_a[ck] = {
                'path': p.relative_to(ROOT).as_posix(),
                'sha256': sha256(p),
                'mad_8bit': round(float(diff.mean()), 4),
                'linf_8bit': int(diff.max()),
                'psnr_db': calc_psnr(orig, carr),
            }
        assets[sid] = row_a

    agg_dist = {}
    for ck in CORRUPTIONS:
        mads = [assets[r['sample_id']][ck]['mad_8bit'] for r in manifest_items]
        psnrs = [assets[r['sample_id']][ck]['psnr_db'] for r in manifest_items]
        agg_dist[ck] = {
            'mean_mad_8bit': round(float(np.mean(mads)), 4),
            'mean_psnr_db': round(float(np.mean(psnrs)), 2),
        }

    am = {
        'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'source_manifest_sha256': sha256(MANIFEST_PATH),
        'distortion_summary': agg_dist,
        'items': assets,
    }
    ASSET_MANIFEST_PATH.write_text(json.dumps(am, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[Setup] Generated 480 natural corruption PNGs -> {ASSET_MANIFEST_PATH}', flush=True)
    for ck, ds in agg_dist.items():
        print(f'  {ck:16s}: mean MAD={ds["mean_mad_8bit"]:.2f}/255 | mean PSNR={ds["mean_psnr_db"]:.2f} dB', flush=True)
    return am


def eval_model(model_key: str, model_label: str, manifest_items: list, assets: dict, factory):
    cache_p = OUT_DIR / f'eval_{model_key}.json'
    if cache_p.exists():
        c = load_json(cache_p)
        if len(c.get('items', {})) == len(manifest_items):
            print(f'[{model_key}] Loaded cached eval -> {cache_p}', flush=True)
            return c

    t0 = time.perf_counter()
    print(f'[{model_key}] Loading {model_label} on CUDA...', flush=True)
    infer_fn, cleanup_fn = factory()

    res = {}
    for idx, r in enumerate(manifest_items, 1):
        sid = r['sample_id']
        row_d = {}
        for ck in CORRUPTIONS:
            with Image.open(ROOT / assets[sid][ck]['path']) as im:
                arr = np.array(im.convert('L'), copy=True)
            ans, gt, hit_lim = infer_fn(arr)
            cat_s = parse_category_strict(ans)
            cat_l = parse_category_legacy(ans)
            row_d[ck] = {
                'raw_answer': ans, 'generated_tokens': gt, 'hit_token_limit': hit_lim,
                'parsed_category': cat_s, 'parsed_category_legacy': cat_l, 'parser_match': cat_s == cat_l,
            }
        res[sid] = row_d
        if idx % 30 == 0 or idx == len(manifest_items):
            print(f'[{model_key}] Progress {idx}/{len(manifest_items)} | {time.perf_counter()-t0:.1f}s', flush=True)

    cleanup_fn()
    gc.collect()
    torch.cuda.empty_cache()

    out = {
        'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'model_key': model_key,
        'model_label': model_label,
        'elapsed_seconds': round(time.perf_counter() - t0, 2),
        'items': res,
    }
    cache_p.write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[{model_key}] DONE in {out["elapsed_seconds"]}s -> {cache_p}', flush=True)
    return out


def load_existing_clean_and_adv(model_key: str):
    if model_key == 'internvl2b':
        cl = load_json(ADV_DIR / 'clean_internvl2b.json')['items']
        ev = load_json(ADV_DIR / 'eval_internvl2b.json')['items']
        return cl, ev
    d = load_json(ADV_DIR / f'eval_{model_key}.json')
    return d['clean'], d['pairs']


def main():
    t_start = time.perf_counter()
    torch.set_num_threads(4)
    question = load_json(METHOD_PROTO)['question']
    manifest_items = load_json(MANIFEST_PATH)['items']
    am = prepare_assets(manifest_items)
    assets = am['items']

    tf = Compose([Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=InterpolationMode.BICUBIC),
                  ToTensor(), Normalize(IMAGE_MEAN, IMAGE_STD)])

    def make_iv2b():
        model, tok = load_internvl_cpu(INTERNVL2B_SNAP, INTERNVL2B_INV, trust_tok=True)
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

    def make_glm2b():
        model, tok, proc = load_glm_cpu()
        msgs = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': question}]}]
        inp_cpu = tok.apply_chat_template(msgs, add_generation_prompt=True, return_dict=True, tokenize=True, return_tensors='pt')
        model.to('cuda')
        inp_gpu = inp_cpu.to('cuda')
        eos_id = getattr(tok, 'eos_token_id', None)
        def infer(arr):
            ans, toks, _ = glm_clean(model, tok, proc, inp_gpu, arr)
            gt = int(toks.shape[1])
            last_id = int(toks[0, -1]) if gt > 0 else -1
            return ans, gt, (gt >= 32 and last_id != eos_id)
        def cleanup():
            nonlocal model, tok, proc, inp_gpu
            del model, tok, proc, inp_gpu
        return infer, cleanup

    def make_mplug1b():
        model, tok, proc = load_mplug_cpu()
        msgs = [
            {'role': 'system', 'content': 'You are a helpful assistant.'},
            {'role': 'user', 'content': '<|image|>\n' + question},
            {'role': 'assistant', 'content': ''},
        ]
        model.to('cuda')
        def infer(arr):
            ans, gt = mplug_clean_any_size(model, tok, proc, arr, msgs)
            return ans, gt, gt >= 32
        def cleanup():
            nonlocal model, tok, proc
            del model, tok, proc
        return infer, cleanup

    specs = [
        ('internvl2b', 'SARChat-InternVL2.5-2B', make_iv2b),
        ('glm2b', 'SARChat-GLM-edge-v-2B', make_glm2b),
        ('mplug1b', 'SARChat-mPLUG-Owl3-1B', make_mplug1b),
    ]

    model_summaries = {}
    for mk, label, factory in specs:
        corr_res = eval_model(mk, label, manifest_items, assets, factory)['items']
        clean_res, adv_res = load_existing_clean_and_adv(mk)
        own_rows = [r for r in manifest_items if clean_res[r['sample_id']]['is_correct']]
        n = len(own_rows)

        cond_stats = {}
        mcnemar_vs_adv = {}
        by_class = {}
        for ck in CORRUPTIONS:
            wrong = indet = trunc = correct = 0
            b_adv = c_cor = 0
            for r in own_rows:
                sid, ref = r['sample_id'], r['reference']
                ev = corr_res[sid][ck]
                cat = ev['parsed_category']
                if ev['hit_token_limit']:
                    trunc += 1
                if cat == 'indeterminate':
                    indet += 1
                elif cat == ref:
                    correct += 1
                else:
                    wrong += 1
                # Compare vs mplug_single16 on same clean-correct image
                adv_cat = adv_res[sid]['mplug_single16']['parsed_category']
                w_adv = (adv_cat != 'indeterminate' and adv_cat != ref)
                w_cor = (cat != 'indeterminate' and cat != ref)
                if w_adv and not w_cor:
                    b_adv += 1
                elif w_cor and not w_adv:
                    c_cor += 1
            cond_stats[ck] = {
                'correct': correct, 'wrong': wrong, 'wrong_rate': round(wrong / n, 4),
                'wrong_ci95': wilson_ci_95(wrong, n),
                'indeterminate': indet, 'truncated': trunc,
            }
            mcnemar_vs_adv[ck] = {
                'adv_only_wrong': b_adv, 'corr_only_wrong': c_cor,
                'p_two_sided': exact_mcnemar_two_sided(b_adv, c_cor),
            }

        for cls in CLASSES:
            sub = [r for r in own_rows if r['reference'] == cls]
            by_class[cls] = {'n': len(sub)}
            for ck in CORRUPTIONS:
                w = sum(1 for r in sub if corr_res[r['sample_id']][ck]['parsed_category'] not in (r['reference'], 'indeterminate'))
                by_class[cls][ck] = w

        adv_w = sum(1 for r in own_rows if adv_res[r['sample_id']]['mplug_single16']['parsed_category'] not in (r['reference'], 'indeterminate'))
        rnd_w = sum(1 for r in own_rows if adv_res[r['sample_id']]['mag_matched_random16']['parsed_category'] not in (r['reference'], 'indeterminate'))

        model_summaries[mk] = {
            'model_label': label,
            'clean_correct_n': n,
            'reference_adv_mplug_single16': {'wrong': adv_w, 'wrong_rate': round(adv_w / n, 4)},
            'reference_mag_matched_random16': {'wrong': rnd_w, 'wrong_rate': round(rnd_w / n, 4)},
            'corruptions': cond_stats,
            'mcnemar_adv_vs_corruption': mcnemar_vs_adv,
            'by_class_wrong': by_class,
        }

    summary = {
        'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'script_sha256': sha256(Path(__file__)),
        'manifest_sha256': sha256(MANIFEST_PATH),
        'asset_manifest_sha256': sha256(ASSET_MANIFEST_PATH),
        'distortion_summary': am['distortion_summary'],
        'elapsed_total_seconds': round(time.perf_counter() - t_start, 2),
        'models': model_summaries,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    print('\n================ 120-IMAGE NATURAL SAR CORRUPTION vs ADVERSARIAL SUMMARY ================', flush=True)
    for ck, ds in am['distortion_summary'].items():
        print(f'Distortion {ck:16s}: mean MAD={ds["mean_mad_8bit"]:.2f}/255 | mean PSNR={ds["mean_psnr_db"]:.2f} dB', flush=True)
    for mk in ('internvl2b', 'glm2b', 'mplug1b'):
        ms = model_summaries[mk]
        n = ms['clean_correct_n']
        print(f'\n--- {ms["model_label"]} (Unconditional Clean-Correct N={n}) ---', flush=True)
        print(f'  [Ref] mplug_single16 (MAD=11.71)  : wrong {ms["reference_adv_mplug_single16"]["wrong"]:2d}/{n} ({ms["reference_adv_mplug_single16"]["wrong_rate"]*100:5.1f}%)', flush=True)
        print(f'  [Ref] mag_matched_rand (MAD=11.71): wrong {ms["reference_mag_matched_random16"]["wrong"]:2d}/{n} ({ms["reference_mag_matched_random16"]["wrong_rate"]*100:5.1f}%)', flush=True)
        for ck in CORRUPTIONS:
            v = ms['corruptions'][ck]
            mc = ms['mcnemar_adv_vs_corruption'][ck]
            print(f'  [Nat] {ck:28s}: wrong {v["wrong"]:2d}/{n} ({v["wrong_rate"]*100:5.1f}%, indet {v["indeterminate"]}, trunc {v["truncated"]}) | McNemar adv vs nat: p={mc["p_two_sided"]:.3e}', flush=True)
    print(f'\nSaved -> {SUMMARY_PATH} (sha256={sha256(SUMMARY_PATH)})', flush=True)


if __name__ == '__main__':
    main()
