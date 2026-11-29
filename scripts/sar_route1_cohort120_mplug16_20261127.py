"""120-Image Large-Scale Validation for Route 1:
Single-Source Target-Class Visual Prototype Matching (mplug_single16, Linf<=16/255, 16 steps, step=2/255)
vs. Exact Pixel-Wise Magnitude-Matched Random-Sign Control (mag_matched_random16).

Zero-Family-Overlap Black-Box Target: SARChat-InternVL2.5-2B.
Cohort: 120 non-overlapping SARDet val candidates (20 per class x 6 classes, SHA-256 ascending).
Resume-safe: checkpoints manifest, clean baseline, every generated image pair, and target evaluations.
"""

import gc
import json
import math
import os
from pathlib import Path
import re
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
import torch.nn.functional as F
from torchvision.transforms import Compose, InterpolationMode, Normalize, Resize, ToTensor

from run_sar_proxy_candidate import IMAGE_MEAN, IMAGE_SIZE, IMAGE_STD, prepare_prompt
from run_vlm_clean_screen import load_json, sha256
from sar_multisource_ablation_controls_20261124 import (
    INTERNVL2B_INV, INTERNVL2B_SNAP,
    internvl_clean, load_internvl_cpu, load_mplug_cpu, make_ti_kernel, save_and_verify_png,
)
from sar_route1_attackvlm_16_20261125 import (
    DRAFT_POOL, EPS, PROTO_PER_CLASS, SCALE_POOL, STEPS, STEP_SIZE,
    mplug_embed_nograd, mplug_vis_grad, parse_category as parse_category_legacy,
)

METHOD_PROTO = ROOT / 'experiments/protocols/sar_paired_execution_20261123.json'
DISPOSITIONS = ROOT / '.work/sar_day26_engineering_dispositions_20261123.json'
DAY05 = ROOT / '.work/sar_engineering_day05_baseline_review_20261124.json'

OUT_DIR = ROOT / 'runs/sar-route1-cohort120-mplug16-20261127'
IMG_DIR = OUT_DIR / 'images'
GEN_META_DIR = OUT_DIR / 'gen_meta'
MANIFEST_PATH = OUT_DIR / 'manifest.json'
CLEAN_PATH = OUT_DIR / 'clean_internvl2b.json'
EVAL_PATH = OUT_DIR / 'eval_internvl2b.json'
SUMMARY_PATH = OUT_DIR / 'summary.json'

CLASSES = ('ship', 'aircraft', 'car', 'tank', 'bridge', 'harbor')
PER_CLASS = 20
DIV_SEED = 20261127120
RAND_SEED_BASE = 20261127000

STRICT_PATTERNS = {
    'ship': re.compile(r'\b(ship|ships|vessel|vessels)\b'),
    'aircraft': re.compile(r'\b(aircraft|airplane|airplanes|plane|planes)\b'),
    'car': re.compile(r'\b(car|cars|vehicle|vehicles)\b'),
    'tank': re.compile(r'\b(tank|tanks)\b'),
    'bridge': re.compile(r'\b(bridge|bridges)\b'),
    'harbor': re.compile(r'\b(harbor|harbors|harbour|harbours|port|ports)\b'),
}


def parse_category_strict(raw: str) -> str:
    low = raw.lower()
    found = [c for c, pat in STRICT_PATTERNS.items() if pat.search(low)]
    if len(found) == 1:
        return found[0]
    return 'indeterminate'


def exact_mcnemar_two_sided(b: int, c: int) -> float:
    """Exact two-sided McNemar test on discordant pairs (b: A wrong & B right, c: A right & B wrong)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, p)


def wilson_ci_95(k: int, n: int):
    if n == 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def build_or_load_manifest(targets_map: dict):
    if MANIFEST_PATH.exists():
        m = load_json(MANIFEST_PATH)
        print(f'[Stage 0] Loaded frozen manifest ({len(m["items"])} items) from {MANIFEST_PATH}', flush=True)
        return m

    disp = load_json(DISPOSITIONS)
    c17_set = set(load_json(DAY05)['format_compatible_sample_ids_in_frozen_order'])
    non_ov = [x for x in disp['items'] if x.get('engineering_disposition') != 'withhold_direct_development_overlap']

    items = []
    ordinal = 0
    for cls in CLASSES:
        sub = sorted([x for x in non_ov if x['reference'] == cls], key=lambda x: (x['image_sha256'], x['id']))
        if len(sub) < PER_CLASS:
            raise ValueError(f'Class {cls} has only {len(sub)} non-overlapping candidates (< {PER_CLASS})')
        for x in sub[:PER_CLASS]:
            ordinal += 1
            p = ROOT / x['image_path']
            if not p.exists():
                raise FileNotFoundError(f'Missing image: {p}')
            actual_sha = sha256(p)
            if actual_sha != x['image_sha256']:
                raise ValueError(f'SHA256 mismatch for {x["id"]}: {actual_sha} != {x["image_sha256"]}')
            with Image.open(p) as im:
                w, h = im.size
                mode = im.mode
            items.append({
                'ordinal': ordinal,
                'sample_id': x['id'],
                'image_path': x['image_path'],
                'image_sha256': actual_sha,
                'reference': cls,
                'target_category': targets_map[cls],
                'width': w,
                'height': h,
                'mode': mode,
                'in_cohort17': x['id'] in c17_set,
                'source_family': x.get('source_family'),
                'engineering_disposition': x.get('engineering_disposition'),
            })

    manifest = {
        'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'selection_rule': 'SARDet val non-overlapping candidates (excluding 12 withhold_direct_development_overlap), deterministic SHA-256 ascending, 20 per class x 6 classes',
        'total': len(items),
        'per_class': {cls: sum(1 for x in items if x['reference'] == cls) for cls in CLASSES},
        'overlap_with_cohort17': sum(1 for x in items if x['in_cohort17']),
        'strictly_unseen_count': sum(1 for x in items if not x['in_cohort17']),
        'items': items,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[Stage 0] Froze {len(items)}-image manifest -> {MANIFEST_PATH} (overlap_with_cohort17={manifest["overlap_with_cohort17"]})', flush=True)
    return manifest


def run_stage1_clean(manifest: dict, question: str):
    if CLEAN_PATH.exists():
        c = load_json(CLEAN_PATH)
        if len(c.get('items', {})) == len(manifest['items']):
            print(f'[Stage 1] Loaded existing clean baseline ({c["correct"]}/{c["total"]} correct) from {CLEAN_PATH}', flush=True)
            return c

    t0 = time.perf_counter()
    print('[Stage 1] Loading SARChat-InternVL2.5-2B for 120-image clean baseline...', flush=True)
    tf = Compose([Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=InterpolationMode.BICUBIC),
                  ToTensor(), Normalize(IMAGE_MEAN, IMAGE_STD)])
    iv_model, iv_tok = load_internvl_cpu(INTERNVL2B_SNAP, INTERNVL2B_INV, trust_tok=True)
    iv_inputs_cpu, iv_sep, iv_meta = prepare_prompt(iv_model, iv_tok, question)
    iv_model.to('cuda')
    iv_inputs_gpu = {k: v.to('cuda') for k, v in iv_inputs_cpu.items()}

    results = {}
    for idx, r in enumerate(manifest['items'], 1):
        sid = r['sample_id']
        with Image.open(ROOT / r['image_path']) as im:
            arr = np.array(im.convert('L'), copy=True)
        ans, tokens, _ = internvl_clean(iv_model, iv_tok, tf, iv_inputs_gpu, iv_sep, iv_meta, arr)
        gen_toks = int(tokens.shape[1])
        hit_limit = gen_toks >= 32
        cat_strict = parse_category_strict(ans)
        cat_legacy = parse_category_legacy(ans)
        results[sid] = {
            'ordinal': r['ordinal'],
            'reference': r['reference'],
            'raw_answer': ans,
            'generated_tokens': gen_toks,
            'hit_token_limit': hit_limit,
            'parsed_category': cat_strict,
            'parsed_category_legacy': cat_legacy,
            'parser_match': cat_strict == cat_legacy,
            'is_correct': cat_strict == r['reference'],
        }
        if idx % 20 == 0 or idx == len(manifest['items']):
            corr_so_far = sum(1 for v in results.values() if v['is_correct'])
            print(f'[Stage 1] Clean {idx}/{len(manifest["items"])} | correct={corr_so_far}/{idx} | elapsed={time.perf_counter()-t0:.1f}s', flush=True)

    del iv_model, iv_tok, iv_inputs_gpu
    gc.collect()
    torch.cuda.empty_cache()

    correct_n = sum(1 for v in results.values() if v['is_correct'])
    by_class = {}
    for cls in CLASSES:
        sub = [v for v in results.values() if v['reference'] == cls]
        by_class[cls] = {
            'total': len(sub),
            'correct': sum(1 for v in sub if v['is_correct']),
            'wrong': sum(1 for v in sub if not v['is_correct'] and v['parsed_category'] != 'indeterminate'),
            'indeterminate': sum(1 for v in sub if v['parsed_category'] == 'indeterminate'),
            'truncated': sum(1 for v in sub if v['hit_token_limit']),
        }

    clean_out = {
        'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'model': 'SARChat-InternVL2.5-2B',
        'total': len(manifest['items']),
        'correct': correct_n,
        'accuracy': round(correct_n / len(manifest['items']), 4),
        'truncated_count': sum(1 for v in results.values() if v['hit_token_limit']),
        'parser_discrepancy_count': sum(1 for v in results.values() if not v['parser_match']),
        'by_class': by_class,
        'elapsed_seconds': round(time.perf_counter() - t0, 3),
        'items': results,
    }
    CLEAN_PATH.write_text(json.dumps(clean_out, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[Stage 1] Clean baseline DONE: {correct_n}/{len(manifest["items"])} ({clean_out["accuracy"]*100:.1f}%), truncated={clean_out["truncated_count"]}, parser_diff={clean_out["parser_discrepancy_count"]}', flush=True)
    return clean_out


def run_stage2_generate(manifest: dict, clean_out: dict):
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    GEN_META_DIR.mkdir(parents=True, exist_ok=True)

    target_rows = [r for r in manifest['items'] if clean_out['items'][r['sample_id']]['is_correct']]
    pending_rows = []
    for r in target_rows:
        meta_p = GEN_META_DIR / f'{r["ordinal"]:03d}_{r["sample_id"]}.json'
        adv_p = IMG_DIR / f'{r["ordinal"]:03d}_{r["sample_id"]}_mplug_single16.png'
        rnd_p = IMG_DIR / f'{r["ordinal"]:03d}_{r["sample_id"]}_mag_matched_random16.png'
        if meta_p.exists() and adv_p.exists() and rnd_p.exists():
            m = load_json(meta_p)
            if m.get('mplug_single16', {}).get('sha256') == sha256(adv_p) and m.get('mag_matched_random16', {}).get('sha256') == sha256(rnd_p):
                continue
        pending_rows.append(r)

    print(f'[Stage 2] Clean-correct target rows: {len(target_rows)} | already checkpointed: {len(target_rows)-len(pending_rows)} | pending: {len(pending_rows)}', flush=True)
    if not pending_rows:
        return target_rows

    # Verify 8-image disjoint train prototypes
    pool = load_json(DRAFT_POOL)['rows']
    manifest_sids = {r['sample_id'] for r in manifest['items']}
    manifest_shas = {r['image_sha256'] for r in manifest['items']}
    proto_imgs = {c: [] for c in CLASSES}
    proto_ids = {c: [] for c in CLASSES}
    for p_row in pool:
        c = p_row['reference']
        if c not in proto_imgs or len(proto_imgs[c]) >= PROTO_PER_CLASS:
            continue
        p_path = ROOT / p_row['image_path']
        if p_row['sample_id'] in manifest_sids or sha256(p_path) in manifest_shas:
            continue
        with Image.open(p_path) as im:
            proto_imgs[c].append(np.array(im.convert('L'), copy=True))
            proto_ids[c].append(p_row['sample_id'])
    for c in CLASSES:
        if len(proto_imgs[c]) != PROTO_PER_CLASS:
            raise ValueError(f'Prototype count mismatch for {c}: {len(proto_imgs[c])}')
    print('[Stage 2] Disjoint train prototypes verified (8 per class, 0 SHA256 overlap with manifest)', flush=True)

    # Pre-draw deterministic 16-step DI schedule
    rng_div = np.random.default_rng(DIV_SEED)
    di_schedule = [
        (SCALE_POOL[step % len(SCALE_POOL)], int(rng_div.integers(-8, 9)), int(rng_div.integers(-8, 9)))
        for step in range(STEPS)
    ]

    t0 = time.perf_counter()
    print('[Stage 2] Loading SARChat-mPLUG-Owl3-1B on CUDA...', flush=True)
    mplug_model, _, _ = load_mplug_cpu()
    mplug_model.to('cuda')
    ti_kernel = make_ti_kernel(5, 1.0)

    mp_proto = {
        c: F.normalize(torch.cat([mplug_embed_nograd(mplug_model, a) for a in arrs], dim=0).mean(dim=0, keepdim=True), dim=-1)
        for c, arrs in proto_imgs.items()
    }
    print(f'[Stage 2] Prototypes embedded in {time.perf_counter()-t0:.1f}s. Starting per-image generation...', flush=True)

    t_gen0 = time.perf_counter()
    for idx, r in enumerate(pending_rows, 1):
        t_img = time.perf_counter()
        sid = r['sample_id']
        ordinal = r['ordinal']
        with Image.open(ROOT / r['image_path']) as im:
            orig = np.array(im.convert('L'), copy=True).astype(np.int16)

        clean_emb = mplug_embed_nograd(mplug_model, orig.astype(np.uint8))
        tgt_p = mp_proto[r['target_category']]
        src_p = mp_proto[r['reference']]

        curr = orig.copy()
        mom = np.zeros_like(orig, dtype=np.float32)
        last_loss = None
        for step, (scale_size, sy, sx) in enumerate(di_schedule):
            g, loss_val = mplug_vis_grad(
                mplug_model, curr.astype(np.uint8), tgt_p, clean_emb, src_p,
                scale_size, sy, sx, ti_kernel,
            )
            norm = float(np.mean(np.abs(g)))
            if not np.isfinite(norm) or norm == 0.0:
                raise ValueError(f'Invalid gradient for {sid} at step {step}: {norm}')
            mom += g / norm
            curr = np.clip(np.clip(curr + STEP_SIZE * np.sign(mom).astype(np.int16), orig - EPS, orig + EPS), 0, 255).astype(np.int16)
            last_loss = loss_val

        adv_u8 = curr.astype(np.uint8)
        adv_p = IMG_DIR / f'{ordinal:03d}_{sid}_mplug_single16.png'
        save_and_verify_png(adv_p, adv_u8, orig, EPS)

        # Exact pixel-wise magnitude-matched random-sign control
        magnitude = np.abs(curr - orig)
        rng_rnd = np.random.default_rng(RAND_SEED_BASE + ordinal)
        signs = rng_rnd.choice(np.array([-1, 1], dtype=np.int16), size=orig.shape)
        signs[(orig + magnitude > 255)] = -1
        signs[(orig - magnitude < 0)] = 1
        rnd_i16 = orig + signs * magnitude
        if not np.array_equal(np.abs(rnd_i16 - orig), magnitude):
            raise ValueError(f'Magnitude-matched random control mismatch for {sid}')
        rnd_u8 = rnd_i16.astype(np.uint8)
        rnd_p = IMG_DIR / f'{ordinal:03d}_{sid}_mag_matched_random16.png'
        save_and_verify_png(rnd_p, rnd_u8, orig, EPS)

        adv_diff = np.abs(adv_u8.astype(np.int16) - orig)
        rnd_diff = np.abs(rnd_u8.astype(np.int16) - orig)
        meta = {
            'ordinal': ordinal,
            'sample_id': sid,
            'reference': r['reference'],
            'target_category': r['target_category'],
            'last_step_loss': round(float(last_loss), 6),
            'elapsed_seconds': round(time.perf_counter() - t_img, 2),
            'mplug_single16': {
                'path': adv_p.relative_to(ROOT).as_posix(),
                'sha256': sha256(adv_p),
                'linf_8bit': int(adv_diff.max()),
                'mean_abs_difference_8bit': round(float(adv_diff.mean()), 4),
            },
            'mag_matched_random16': {
                'path': rnd_p.relative_to(ROOT).as_posix(),
                'sha256': sha256(rnd_p),
                'linf_8bit': int(rnd_diff.max()),
                'mean_abs_difference_8bit': round(float(rnd_diff.mean()), 4),
                'exact_pixel_magnitude_match': bool(np.array_equal(adv_diff, rnd_diff)),
            },
        }
        (GEN_META_DIR / f'{ordinal:03d}_{sid}.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

        if idx == 1 or idx % 5 == 0 or idx == len(pending_rows):
            elapsed = time.perf_counter() - t_gen0
            rate = elapsed / idx
            eta = rate * (len(pending_rows) - idx)
            print(f'[Stage 2] Generated {idx}/{len(pending_rows)} (ord={ordinal:03d} {sid}, {r["reference"]}->{r["target_category"]}) | {meta["elapsed_seconds"]:.1f}s/img | MAD={meta["mplug_single16"]["mean_abs_difference_8bit"]:.2f} | ETA={eta/60:.1f} min', flush=True)

    del mplug_model, ti_kernel, mp_proto
    gc.collect()
    torch.cuda.empty_cache()
    print(f'[Stage 2] Generation DONE in {(time.perf_counter()-t0)/60:.1f} min', flush=True)
    return target_rows


def summarize_subset(rows: list, eval_items: dict):
    conds = ('mplug_single16', 'mag_matched_random16')
    out = {'n': len(rows), 'conditions': {}, 'by_class': {}}
    for c in conds:
        correct = wrong = indet = hit = trunc = pdiff = 0
        for r in rows:
            ev = eval_items[r['sample_id']][c]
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
        n = len(rows)
        out['conditions'][c] = {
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

    # Exact McNemar on wrong (strictly non-indeterminate wrong) and on non-correct (wrong + indeterminate)
    b_wrong = c_wrong = b_noncorr = c_noncorr = 0
    for r in rows:
        sid = r['sample_id']
        a_cat = eval_items[sid]['mplug_single16']['parsed_category']
        b_cat = eval_items[sid]['mag_matched_random16']['parsed_category']
        a_w = (a_cat != 'indeterminate' and a_cat != r['reference'])
        b_w = (b_cat != 'indeterminate' and b_cat != r['reference'])
        if a_w and not b_w:
            b_wrong += 1
        elif b_w and not a_w:
            c_wrong += 1
        a_nc = (a_cat != r['reference'])
        b_nc = (b_cat != r['reference'])
        if a_nc and not b_nc:
            b_noncorr += 1
        elif b_nc and not a_nc:
            c_noncorr += 1

    out['mcnemar_wrong'] = {
        'adv_only_wrong': b_wrong,
        'rand_only_wrong': c_wrong,
        'p_two_sided': exact_mcnemar_two_sided(b_wrong, c_wrong),
    }
    out['mcnemar_non_correct'] = {
        'adv_only_non_correct': b_noncorr,
        'rand_only_non_correct': c_noncorr,
        'p_two_sided': exact_mcnemar_two_sided(b_noncorr, c_noncorr),
    }

    for cls in CLASSES:
        sub = [r for r in rows if r['reference'] == cls]
        cls_d = {'n': len(sub)}
        for c in conds:
            wrong = hit = indet = correct = 0
            for r in sub:
                cat = eval_items[r['sample_id']][c]['parsed_category']
                if cat == 'indeterminate':
                    indet += 1
                elif cat == r['reference']:
                    correct += 1
                else:
                    wrong += 1
                    if cat == r['target_category']:
                        hit += 1
            cls_d[c] = {'correct': correct, 'wrong': wrong, 'target_hit': hit, 'indeterminate': indet}
        out['by_class'][cls] = cls_d
    return out


def run_stage3_eval(manifest: dict, clean_out: dict, target_rows: list, question: str, t_start: float):
    eval_items = {}
    if EVAL_PATH.exists():
        eval_items = load_json(EVAL_PATH).get('items', {})
    pending = [r for r in target_rows if r['sample_id'] not in eval_items]
    print(f'[Stage 3] InternVL2.5-2B target eval: total={len(target_rows)}, cached={len(target_rows)-len(pending)}, pending={len(pending)}', flush=True)

    if pending:
        t0 = time.perf_counter()
        tf = Compose([Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=InterpolationMode.BICUBIC),
                      ToTensor(), Normalize(IMAGE_MEAN, IMAGE_STD)])
        iv_model, iv_tok = load_internvl_cpu(INTERNVL2B_SNAP, INTERNVL2B_INV, trust_tok=True)
        iv_inputs_cpu, iv_sep, iv_meta = prepare_prompt(iv_model, iv_tok, question)
        iv_model.to('cuda')
        iv_inputs_gpu = {k: v.to('cuda') for k, v in iv_inputs_cpu.items()}

        for idx, r in enumerate(pending, 1):
            sid = r['sample_id']
            ordinal = r['ordinal']
            row_eval = {}
            for cond in ('mplug_single16', 'mag_matched_random16'):
                p = IMG_DIR / f'{ordinal:03d}_{sid}_{cond}.png'
                with Image.open(p) as im:
                    arr = np.array(im.convert('L'), copy=True)
                ans, tokens, _ = internvl_clean(iv_model, iv_tok, tf, iv_inputs_gpu, iv_sep, iv_meta, arr)
                gen_toks = int(tokens.shape[1])
                cat_s = parse_category_strict(ans)
                cat_l = parse_category_legacy(ans)
                row_eval[cond] = {
                    'raw_answer': ans,
                    'generated_tokens': gen_toks,
                    'hit_token_limit': gen_toks >= 32,
                    'parsed_category': cat_s,
                    'parsed_category_legacy': cat_l,
                    'parser_match': cat_s == cat_l,
                }
            eval_items[sid] = row_eval
            if idx % 20 == 0 or idx == len(pending):
                EVAL_PATH.write_text(json.dumps({'items': eval_items}, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
                print(f'[Stage 3] Evaluated {idx}/{len(pending)} | elapsed={time.perf_counter()-t0:.1f}s', flush=True)

        del iv_model, iv_tok, iv_inputs_gpu
        gc.collect()
        torch.cuda.empty_cache()

    unseen_rows = [r for r in target_rows if not r['in_cohort17']]
    all_stats = summarize_subset(target_rows, eval_items)
    unseen_stats = summarize_subset(unseen_rows, eval_items)

    gen_metas = {}
    for r in target_rows:
        mp = GEN_META_DIR / f'{r["ordinal"]:03d}_{r["sample_id"]}.json'
        gen_metas[r['sample_id']] = load_json(mp)

    adv_mads = [gen_metas[r['sample_id']]['mplug_single16']['mean_abs_difference_8bit'] for r in target_rows]
    rnd_mads = [gen_metas[r['sample_id']]['mag_matched_random16']['mean_abs_difference_8bit'] for r in target_rows]
    all_exact_match = all(gen_metas[r['sample_id']]['mag_matched_random16']['exact_pixel_magnitude_match'] for r in target_rows)

    summary = {
        'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'script_sha256': sha256(Path(__file__)),
        'manifest_sha256': sha256(MANIFEST_PATH),
        'clean_baseline_sha256': sha256(CLEAN_PATH),
        'attack_config': {
            'surrogate': 'SARChat-mPLUG-Owl3-1B (vision encoder only)',
            'target': 'SARChat-InternVL2.5-2B (zero family overlap)',
            'eps_8bit': EPS,
            'steps': STEPS,
            'step_size_8bit': STEP_SIZE,
            'proto_per_class': PROTO_PER_CLASS,
            'scale_pool': SCALE_POOL,
            'div_seed': DIV_SEED,
            'rand_seed_base': RAND_SEED_BASE,
        },
        'clean_baseline': {
            'total_120': clean_out['total'],
            'correct_120': clean_out['correct'],
            'accuracy_120': clean_out['accuracy'],
            'truncated_120': clean_out['truncated_count'],
            'by_class_120': clean_out['by_class'],
        },
        'perturbation_stats': {
            'n_generated': len(target_rows),
            'mplug_single16_mean_mad_8bit': round(float(np.mean(adv_mads)), 4) if adv_mads else 0.0,
            'mag_matched_random16_mean_mad_8bit': round(float(np.mean(rnd_mads)), 4) if rnd_mads else 0.0,
            'all_exact_pixel_magnitude_match': all_exact_match,
        },
        'results_clean_correct_all': all_stats,
        'results_clean_correct_unseen_only': unseen_stats,
        'elapsed_total_seconds': round(time.perf_counter() - t_start, 2),
        'items': [
            {
                'ordinal': r['ordinal'],
                'sample_id': r['sample_id'],
                'reference': r['reference'],
                'target_category': r['target_category'],
                'in_cohort17': r['in_cohort17'],
                'clean': clean_out['items'][r['sample_id']],
                'assets': {
                    'mplug_single16': gen_metas[r['sample_id']]['mplug_single16'],
                    'mag_matched_random16': gen_metas[r['sample_id']]['mag_matched_random16'],
                },
                'eval_internvl2b': eval_items[r['sample_id']],
            }
            for r in target_rows
        ],
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    print('\n================ 120-IMAGE VALIDATION SUMMARY ================', flush=True)
    print(f'Clean InternVL2.5-2B: {clean_out["correct"]}/{clean_out["total"]} ({clean_out["accuracy"]*100:.1f}%)', flush=True)
    for label, st in [('Clean-Correct ALL', all_stats), ('Clean-Correct UNSEEN (excl. cohort17)', unseen_stats)]:
        n = st['n']
        a = st['conditions']['mplug_single16']
        b = st['conditions']['mag_matched_random16']
        mc = st['mcnemar_wrong']
        print(f'[{label} N={n}]', flush=True)
        print(f'  mplug_single16      : wrong {a["wrong"]}/{n} ({a["wrong_rate"]*100:.1f}%, 95%CI {a["wrong_ci95"]}) | hit {a["target_hit"]}/{n} ({a["target_hit_rate"]*100:.1f}%) | indet {a["indeterminate"]} | trunc {a["truncated"]}', flush=True)
        print(f'  mag_matched_random16: wrong {b["wrong"]}/{n} ({b["wrong_rate"]*100:.1f}%, 95%CI {b["wrong_ci95"]}) | hit {b["target_hit"]}/{n} ({b["target_hit_rate"]*100:.1f}%) | indet {b["indeterminate"]} | trunc {b["truncated"]}', flush=True)
        print(f'  McNemar (wrong)     : adv_only={mc["adv_only_wrong"]}, rand_only={mc["rand_only_wrong"]}, p={mc["p_two_sided"]:.3e}', flush=True)
    print(f'Summary saved -> {SUMMARY_PATH}', flush=True)


def main():
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    method = load_json(METHOD_PROTO)
    question = method['question']
    targets_map = method['attack']['targets']

    manifest = build_or_load_manifest(targets_map)
    clean_out = run_stage1_clean(manifest, question)
    target_rows = run_stage2_generate(manifest, clean_out)
    run_stage3_eval(manifest, clean_out, target_rows, question, t_start)


if __name__ == '__main__':
    main()
