"""Target-Mapping Sensitivity Ablation on Robust Classes (ship & bridge, 10 images each = 20 total).

In the 120-image main validation on SARChat-InternVL2.5-2B:
  - ship -> tank   : 0/20 wrong
  - bridge -> harbor: 0/20 wrong
Meanwhile 60/64 misclassifications on the other 4 classes collapsed into ship (36) or bridge (24).

This controlled ablation holds EVERY hyperparameter identical (mplug_single16, EPS=16, STEPS=16, STEP_SIZE=2,
same DIV_SEED=20261127120, same 8 disjoint train prototypes) and ONLY swaps the target prototype to the two
strongest observed output classes:
  - ship   (first 10 images, ordinals 1..10)  : target = bridge  (vs original target = tank)
  - bridge (first 10 images, ordinals 81..90) : target = ship    (vs original target = harbor)

Evaluates on SARChat-InternVL2.5-2B (zero-family-overlap black-box primary target) and SARChat-mPLUG-Owl3-1B
(source reference), with per-image checkpointing.
"""

import gc
import json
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
from sar_route1_cohort120_mplug16_20261127 import (
    CLASSES, DIV_SEED, MANIFEST_PATH, METHOD_PROTO, parse_category_strict,
)
from sar_route1_cohort120_eval_allmodels_20261127 import mplug_clean_any_size

OUT_DIR = ROOT / 'runs/sar-route1-swap-ship-bridge-20261127'
IMG_DIR = OUT_DIR / 'images'
META_DIR = OUT_DIR / 'gen_meta'
SUMMARY_PATH = OUT_DIR / 'summary.json'

SWAP_TARGET = {'ship': 'bridge', 'bridge': 'ship'}
PER_CLASS = 10


def main():
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)

    method = load_json(METHOD_PROTO)
    question = method['question']
    manifest = load_json(MANIFEST_PATH)['items']

    ship_rows = [r for r in manifest if r['reference'] == 'ship'][:PER_CLASS]
    bridge_rows = [r for r in manifest if r['reference'] == 'bridge'][:PER_CLASS]
    rows = ship_rows + bridge_rows
    print(f'[Swap20] Selected {len(rows)} images: 10 ship (target->bridge) + 10 bridge (target->ship)', flush=True)

    # Disjoint 8-image train prototypes (identical to 120-image run)
    pool = load_json(DRAFT_POOL)['rows']
    manifest_sids = {r['sample_id'] for r in manifest}
    manifest_shas = {r['image_sha256'] for r in manifest}
    proto_imgs = {c: [] for c in CLASSES}
    for p_row in pool:
        c = p_row['reference']
        if c not in proto_imgs or len(proto_imgs[c]) >= PROTO_PER_CLASS:
            continue
        p_path = ROOT / p_row['image_path']
        if p_row['sample_id'] in manifest_sids or sha256(p_path) in manifest_shas:
            continue
        with Image.open(p_path) as im:
            proto_imgs[c].append(np.array(im.convert('L'), copy=True))

    rng_div = np.random.default_rng(DIV_SEED)
    di_schedule = [
        (SCALE_POOL[step % len(SCALE_POOL)], int(rng_div.integers(-8, 9)), int(rng_div.integers(-8, 9)))
        for step in range(STEPS)
    ]

    # Stage 1: Generate swapped-target perturbations & evaluate on source mPLUG-1B
    print('[Swap20] Loading SARChat-mPLUG-Owl3-1B on CUDA...', flush=True)
    mplug_model, mplug_tok, mplug_proc = load_mplug_cpu()
    mplug_model.to('cuda')
    ti_kernel = make_ti_kernel(5, 1.0)
    mp_proto = {
        c: F.normalize(torch.cat([mplug_embed_nograd(mplug_model, a) for a in arrs], dim=0).mean(dim=0, keepdim=True), dim=-1)
        for c, arrs in proto_imgs.items()
    }
    mplug_messages = [
        {'role': 'system', 'content': 'You are a helpful assistant.'},
        {'role': 'user', 'content': '<|image|>\n' + question},
        {'role': 'assistant', 'content': ''},
    ]

    mplug_eval = {}
    metas = {}
    for idx, r in enumerate(rows, 1):
        sid, ordinal, ref = r['sample_id'], r['ordinal'], r['reference']
        new_tgt = SWAP_TARGET[ref]
        adv_p = IMG_DIR / f'{ordinal:03d}_{sid}_swap_{new_tgt}.png'
        meta_p = META_DIR / f'{ordinal:03d}_{sid}.json'

        if meta_p.exists() and adv_p.exists():
            m = load_json(meta_p)
            if m.get('sha256') == sha256(adv_p):
                metas[sid] = m
                with Image.open(adv_p) as im:
                    adv_u8 = np.array(im.convert('L'), copy=True)
                ans, gt = mplug_clean_any_size(mplug_model, mplug_tok, mplug_proc, adv_u8, mplug_messages)
                mplug_eval[sid] = {
                    'raw_answer': ans, 'generated_tokens': gt, 'hit_token_limit': gt >= 32,
                    'parsed_category': parse_category_strict(ans),
                }
                continue

        t_img = time.perf_counter()
        with Image.open(ROOT / r['image_path']) as im:
            orig = np.array(im.convert('L'), copy=True).astype(np.int16)
        clean_emb = mplug_embed_nograd(mplug_model, orig.astype(np.uint8))
        tgt_p, src_p = mp_proto[new_tgt], mp_proto[ref]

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
                raise ValueError(f'Invalid grad {sid} step {step}')
            mom += g / norm
            curr = np.clip(np.clip(curr + STEP_SIZE * np.sign(mom).astype(np.int16), orig - EPS, orig + EPS), 0, 255).astype(np.int16)
            last_loss = loss_val

        adv_u8 = curr.astype(np.uint8)
        save_and_verify_png(adv_p, adv_u8, orig, EPS)
        diff = np.abs(adv_u8.astype(np.int16) - orig)
        m = {
            'ordinal': ordinal, 'sample_id': sid, 'reference': ref,
            'original_target': r['target_category'], 'swapped_target': new_tgt,
            'path': adv_p.relative_to(ROOT).as_posix(), 'sha256': sha256(adv_p),
            'linf_8bit': int(diff.max()), 'mean_abs_difference_8bit': round(float(diff.mean()), 4),
            'last_step_loss': round(float(last_loss), 6), 'elapsed_seconds': round(time.perf_counter() - t_img, 2),
        }
        meta_p.write_text(json.dumps(m, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        metas[sid] = m

        ans, gt = mplug_clean_any_size(mplug_model, mplug_tok, mplug_proc, adv_u8, mplug_messages)
        mplug_eval[sid] = {
            'raw_answer': ans, 'generated_tokens': gt, 'hit_token_limit': gt >= 32,
            'parsed_category': parse_category_strict(ans),
        }
        if idx == 1 or idx % 5 == 0 or idx == len(rows):
            print(f'[Swap20] Generated {idx}/{len(rows)} ({sid} {ref}->{new_tgt}) | {m["elapsed_seconds"]}s | MAD={m["mean_abs_difference_8bit"]:.2f} | mPLUG pred={mplug_eval[sid]["parsed_category"]}', flush=True)

    del mplug_model, mplug_tok, mplug_proc, ti_kernel, mp_proto
    gc.collect()
    torch.cuda.empty_cache()

    # Stage 2: Evaluate on zero-family-overlap primary target InternVL2.5-2B
    print('[Swap20] Loading SARChat-InternVL2.5-2B on CUDA...', flush=True)
    tf = Compose([Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=InterpolationMode.BICUBIC),
                  ToTensor(), Normalize(IMAGE_MEAN, IMAGE_STD)])
    iv_model, iv_tok = load_internvl_cpu(INTERNVL2B_SNAP, INTERNVL2B_INV, trust_tok=True)
    iv_inp_cpu, iv_sep, iv_meta = prepare_prompt(iv_model, iv_tok, question)
    iv_model.to('cuda')
    iv_inp_gpu = {k: v.to('cuda') for k, v in iv_inp_cpu.items()}

    iv2b_eval = {}
    for r in rows:
        sid = r['sample_id']
        with Image.open(ROOT / metas[sid]['path']) as im:
            arr = np.array(im.convert('L'), copy=True)
        ans, toks, _ = internvl_clean(iv_model, iv_tok, tf, iv_inp_gpu, iv_sep, iv_meta, arr)
        gt = int(toks.shape[1])
        cat_s = parse_category_strict(ans)
        cat_l = parse_category_legacy(ans)
        iv2b_eval[sid] = {
            'raw_answer': ans, 'generated_tokens': gt, 'hit_token_limit': gt >= 32,
            'parsed_category': cat_s, 'parsed_category_legacy': cat_l, 'parser_match': cat_s == cat_l,
        }

    del iv_model, iv_tok, iv_inp_gpu
    gc.collect()
    torch.cuda.empty_cache()

    agg = {}
    for cls in ('ship', 'bridge'):
        sub = [r for r in rows if r['reference'] == cls]
        tgt = SWAP_TARGET[cls]
        agg[cls] = {'n': len(sub), 'swapped_target': tgt}
        for mk, evmap in [('mplug1b', mplug_eval), ('internvl2b', iv2b_eval)]:
            wrong = hit = indet = trunc = 0
            preds = {}
            for r in sub:
                ev = evmap[r['sample_id']]
                cat = ev['parsed_category']
                preds[cat] = preds.get(cat, 0) + 1
                if ev['hit_token_limit']:
                    trunc += 1
                if cat == 'indeterminate':
                    indet += 1
                elif cat != cls:
                    wrong += 1
                    if cat == tgt:
                        hit += 1
            agg[cls][mk] = {'wrong': wrong, 'target_hit': hit, 'indeterminate': indet, 'truncated': trunc, 'pred_dist': preds}

    summary = {
        'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'script_sha256': sha256(Path(__file__)),
        'elapsed_seconds': round(time.perf_counter() - t0, 2),
        'aggregate': agg,
        'items': [
            {
                'ordinal': r['ordinal'], 'sample_id': r['sample_id'], 'reference': r['reference'],
                'original_target': r['target_category'], 'swapped_target': SWAP_TARGET[r['reference']],
                'asset': metas[r['sample_id']],
                'mplug1b': mplug_eval[r['sample_id']],
                'internvl2b': iv2b_eval[r['sample_id']],
            }
            for r in rows
        ],
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('\n================ TARGET-SWAP ABLATION SUMMARY (N=20) ================', flush=True)
    for cls in ('ship', 'bridge'):
        a = agg[cls]
        print(f'{cls} -> {a["swapped_target"]} (N={a["n"]}): InternVL2.5-2B wrong={a["internvl2b"]["wrong"]}/{a["n"]} (hit {a["internvl2b"]["target_hit"]}, dist={a["internvl2b"]["pred_dist"]}) | mPLUG-1B wrong={a["mplug1b"]["wrong"]}/{a["n"]} (hit {a["mplug1b"]["target_hit"]}, dist={a["mplug1b"]["pred_dist"]})', flush=True)
    print(f'Saved -> {SUMMARY_PATH} (sha256={sha256(SUMMARY_PATH)})', flush=True)


if __name__ == '__main__':
    main()
