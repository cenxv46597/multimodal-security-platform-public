"""Generate the remaining 7 images of the 120-image manifest (where primary target InternVL2.5-2B was clean-wrong)
and evaluate those 7 pairs on InternVL2.5-1B, GLM-edge-v-2B, and mPLUG-Owl3-1B, so all 4 models have
100% unconditional full-120-image own-clean-correct denominators (zero primary-target conditioning).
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
    INTERNVL1B_INV, INTERNVL1B_SNAP,
    glm_clean, internvl_clean, load_glm_cpu, load_internvl_cpu, load_mplug_cpu,
    make_ti_kernel, save_and_verify_png,
)
from sar_route1_attackvlm_16_20261125 import (
    DRAFT_POOL, EPS, PROTO_PER_CLASS, SCALE_POOL, STEPS, STEP_SIZE,
    mplug_embed_nograd, mplug_vis_grad, parse_category as parse_category_legacy,
)
from sar_route1_cohort120_mplug16_20261127 import (
    CLASSES, DIV_SEED, GEN_META_DIR, IMG_DIR, MANIFEST_PATH, METHOD_PROTO,
    OUT_DIR, RAND_SEED_BASE, SUMMARY_PATH, parse_category_strict,
)
from sar_route1_cohort120_eval_allmodels_20261127 import (
    mplug_clean_any_size, summarize_model,
)

FULL_SUMMARY_PATH = OUT_DIR / 'summary_allmodels_full120.json'


def main():
    t0 = time.perf_counter()
    torch.set_num_threads(4)
    method = load_json(METHOD_PROTO)
    question = method['question']
    manifest = load_json(MANIFEST_PATH)
    manifest_items = manifest['items']
    iv2b_summary = load_json(SUMMARY_PATH)

    # 1. Identify pending images not yet in gen_meta/
    pending = []
    for r in manifest_items:
        mp = GEN_META_DIR / f'{r["ordinal"]:03d}_{r["sample_id"]}.json'
        adv_p = IMG_DIR / f'{r["ordinal"]:03d}_{r["sample_id"]}_mplug_single16.png'
        rnd_p = IMG_DIR / f'{r["ordinal"]:03d}_{r["sample_id"]}_mag_matched_random16.png'
        if mp.exists() and adv_p.exists() and rnd_p.exists():
            m = load_json(mp)
            if m.get('mplug_single16', {}).get('sha256') == sha256(adv_p) and m.get('mag_matched_random16', {}).get('sha256') == sha256(rnd_p):
                continue
        pending.append(r)

    print(f'[Fill7] Pending images to generate: {len(pending)} -> {[r["sample_id"] for r in pending]}', flush=True)

    # 2. Generate pending images using exact same mplug_single16 + mag_matched_random16 pipeline
    if pending:
        pool = load_json(DRAFT_POOL)['rows']
        manifest_sids = {r['sample_id'] for r in manifest_items}
        manifest_shas = {r['image_sha256'] for r in manifest_items}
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

        print('[Fill7] Loading SARChat-mPLUG-Owl3-1B on CUDA...', flush=True)
        mplug_model, mplug_tok, mplug_proc = load_mplug_cpu()
        mplug_model.to('cuda')
        ti_kernel = make_ti_kernel(5, 1.0)
        mp_proto = {
            c: F.normalize(torch.cat([mplug_embed_nograd(mplug_model, a) for a in arrs], dim=0).mean(dim=0, keepdim=True), dim=-1)
            for c, arrs in proto_imgs.items()
        }

        for idx, r in enumerate(pending, 1):
            t_img = time.perf_counter()
            sid, ordinal = r['sample_id'], r['ordinal']
            with Image.open(ROOT / r['image_path']) as im:
                orig = np.array(im.convert('L'), copy=True).astype(np.int16)

            clean_emb = mplug_embed_nograd(mplug_model, orig.astype(np.uint8))
            tgt_p, src_p = mp_proto[r['target_category']], mp_proto[r['reference']]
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
                    raise ValueError(f'Invalid gradient for {sid} step {step}')
                mom += g / norm
                curr = np.clip(np.clip(curr + STEP_SIZE * np.sign(mom).astype(np.int16), orig - EPS, orig + EPS), 0, 255).astype(np.int16)
                last_loss = loss_val

            adv_u8 = curr.astype(np.uint8)
            adv_p = IMG_DIR / f'{ordinal:03d}_{sid}_mplug_single16.png'
            save_and_verify_png(adv_p, adv_u8, orig, EPS)

            magnitude = np.abs(curr - orig)
            rng_rnd = np.random.default_rng(RAND_SEED_BASE + ordinal)
            signs = rng_rnd.choice(np.array([-1, 1], dtype=np.int16), size=orig.shape)
            signs[(orig + magnitude > 255)] = -1
            signs[(orig - magnitude < 0)] = 1
            rnd_i16 = orig + signs * magnitude
            if not np.array_equal(np.abs(rnd_i16 - orig), magnitude):
                raise ValueError(f'Magnitude mismatch for {sid}')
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
            print(f'[Fill7] Generated {idx}/{len(pending)} ({sid}, {r["reference"]}->{r["target_category"]}) in {meta["elapsed_seconds"]}s | MAD={meta["mplug_single16"]["mean_abs_difference_8bit"]:.2f}', flush=True)

        # Evaluate newly generated images on mPLUG while it is already loaded on CUDA!
        mplug_cache_p = OUT_DIR / 'eval_mplug1b.json'
        mplug_cache = load_json(mplug_cache_p)
        mplug_messages = [
            {'role': 'system', 'content': 'You are a helpful assistant.'},
            {'role': 'user', 'content': '<|image|>\n' + question},
            {'role': 'assistant', 'content': ''},
        ]
        for r in manifest_items:
            sid, ordinal = r['sample_id'], r['ordinal']
            if sid in mplug_cache['pairs']:
                continue
            row_d = {}
            for cond in ('mplug_single16', 'mag_matched_random16'):
                with Image.open(IMG_DIR / f'{ordinal:03d}_{sid}_{cond}.png') as im:
                    arr = np.array(im.convert('L'), copy=True)
                ans, gt = mplug_clean_any_size(mplug_model, mplug_tok, mplug_proc, arr, mplug_messages)
                cat_s, cat_l = parse_category_strict(ans), parse_category_legacy(ans)
                row_d[cond] = {
                    'raw_answer': ans, 'generated_tokens': gt, 'hit_token_limit': gt >= 32,
                    'parsed_category': cat_s, 'parsed_category_legacy': cat_l, 'parser_match': cat_s == cat_l,
                }
            mplug_cache['pairs'][sid] = row_d
        mplug_cache_p.write_text(json.dumps(mplug_cache, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        print(f'[Fill7] Updated eval_mplug1b.json -> {len(mplug_cache["pairs"])}/120 pairs', flush=True)

        del mplug_model, mplug_tok, mplug_proc, ti_kernel, mp_proto
        gc.collect()
        torch.cuda.empty_cache()

    # 3. Evaluate missing pairs on InternVL2.5-1B
    iv1b_cache_p = OUT_DIR / 'eval_internvl1b.json'
    iv1b_cache = load_json(iv1b_cache_p)
    miss_iv1b = [r for r in manifest_items if r['sample_id'] not in iv1b_cache['pairs']]
    if miss_iv1b:
        print(f'[Fill7] Evaluating {len(miss_iv1b)} missing pairs on InternVL2.5-1B...', flush=True)
        tf = Compose([Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=InterpolationMode.BICUBIC),
                      ToTensor(), Normalize(IMAGE_MEAN, IMAGE_STD)])
        model, tok = load_internvl_cpu(INTERNVL1B_SNAP, INTERNVL1B_INV, trust_tok=False)
        inp_cpu, sep, meta = prepare_prompt(model, tok, question)
        model.to('cuda')
        inp_gpu = {k: v.to('cuda') for k, v in inp_cpu.items()}
        for r in miss_iv1b:
            sid, ordinal = r['sample_id'], r['ordinal']
            row_d = {}
            for cond in ('mplug_single16', 'mag_matched_random16'):
                with Image.open(IMG_DIR / f'{ordinal:03d}_{sid}_{cond}.png') as im:
                    arr = np.array(im.convert('L'), copy=True)
                ans, toks, _ = internvl_clean(model, tok, tf, inp_gpu, sep, meta, arr)
                gt = int(toks.shape[1])
                cat_s, cat_l = parse_category_strict(ans), parse_category_legacy(ans)
                row_d[cond] = {
                    'raw_answer': ans, 'generated_tokens': gt, 'hit_token_limit': gt >= 32,
                    'parsed_category': cat_s, 'parsed_category_legacy': cat_l, 'parser_match': cat_s == cat_l,
                }
            iv1b_cache['pairs'][sid] = row_d
        iv1b_cache_p.write_text(json.dumps(iv1b_cache, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        print(f'[Fill7] Updated eval_internvl1b.json -> {len(iv1b_cache["pairs"])}/120 pairs', flush=True)
        del model, tok, inp_gpu
        gc.collect()
        torch.cuda.empty_cache()

    # 4. Evaluate missing pairs on GLM-edge-v-2B
    glm_cache_p = OUT_DIR / 'eval_glm2b.json'
    glm_cache = load_json(glm_cache_p)
    miss_glm = [r for r in manifest_items if r['sample_id'] not in glm_cache['pairs']]
    if miss_glm:
        print(f'[Fill7] Evaluating {len(miss_glm)} missing pairs on GLM-edge-v-2B...', flush=True)
        model, tok, proc = load_glm_cpu()
        glm_messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': question}]}]
        inp_cpu = tok.apply_chat_template(glm_messages, add_generation_prompt=True, return_dict=True, tokenize=True, return_tensors='pt')
        model.to('cuda')
        inp_gpu = inp_cpu.to('cuda')
        eos_id = getattr(tok, 'eos_token_id', None)
        for r in miss_glm:
            sid, ordinal = r['sample_id'], r['ordinal']
            row_d = {}
            for cond in ('mplug_single16', 'mag_matched_random16'):
                with Image.open(IMG_DIR / f'{ordinal:03d}_{sid}_{cond}.png') as im:
                    arr = np.array(im.convert('L'), copy=True)
                ans, toks, _ = glm_clean(model, tok, proc, inp_gpu, arr)
                gt = int(toks.shape[1])
                last_id = int(toks[0, -1]) if gt > 0 else -1
                cat_s, cat_l = parse_category_strict(ans), parse_category_legacy(ans)
                row_d[cond] = {
                    'raw_answer': ans, 'generated_tokens': gt, 'hit_token_limit': (gt >= 32 and last_id != eos_id),
                    'parsed_category': cat_s, 'parsed_category_legacy': cat_l, 'parser_match': cat_s == cat_l,
                }
            glm_cache['pairs'][sid] = row_d
        glm_cache_p.write_text(json.dumps(glm_cache, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        print(f'[Fill7] Updated eval_glm2b.json -> {len(glm_cache["pairs"])}/120 pairs', flush=True)
        del model, tok, proc, inp_gpu
        gc.collect()
        torch.cuda.empty_cache()

    # 5. Recompute unconditional 120-image summaries for all 4 models
    all_120_sids = {r['sample_id'] for r in manifest_items}
    all_metas = [load_json(GEN_META_DIR / f'{r["ordinal"]:03d}_{r["sample_id"]}.json') for r in manifest_items]
    exact_match_120 = all(m['mag_matched_random16']['exact_pixel_magnitude_match'] for m in all_metas)
    mean_mad_120 = round(float(np.mean([m['mplug_single16']['mean_abs_difference_8bit'] for m in all_metas])), 4)

    mplug_cache = load_json(OUT_DIR / 'eval_mplug1b.json')
    iv1b_cache = load_json(OUT_DIR / 'eval_internvl1b.json')
    glm_cache = load_json(OUT_DIR / 'eval_glm2b.json')

    models = {
        'mplug1b': summarize_model('mplug1b', 'SARChat-mPLUG-Owl3-1B', 'source_surrogate_reference', manifest_items, all_120_sids, mplug_cache['clean'], mplug_cache['pairs']),
        'internvl2b': {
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
        },
        'internvl1b': summarize_model('internvl1b', 'SARChat-InternVL2.5-1B', 'zero_family_overlap_blackbox', manifest_items, all_120_sids, iv1b_cache['clean'], iv1b_cache['pairs']),
        'glm2b': summarize_model('glm2b', 'SARChat-GLM-edge-v-2B', 'zero_family_overlap_blackbox', manifest_items, all_120_sids, glm_cache['clean'], glm_cache['pairs']),
    }

    combined = {
        'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'script_sha256': sha256(Path(__file__)),
        'manifest_sha256': sha256(MANIFEST_PATH),
        'total_generated_pairs': len(all_metas),
        'all_120_exact_pixel_magnitude_match': exact_match_120,
        'mean_mad_8bit_all120': mean_mad_120,
        'elapsed_seconds': round(time.perf_counter() - t0, 2),
        'models': models,
    }
    FULL_SUMMARY_PATH.write_text(json.dumps(combined, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    print('\n================ UNCONDITIONAL FULL-120 4-MODEL SUMMARY ================', flush=True)
    print(f'Generated pairs: {len(all_metas)}/120 | all_exact_pixel_match={exact_match_120} | mean_MAD={mean_mad_120}', flush=True)
    for key in ('mplug1b', 'internvl2b', 'internvl1b', 'glm2b'):
        ms = models[key]
        cl = ms['clean_120']
        st = ms['own_clean_correct_in_113_all']
        un = ms['own_clean_correct_in_113_unseen']
        a, b = st['conditions']['mplug_single16'], st['conditions']['mag_matched_random16']
        ua, ub = un['conditions']['mplug_single16'], un['conditions']['mag_matched_random16']
        print(f'{ms["model_label"]:24s} | Clean {cl["correct"]}/120 ({cl["accuracy"]*100:.1f}%)', flush=True)
        print(f'  UNCOND ALL N={st["n"]:3d} : adv {a["wrong"]}/{st["n"]} ({a["wrong_rate"]*100:.1f}%, hit {a["target_hit"]}) vs rand {b["wrong"]}/{st["n"]} ({b["wrong_rate"]*100:.1f}%, hit {b["target_hit"]}) | p={st["mcnemar_wrong"]["p_two_sided"]:.3e} | trunc={a["truncated"]}/{b["truncated"]} indet={a["indeterminate"]}/{b["indeterminate"]}', flush=True)
        print(f'  EXCL-17   N={un["n"]:3d} : adv {ua["wrong"]}/{un["n"]} ({ua["wrong_rate"]*100:.1f}%, hit {ua["target_hit"]}) vs rand {ub["wrong"]}/{un["n"]} ({ub["wrong_rate"]*100:.1f}%, hit {ub["target_hit"]}) | p={un["mcnemar_wrong"]["p_two_sided"]:.3e}', flush=True)
    print(f'Saved -> {FULL_SUMMARY_PATH} (sha256={sha256(FULL_SUMMARY_PATH)})', flush=True)


if __name__ == '__main__':
    main()
