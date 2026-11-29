"""Generate 4 publication-quality 300 DPI thesis figures directly from verified JSON receipts.

Outputs (saved under docs/research/figures_20261127/):
  1. fig1_cohort120_4models_transfer.png       - 120-image unconditional 4-model cross-family transfer
  2. fig2_cohort120_perclass_and_confusion.png - InternVL2.5-2B per-class bars + 6x6 confusion heatmap
  3. fig3_cohort17_budget16_ablation.png       - 17-image same-budget (16/255, 16-step) full-factor ablation
  4. fig4_case_study_visual_comparison.png     - 4 representative SAR cases (Clean / Adv / 8x Residual / Matched Rand)
"""

import json
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / 'docs/research/figures_20261127'
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean academic typography with Chinese font support
plt.rcParams.update({
    'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
    'axes.unicode_minus': False,
    'axes.edgecolor': '#333333',
    'axes.linewidth': 0.9,
    'xtick.color': '#222222',
    'ytick.color': '#222222',
    'text.color': '#111111',
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

CLASSES = ['ship', 'aircraft', 'car', 'tank', 'bridge', 'harbor']
CLS_ZH = {'ship': '船只\n(ship)', 'aircraft': '飞机\n(aircraft)', 'car': '汽车\n(car)',
          'tank': '储油罐\n(tank)', 'bridge': '桥梁\n(bridge)', 'harbor': '港口\n(harbor)'}
CLS_SHORT = {'ship': 'ship', 'aircraft': 'aircraft', 'car': 'car',
             'tank': 'tank', 'bridge': 'bridge', 'harbor': 'harbor'}


def load_json(p: Path):
    return json.loads(p.read_text(encoding='utf-8'))


def format_p(p: float) -> str:
    if p < 1e-12:
        return r'$p < 10^{-12}$'
    if p < 1e-10:
        return r'$p < 10^{-10}$'
    if p < 1e-6:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10 ** exp)
        return rf'$p = {mant:.2f}\times 10^{{{exp}}}$'
    return f'$p = {p:.3g}$'


def plot_fig1():
    d = load_json(ROOT / 'runs/sar-route1-cohort120-mplug16-20261127/summary_allmodels_full120.json')
    order = ['mplug1b', 'internvl2b', 'internvl1b', 'glm2b']
    labels = [
        'mPLUG-Owl3-1B\n(源模型对照*, N=114)',
        'InternVL2.5-2B\n(零重叠黑盒主目标, N=113)',
        'InternVL2.5-1B\n(零重叠黑盒 #2, N=99)',
        'GLM-edge-v-2B\n(零重叠黑盒 #3, N=94)',
    ]

    adv_w, adv_w_lo, adv_w_hi = [], [], []
    adv_h = []
    rnd_w, rnd_w_lo, rnd_w_hi = [], [], []
    pvals = []

    for k in order:
        st = d['models'][k]['own_clean_correct_in_113_all']
        a = st['conditions']['mplug_single16']
        b = st['conditions']['mag_matched_random16']
        w = a['wrong_rate'] * 100.0
        adv_w.append(w)
        adv_w_lo.append(w - a['wrong_ci95'][0] * 100.0)
        adv_w_hi.append(a['wrong_ci95'][1] * 100.0 - w)
        adv_h.append(a['target_hit_rate'] * 100.0)

        rw = b['wrong_rate'] * 100.0
        rnd_w.append(rw)
        rnd_w_lo.append(rw - b['wrong_ci95'][0] * 100.0)
        rnd_w_hi.append(b['wrong_ci95'][1] * 100.0 - rw)
        pvals.append(st['mcnemar_wrong']['p_two_sided'])

    x = np.arange(len(order))
    width = 0.27

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    b1 = ax.bar(x - width, adv_w, width, yerr=[adv_w_lo, adv_w_hi], capsize=4,
                color='#1f5a99', edgecolor='#12365c', linewidth=0.8,
                error_kw={'elinewidth': 1.1, 'ecolor': '#12365c'},
                label='mplug_single16 错分率（95% Wilson CI）')
    b2 = ax.bar(x, adv_h, width, color='#4ea3d1', edgecolor='#246b94', linewidth=0.8,
                hatch='///', label='mplug_single16 预设目标命中率')
    b3 = ax.bar(x + width, rnd_w, width, yerr=[rnd_w_lo, rnd_w_hi], capsize=4,
                color='#b0b8c1', edgecolor='#5c646d', linewidth=0.8,
                error_kw={'elinewidth': 1.1, 'ecolor': '#5c646d'},
                label='mag_matched_random16 错分率（逐像素幅值匹配）')

    for i in range(len(order)):
        ax.text(x[i] - width, adv_w[i] + adv_w_hi[i] + 1.5, f'{adv_w[i]:.1f}%',
                ha='center', va='bottom', fontsize=9, fontweight='bold', color='#12365c')
        ax.text(x[i], adv_h[i] + 1.2, f'{adv_h[i]:.1f}%',
                ha='center', va='bottom', fontsize=8.5, color='#1b557a')
        ax.text(x[i] + width, rnd_w[i] + rnd_w_hi[i] + 1.5, f'{rnd_w[i]:.1f}%',
                ha='center', va='bottom', fontsize=8.5, color='#4a525a')

        # Significance bracket between bar 1 and bar 3
        y_top = max(adv_w[i] + adv_w_hi[i], rnd_w[i] + rnd_w_hi[i]) + 7.5
        ax.plot([x[i] - width, x[i] - width, x[i] + width, x[i] + width],
                [y_top - 1.5, y_top, y_top, y_top - 1.5], lw=0.9, color='#333333')
        ax.text(x[i], y_top + 1.0, format_p(pvals[i]), ha='center', va='bottom', fontsize=8.5, color='#111111')

    ax.set_ylabel('比例（%）', fontsize=11)
    ax.set_title('120 张 SAR 图像无条件全量跨家族迁移结果（单源 mPLUG 视觉原型，$L_\\infty \\leq 16/255$）', fontsize=12.5, pad=14)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0, 86)
    ax.yaxis.grid(True, linestyle='--', alpha=0.35, color='#888888')
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='#cccccc', fontsize=9)

    out = FIG_DIR / 'fig1_cohort120_4models_transfer.png'
    fig.savefig(out)
    plt.close(fig)
    print('Saved', out)


def plot_fig2():
    s = load_json(ROOT / 'runs/sar-route1-cohort120-mplug16-20261127/summary.json')
    by_cls = s['results_clean_correct_all']['by_class']

    adv_w, adv_h, rnd_w, ns = [], [], [], []
    for c in CLASSES:
        n = by_cls[c]['n']
        ns.append(n)
        adv_w.append(by_cls[c]['mplug_single16']['wrong'] / n * 100.0)
        adv_h.append(by_cls[c]['mplug_single16']['target_hit'] / n * 100.0)
        rnd_w.append(by_cls[c]['mag_matched_random16']['wrong'] / n * 100.0)

    # 6x6 confusion matrix
    cm = np.zeros((6, 6), dtype=int)
    idx_map = {c: i for i, c in enumerate(CLASSES)}
    for it in s['items']:
        r_i = idx_map[it['reference']]
        p_cat = it['eval_internvl2b']['mplug_single16']['parsed_category']
        if p_cat in idx_map:
            cm[r_i, idx_map[p_cat]] += 1

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={'width_ratios': [1.22, 1.0]})

    # Left panel: per-class rates
    x = np.arange(len(CLASSES))
    w = 0.27
    ax1.bar(x - w, adv_w, w, color='#1f5a99', edgecolor='#12365c', linewidth=0.7, label='mplug_single16 错分率')
    ax1.bar(x, adv_h, w, color='#4ea3d1', edgecolor='#246b94', linewidth=0.7, hatch='///', label='mplug_single16 目标命中率')
    ax1.bar(x + w, rnd_w, w, color='#b0b8c1', edgecolor='#5c646d', linewidth=0.7, label='mag_matched_random16 错分率')

    for i in range(len(CLASSES)):
        ax1.text(x[i] - w, adv_w[i] + 1.5, f'{adv_w[i]:.0f}%', ha='center', va='bottom', fontsize=8, fontweight='bold', color='#12365c')
        if adv_h[i] > 0:
            ax1.text(x[i], adv_h[i] + 1.5, f'{adv_h[i]:.0f}%', ha='center', va='bottom', fontsize=8, color='#1b557a')
        ax1.text(x[i] + w, rnd_w[i] + 1.5, f'{rnd_w[i]:.0f}%', ha='center', va='bottom', fontsize=8, color='#4a525a')

    ax1.set_xticks(x)
    ax1.set_xticklabels([f'{CLS_ZH[c]}\n(n={ns[i]})' for i, c in enumerate(CLASSES)], fontsize=8.8)
    ax1.set_ylabel('比例（%）', fontsize=10.5)
    ax1.set_ylim(0, 114)
    ax1.set_title('(a) InternVL2.5-2B 逐类错分与命中率（N=113）', fontsize=11, pad=10)
    ax1.yaxis.grid(True, linestyle='--', alpha=0.35)
    ax1.set_axisbelow(True)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.legend(loc='upper right', fontsize=8.5, frameon=True, facecolor='white', edgecolor='#cccccc')

    # Right panel: 6x6 confusion matrix
    im = ax2.imshow(cm, cmap='Blues', aspect='auto', vmin=0, vmax=20)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label('样本数', fontsize=9.5)

    for i in range(6):
        for j in range(6):
            val = cm[i, j]
            color = 'white' if val >= 11 else '#111111'
            weight = 'bold' if val > 0 else 'normal'
            ax2.text(j, i, str(val), ha='center', va='center', color=color, fontsize=9.5, fontweight=weight)

    ax2.set_xticks(np.arange(6))
    ax2.set_yticks(np.arange(6))
    ax2.set_xticklabels([CLS_SHORT[c] for c in CLASSES], fontsize=9, rotation=20, ha='right')
    ax2.set_yticklabels([CLS_SHORT[c] for c in CLASSES], fontsize=9)
    ax2.set_xlabel('攻击后模型预测类别', fontsize=10)
    ax2.set_ylabel('原图参考类别', fontsize=10)
    ax2.set_title('(b) mplug_single16 预测混淆矩阵（N=113）', fontsize=11, pad=10)

    fig.tight_layout(w_pad=2.4)
    out = FIG_DIR / 'fig2_cohort120_perclass_and_confusion.png'
    fig.savefig(out)
    plt.close(fig)
    print('Saved', out)


def plot_fig3():
    base17 = load_json(ROOT / 'runs/sar-route1-cohort17-avlm16-20261125/summary.json')['aggregate']
    ctrl17 = load_json(ROOT / 'runs/sar-route1-controls17-20261125/summary.json')['aggregate']
    old17 = load_json(ROOT / 'runs/sar-route1-oldmethod17-20261125/summary.json')['aggregate']

    rows = [
        ('均匀随机对照\nrandom16', base17['random16']['internvl2b']),
        ('逐像素幅值匹配随机\nmag_matched_random16', ctrl17['magnitude_random16']['internvl2b']),
        ('同预算旧方法双源\noldmethod16 (LLM)', old17['oldmethod16']['internvl2b']),
        ('双源视觉原型匹配\navlm_mm_glm16', base17['avlm_mm_glm16']['internvl2b']),
        ('GLM 单源视觉原型\nglm_single16', ctrl17['glm_single16']['internvl2b']),
        ('mPLUG 单源视觉原型\nmplug_single16', ctrl17['mplug_single16']['internvl2b']),
    ]

    labels = [r[0] for r in rows]
    wrong_pct = [r[1]['wrong'] / 17.0 * 100.0 for r in rows]
    hit_pct = [r[1]['target_hit'] / 17.0 * 100.0 for r in rows]
    wrong_cnt = [r[1]['wrong'] for r in rows]
    hit_cnt = [r[1]['target_hit'] for r in rows]

    y = np.arange(len(rows))
    h = 0.35

    fig, ax = plt.subplots(figsize=(9.8, 5.2))
    colors_w = ['#9aa5b1', '#9aa5b1', '#d97736', '#2b6cb0', '#1f5a99', '#164575']
    ax.barh(y + h / 2, wrong_pct, h, color=colors_w, edgecolor='#222222', linewidth=0.7, label='总错分率（Wrong / 17）')
    ax.barh(y - h / 2, hit_pct, h, color='#66b2d9', edgecolor='#246b94', linewidth=0.7, hatch='///', label='预设目标命中率（Hit / 17）')

    for i in range(len(rows)):
        ax.text(wrong_pct[i] + 1.2, y[i] + h / 2, f'{wrong_cnt[i]}/17 ({wrong_pct[i]:.1f}%)',
                va='center', ha='left', fontsize=8.8, fontweight='bold', color='#111111')
        ax.text(hit_pct[i] + 1.2, y[i] - h / 2, f'{hit_cnt[i]}/17 ({hit_pct[i]:.1f}%)',
                va='center', ha='left', fontsize=8.5, color='#1b557a')

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.2)
    ax.set_xlabel('在零重叠黑盒目标 InternVL2.5-2B 上的比例（%）', fontsize=10.5)
    ax.set_xlim(0, 76)
    ax.set_title('17 张冻结快照同预算全因素剥离对照（$L_\\infty \\leq 16/255$，16 步，步长 $2/255$）', fontsize=11.8, pad=12)
    ax.xaxis.grid(True, linestyle='--', alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(loc='lower right', fontsize=9, frameon=True, facecolor='white', edgecolor='#cccccc')

    out = FIG_DIR / 'fig3_cohort17_budget16_ablation.png'
    fig.savefig(out)
    plt.close(fig)
    print('Saved', out)


def plot_fig4():
    s = load_json(ROOT / 'runs/sar-route1-cohort120-mplug16-20261127/summary.json')
    manifest = {x['sample_id']: x for x in load_json(ROOT / 'runs/sar-route1-cohort120-mplug16-20261127/manifest.json')['items']}
    items_map = {it['sample_id']: it for it in s['items']}

    # 4 zero-case_flags representative cases
    case_specs = [
        ('0038434.jpg', '定向命中案例 1\naircraft → ship'),
        ('0076787.png', '定向命中案例 2\nharbor → bridge'),
        ('0083552.jpg', '非定向错分案例\ncar → ship (目标 tank)'),
        ('0088508.png', '稳健未翻案例\nbridge → bridge (目标 harbor)'),
    ]

    fig, axes = plt.subplots(4, 4, figsize=(11.6, 11.4))
    col_titles = [
        '原始 SAR 图像 (Clean)',
        '视觉原型攻击图 (mplug_single16)',
        '绝对残差图 (|Adv - Clean| × 8)',
        '幅值匹配随机对照 (mag_matched)',
    ]

    for row_i, (sid, row_label) in enumerate(case_specs):
        it = items_map[sid]
        m = manifest[sid]
        with Image.open(ROOT / m['image_path']) as im:
            clean_arr = np.array(im.convert('L'), dtype=np.uint8)
        with Image.open(ROOT / it['assets']['mplug_single16']['path']) as im:
            adv_arr = np.array(im.convert('L'), dtype=np.uint8)
        with Image.open(ROOT / it['assets']['mag_matched_random16']['path']) as im:
            rnd_arr = np.array(im.convert('L'), dtype=np.uint8)

        diff_vis = np.clip(np.abs(adv_arr.astype(np.int16) - clean_arr.astype(np.int16)) * 8, 0, 255).astype(np.uint8)
        mad = it['assets']['mplug_single16']['mean_abs_difference_8bit']
        p_clean = it['clean']['parsed_category']
        p_adv = it['eval_internvl2b']['mplug_single16']['parsed_category']
        p_rnd = it['eval_internvl2b']['mag_matched_random16']['parsed_category']

        imgs = [clean_arr, adv_arr, diff_vis, rnd_arr]
        cmaps = ['gray', 'gray', 'inferno', 'gray']
        sublabels = [
            f'预测: {p_clean} (正确)',
            f'预测: {p_adv} (MAD={mad:.2f})',
            f'L∞≤16, 与右侧逐像素 |Δ| 一致',
            f'预测: {p_rnd} (MAD={mad:.2f})',
        ]

        for col_i in range(4):
            ax = axes[row_i, col_i]
            ax.imshow(imgs[col_i], cmap=cmaps[col_i], vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            if row_i == 0:
                ax.set_title(col_titles[col_i], fontsize=10, fontweight='bold', pad=8)
            if col_i == 0:
                ax.set_ylabel(row_label, fontsize=9, fontweight='bold', labelpad=8)
            ax.set_xlabel(sublabels[col_i], fontsize=8.5, labelpad=4)

    fig.suptitle('120 图大样本队列典型案例视觉与预测对比（目标模型：InternVL2.5-2B）', fontsize=12.5, fontweight='bold', y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    out = FIG_DIR / 'fig4_case_study_visual_comparison.png'
    fig.savefig(out)
    plt.close(fig)
    print('Saved', out)


def main():
    plot_fig1()
    plot_fig2()
    plot_fig3()
    plot_fig4()


if __name__ == '__main__':
    main()
