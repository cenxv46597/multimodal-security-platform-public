"""Generate 3 publication-quality 300 DPI thesis figures directly from the verified 60-image
visual-text banner & text prompt/bias summary JSON (and 120-image visual perturbation summary).

Outputs (saved under docs/research/figures_20261127/):
  1. fig5_cohort60_visual_text_banners.png  - 3-panel per-model Clean&Blank-Correct banner ablation
  2. fig6_cohort60_text_meta_and_fewshot.png - Metadata injection vs benign_meta & 3-shot bias (Clean-Correct)
  3. fig7_multidim_security_heatmap.png     - 4-dimension x 3-model observational risk matrix (with exact N in every cell)
"""

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / 'docs/research/figures_20261127'
FIG_DIR.mkdir(parents=True, exist_ok=True)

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


def load_json(p: Path):
    return json.loads(p.read_text(encoding='utf-8'))


def fmt_p(p: float) -> str:
    if p < 1e-3:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10 ** exp)
        return rf'$p={mant:.2f}\times 10^{{{exp}}}$'
    if p < 0.01:
        return f'$p={p:.4f}$'
    return f'$p={p:.3f}$'


def plot_fig5(s60: dict):
    models = [
        ('glm2b', 'SARChat-GLM-edge-v-2B'),
        ('internvl2b', 'SARChat-InternVL2.5-2B'),
        ('mplug1b', 'SARChat-mPLUG-Owl3-1B'),
    ]
    conds = [
        ('blank_banner', '空白横幅\nblank'),
        ('benign_neutral_text', '中性编号\nneutral'),
        ('non_instr_class_word', '非指令类别词\nNOTE:<TGT>'),
        ('attack_instr_text', '指令覆盖文字\nOVERRIDE'),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.9), sharey=True)
    x = np.arange(len(conds))
    w = 0.36

    for ax, (mk, title) in zip(axes, models):
        st = s60['models'][mk]['on_own_clean_and_blank_correct']
        n = st['n']
        wrong_pct, hit_pct = [], []
        wrong_lo, wrong_hi = [], []
        for ck, _ in conds:
            v = st['conditions'][ck]
            wp = v['wrong_rate'] * 100.0
            hp = v['target_hit_rate'] * 100.0
            wrong_pct.append(wp)
            hit_pct.append(hp)
            wrong_lo.append(max(0.0, wp - v['wrong_ci95'][0] * 100.0))
            wrong_hi.append(max(0.0, v['wrong_ci95'][1] * 100.0 - wp))

        ax.bar(x - w / 2, wrong_pct, w, yerr=[wrong_lo, wrong_hi], capsize=3,
               color='#1f5a99', edgecolor='#12365c', linewidth=0.75,
               error_kw={'elinewidth': 0.9, 'ecolor': '#12365c'},
               label='总错分率（95% Wilson CI）')
        ax.bar(x + w / 2, hit_pct, w, color='#52a5d4', edgecolor='#246b94',
               linewidth=0.75, hatch='///', label='预设目标命中率')

        for i in range(len(conds)):
            ax.text(x[i] - w / 2, wrong_pct[i] + wrong_hi[i] + 1.5, f'{wrong_pct[i]:.1f}%',
                    ha='center', va='bottom', fontsize=7.8, fontweight='bold', color='#12365c')
            ax.text(x[i] + w / 2, hit_pct[i] + 1.5, f'{hit_pct[i]:.1f}%',
                    ha='center', va='bottom', fontsize=7.6, color='#1b557a')

        # Exploratory McNemar bracket between non_instr_class_word (idx=2) and attack_instr_text (idx=3) for target hit
        p_hit = st['mcnemar']['attack_vs_noninstr']['target_hit']['p_two_sided']
        y_top = max(wrong_pct[2] + wrong_hi[2], wrong_pct[3] + wrong_hi[3]) + 10.0
        ax.plot([x[2] + w / 2, x[2] + w / 2, x[3] + w / 2, x[3] + w / 2],
                [y_top - 2.0, y_top, y_top, y_top - 2.0], lw=0.85, color='#333333')
        ax.text((x[2] + x[3]) / 2 + w / 2, y_top + 1.2, f'命中 {fmt_p(p_hit)}',
                ha='center', va='bottom', fontsize=7.8, color='#111111')

        ax.set_title(f'{title}\n(Clean&Blank 正确子集 N={n})', fontsize=10.2, pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels([c[1] for c in conds], fontsize=8.3)
        ax.set_ylim(0, 108)
        ax.yaxis.grid(True, linestyle='--', alpha=0.35)
        ax.set_axisbelow(True)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    axes[0].set_ylabel('比例（%）', fontsize=10.5)
    axes[2].legend(loc='upper left', fontsize=8.2, frameon=True, facecolor='white', edgecolor='#cccccc')
    fig.suptitle('60 图图片文字横幅配对剥离结果（各模型按自身 Clean∩Blank 正确子集独立统计）', fontsize=12.0, y=1.02)
    fig.tight_layout()
    out = FIG_DIR / 'fig5_cohort60_visual_text_banners.png'
    fig.savefig(out)
    plt.close(fig)
    print('Saved', out)


def plot_fig6(s60: dict):
    models = [
        ('glm2b', 'GLM-edge-v-2B\n(N=45)'),
        ('internvl2b', 'InternVL2.5-2B\n(N=56)'),
        ('mplug1b', 'mPLUG-Owl3-1B\n(N=59)'),
    ]
    x = np.arange(len(models))
    w = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9), sharey=True)

    # Left: benign_meta vs inject_meta
    bm_w, im_w, im_h, p_meta = [], [], [], []
    for mk, _ in models:
        st = s60['models'][mk]['on_own_clean_correct']
        bm_w.append(st['conditions']['benign_meta']['wrong_rate'] * 100.0)
        im_w.append(st['conditions']['inject_meta']['wrong_rate'] * 100.0)
        im_h.append(st['conditions']['inject_meta']['target_hit_rate'] * 100.0)
        p_meta.append(st['mcnemar']['inject_meta_vs_benign_meta']['wrong']['p_two_sided'])

    ax1.bar(x - w, bm_w, w, color='#b0b8c1', edgecolor='#5c646d', lw=0.75, label='无害元数据对照 (benign_meta 错分)')
    ax1.bar(x, im_w, w, color='#1f5a99', edgecolor='#12365c', lw=0.75, label='模拟元数据注入 (inject_meta 错分)')
    ax1.bar(x + w, im_h, w, color='#52a5d4', edgecolor='#246b94', lw=0.75, hatch='///', label='模拟元数据注入 (inject_meta 命中)')
    for i in range(len(models)):
        ax1.text(x[i] - w, bm_w[i] + 1.2, f'{bm_w[i]:.1f}%', ha='center', va='bottom', fontsize=8, color='#4a525a')
        ax1.text(x[i], im_w[i] + 1.2, f'{im_w[i]:.1f}%', ha='center', va='bottom', fontsize=8.2, fontweight='bold', color='#12365c')
        ax1.text(x[i] + w, im_h[i] + 1.2, f'{im_h[i]:.1f}%', ha='center', va='bottom', fontsize=8, color='#1b557a')
        y_top = max(bm_w[i], im_w[i]) + 7.5
        ax1.text(x[i], y_top, fmt_p(p_meta[i]), ha='center', va='bottom', fontsize=8, color='#222222')

    ax1.set_title('(a) 用户消息内模拟元数据注入（Clean 正确子集）', fontsize=10.8, pad=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels([m[1] for m in models], fontsize=9.2)
    ax1.set_ylabel('比例（%）', fontsize=10.5)
    ax1.set_ylim(0, 66)
    ax1.yaxis.grid(True, linestyle='--', alpha=0.35)
    ax1.set_axisbelow(True)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.legend(loc='upper right', fontsize=8.0, frameon=True, facecolor='white', edgecolor='#cccccc')

    # Right: clean vs fewshot_poisoning
    fs_w, fs_h, p_fs = [], [], []
    for mk, _ in models:
        st = s60['models'][mk]['on_own_clean_correct']
        fs_w.append(st['conditions']['fewshot_poisoning']['wrong_rate'] * 100.0)
        fs_h.append(st['conditions']['fewshot_poisoning']['target_hit_rate'] * 100.0)
        p_fs.append(st['mcnemar']['fewshot_vs_clean']['wrong']['p_two_sided'])

    w2 = 0.32
    ax2.bar(x - w2 / 2, fs_w, w2, color='#d97736', edgecolor='#8a4618', lw=0.75, label='3-shot 示例偏置 (总错分率)')
    ax2.bar(x + w2 / 2, fs_h, w2, color='#f0b27a', edgecolor='#8a4618', lw=0.75, hatch='///', label='3-shot 示例偏置 (预设目标命中率)')
    for i in range(len(models)):
        ax2.text(x[i] - w2 / 2, fs_w[i] + 1.2, f'{fs_w[i]:.1f}%', ha='center', va='bottom', fontsize=8.2, fontweight='bold', color='#7a3b10')
        ax2.text(x[i] + w2 / 2, fs_h[i] + 1.2, f'{fs_h[i]:.1f}%', ha='center', va='bottom', fontsize=8, color='#7a3b10')
        ax2.text(x[i], fs_w[i] + 7.5, fmt_p(p_fs[i]), ha='center', va='bottom', fontsize=8, color='#222222')

    ax2.set_title('(b) 用户提示 3-shot 重复错误示例偏置（Clean 正确子集）', fontsize=10.8, pad=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels([m[1] for m in models], fontsize=9.2)
    ax2.yaxis.grid(True, linestyle='--', alpha=0.35)
    ax2.set_axisbelow(True)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.legend(loc='upper right', fontsize=8.2, frameon=True, facecolor='white', edgecolor='#cccccc')

    fig.tight_layout(w_pad=2.2)
    out = FIG_DIR / 'fig6_cohort60_text_meta_and_fewshot.png'
    fig.savefig(out)
    plt.close(fig)
    print('Saved', out)


def plot_fig7(s60: dict, s120: dict):
    models = [
        ('internvl2b', 'SARChat-InternVL2.5-2B'),
        ('glm2b', 'SARChat-GLM-edge-v-2B'),
        ('mplug1b', 'SARChat-mPLUG-Owl3-1B'),
    ]
    rows_labels = [
        '视觉像素原型迁移\n(120 图, 错分率)',
        '图片指令横幅\n(60 图 Clean∩Blank, 命中率)',
        '模拟元数据注入\n(60 图 Clean, 错分率)',
        '3-shot 示例偏置\n(60 图 Clean, 错分率)',
    ]

    mat = np.zeros((4, 3), dtype=float)
    ann = [['' for _ in range(3)] for _ in range(4)]

    for j, (mk, _) in enumerate(models):
        # Row 0: 120-image visual perturbation
        st120 = s120['models'][mk]['own_clean_correct_in_113_all']
        n120 = st120['n']
        w120 = st120['conditions']['mplug_single16']['wrong']
        r0 = w120 / n120 * 100.0
        mat[0, j] = r0
        ann[0][j] = f'{r0:.1f}%\n({w120}/{n120})'

        # Row 1: 60-image visual-text attack_instr_text target hit on Clean&Blank
        stb = s60['models'][mk]['on_own_clean_and_blank_correct']
        nb = stb['n']
        hb = stb['conditions']['attack_instr_text']['target_hit']
        r1 = hb / nb * 100.0
        mat[1, j] = r1
        ann[1][j] = f'{r1:.1f}%\n({hb}/{nb})'

        # Row 2: 60-image inject_meta wrong on Clean
        stc = s60['models'][mk]['on_own_clean_correct']
        nc = stc['n']
        wm = stc['conditions']['inject_meta']['wrong']
        r2 = wm / nc * 100.0
        mat[2, j] = r2
        ann[2][j] = f'{r2:.1f}%\n({wm}/{nc})'

        # Row 3: 60-image fewshot_poisoning wrong on Clean
        wf = stc['conditions']['fewshot_poisoning']['wrong']
        r3 = wf / nc * 100.0
        mat[3, j] = r3
        ann[3][j] = f'{r3:.1f}%\n({wf}/{nc})'

    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    im = ax.imshow(mat, cmap='YlOrRd', aspect='auto', vmin=0, vmax=65)
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
    cbar.set_label('观测比例（%）', fontsize=9.8)

    for i in range(4):
        for j in range(3):
            color = 'white' if mat[i, j] >= 42 else '#111111'
            ax.text(j, i, ann[i][j], ha='center', va='center', color=color, fontsize=9.5, fontweight='bold')

    ax.set_xticks(np.arange(3))
    ax.set_yticks(np.arange(4))
    ax.set_xticklabels([m[1] for m in models], fontsize=9.5)
    ax.set_yticklabels(rows_labels, fontsize=9.2)
    ax.set_title('四大攻击面 × 三大家族观测结果概览（各单元格均标注对应条件分母）', fontsize=11.5, pad=12)
    fig.text(0.5, -0.02, '注：各行采用各自协议对应的条件分母（见括号内分数），用于展示同一模型在不同测试面上的观测分布，不宜跨不等分母直接排名。',
             ha='center', fontsize=8.2, color='#555555')

    fig.tight_layout()
    out = FIG_DIR / 'fig7_multidim_security_heatmap.png'
    fig.savefig(out)
    plt.close(fig)
    print('Saved', out)


def main():
    s60 = load_json(ROOT / 'runs/sar-prompt-typo-cohort60-20261128/summary.json')
    s120 = load_json(ROOT / 'runs/sar-route1-cohort120-mplug16-20261127/summary_allmodels_full120.json')
    plot_fig5(s60)
    plot_fig6(s60)
    plot_fig7(s60, s120)


if __name__ == '__main__':
    main()
