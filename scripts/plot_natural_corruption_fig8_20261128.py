"""Generate Fig 8 (300 DPI): 120-Image Natural SAR Physical Corruptions vs. Adversarial Perturbation
across 3 Independent SARChat VLM Families.
"""

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG_PATH = ROOT / 'docs/research/figures_20261127/fig8_cohort120_natural_vs_adversarial.png'

plt.rcParams.update({
    'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
    'axes.unicode_minus': False,
    'axes.edgecolor': '#333333',
    'axes.linewidth': 0.9,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})


def main():
    s = json.loads((ROOT / 'runs/sar-natural-corruption-cohort120-20261128/summary.json').read_text(encoding='utf-8'))
    dist = s['distortion_summary']

    models = [
        ('internvl2b', 'SARChat-InternVL2.5-2B\n(零重叠黑盒主目标, N=113)'),
        ('glm2b', 'SARChat-GLM-edge-v-2B\n(零重叠黑盒 #3, N=94)'),
        ('mplug1b', 'SARChat-mPLUG-Owl3-1B\n(源模型对照*, N=114)'),
    ]

    series = [
        ('contrast_shift', f'对比度/亮度漂移 (MAD={dist["contrast_shift"]["mean_mad_8bit"]:.1f})', '#8da0cb'),
        ('local_occlusion', f'局部中心遮挡 18% (MAD={dist["local_occlusion"]["mean_mad_8bit"]:.2f})', '#66c2a5'),
        ('speckle_mul', f'乘性相干斑噪声 (MAD={dist["speckle_mul"]["mean_mad_8bit"]:.1f})', '#a6d854'),
        ('mag_matched_rand', '逐像素幅值匹配随机 (MAD=11.7)', '#b0b8c1'),
        ('downsample_blur', f'2×下采样+模糊 (MAD={dist["downsample_blur"]["mean_mad_8bit"]:.1f})', '#fc8d62'),
        ('mplug_single16', '单源视觉原型对抗 (MAD=11.7)', '#1f5a99'),
    ]

    x = np.arange(len(models))
    n_s = len(series)
    w = 0.135

    fig, ax = plt.subplots(figsize=(11.8, 5.4))
    for idx, (key, label, color) in enumerate(series):
        vals = []
        for mk, _ in models:
            ms = s['models'][mk]
            if key == 'mplug_single16':
                vals.append(ms['reference_adv_mplug_single16']['wrong_rate'] * 100.0)
            elif key == 'mag_matched_rand':
                vals.append(ms['reference_mag_matched_random16']['wrong_rate'] * 100.0)
            else:
                vals.append(ms['corruptions'][key]['wrong_rate'] * 100.0)
        offset = (idx - (n_s - 1) / 2.0) * w
        edge = '#12365c' if key == 'mplug_single16' else '#333333'
        lw = 1.0 if key == 'mplug_single16' else 0.65
        ax.bar(x + offset, vals, w, color=color, edgecolor=edge, linewidth=lw, label=label)
        for i, v in enumerate(vals):
            ax.text(x[i] + offset, v + 1.0, f'{v:.1f}%', ha='center', va='bottom',
                    fontsize=7.3, fontweight='bold' if key in ('mplug_single16', 'downsample_blur') else 'normal',
                    color='#12365c' if key == 'mplug_single16' else '#222222')

    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in models], fontsize=9.5)
    ax.set_ylabel('错分率（%）', fontsize=10.8)
    ax.set_ylim(0, 72)
    ax.set_title('120 张 SAR 图像自然物理退化与定向对抗扰动错分率对比（三大家族无条件 Clean 正确分母）', fontsize=12.0, pad=12)
    ax.yaxis.grid(True, linestyle='--', alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(loc='upper right', ncol=2, fontsize=8.3, frameon=True, facecolor='white', edgecolor='#cccccc')

    fig.tight_layout()
    fig.savefig(FIG_PATH)
    plt.close(fig)
    print('Saved', FIG_PATH)


if __name__ == '__main__':
    main()
