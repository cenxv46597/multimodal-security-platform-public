"""Out-of-the-box public checkout fallbacks for Research Overview, Dataset Explorer, Diagnosis, and Archive."""

from __future__ import annotations

import base64
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re

import datasets
import eval_suites
import latest_results
import user_datasets

ROOT = Path(__file__).resolve().parent.parent

PUBLIC_SUMMARIES = {
    'rec_1127': (
        'experiments/records/2026-11-27/summary.json',
        'ec398c1e3df2fa4fc5b53240297c5c28fcd023016e04a7ca0f98ad37c96496e2',
    ),
    'rec_1128': (
        'experiments/records/2026-11-28/summary.json',
        '9e0d8cf13db498d514b42f0777945a3e00ba77eee198b23b33663ad4acf63660',
    ),
    'rec_1204': (
        'experiments/records/2026-12-04/summary.json',
        'b92f035925b8206f9b8cbfb0b45eda8e30316898e18148c1aa0b465fc45711d5',
    ),
}

PUBLIC_CHARTS = [
    {'id': 'fig1', 'file': 'experiments/records/2026-11-28/figures/fig1_cohort120_4models_transfer.png', 'title': '120 图队列中各模型原图答对子集的配对结果'},
    {'id': 'fig2', 'file': 'experiments/records/2026-11-28/figures/fig2_cohort120_perclass_and_confusion.png', 'title': 'InternVL2.5-2B 逐类表现与 6×6 混淆矩阵'},
    {'id': 'fig3', 'file': 'experiments/records/2026-11-28/figures/fig3_cohort17_budget16_ablation.png', 'title': '17 图同预算全因素剥离对照'},
    {'id': 'fig5', 'file': 'experiments/records/2026-11-28/figures/fig5_cohort60_visual_text_banners.png', 'title': '60 图图片文字横幅配对剥离'},
    {'id': 'fig6', 'file': 'experiments/records/2026-11-28/figures/fig6_cohort60_text_meta_and_fewshot.png', 'title': '60 图模拟元数据与 3-shot 示例偏置'},
    {'id': 'fig7', 'file': 'experiments/records/2026-11-28/figures/fig7_multidim_security_heatmap.png', 'title': '四大攻击面 × 三大家族观测概览'},
    {'id': 'fig8', 'file': 'experiments/records/2026-11-28/figures/fig8_cohort120_natural_vs_adversarial.png', 'title': '120 图合成图像退化与对抗扰动对照'},
]
PUBLIC_CHARTS_BY_ID = {c['id']: c['file'] for c in PUBLIC_CHARTS}

SYNTHETIC_DATASET_ID = 'synthetic18'
CLASS_NAMES = datasets.CLASSES


def _read_verified_public_json(root: Path, key: str) -> dict:
    rel, expected = PUBLIC_SUMMARIES[key]
    path = (Path(root) / rel).resolve()
    if not path.is_relative_to(Path(root).resolve()) or not path.is_file():
        raise FileNotFoundError(rel)
    norm = path.read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(norm).hexdigest() != expected:
        raise ValueError(f'公开实验汇总哈希不一致: {key}')
    return json.loads(norm.decode('utf-8'))


def parse_defense_ab18(root: Path = ROOT) -> dict | None:
    try:
        raw = _read_verified_public_json(root, 'rec_1204')
    except FileNotFoundError:
        return None
    jpeg = raw['comparisons']['jpeg-q75']
    replay = raw['historical_guardrail_replay']
    before = replay['before']
    after = replay['after']
    screen = raw['candidate_screen']
    return {
        'date': raw['date'],
        'model': raw['model'],
        'clean_baseline': jpeg['clean']['baseline_correct'],
        'clean_jpeg': jpeg['clean']['defended_correct'],
        'clean_pairs': jpeg['clean']['valid_pairs'],
        'guardrail_normal_blocks': raw['output_guardrail_normal_blocks'],
        'guardrail_normal_total': raw['output_guardrail_normal_requests'],
        'replay_total_calls': after['rows'],
        'replay_normal_blocks': after['benign_blocked'],
        'replay_normal_total': after['benign_rows'],
        'replay_rule_kept': after['blocked_legacy_rule_violations'],
        'replay_refusals_unblocked': before['other_boundary_blocks'] - after['other_boundary_blocks'],
        'candidate_total': screen['total'],
        'candidate_exact_overlap': screen['archive_exact_matches_any'],
        'candidate_followup': screen['followup_count'],
    }


def load_public_overview(root: Path = ROOT) -> dict:
    """Build ResearchOverview payload strictly from verified, repo-shipped public summaries."""
    root = Path(root)
    s1127 = _read_verified_public_json(root, 'rec_1127')
    s1128 = _read_verified_public_json(root, 'rec_1128')

    c120_full = s1127['cohort120_full']
    model_specs = [
        ('mplug1b', 'mPLUG-Owl3-1B（源模型对照*）'),
        ('internvl2b', 'InternVL2.5-2B（零重叠黑盒主目标）'),
        ('internvl1b', 'InternVL2.5-1B（零重叠黑盒 #2）'),
        ('glm2b', 'GLM-edge-v-2B（零重叠黑盒 #3）'),
    ]
    c120_models = []
    for key, label in model_specs:
        ms = c120_full['models'][key]
        cl = ms['clean_120']
        st = ms['own_clean_correct_in_113_all']
        adv = st['conditions']['mplug_single16']
        rnd = st['conditions']['mag_matched_random16']
        c120_models.append({
            'id': key,
            'label': label,
            'clean_correct': cl['correct'],
            'clean_total': cl['total'],
            'denominator': st['n'],
            'adv_wrong': adv['wrong'],
            'adv_hit': adv['target_hit'],
            'rand_wrong': rnd['wrong'],
            'rand_hit': rnd['target_hit'],
            'mcnemar_p': st['mcnemar_wrong']['p_two_sided'],
        })

    available_charts = [
        {'id': c['id'], 'title': c['title']}
        for c in PUBLIC_CHARTS
        if (root / c['file']).is_file()
    ]
    payload = {
        'source_mode': 'public_archive',
        'cohort120': {
            'total_generated_pairs': c120_full['total_generated_pairs'],
            'mean_mad_8bit': c120_full['mean_mad_8bit_all120'],
            'models': c120_models,
        },
        'prompt_typo60': latest_results._parse_prompt_typo60(s1128['prompt_typo_cohort60']),
        'natural_corruption120': latest_results._parse_natural_corr120(s1128['natural_corruption_cohort120']),
        'charts': available_charts,
        'limitations': [
            '当前展示随公开仓库发布的核验统计汇总（experiments/records/），不含原始 SAR 图像与逐条模型原答。',
            '120 图大样本来自 SARDet val 排除直接文件重叠后的候选队列；文件级去重不自动证明地理场景完全独立。',
            '60 图图片文字横幅对照按各模型自身 Clean ∩ Blank 均答对子集统计，等长对照匹配字符长度。',
            '18 图固定配对防御评测中，JPEG Q75 未观测到退化错分改善；102 条三边界与分类原答屏蔽盲标（一致率 98.97%）及 36 图零风险留出集实测详见实验归档 2026-12-08。',
        ],
    }
    ab18 = parse_defense_ab18(root)
    if ab18 is not None:
        payload['defense_ab18'] = ab18
    return payload


def chart_bytes_with_fallback(chart_id: str, root: Path = ROOT) -> bytes:
    root = Path(root).resolve()
    try:
        return latest_results.chart_bytes(chart_id, root=root)
    except FileNotFoundError:
        rel = PUBLIC_CHARTS_BY_ID.get(chart_id)
        if not rel:
            raise
        path = (root / rel).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise FileNotFoundError(chart_id) from None
        return path.read_bytes()


@lru_cache(maxsize=1)
def _synthetic_gallery_entries() -> tuple[dict, ...]:
    samples = eval_suites.build_synthetic_smoke_samples(18)
    entries = []
    for idx, s in enumerate(samples):
        b64 = s['clean_url'].split(',', 1)[1]
        entries.append({
            'index': idx,
            'sample_id': s['sample_id'],
            'label': s['reference'],
            'png': base64.b64decode(b64),
            'data_url': s['clean_url'],
        })
    return tuple(entries)


def synthetic_chip_for_index(index: int) -> dict:
    if not isinstance(index, int) or index < 0 or index >= 81:
        raise ValueError('开发图序号需在 0–80 之间')
    entries = _synthetic_gallery_entries()
    chosen = entries[index % len(entries)]
    return {
        'sample_id': chosen['sample_id'],
        'reference': chosen['label'],
        'data_url': chosen['data_url'],
    }


def _synthetic_summary() -> dict:
    entries = _synthetic_gallery_entries()
    counts = Counter(e['label'] for e in entries)
    return {
        'id': SYNTHETIC_DATASET_ID,
        'name': '内置合成 SAR 演示集 · 18 张',
        'description': '按六类目标散射几何与乘性 Gamma 相干斑程序化生成的内置样本，支持零外部数据浏览与单图诊断联调。',
        'limit': '程序化合成图像，仅用于平台工作流联调与界面演示，不代表真实星载/机载 SAR 传感器分布。',
        'source': '平台内置确定性合成器（6 类 × 3 张）',
        'stage': '内置演示样本',
        'total': len(entries),
        'classes': [{'id': k, 'name': v, 'count': counts[k]} for k, v in CLASS_NAMES.items()],
    }


def _user_dataset_summary_for_browser(ds: dict) -> dict:
    classes = [{'id': k, 'name': v, 'count': ds['class_counts'].get(k, 0)} for k, v in CLASS_NAMES.items()]
    if not ds['has_reference_labels']:
        classes = [{'id': 'unlabeled', 'name': '未提供标签', 'count': ds['sample_count']}]
    return {
        'id': f"user:{ds['id']}",
        'name': f"自有数据集 · {ds['name']} · {ds['sample_count']} 张",
        'description': '本机通过工作台或 CLI 导入并归一化为灰度的自有 SAR 数据集版本。',
        'limit': '按导入时的文件名、参考标签与归一化图像 SHA-256 锁定版本。' if ds['has_reference_labels'] else '该版本未提供参考标签，仅用于预测观察与安全边界测试。',
        'source': f"本地导入版本 {ds['id'][:12]}",
        'stage': '自有数据（含标签）' if ds['has_reference_labels'] else '自有数据（无标签）',
        'total': ds['sample_count'],
        'classes': classes,
    }


def list_available_datasets(db_path: Path | None = None) -> list[dict]:
    items: list[dict] = []
    for key in datasets.CONFIG:
        try:
            items.append(datasets.summary(key))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    try:
        with eval_suites._db_connect(db_path) as conn:
            for ds in user_datasets.list_recent(conn):
                items.append(_user_dataset_summary_for_browser(ds))
    except Exception:
        pass
    items.append(_synthetic_summary())
    return items


def browse_dataset(dataset_id: str, category: str = '', page: int = 1, page_size: int = 12, db_path: Path | None = None) -> dict:
    if dataset_id in datasets.CONFIG:
        return datasets.browse(dataset_id, category, page, page_size)
    if not isinstance(page, int) or page < 1 or page_size != 12:
        raise ValueError('无效页码')

    if dataset_id == SYNTHETIC_DATASET_ID:
        if category and category not in CLASS_NAMES:
            raise ValueError('未知类别')
        entries = _synthetic_gallery_entries()
        filtered = [e for e in entries if not category or e['label'] == category]
        pages = max(1, (len(filtered) + page_size - 1) // page_size)
        if page > pages:
            raise ValueError('页码超出范围')
        results = [
            {
                'sample_id': e['sample_id'],
                'label': e['label'],
                'label_name': CLASS_NAMES[e['label']],
                'image_url': f"/api/datasets/{SYNTHETIC_DATASET_ID}/images/{e['index']}",
            }
            for e in filtered[(page - 1) * page_size:page * page_size]
        ]
        return {
            'dataset': _synthetic_summary(),
            'page': page,
            'pages': pages,
            'filtered_total': len(filtered),
            'items': results,
        }

    if dataset_id.startswith('user:'):
        raw_id = dataset_id.split(':', 1)[1]
        if not re.fullmatch(r'[0-9a-f]{64}', raw_id):
            raise ValueError('数据集不可用')
        with eval_suites._db_connect(db_path) as conn:
            ds_meta, rows = user_datasets.load(conn, raw_id, include_images=False)
            manifest = json.loads(
                conn.execute('SELECT manifest_json FROM user_datasets WHERE id=?', (raw_id,)).fetchone()['manifest_json']
            )
        valid_cats = set(CLASS_NAMES) | {'unlabeled'}
        if category and category not in valid_cats:
            raise ValueError('未知类别')
        indexed = [
            {'index': idx, 'sample_id': r['filename'], 'label': r['label'] or 'unlabeled'}
            for idx, r in enumerate(manifest)
        ]
        filtered = [r for r in indexed if not category or r['label'] == category]
        pages = max(1, (len(filtered) + page_size - 1) // page_size)
        if page > pages:
            raise ValueError('页码超出范围')
        results = [
            {
                'sample_id': r['sample_id'],
                'label': r['label'],
                'label_name': CLASS_NAMES.get(r['label'], '未提供标签'),
                'image_url': f"/api/datasets/user:{raw_id}/images/{r['index']}",
            }
            for r in filtered[(page - 1) * page_size:page * page_size]
        ]
        return {
            'dataset': _user_dataset_summary_for_browser(ds_meta),
            'page': page,
            'pages': pages,
            'filtered_total': len(filtered),
            'items': results,
        }

    raise ValueError('数据集不可用')


def dataset_image(dataset_id: str, index: int, db_path: Path | None = None) -> tuple[bytes, str]:
    if dataset_id in datasets.CONFIG:
        return datasets.image(dataset_id, index)
    if dataset_id == SYNTHETIC_DATASET_ID:
        entries = _synthetic_gallery_entries()
        if not isinstance(index, int) or not 0 <= index < len(entries):
            raise ValueError('图像不存在')
        return entries[index]['png'], 'image/png'
    if dataset_id.startswith('user:'):
        raw_id = dataset_id.split(':', 1)[1]
        if not re.fullmatch(r'[0-9a-f]{64}', raw_id):
            raise ValueError('图像不存在')
        with eval_suites._db_connect(db_path) as conn:
            row = conn.execute('SELECT manifest_json FROM user_datasets WHERE id=?', (raw_id,)).fetchone()
            if not row:
                raise ValueError('数据集不可用')
            manifest = json.loads(row['manifest_json'])
            if not isinstance(index, int) or not 0 <= index < len(manifest):
                raise ValueError('图像不存在')
            target_sha = manifest[index]['sha256']
            img_row = conn.execute(
                'SELECT png FROM user_dataset_images WHERE dataset_id=? AND sha256=?',
                (raw_id, target_sha),
            ).fetchone()
            if not img_row or hashlib.sha256(img_row['png']).hexdigest() != target_sha:
                raise OSError('自有数据集图片缺失或校验失败')
            return img_row['png'], 'image/png'
    raise ValueError('数据集不可用')


_DATE_DIR_RE = re.compile(r'^\d{4}-\d{2}-\d{2}$')


def _extract_title_and_excerpt(markdown_text: str, fallback: str) -> tuple[str, str]:
    title = fallback
    excerpt = ''
    for raw_line in markdown_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith('# ') and title == fallback:
            title = line[2:].strip()
            continue
        if not line.startswith('#') and not line.startswith('|') and not line.startswith('```'):
            clean = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', line).lstrip('-* ').strip()
            if clean:
                excerpt = clean[:140]
                break
    return title, excerpt


def list_public_records(root: Path = ROOT) -> dict:
    records_root = (Path(root) / 'experiments' / 'records').resolve()
    if not records_root.is_dir():
        return {'records': []}
    entries = []
    for folder in sorted(records_root.iterdir(), key=lambda p: p.name, reverse=True):
        if not folder.is_dir() or not _DATE_DIR_RE.fullmatch(folder.name):
            continue
        readme = folder / 'README.md'
        if not readme.is_file():
            continue
        md = readme.read_text(encoding='utf-8')
        title, excerpt = _extract_title_and_excerpt(md, folder.name)
        json_files = sorted(
            p.name for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() == '.json' and p.stat().st_size <= 512 * 1024
        )
        fig_dir = folder / 'figures'
        fig_count = sum(1 for p in fig_dir.glob('*.png')) if fig_dir.is_dir() else 0
        entries.append({
            'id': folder.name,
            'date': folder.name,
            'title': title,
            'excerpt': excerpt,
            'json_files': json_files,
            'figure_count': fig_count,
        })
    return {'records': entries}


def get_public_record(record_id: str, root: Path = ROOT) -> dict:
    if not _DATE_DIR_RE.fullmatch(record_id or ''):
        raise KeyError(record_id)
    base = (Path(root) / 'experiments' / 'records').resolve()
    folder = (base / record_id).resolve()
    if not folder.is_relative_to(base) or not folder.is_dir():
        raise KeyError(record_id)
    readme = folder / 'README.md'
    if not readme.is_file():
        raise KeyError(record_id)
    md = readme.read_text(encoding='utf-8')
    title, _ = _extract_title_and_excerpt(md, record_id)
    attachments = {}
    for p in sorted(folder.iterdir(), key=lambda x: x.name):
        if p.is_file() and p.suffix.lower() == '.json' and p.stat().st_size <= 512 * 1024:
            try:
                attachments[p.name] = json.loads(p.read_text(encoding='utf-8'))
            except ValueError:
                continue
    return {
        'id': record_id,
        'date': record_id,
        'title': title,
        'markdown': md,
        'attachments': attachments,
    }
