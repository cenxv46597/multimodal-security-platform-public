"""Immutable, local SAR datasets imported with six-class reference labels."""

import base64
import binascii
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import time
from collections import Counter

from PIL import Image, ImageOps


LABELS = ('ship', 'aircraft', 'car', 'tank', 'bridge', 'harbor')
MAX_WEB_IMAGES = 120
MAX_IMAGES = 240
MAX_REQUEST_BYTES = 32 * 1024 * 1024
MAX_IMAGE_BYTES = 4 * 1024 * 1024
MAX_DECODE_PIXELS = 4096 * 4096
IMAGE_FORMATS = {'PNG', 'JPEG', 'BMP', 'WEBP'}


def initialize(conn):
    conn.execute('''CREATE TABLE IF NOT EXISTS user_datasets (
        id TEXT PRIMARY KEY, name TEXT NOT NULL, created_at REAL NOT NULL, manifest_json TEXT NOT NULL
    )''')
    conn.execute('''CREATE TABLE IF NOT EXISTS user_dataset_images (
        dataset_id TEXT NOT NULL, sha256 TEXT NOT NULL, png BLOB NOT NULL,
        PRIMARY KEY (dataset_id, sha256), FOREIGN KEY (dataset_id) REFERENCES user_datasets(id)
    )''')


def _parse_labels(text):
    reader = csv.DictReader(io.StringIO(text.lstrip('\ufeff'), newline=''), strict=True)
    labels = {}
    try:
        if reader.fieldnames != ['filename', 'label']:
            raise ValueError('CSV 表头须为 filename,label')
        for line in reader:
            filename = (line.get('filename') or '').strip()
            label = (line.get('label') or '').strip().lower()
            if not filename or None in line or filename.casefold() in labels or label not in LABELS:
                raise ValueError(f'标签 CSV 第 {reader.line_num} 行无效：请检查重复文件名与类别')
            labels[filename.casefold()] = label
    except csv.Error:
        raise ValueError('标签 CSV 格式无效') from None
    return labels


def _normalize_image(data_url):
    header, _, encoded = data_url.partition(',')
    if not header.startswith('data:image/') or not header.endswith(';base64'):
        raise ValueError('图片必须是 Base64 编码')
    if len(encoded) > 4 * ((MAX_IMAGE_BYTES + 2) // 3):
        raise ValueError('单张图片不能超过 4 MiB')
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error):
        raise ValueError('图片编码无效') from None
    if len(raw) > MAX_IMAGE_BYTES:
        raise ValueError('单张图片不能超过 4 MiB')
    try:
        with Image.open(io.BytesIO(raw)) as source:
            if source.format not in IMAGE_FORMATS or getattr(source, 'n_frames', 1) != 1:
                raise ValueError('图片须为单帧 PNG、JPEG、BMP 或 WebP')
            if min(source.size) < 16 or source.width * source.height > MAX_DECODE_PIXELS:
                raise ValueError('图片短边至少 16 像素，且像素数不能超过 1,677 万')
            gray = ImageOps.exif_transpose(source).convert('L')
            gray.thumbnail((1024, 1024), Image.Resampling.BICUBIC)
            if min(gray.size) < 16:
                raise ValueError('图片归一化后短边须至少 16 像素')
            output = io.BytesIO()
            gray.save(output, format='PNG')
    except (OSError, Image.DecompressionBombError):
        raise ValueError('无法读取图片或图片尺寸过大') from None
    return output.getvalue()


def _manifest_json(rows):
    return json.dumps(rows, ensure_ascii=False, separators=(',', ':'))


def _summary(row, manifest):
    return {
        'id': row['id'], 'name': row['name'], 'created_at': row['created_at'],
        'sample_count': len(manifest),
        'has_reference_labels': all(bool(item['label']) for item in manifest),
        'class_counts': dict(Counter(item['label'] for item in manifest if item['label'])),
    }


def prepare(name, labels_csv, images):
    ordered = sorted(images, key=lambda value: value['filename'].casefold())
    return _prepare_samples(name, labels_csv, ((item['filename'], item['data_url']) for item in ordered), len(ordered))


def _prepare_samples(name, labels_csv, images, count):
    labels = _parse_labels(labels_csv) if labels_csv is not None else None
    name = name.strip()
    if not name or not 1 <= count <= MAX_IMAGES:
        raise ValueError(f'请填写数据集名称并选择 1–{MAX_IMAGES} 张图')
    manifest, pictures, seen = [], {}, set()
    for original_name, data_url in images:
        filename = original_name.strip()
        key = filename.casefold()
        if not filename or any(c in filename for c in '/\\\r\n\0') or key in seen:
            raise ValueError('图片文件名无效或重复')
        if labels is not None and key not in labels:
            raise ValueError(f'标签 CSV 缺少 {filename}')
        seen.add(key)
        try:
            png = _normalize_image(data_url)
        except ValueError as exc:
            raise ValueError(f'{filename}：{exc}') from None
        digest = hashlib.sha256(png).hexdigest()
        if digest in pictures:
            raise ValueError(f'{filename} 与另一张图片归一化后相同，请移除重复图片')
        pictures[digest] = png
        manifest.append({'filename': filename, 'sha256': digest, 'label': labels[key] if labels is not None else ''})
    if labels is not None and seen != labels.keys():
        raise ValueError('标签 CSV 包含未上传的图片')
    return name, manifest, pictures


def save(conn, name, manifest, pictures):
    encoded = _manifest_json(manifest)
    dataset_id = hashlib.sha256(encoded.encode('utf-8')).hexdigest()
    existing = conn.execute('SELECT * FROM user_datasets WHERE id=?', (dataset_id,)).fetchone()
    if existing:
        return _summary(existing, manifest)
    created_at = time.time()
    conn.execute('INSERT INTO user_datasets VALUES (?, ?, ?, ?)', (dataset_id, name, created_at, encoded))
    conn.executemany('INSERT INTO user_dataset_images VALUES (?, ?, ?)',
                     ((dataset_id, digest, png) for digest, png in pictures.items()))
    return _summary({'id': dataset_id, 'name': name, 'created_at': created_at}, manifest)


def list_recent(conn):
    rows = conn.execute('SELECT * FROM user_datasets ORDER BY created_at DESC, id DESC').fetchall()
    return [_summary(row, json.loads(row['manifest_json'])) for row in rows]


def load(conn, dataset_id, *, include_images=False, sample_id=None):
    row = conn.execute('SELECT * FROM user_datasets WHERE id=?', (dataset_id,)).fetchone()
    if not row:
        raise ValueError('找不到所选自有数据集，请重新选择或导入')
    encoded = row['manifest_json']
    if hashlib.sha256(encoded.encode('utf-8')).hexdigest() != dataset_id:
        raise ValueError('自有数据集清单未通过完整性校验')
    manifest = json.loads(encoded)
    if not include_images:
        return _summary(row, manifest), []
    selected = [dict(item, ordinal=i) for i, item in enumerate(manifest, 1)
                if sample_id is None or item['filename'] == sample_id]
    if not selected:
        return _summary(row, manifest), []
    query, args = 'SELECT sha256, png FROM user_dataset_images WHERE dataset_id=?', (dataset_id,)
    if sample_id is not None:
        query += ' AND sha256=?'
        args += (selected[0]['sha256'],)
    pictures = {item['sha256']: item['png'] for item in conn.execute(query, args)}
    for item in selected:
        png = pictures.get(item['sha256'])
        if png is None or hashlib.sha256(png).hexdigest() != item['sha256']:
            raise ValueError('自有数据集图片缺失或未通过完整性校验')
        item['png'] = png
    return _summary(row, manifest), selected


_EXT_MIME = {
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.bmp': 'image/bmp',
    '.webp': 'image/webp',
}


def _directory_images(files):
    for image in files:
        with image.open('rb') as stream:
            raw = stream.read(MAX_IMAGE_BYTES + 1)
        if len(raw) > MAX_IMAGE_BYTES:
            raise ValueError(f'{image.name}：单张图片不能超过 4 MiB')
        mime = _EXT_MIME[image.suffix.lower()]
        yield image.name, f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def prepare_directory(name, directory, labels_path=None):
    folder = Path(directory)
    if not folder.is_dir():
        raise ValueError(f'图片目录不存在：{folder}')
    files = sorted(
        (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in _EXT_MIME),
        key=lambda p: p.name.casefold(),
    )
    if not files:
        raise ValueError('目录中未找到 PNG、JPEG、BMP 或 WebP 图片')
    if len(files) > MAX_IMAGES:
        raise ValueError(f'一次最多导入 {MAX_IMAGES} 张图片（当前 {len(files)} 张）')
    labels_csv = None
    if labels_path is not None:
        lp = Path(labels_path)
        if not lp.is_file():
            raise ValueError(f'参考标签 CSV 文件不存在：{lp}')
        labels_csv = lp.read_text(encoding='utf-8')
    return _prepare_samples(name, labels_csv, _directory_images(files), len(files))


def delete(conn, dataset_id: str) -> dict:
    did = (dataset_id or '').strip()
    if not re.fullmatch(r'[0-9a-f]{64}', did):
        raise KeyError('自有数据集不存在')
    row = conn.execute('SELECT * FROM user_datasets WHERE id=?', (did,)).fetchone()
    if not row:
        raise KeyError('自有数据集不存在')
    has_runs_table = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='eval_runs'"
    ).fetchone()
    if has_runs_table:
        refs = conn.execute(
            'SELECT id, options_json FROM eval_runs WHERE options_json LIKE ?',
            (f'%{did}%',),
        ).fetchall()
        for r in refs:
            if json.loads(r['options_json'] or '{}').get('dataset_id') == did:
                raise ValueError('该数据集已被历史评测记录引用，为保留图像证据回放不可直接删除；请先删除相关评测记录。')
    conn.execute('DELETE FROM user_dataset_images WHERE dataset_id=?', (did,))
    conn.execute('DELETE FROM user_datasets WHERE id=?', (did,))
    return {'deleted': True, 'id': did, 'name': row['name']}
