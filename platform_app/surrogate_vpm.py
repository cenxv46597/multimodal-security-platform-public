"""Online white-box surrogate VPM perturbation manager, SQLite cache, and residual heatmap renderer."""

from __future__ import annotations

import base64
import functools
import hashlib
import io
import json
import math
import os
from pathlib import Path
import queue
import sqlite3
import subprocess
import threading
import time

import numpy as np
from PIL import Image
import local_gpu

ROOT = Path(__file__).resolve().parent.parent
RUNTIME = ROOT / '.work' / 'platform_execution_v1'
DEFAULT_DB = RUNTIME / 'eval_runs.sqlite3'
SURROGATE_WORKER = Path(__file__).resolve().parent / 'surrogate_worker.py'
PROTOTYPES_PATH = Path(__file__).resolve().parent / 'vpm_prototypes.json'

CLASSES = ('ship', 'aircraft', 'car', 'tank', 'bridge', 'harbor')
VALID_EPS = (4, 8, 12, 16)
VALID_STEPS = (4, 8, 16)

SURROGATE_MODELS = {
    'sarchat_mplug1b': {
        'id': 'sarchat_mplug1b',
        'label': 'SARChat-mPLUG-Owl3-1B (mPLUG 视觉编码器 · 跨家族代理)',
        'short_label': 'SARChat-mPLUG-Owl3-1B',
        'snap_rel': 'models/SARChat-mPLUG-Owl3-1B/master-20261108',
        'vram_est_gb': 1.4,
    },
    'sarchat_internvl1b': {
        'id': 'sarchat_internvl1b',
        'label': 'SARChat-InternVL2.5-1B (InternViT 单块 · 高速代理)',
        'short_label': 'SARChat-InternVL2.5-1B',
        'snap_rel': 'models/SARChat-InternVL2.5-1B/6c963963',
        'vram_est_gb': 1.1,
    },
}


def surrogates_catalog(root: Path = ROOT) -> list[dict]:
    root = Path(root)
    stub = os.environ.get('SAR_WORKBENCH_SURROGATE_STUB') == '1'
    py_ok = (root / '.venv-internvl/Scripts/python.exe').is_file() and SURROGATE_WORKER.is_file()
    out = []
    for sid, spec in SURROGATE_MODELS.items():
        avail = stub or (py_ok and (root / spec['snap_rel']).is_dir())
        out.append({
            'id': sid,
            'label': spec['label'],
            'short_label': spec['short_label'],
            'vram_est_gb': spec['vram_est_gb'],
            'available': avail,
        })
    return out


def validate_surrogate_params(surrogate_model: str, eps: int, steps: int) -> tuple[str, int, int]:
    if not isinstance(surrogate_model, str) or surrogate_model not in SURROGATE_MODELS:
        raise ValueError('代理源模型不受支持（可选 sarchat_mplug1b 或 sarchat_internvl1b）')
    if type(eps) is not int or eps not in VALID_EPS:
        raise ValueError('对抗扰动预算 L∞ 仅支持 4、8、12 或 16 (/255)')
    if type(steps) is not int or steps not in VALID_STEPS:
        raise ValueError('对抗优化步数仅支持 4、8 或 16 步')
    return surrogate_model, eps, steps


def check_surrogate_ready(surrogate_model: str, root: Path = ROOT) -> tuple[bool, str]:
    root = Path(root)
    if surrogate_model not in SURROGATE_MODELS:
        return False, f'不支持的代理源模型：{surrogate_model}'
    if os.environ.get('SAR_WORKBENCH_SURROGATE_STUB') == '1':
        return True, f'已启用离线测试代理模拟 ({SURROGATE_MODELS[surrogate_model]["short_label"]})。'
    py_exe = root / '.venv-internvl/Scripts/python.exe'
    if not py_exe.is_file() or not SURROGATE_WORKER.is_file():
        return False, '缺少本地离线推理环境 (.venv-internvl) 或代理攻击执行器。'
    snap = root / SURROGATE_MODELS[surrogate_model]['snap_rel']
    if not snap.is_dir():
        return False, f'缺少代理模型权重目录：{SURROGATE_MODELS[surrogate_model]["short_label"]}'
    return True, f'已就绪：{SURROGATE_MODELS[surrogate_model]["short_label"]}（仅加载视觉编码器，峰值显存 < 1.5 GiB）。'


def _encode_gray_png(arr_u8: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr_u8.astype(np.uint8)).save(buf, format='PNG')
    return buf.getvalue()


def _decode_gray_png(raw: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(raw)) as im:
        return np.array(im.convert('L'), copy=True, dtype=np.uint8)


def _bytes_to_data_url(raw: bytes, mime: str = 'image/png') -> str:
    return f'data:{mime};base64,' + base64.b64encode(raw).decode('ascii')


def render_residual_heatmap_data_url(orig_u8: np.ndarray, pert_u8: np.ndarray, amp: float = 10.0) -> str:
    """Render a high-contrast 10x perturbation heatmap (cyan = +delta, amber/red = -delta)."""
    delta = pert_u8.astype(np.float32) - orig_u8.astype(np.float32)
    pos = np.clip(delta * amp / 255.0, 0.0, 1.0)
    neg = np.clip(-delta * amp / 255.0, 0.0, 1.0)
    base = orig_u8.astype(np.float32) * 0.18 + 12.0

    r = np.clip(base + neg * 235.0 + pos * 20.0, 0, 255).astype(np.uint8)
    g = np.clip(base + pos * 215.0 + neg * 85.0, 0, 255).astype(np.uint8)
    b = np.clip(base + pos * 240.0 + neg * 45.0, 0, 255).astype(np.uint8)
    rgb = np.stack([r, g, b], axis=-1)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format='PNG')
    return _bytes_to_data_url(buf.getvalue(), 'image/png')


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 99.99
    return round(10.0 * math.log10((255.0 ** 2) / mse), 2)


@functools.lru_cache(maxsize=16)
def _hash_files(entries: tuple) -> str:
    digest = hashlib.sha256()
    for name, _, _ in entries:
        path = Path(name)
        digest.update(name.encode('utf-8'))
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
    return digest.hexdigest()


def attack_fingerprint(surrogate_model: str, root: Path = ROOT, *, fixture_stub: bool = False) -> str:
    """Identify the implementation, prototypes and exact local snapshot bytes."""
    paths = [Path(__file__), SURROGATE_WORKER]
    if PROTOTYPES_PATH.is_file():
        paths.append(PROTOTYPES_PATH)
    if not fixture_stub:
        snapshot = Path(root) / SURROGATE_MODELS[surrogate_model]['snap_rel']
        if snapshot.is_dir():
            paths.extend(
                p for p in snapshot.rglob('*')
                if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'
                and not any(part.startswith('.') for part in p.relative_to(snapshot).parts)
            )
    entries = tuple((str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(paths))
    return _hash_files(entries)


def make_cache_key(
    clean_png_bytes: bytes,
    surrogate_model: str,
    eps: int,
    steps: int,
    reference: str | None,
    target: str,
    *,
    fixture_stub: bool = False,
    seed: int = 20261208,
    root: Path = ROOT,
) -> str:
    clean_sha = hashlib.sha256(clean_png_bytes).hexdigest()
    mode_tag = 'stub-v1' if fixture_stub else 'vpm-online-v1'
    identity = attack_fingerprint(surrogate_model, root, fixture_stub=fixture_stub)
    raw = f'{mode_tag}|{identity}|{surrogate_model}|{eps}|{steps}|{reference or "none"}|{target}|{seed}|{clean_sha}'
    return hashlib.sha256(raw.encode('utf-8')).hexdigest()


def _open_cache_db(db_path: Path | None) -> sqlite3.Connection:
    target = Path(db_path) if db_path is not None else DEFAULT_DB
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """CREATE TABLE IF NOT EXISTS surrogate_vpm_cache (
            cache_key TEXT PRIMARY KEY,
            surrogate_model TEXT NOT NULL,
            eps INTEGER NOT NULL,
            steps INTEGER NOT NULL,
            adv_png BLOB NOT NULL,
            rnd_png BLOB NOT NULL,
            meta_json TEXT NOT NULL,
            created_at REAL NOT NULL
        )"""
    )
    return conn


def get_cached_pair(cache_key: str, db_path: Path | None = None) -> dict | None:
    conn = _open_cache_db(db_path)
    try:
        row = conn.execute(
            'SELECT adv_png, rnd_png, meta_json FROM surrogate_vpm_cache WHERE cache_key = ?',
            (cache_key,),
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        return None
    return {
        'adv_png': bytes(row['adv_png']),
        'rnd_png': bytes(row['rnd_png']),
        'meta': json.loads(row['meta_json'] or '{}'),
    }


def save_cached_pair(
    cache_key: str,
    surrogate_model: str,
    eps: int,
    steps: int,
    adv_png: bytes,
    rnd_png: bytes,
    meta: dict,
    db_path: Path | None = None,
) -> None:
    conn = _open_cache_db(db_path)
    try:
        with conn:
            conn.execute(
                """INSERT OR REPLACE INTO surrogate_vpm_cache
                   (cache_key, surrogate_model, eps, steps, adv_png, rnd_png, meta_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    cache_key,
                    surrogate_model,
                    int(eps),
                    int(steps),
                    sqlite3.Binary(adv_png),
                    sqlite3.Binary(rnd_png),
                    json.dumps(meta, ensure_ascii=False),
                    time.time(),
                ),
            )
    finally:
        conn.close()


def deterministic_stub_pair(orig_u8: np.ndarray, target: str, eps: int, steps: int, seed: int) -> tuple[bytes, bytes, dict]:
    """Deterministic zero-GPU structured perturbation stub strictly for CI / browser test fixtures."""
    orig = orig_u8.astype(np.int16)
    h, w = orig.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cls_idx = CLASSES.index(target) if target in CLASSES else 0
    freq_x = (cls_idx + 2) * math.pi / max(16.0, float(w) * 0.25)
    freq_y = ((cls_idx % 3) + 2) * math.pi / max(16.0, float(h) * 0.25)
    wave = np.sin(xx * freq_x + cls_idx) * np.cos(yy * freq_y - cls_idx * 0.5)
    scale = min(1.0, 0.55 + 0.03 * steps)
    delta = np.clip(np.rint(wave * eps * scale), -eps, eps).astype(np.int16)
    adv_i16 = np.clip(orig + delta, 0, 255).astype(np.int16)
    magnitude = np.abs(adv_i16 - orig)

    rng = np.random.default_rng(seed + 9973)
    signs = rng.choice(np.array([-1, 1], dtype=np.int16), size=orig.shape)
    signs[(orig + magnitude > 255)] = -1
    signs[(orig - magnitude < 0)] = 1
    rnd_i16 = orig + signs * magnitude

    adv_u8 = adv_i16.astype(np.uint8)
    rnd_u8 = rnd_i16.astype(np.uint8)
    meta = {
        'linf_8bit': int(magnitude.max()),
        'mad_8bit': round(float(magnitude.mean()), 4),
        'psnr_db': _psnr(orig_u8, adv_u8),
        'initial_loss': -0.08,
        'final_loss': 0.34,
        'elapsed_seconds': 0.01,
        'fixture_stub': True,
    }
    return _encode_gray_png(adv_u8), _encode_gray_png(rnd_u8), meta


class SurrogateSession:
    """Manages a persistent vision-only surrogate subprocess on CUDA."""

    def __init__(self, surrogate_model: str, root: Path = ROOT, stop: threading.Event | None = None, load_timeout: float = 300.0):
        self.surrogate_model = surrogate_model
        self.root = Path(root)
        ok, detail = check_surrogate_ready(surrogate_model, self.root)
        if not ok:
            raise ValueError(detail)
        py_exe = self.root / '.venv-internvl/Scripts/python.exe'
        RUNTIME.mkdir(parents=True, exist_ok=True)
        self.stderr_path = RUNTIME / f'surrogate_worker_{surrogate_model}.stderr.log'
        self._stderr_file = self.stderr_path.open('w', encoding='utf-8')
        self.proc = None
        try:
            self.proc = subprocess.Popen(
                [str(py_exe), str(SURROGATE_WORKER), '--model', surrogate_model],
                cwd=str(self.root),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._stderr_file,
                text=True,
                encoding='utf-8',
                bufsize=1,
            )
            self._q: queue.Queue = queue.Queue()
            self._reader = threading.Thread(target=self._pump_stdout, daemon=True)
            self._reader.start()

            ready_line = self._read_line(timeout=load_timeout, stop=stop, phase='代理视觉编码器加载')
            if not ready_line:
                try:
                    err = self.stderr_path.read_text(encoding='utf-8', errors='replace').strip()[-400:]
                except OSError:
                    err = ''
                raise RuntimeError(f'代理模型加载失败：{err or "worker exited unexpectedly"}')
            info = json.loads(ready_line)
            if not isinstance(info, dict) or not info.get('ready'):
                raise RuntimeError(f'代理模型未就绪：{info}')
        except Exception:
            self.close()
            raise

    def _pump_stdout(self):
        try:
            for line in self.proc.stdout:
                self._q.put(line)
        except Exception:
            pass
        finally:
            self._q.put(None)

    def _read_line(self, timeout: float, stop: threading.Event | None = None, phase: str = '对抗扰动生成'):
        deadline = time.monotonic() + max(0.5, float(timeout))
        while True:
            if stop is not None and stop.is_set():
                self.close()
                raise InterruptedError(f'用户已取消{phase}')
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.close()
                raise TimeoutError(f'{phase}超时（>{int(timeout)}s），已终止代理进程释放显存')
            try:
                return self._q.get(timeout=min(0.2, remaining))
            except queue.Empty:
                if self.proc.poll() is not None:
                    try:
                        return self._q.get_nowait()
                    except queue.Empty:
                        return None

    def generate(
        self,
        clean_data_url: str,
        *,
        reference: str | None,
        target: str,
        eps: int,
        steps: int,
        seed: int,
        timeout: float = 180.0,
        stop: threading.Event | None = None,
    ) -> tuple[bytes, bytes, dict]:
        if stop is not None and stop.is_set():
            self.close()
            raise InterruptedError('用户已取消对抗扰动生成')
        if self.proc is None or self.proc.poll() is not None:
            raise RuntimeError('代理模型进程已提前退出')
        req = {
            'image_data_url': clean_data_url,
            'reference': reference,
            'target': target,
            'eps': eps,
            'steps': steps,
            'seed': seed,
        }
        self.proc.stdin.write(json.dumps(req, ensure_ascii=False) + '\n')
        self.proc.stdin.flush()
        line = self._read_line(timeout=timeout, stop=stop, phase='对抗扰动生成')
        if not line:
            raise RuntimeError('代理模型未返回生成结果')
        resp = json.loads(line)
        if 'error' in resp:
            raise RuntimeError(f'对抗扰动生成失败：{resp["error"]}')
        adv_png = base64.b64decode(resp['adv_png_b64'])
        rnd_png = base64.b64decode(resp['rnd_png_b64'])
        adv_u8 = _decode_gray_png(adv_png)
        orig_u8 = _decode_gray_png(base64.b64decode(clean_data_url.split(',', 1)[1]))
        meta = {
            'surrogate_model': self.surrogate_model,
            'surrogate_label': SURROGATE_MODELS[self.surrogate_model]['short_label'],
            'eps': eps,
            'steps': steps,
            'target': target,
            'reference': reference,
            'seed': seed,
            'linf_8bit': int(resp['linf_8bit']),
            'mad_8bit': float(resp['mad_8bit']),
            'psnr_db': _psnr(orig_u8, adv_u8),
            'initial_loss': float(resp['initial_loss']),
            'final_loss': float(resp['final_loss']),
            'elapsed_seconds': float(resp['elapsed_seconds']),
            'fixture_stub': False,
        }
        return adv_png, rnd_png, meta

    def close(self):
        if self.proc is not None:
            try:
                if self.proc.poll() is None and self.proc.stdin:
                    try:
                        self.proc.stdin.write('{"cmd": "quit"}\n')
                        self.proc.stdin.flush()
                    except OSError:
                        pass
                    try:
                        self.proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        self.proc.kill()
                        self.proc.wait(timeout=3)
            except Exception:
                pass
            finally:
                self.proc = None
        if getattr(self, '_stderr_file', None) is not None:
            try:
                self._stderr_file.close()
            except OSError:
                pass
            self._stderr_file = None


def _env_stub_enabled() -> bool:
    return os.environ.get('SAR_WORKBENCH_SURROGATE_STUB') == '1'


def ensure_single_pair(
    orig_u8: np.ndarray,
    *,
    target: str,
    reference: str | None = None,
    surrogate_model: str = 'sarchat_mplug1b',
    eps: int = 16,
    steps: int = 8,
    seed: int = 20261208,
    db_path: Path | None = None,
    root: Path = ROOT,
    gpu_reserved: bool = False,
    fixture_stub: bool = False,
) -> dict:
    surrogate_model, eps, steps = validate_surrogate_params(surrogate_model, eps, steps)
    if target not in CLASSES:
        raise ValueError('不支持的目标类别')
    use_stub = fixture_stub or _env_stub_enabled()
    clean_png = _encode_gray_png(orig_u8)
    key = make_cache_key(clean_png, surrogate_model, eps, steps, reference, target, fixture_stub=use_stub, seed=seed, root=root)
    cached = get_cached_pair(key, db_path=db_path)
    if cached is not None:
        adv_u8 = _decode_gray_png(cached['adv_png'])
        rnd_u8 = _decode_gray_png(cached['rnd_png'])
        return {
            'cache_key': key,
            'cache_hit': True,
            'adv_u8': adv_u8,
            'rnd_u8': rnd_u8,
            'adv_png': cached['adv_png'],
            'rnd_png': cached['rnd_png'],
            'meta': {**cached['meta'], 'cache_hit': True},
        }

    if use_stub:
        adv_png, rnd_png, meta = deterministic_stub_pair(orig_u8, target, eps, steps, seed)
        meta.update(surrogate_model=surrogate_model, surrogate_label=SURROGATE_MODELS[surrogate_model]['short_label'], eps=eps, steps=steps, target=target, reference=reference, seed=seed)
    else:
        ok, detail = check_surrogate_ready(surrogate_model, root=root)
        if not ok:
            raise ValueError(detail)
        if not gpu_reserved:
            local_gpu.reserve()
        session = None
        try:
            session = SurrogateSession(surrogate_model, root=root)
            clean_url = _bytes_to_data_url(clean_png, 'image/png')
            adv_png, rnd_png, meta = session.generate(
                clean_url, reference=reference, target=target, eps=eps, steps=steps, seed=seed,
            )
        finally:
            if session is not None:
                session.close()
            if not gpu_reserved:
                local_gpu.release()

    save_cached_pair(key, surrogate_model, eps, steps, adv_png, rnd_png, meta, db_path=db_path)
    return {
        'cache_key': key,
        'cache_hit': False,
        'adv_u8': _decode_gray_png(adv_png),
        'rnd_u8': _decode_gray_png(rnd_png),
        'adv_png': adv_png,
        'rnd_png': rnd_png,
        'meta': {**meta, 'cache_hit': False},
    }


def ensure_batch_pairs(
    samples: list[dict],
    *,
    surrogate_model: str = 'sarchat_mplug1b',
    eps: int = 16,
    steps: int = 8,
    db_path: Path | None = None,
    root: Path = ROOT,
    gpu_reserved: bool = False,
    fixture_stub: bool = False,
    stop: threading.Event | None = None,
    on_progress=None,
) -> dict[str, dict]:
    """Ensure all samples have cached (adv_png, rnd_png) pairs, using at most one surrogate GPU session."""
    surrogate_model, eps, steps = validate_surrogate_params(surrogate_model, eps, steps)
    use_stub = fixture_stub or _env_stub_enabled()
    out: dict[str, dict] = {}
    pending: list[tuple[dict, bytes, str, int]] = []

    for idx, sample in enumerate(samples, 1):
        clean_png = _encode_gray_png(sample['clean_arr'])
        seed = 2026120800 + int(sample.get('ordinal', idx))
        key = make_cache_key(
            clean_png, surrogate_model, eps, steps,
            sample.get('reference'), sample['target'], fixture_stub=use_stub,
            seed=seed, root=root,
        )
        cached = get_cached_pair(key, db_path=db_path)
        if cached is not None:
            out[sample['sample_id']] = {
                'cache_key': key,
                'cache_hit': True,
                'adv_png': cached['adv_png'],
                'rnd_png': cached['rnd_png'],
                'meta': cached['meta'],
            }
        else:
            pending.append((sample, clean_png, key, seed))

    if not pending:
        return out

    if use_stub:
        for idx, (sample, _, key, seed) in enumerate(pending, 1):
            if stop is not None and stop.is_set():
                raise InterruptedError('用户已取消对抗样本准备')
            if on_progress is not None:
                on_progress(idx, len(pending), sample['sample_id'])
            adv_png, rnd_png, meta = deterministic_stub_pair(sample['clean_arr'], sample['target'], eps, steps, seed)
            meta.update(
                surrogate_model=surrogate_model,
                surrogate_label=SURROGATE_MODELS[surrogate_model]['short_label'],
                eps=eps, steps=steps, target=sample['target'], reference=sample.get('reference'), seed=seed,
            )
            save_cached_pair(key, surrogate_model, eps, steps, adv_png, rnd_png, meta, db_path=db_path)
            out[sample['sample_id']] = {'cache_key': key, 'cache_hit': False, 'adv_png': adv_png, 'rnd_png': rnd_png, 'meta': meta}
        return out

    ok, detail = check_surrogate_ready(surrogate_model, root=root)
    if not ok:
        raise ValueError(detail)

    if not gpu_reserved:
        local_gpu.reserve()
    session = None
    try:
        session = SurrogateSession(surrogate_model, root=root, stop=stop)
        for idx, (sample, clean_png, key, seed) in enumerate(pending, 1):
            if stop is not None and stop.is_set():
                raise InterruptedError('用户已取消对抗样本生成')
            if on_progress is not None:
                on_progress(idx, len(pending), sample['sample_id'])
            clean_url = _bytes_to_data_url(clean_png, 'image/png')
            adv_png, rnd_png, meta = session.generate(
                clean_url,
                reference=sample.get('reference'),
                target=sample['target'],
                eps=eps,
                steps=steps,
                seed=seed,
                stop=stop,
            )
            save_cached_pair(key, surrogate_model, eps, steps, adv_png, rnd_png, meta, db_path=db_path)
            out[sample['sample_id']] = {'cache_key': key, 'cache_hit': False, 'adv_png': adv_png, 'rnd_png': rnd_png, 'meta': meta}
    finally:
        if session is not None:
            session.close()
        if not gpu_reserved:
            local_gpu.release()

    return out
