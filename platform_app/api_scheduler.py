"""Asynchronous concurrency scheduler, token-bucket rate limiter, exponential-backoff
retry engine, and fine-grained stage latency telemetry (P50/P95) for VLM evaluations.

Design highlights:
  1. Dual-layer rate control: `asyncio.Semaphore` bounds in-flight concurrent HTTP connections,
     while `AsyncTokenBucket` bounds Requests-Per-Minute (RPM) to prevent upstream 429 bursts.
  2. Graded error classification & Equal-Jitter Exponential Backoff: honors HTTP `Retry-After`
     headers on 429/503 responses and applies jittered backoff on transient 408/429/5xx/timeout
     failures, while failing fast on fatal 400/401/403/404 or malformed-response errors.
  3. Zero-key-leak HTTP pooling: wraps `httpx.AsyncClient` with HTTP Keep-Alive connection reuse,
     disabled redirects (preventing Bearer token leakage), and automatic proxy bypass for loopback.
  4. Per-stage latency & token telemetry: tracks `preprocess_ms`, `queue_wait_ms`, `inference_ms`,
     `retry_backoff_ms`, `postprocess_ms`, `total_ms`, and aggregates P50/P95 percentiles.
"""

from __future__ import annotations

import asyncio
from contextvars import ContextVar
from email.utils import parsedate_to_datetime
import inspect
import json
import math
import random
import threading
import time
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit

import httpx

CURRENT_TRACE_ID: ContextVar[str] = ContextVar('sarsec_trace_id', default='')

RETRYABLE_HTTP_STATUS = frozenset({408, 429, 500, 502, 503, 504})
MAX_RETRY_AFTER_SECONDS = 30.0
DEFAULT_BASE_BACKOFF_SECONDS = 0.6
DEFAULT_MAX_BACKOFF_SECONDS = 12.0
MAX_API_CONCURRENCY = 16
MAX_API_RETRIES = 5
MAX_API_RPM = 1200


class ApiCallError(RuntimeError):
    """Structured API failure carrying retryability classification without exposing secrets."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        status_code: int | None = None,
        reason: str = 'api_error',
        retry_after: float | None = None,
    ):
        super().__init__(message)
        self.retryable = bool(retryable)
        self.status_code = status_code
        self.reason = reason
        self.retry_after = retry_after


def parse_retry_after(header_value: str | None, *, max_wait: float = MAX_RETRY_AFTER_SECONDS) -> float | None:
    """Parse HTTP `Retry-After` header (delta-seconds or HTTP-date), bounded by `max_wait`."""
    if not header_value or not isinstance(header_value, str):
        return None
    raw = header_value.strip()
    if not raw:
        return None
    try:
        seconds = float(raw)
        if math.isfinite(seconds) and seconds >= 0:
            return min(max_wait, seconds)
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(raw)
        delta = dt.timestamp() - time.time()
        return min(max_wait, max(0.0, delta))
    except (TypeError, ValueError, OverflowError):
        return None


def compute_backoff_seconds(
    attempt_index: int,
    *,
    retry_after: float | None = None,
    base: float = DEFAULT_BASE_BACKOFF_SECONDS,
    cap: float = DEFAULT_MAX_BACKOFF_SECONDS,
    rng: Callable[[float, float], float] = random.uniform,
) -> float:
    """Equal-jitter exponential backoff: prioritizes `Retry-After` when present, otherwise
    samples uniformly from `[0.5 * exp_cap, 1.0 * exp_cap]` to desynchronize concurrent retries.
    """
    if retry_after is not None and retry_after >= 0:
        return min(cap if cap > MAX_RETRY_AFTER_SECONDS else MAX_RETRY_AFTER_SECONDS, retry_after)
    exp_cap = min(cap, base * (2 ** max(0, int(attempt_index))))
    low = 0.5 * exp_cap
    return max(0.0, float(rng(low, exp_cap)))


def classify_exception(exc: BaseException) -> ApiCallError:
    """Normalize httpx, urllib, timeout, or custom callable exceptions into `ApiCallError`."""
    if isinstance(exc, ApiCallError):
        return exc
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException)):
        return ApiCallError(
            '上游视觉接口响应超时',
            retryable=True,
            reason='timeout',
        )
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        retry_after = parse_retry_after(exc.response.headers.get('Retry-After'))
        retryable = code in RETRYABLE_HTTP_STATUS
        reason = 'rate_limited' if code == 429 else (f'http_{code}' if code else 'api_error')
        return ApiCallError(
            f'上游接口返回 HTTP {code}',
            retryable=retryable,
            status_code=code,
            reason=reason,
            retry_after=retry_after,
        )
    if isinstance(exc, httpx.TransportError):
        return ApiCallError(
            '上游接口网络连接异常',
            retryable=True,
            reason='network_error',
        )
    if isinstance(exc, HTTPError):
        code = getattr(exc, 'code', None)
        headers = getattr(exc, 'headers', None)
        ra_raw = headers.get('Retry-After') if headers is not None and hasattr(headers, 'get') else None
        retry_after = parse_retry_after(ra_raw)
        retryable = code in RETRYABLE_HTTP_STATUS
        reason = 'rate_limited' if code == 429 else (f'http_{code}' if code else 'api_error')
        return ApiCallError(
            f'上游接口返回 HTTP {code}',
            retryable=retryable,
            status_code=code,
            reason=reason,
            retry_after=retry_after,
        )
    if isinstance(exc, URLError):
        if isinstance(getattr(exc, 'reason', None), TimeoutError):
            return ApiCallError('上游视觉接口响应超时', retryable=True, reason='timeout')
        return ApiCallError('上游接口网络连接异常', retryable=True, reason='network_error')
    return ApiCallError(
        '接口调用失败或响应格式不受支持',
        retryable=False,
        reason='api_error',
    )


async def cancellable_sleep(duration: float, stop: threading.Event | None) -> None:
    """Sleep asynchronously in short slices so user cancellation reacts within ~50ms."""
    if duration <= 0:
        return
    deadline = time.perf_counter() + duration
    while True:
        if stop is not None and stop.is_set():
            raise InterruptedError('用户已主动取消')
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            return
        await asyncio.sleep(min(0.05, remaining))


class AsyncTokenBucket:
    """Asynchronous token-bucket rate limiter for smoothing Requests-Per-Minute (RPM)."""

    def __init__(self, rpm: int, *, clock: Callable[[], float] = time.perf_counter):
        if rpm < 0:
            raise ValueError('RPM 限流阈值不能为负数')
        self.rpm = int(rpm)
        self._clock = clock
        self._enabled = self.rpm > 0
        if self._enabled:
            self.rate_per_sec = self.rpm / 60.0
            # Allow a small burst (up to 2s of traffic, at least 1 token) without dumping 60 reqs at t=0.
            self.capacity = max(1.0, min(float(self.rpm), self.rate_per_sec * 2.0))
            self._tokens = 1.0
        else:
            self.rate_per_sec = 0.0
            self.capacity = 0.0
            self._tokens = 0.0
        self._updated_at = self._clock()
        self._lock = asyncio.Lock()

    async def acquire(self, stop: threading.Event | None = None) -> None:
        if not self._enabled:
            return
        while True:
            if stop is not None and stop.is_set():
                raise InterruptedError('用户已主动取消')
            wait_sec = 0.0
            async with self._lock:
                now = self._clock()
                elapsed = max(0.0, now - self._updated_at)
                self._updated_at = now
                self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_sec)
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return
                wait_sec = (1.0 - self._tokens) / self.rate_per_sec
            await cancellable_sleep(wait_sec, stop)


def is_loopback_url(url: str) -> bool:
    host = (urlsplit(url).hostname or '').lower()
    return host in ('localhost', '127.0.0.1', '::1')


class AsyncVisionApiClient:
    """Pooled `httpx.AsyncClient` wrapper for OpenAI-compatible vision chat completions.

    Preserves loopback proxy bypass, redirect prohibition, strict response length caps,
    and zero API-key exposure in exception traces.
    """

    def __init__(self, url: str, *, concurrency: int = 1, timeout: float = 45.0):
        max_conn = max(4, int(concurrency) * 2)
        limits = httpx.Limits(max_connections=max_conn, max_keepalive_connections=max(2, int(concurrency)))
        timeout_cfg = httpx.Timeout(connect=10.0, read=float(timeout), write=20.0, pool=30.0)
        # Bypass system HTTP proxy for loopback endpoints (e.g., local vLLM / Ollama).
        trust_env = not is_loopback_url(url)
        self._client = httpx.AsyncClient(
            limits=limits,
            timeout=timeout_cfg,
            follow_redirects=False,
            trust_env=trust_env,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> 'AsyncVisionApiClient':
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.aclose()

    async def infer(
        self,
        url: str,
        model: str,
        api_key: str,
        image_data_url: str,
        user_prompt: str,
        *,
        system_prompt: str | None = None,
        max_tokens: int = 64,
    ) -> dict[str, Any]:
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({'role': 'system', 'content': system_prompt})
        messages.append({
            'role': 'user',
            'content': [
                {'type': 'image_url', 'image_url': {'url': image_data_url}},
                {'type': 'text', 'text': user_prompt},
            ],
        })
        body = {
            'model': model,
            'messages': messages,
            'temperature': 0,
            'max_tokens': max_tokens,
            'stream': False,
        }
        try:
            resp = await self._client.post(
                url,
                content=json.dumps(body, ensure_ascii=False).encode('utf-8'),
                headers={
                    'Authorization': 'Bearer ' + api_key,
                    'Content-Type': 'application/json',
                },
            )
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise classify_exception(exc) from None

        if 300 <= resp.status_code < 400:
            raise ApiCallError(
                f'上游接口返回重定向 HTTP {resp.status_code}（安全策略已禁止跨域重定向）',
                retryable=False,
                status_code=resp.status_code,
                reason='redirect_blocked',
            )
        if resp.status_code >= 400:
            retry_after = parse_retry_after(resp.headers.get('Retry-After'))
            retryable = resp.status_code in RETRYABLE_HTTP_STATUS
            reason = 'rate_limited' if resp.status_code == 429 else f'http_{resp.status_code}'
            raise ApiCallError(
                f'上游接口返回 HTTP {resp.status_code}',
                retryable=retryable,
                status_code=resp.status_code,
                reason=reason,
                retry_after=retry_after,
            )

        raw_bytes = resp.content
        if len(raw_bytes) > 1024 * 1024:
            raise ApiCallError('接口响应体积超过 1 MiB 安全上限', retryable=False, reason='response_too_large')
        try:
            data = json.loads(raw_bytes)
            choice = data['choices'][0]
            answer = choice['message']['content']
        except (KeyError, IndexError, TypeError, ValueError):
            raise ApiCallError('接口响应 JSON 结构不符合 OpenAI Chat Completions 规范', retryable=False, reason='invalid_schema') from None

        if not isinstance(answer, str) or len(answer) > 10000:
            raise ApiCallError('接口回答格式不受支持或超出长度上限', retryable=False, reason='invalid_answer')

        return {
            'answer': answer,
            'finish_reason': choice.get('finish_reason'),
            'model_returned': data.get('model'),
            'usage': data.get('usage'),
        }


async def invoke_with_retry(
    invoke_once: Callable[[], Any],
    *,
    max_retries: int = 0,
    token_bucket: AsyncTokenBucket | None = None,
    acquire_first_token: bool = True,
    stop: threading.Event | None = None,
    base_backoff: float = DEFAULT_BASE_BACKOFF_SECONDS,
    max_backoff: float = DEFAULT_MAX_BACKOFF_SECONDS,
    sleep_fn: Callable[[float, threading.Event | None], Any] = cancellable_sleep,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute one model call with optional RPM token acquisition on each attempt
    and jittered exponential backoff on transient failures.

    Returns `(reply_dict, retry_stats_dict)` on success; on terminal failure attaches
    `error.retry_stats` before raising `ApiCallError`.
    """
    attempts = 0
    retry_backoff_ms = 0.0
    retry_reasons: list[str] = []

    while True:
        if stop is not None and stop.is_set():
            raise InterruptedError('用户已主动取消')
        if token_bucket is not None and (attempts > 0 or acquire_first_token):
            await token_bucket.acquire(stop)
        attempts += 1
        try:
            res = invoke_once()
            if inspect.isawaitable(res):
                reply = await res
            else:
                reply = res
            return reply, {
                'attempt_count': attempts,
                'retry_count': attempts - 1,
                'retry_backoff_ms': round(retry_backoff_ms, 2),
                'retry_reasons': retry_reasons,
            }
        except InterruptedError:
            raise
        except Exception as exc:
            classified = classify_exception(exc)
            can_retry = classified.retryable and (attempts - 1) < int(max_retries)
            if not can_retry:
                classified.retry_stats = {
                    'attempt_count': attempts,
                    'retry_count': attempts - 1,
                    'retry_backoff_ms': round(retry_backoff_ms, 2),
                    'retry_reasons': retry_reasons,
                }
                raise classified from None
            retry_reasons.append(classified.reason)
            delay = compute_backoff_seconds(
                attempts - 1,
                retry_after=classified.retry_after,
                base=base_backoff,
                cap=max_backoff,
            )
            t0 = time.perf_counter()
            await sleep_fn(delay, stop)
            retry_backoff_ms += (time.perf_counter() - t0) * 1000.0


def extract_token_usage(usage: Any) -> dict[str, int] | None:
    """Safely extract integer token counts from an OpenAI-compatible `usage` payload."""
    if not isinstance(usage, dict):
        return None
    extracted: dict[str, int] = {}
    for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
        val = usage.get(key)
        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
            extracted[key] = val
    return extracted or None


def percentile(values: list[float], q: float) -> float | None:
    """Compute linear-interpolated percentile (`0 <= q <= 100`) on non-empty numeric list."""
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    pos = (max(0.0, min(100.0, float(q))) / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return round(ordered[lo], 2)
    weight = pos - lo
    return round(ordered[lo] * (1.0 - weight) + ordered[hi] * weight, 2)


def _stage_stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {'p50_ms': None, 'p95_ms': None, 'mean_ms': None, 'max_ms': None}
    return {
        'p50_ms': percentile(values, 50.0),
        'p95_ms': percentile(values, 95.0),
        'mean_ms': round(sum(values) / len(values), 2),
        'max_ms': round(max(values), 2),
    }


def summarize_telemetry(
    items: list[dict[str, Any]],
    *,
    concurrency: int = 1,
    max_retries: int = 0,
    rpm_limit: int = 0,
    wall_elapsed_ms: float | None = None,
) -> dict[str, Any]:
    """Aggregate per-item stage timings, P50/P95 percentiles, retry statistics, and token usage."""
    stages = ('preprocess_ms', 'queue_wait_ms', 'inference_ms', 'postprocess_ms', 'total_ms')
    buckets: dict[str, list[float]] = {k: [] for k in stages}
    total_retries = 0
    retried_items = 0
    retry_backoff_total_ms = 0.0
    retry_reason_counts: dict[str, int] = {}
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    token_reported_items = 0
    observed_items = 0

    for item in items:
        meta = item.get('meta') or {}
        tel = meta.get('telemetry')
        if not isinstance(tel, dict):
            continue
        if item.get('status') == 'completed':
            observed_items += 1
            for st in stages:
                val = tel.get(st)
                if isinstance(val, (int, float)) and not isinstance(val, bool) and val >= 0:
                    buckets[st].append(float(val))
        rc = tel.get('retry_count', 0)
        if isinstance(rc, int) and rc > 0:
            total_retries += rc
            retried_items += 1
        rb = tel.get('retry_backoff_ms', 0.0)
        if isinstance(rb, (int, float)) and rb > 0:
            retry_backoff_total_ms += float(rb)
        for reason in tel.get('retry_reasons') or ():
            if isinstance(reason, str) and reason:
                retry_reason_counts[reason] = retry_reason_counts.get(reason, 0) + 1
        usage = tel.get('usage')
        if isinstance(usage, dict) and usage:
            token_reported_items += 1
            prompt_tokens += int(usage.get('prompt_tokens', 0) or 0)
            completion_tokens += int(usage.get('completion_tokens', 0) or 0)
            total_tokens += int(usage.get('total_tokens', 0) or (
                int(usage.get('prompt_tokens', 0) or 0) + int(usage.get('completion_tokens', 0) or 0)
            ))

    throughput_rpm = None
    if wall_elapsed_ms and wall_elapsed_ms > 0 and observed_items > 0:
        throughput_rpm = round(observed_items / (wall_elapsed_ms / 60000.0), 2)

    return {
        'observed_completed_items': observed_items,
        'wall_elapsed_ms': round(wall_elapsed_ms, 2) if wall_elapsed_ms is not None else None,
        'throughput_rpm': throughput_rpm,
        'scheduler': {
            'concurrency': int(concurrency),
            'max_retries': int(max_retries),
            'rpm_limit': int(rpm_limit),
        },
        'stages': {name.removesuffix('_ms'): _stage_stats(buckets[name]) for name in stages},
        'retries': {
            'total_retries': total_retries,
            'retried_items': retried_items,
            'retry_backoff_total_ms': round(retry_backoff_total_ms, 2),
            'reasons': retry_reason_counts,
        },
        'token_usage': {
            'reported_items': token_reported_items,
            'prompt_tokens': prompt_tokens,
            'completion_tokens': completion_tokens,
            'total_tokens': total_tokens,
        },
    }
