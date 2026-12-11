"""Thread-safe to asyncio Event-Driven Pub/Sub Bus for real-time SSE progress streaming.

Eliminates high-frequency SQLite full-table polling during active evaluation runs:
  - Background worker threads publish compact run snapshots via `loop.call_soon_threadsafe`.
  - FastAPI SSE coroutines await their per-connection bounded `asyncio.Queue` with zero polling spin.
  - Bounded queue coalescing drops stale intermediate ticks if a slow client lags behind,
    preventing unbounded memory growth while always delivering the latest state and terminal events.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import threading
from typing import Any


@dataclass(eq=False)
class RunSubscriber:
    run_id: str
    loop: asyncio.AbstractEventLoop
    queue: asyncio.Queue[dict[str, Any]]


def _enqueue_coalesced(q: asyncio.Queue[dict[str, Any]], event: dict[str, Any]) -> None:
    if q.full():
        try:
            q.get_nowait()
        except asyncio.QueueEmpty:
            pass
    try:
        q.put_nowait(event)
    except asyncio.QueueFull:
        pass


class RunEventBus:
    """In-memory publish/subscribe broker bridging worker threads and FastAPI SSE coroutines."""

    def __init__(self, *, max_queue_size: int = 32):
        self._max_queue_size = max(4, int(max_queue_size))
        self._lock = threading.Lock()
        self._subscribers: dict[str, set[RunSubscriber]] = {}

    def subscribe(self, run_id: str) -> RunSubscriber:
        loop = asyncio.get_running_loop()
        sub = RunSubscriber(
            run_id=run_id,
            loop=loop,
            queue=asyncio.Queue(maxsize=self._max_queue_size),
        )
        with self._lock:
            self._subscribers.setdefault(run_id, set()).add(sub)
        return sub

    def unsubscribe(self, sub: RunSubscriber) -> None:
        with self._lock:
            bucket = self._subscribers.get(sub.run_id)
            if not bucket:
                return
            bucket.discard(sub)
            if not bucket:
                self._subscribers.pop(sub.run_id, None)

    def subscriber_count(self, run_id: str | None = None) -> int:
        with self._lock:
            if run_id is not None:
                return len(self._subscribers.get(run_id, ()))
            return sum(len(v) for v in self._subscribers.values())

    def publish(self, run_id: str, event: dict[str, Any]) -> int:
        """Publish an event dict to all active SSE subscribers of `run_id` across event loops."""
        with self._lock:
            targets = list(self._subscribers.get(run_id, ()))
        delivered = 0
        for sub in targets:
            if sub.loop.is_closed():
                self.unsubscribe(sub)
                continue
            try:
                sub.loop.call_soon_threadsafe(_enqueue_coalesced, sub.queue, event)
                delivered += 1
            except RuntimeError:
                self.unsubscribe(sub)
        return delivered


GLOBAL_RUN_BUS = RunEventBus()
