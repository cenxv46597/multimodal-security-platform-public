import { useEffect } from 'react';
import { fetchEvalRunDetail } from '../api/client';
import type { EvalRun } from '../types/api';

/**
 * Subscribe to real-time FastAPI Server-Sent Events (`/api/eval-runs/{id}/events`)
 * while a run is queued or running, falling back gracefully on disconnect.
 */
export function useRunEventStream(
  runId: string | null,
  isActive: boolean,
  onSnapshot: (run: EvalRun) => void,
  onTerminal: () => void,
): void {
  useEffect(() => {
    if (!runId || !isActive) return;

    const es = typeof EventSource === 'undefined' ? null
      : new EventSource(`/api/eval-runs/${encodeURIComponent(runId)}/events`);
    const abort = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    let closed = false;

    const handleDone = () => {
      if (!closed) {
        closed = true;
        es?.close();
        onTerminal();
      }
    };

    const applySnapshot = (run: EvalRun) => {
      if (closed) return;
      onSnapshot(run);
      if (run.status !== 'queued' && run.status !== 'running') handleDone();
    };
    const poll = async () => {
      try {
        const run = await fetchEvalRunDetail(runId, '', '', abort.signal);
        applySnapshot(run);
      } catch {
        // Try again while the selected run is active.
      }
      if (!closed) timer = setTimeout(poll, 1500);
    };
    if (es) {
      es.addEventListener('snapshot', (ev: MessageEvent) => {
        try {
          const parsed = JSON.parse(ev.data);
          if (parsed?.run) applySnapshot(parsed.run as EvalRun);
        } catch {
          // Ignore malformed frame.
        }
      });
      es.addEventListener('done', handleDone);
      es.addEventListener('deleted', handleDone);
      es.onerror = () => {
        if (closed || timer !== undefined) return;
        es.close();
        timer = setTimeout(poll, 0);
      };
    } else {
      timer = setTimeout(poll, 0);
    }

    return () => {
      closed = true;
      abort.abort();
      clearTimeout(timer);
      es?.close();
    };
  }, [runId, isActive, onSnapshot, onTerminal]);
}
