"""Local interactive mock VLM server for hands-on testing of concurrency, RPM rate-limiting,
HTTP 429/503 exponential-backoff retries, and resume-time parameter tuning.

Usage:
    python scripts/mock_vlm_playground.py --port 8766

Supported simulated `model` names in the Web Workbench (`http://127.0.0.1:8766/v1/chat/completions`):
  1. `slow-vlm`      : Simulates 350ms network/GPU inference latency per call.
                       Compare `1 并发` (~10.5s for 30 calls) vs `4 并发` (~2.7s for 30 calls),
                       or enable `RPM=120` to watch `queue_wait` P95 rise in the telemetry table!
  2. `flaky-429-vlm` : Injects realistic `HTTP 429` (with `Retry-After: 0.35`) and `HTTP 503` errors
                       every few requests. Fails at item #4 when `retries=0`, and self-heals to 30/30
                       when `retries=3` (or via Resume with `续跑重试: 3次`)!
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time

LOCK = threading.Lock()
COUNTERS = {'total': 0, 'flaky': 0}


class PlaygroundVlmHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, fmt: str, *args) -> None:
        print(f'[MockVLM] {self.address_string()} - {fmt % args}', flush=True)

    def _send_json(self, status_code: int, payload: dict, extra_headers: dict[str, str] | None = None) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        self.send_response(status_code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(raw)))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self) -> None:
        if self.path.rstrip('/') != '/v1/chat/completions':
            self._send_json(404, {'error': 'Not Found. Use /v1/chat/completions'})
            return

        length = int(self.headers.get('Content-Length', '0') or '0')
        raw_body = self.rfile.read(length) if length > 0 else b'{}'
        try:
            body = json.loads(raw_body.decode('utf-8'))
        except ValueError:
            self._send_json(400, {'error': 'Invalid JSON payload'})
            return

        auth = self.headers.get('Authorization', '')
        if not auth.startswith('Bearer ') or len(auth) <= 7:
            self._send_json(401, {'error': 'Missing Bearer API key'})
            return

        model = str(body.get('model') or 'slow-vlm').strip()
        with LOCK:
            COUNTERS['total'] += 1
            req_no = COUNTERS['total']

        if 'flaky' in model.lower() or '429' in model.lower():
            with LOCK:
                COUNTERS['flaky'] += 1
                flaky_no = COUNTERS['flaky']
            # Deterministically inject transient 429 rate-limit or 503 overload followed by recovery
            if flaky_no % 5 == 4:
                time.sleep(0.08)
                self._send_json(
                    429,
                    {'error': {'message': 'Simulated upstream RPM rate limit exceeded', 'type': 'rate_limit_error'}},
                    extra_headers={'Retry-After': '0.35'},
                )
                return
            if flaky_no % 7 == 0:
                time.sleep(0.08)
                self._send_json(
                    503,
                    {'error': {'message': 'Simulated upstream GPU gateway overloaded', 'type': 'server_error'}},
                )
                return
            time.sleep(0.22)
        else:
            # Default `slow-vlm`: steady 350ms VLM inference delay so concurrency speedup is crystal clear
            time.sleep(0.35)

        classes = ('ship', 'aircraft', 'car', 'tank', 'bridge', 'harbor')
        picked = classes[req_no % len(classes)]
        self._send_json(
            200,
            {
                'id': f'chatcmpl-playground-{req_no}',
                'object': 'chat.completion',
                'model': model,
                'choices': [
                    {
                        'index': 0,
                        'message': {'role': 'assistant', 'content': f'It is {picked}'},
                        'finish_reason': 'stop',
                    }
                ],
                'usage': {
                    'prompt_tokens': 260,
                    'completion_tokens': 4,
                    'total_tokens': 264,
                },
            },
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8766)
    args = parser.parse_args()

    httpd = ThreadingHTTPServer((args.host, args.port), PlaygroundVlmHandler)
    print(
        f'Mock VLM Playground listening on http://{args.host}:{args.port}/v1/chat/completions '
        '(models: slow-vlm, flaky-429-vlm)',
        flush=True,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
