"""Unit and integration tests for Module 1:
Async concurrency scheduler, token-bucket RPM rate limiter, graded Retry-After /
exponential-backoff retries, resume-time concurrency tuning, and P50/P95 stage telemetry.
"""

import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'platform_app'))

import api_scheduler  # noqa: E402
import eval_suites  # noqa: E402
import fastapi_app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


def _wait_terminal(run_id: str, db_path: Path, timeout: float = 15.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        run = eval_suites.get_run(run_id, db_path=db_path)
        if run and run['status'] in ('completed', 'failed', 'interrupted'):
            return run
        time.sleep(0.02)
    raise AssertionError(f'run {run_id} did not reach terminal state in {timeout}s')


class TestApiSchedulerPrimitives(unittest.TestCase):
    def test_retry_after_and_equal_jitter_backoff_math(self):
        self.assertEqual(api_scheduler.parse_retry_after('2.5'), 2.5)
        self.assertEqual(api_scheduler.parse_retry_after('999', max_wait=30.0), 30.0)
        self.assertIsNone(api_scheduler.parse_retry_after('invalid-header'))

        # Explicit Retry-After takes precedence over exponential backoff
        self.assertEqual(api_scheduler.compute_backoff_seconds(0, retry_after=1.25), 1.25)

        # Equal-jitter stays strictly inside [0.5 * exp_cap, 1.0 * exp_cap]
        for attempt, expected_cap in ((0, 0.6), (1, 1.2), (2, 2.4), (10, 12.0)):
            val = api_scheduler.compute_backoff_seconds(attempt, base=0.6, cap=12.0)
            self.assertGreaterEqual(val, 0.5 * expected_cap)
            self.assertLessEqual(val, expected_cap)

    def test_token_bucket_rate_limits_bursts_and_respects_cancel(self):
        async def run_bucket():
            bucket = api_scheduler.AsyncTokenBucket(rpm=600)  # 10 tokens/sec -> 100ms per token after initial token
            t0 = time.perf_counter()
            await bucket.acquire()
            await bucket.acquire()
            await bucket.acquire()
            return (time.perf_counter() - t0) * 1000.0

        elapsed_ms = asyncio.run(run_bucket())
        # 1st token immediate, 2nd + 3rd require ~200ms total refill
        self.assertGreaterEqual(elapsed_ms, 150.0)

        stop = threading.Event()
        stop.set()
        with self.assertRaises(InterruptedError):
            asyncio.run(api_scheduler.AsyncTokenBucket(rpm=60).acquire(stop))

    def test_percentile_and_telemetry_summary_aggregation(self):
        self.assertIsNone(api_scheduler.percentile([], 50))
        self.assertEqual(api_scheduler.percentile([12.345], 95), 12.35)
        self.assertEqual(api_scheduler.percentile([10, 20, 30, 40, 50], 50), 30.0)
        self.assertEqual(api_scheduler.percentile([10, 20, 30, 40, 100], 95), 88.0)

        fake_items = [
            {
                'status': 'completed',
                'meta': {
                    'telemetry': {
                        'preprocess_ms': 4.0,
                        'queue_wait_ms': 10.0 * i,
                        'inference_ms': 100.0 * i,
                        'postprocess_ms': 1.5,
                        'total_ms': 115.5 * i,
                        'retry_count': 1 if i == 4 else 0,
                        'retry_backoff_ms': 55.0 if i == 4 else 0.0,
                        'retry_reasons': ['rate_limited'] if i == 4 else [],
                        'usage': {'prompt_tokens': 120, 'completion_tokens': 8, 'total_tokens': 128},
                    }
                },
            }
            for i in range(1, 5)
        ]
        summary = api_scheduler.summarize_telemetry(
            fake_items, concurrency=4, max_retries=3, rpm_limit=120, wall_elapsed_ms=2000.0,
        )
        self.assertEqual(summary['observed_completed_items'], 4)
        self.assertEqual(summary['throughput_rpm'], 120.0)
        self.assertEqual(summary['scheduler'], {'concurrency': 4, 'max_retries': 3, 'rpm_limit': 120})
        self.assertEqual(summary['stages']['inference']['p50_ms'], 250.0)
        self.assertEqual(summary['retries']['total_retries'], 1)
        self.assertEqual(summary['retries']['retried_items'], 1)
        self.assertEqual(summary['retries']['reasons'], {'rate_limited': 1})
        self.assertEqual(summary['token_usage'], {
            'reported_items': 4,
            'prompt_tokens': 480,
            'completion_tokens': 32,
            'total_tokens': 512,
        })


class TestEvalSuitesConcurrencyRetryAndTelemetry(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / 'scheduler_eval.sqlite3'

    def tearDown(self):
        self.tmp.cleanup()

    def test_local_backend_rejects_api_concurrency_or_retry_flags(self):
        with self.assertRaisesRegex(ValueError, '本地单卡 GPU 模式仅支持串行执行'):
            eval_suites.validate_run_config({
                'backend': 'local',
                'local_model': 'sarchat_internvl1b',
                'suites': ['natural_corruption'],
                'count': 6,
                'api_concurrency': 4,
            })

    def test_concurrent_execution_bounds_inflight_and_records_stage_telemetry(self):
        lock = threading.Lock()
        state = {'active': 0, 'peak': 0, 'calls': 0}

        def concurrent_stub(_url, model, _key, _img, _prompt, **_kwargs):
            with lock:
                state['active'] += 1
                state['calls'] += 1
                if state['active'] > state['peak']:
                    state['peak'] = state['active']
            time.sleep(0.03)
            with lock:
                state['active'] -= 1
            return {
                'answer': 'It is ship',
                'finish_reason': 'stop',
                'model_returned': model,
                'usage': {'prompt_tokens': 95, 'completion_tokens': 5, 'total_tokens': 100},
            }

        run_id = eval_suites.create_run(
            {
                'backend': 'api',
                'url': 'https://example.test/v1/chat/completions',
                'model': 'concurrent-vlm',
                'api_key': 'sk-concurrent-secret-key',
                'suites': ['natural_corruption'],
                'count': 6,
                'dataset_mode': 'synthetic_smoke',
                'input_defense': 'jpeg_q75',
                'api_concurrency': 4,
                'api_max_retries': 2,
            },
            call_fn=concurrent_stub,
            root=self.db_path.parent,
            db_path=self.db_path,
            fixture_stub=True,
        )
        run = _wait_terminal(run_id, self.db_path)
        self.assertEqual(run['status'], 'completed')
        self.assertEqual(run['completed_calls'], 30)
        self.assertGreaterEqual(state['peak'], 2)
        self.assertLessEqual(state['peak'], 4)

        # Verify run-level telemetry P50/P95 & token usage
        tel = run['telemetry']
        self.assertIsNotNone(tel)
        self.assertEqual(tel['observed_completed_items'], 30)
        self.assertEqual(tel['scheduler']['concurrency'], 4)
        self.assertGreater(tel['stages']['inference']['p50_ms'], 0.0)
        self.assertGreaterEqual(tel['stages']['inference']['p95_ms'], tel['stages']['inference']['p50_ms'])
        self.assertGreater(tel['stages']['preprocess']['p50_ms'], 0.0)
        self.assertEqual(tel['token_usage']['total_tokens'], 3000)

        # Verify per-item trace_id and stage timings
        first_tel = run['items'][0]['meta']['telemetry']
        self.assertTrue(first_tel['trace_id'].startswith(run_id[:8] + '-'))
        for field in ('preprocess_ms', 'queue_wait_ms', 'inference_ms', 'postprocess_ms', 'total_ms'):
            self.assertIn(field, first_tel)
            self.assertGreaterEqual(first_tel[field], 0.0)

        # Zero API key leak check
        self.assertNotIn(b'sk-concurrent-secret-key', self.db_path.read_bytes())

    def test_pooled_httpx_recovers_from_429_and_503_then_fails_fast_on_401_and_resumes_tuned(self):
        """End-to-end HTTP server test exercising real `AsyncVisionApiClient` (`httpx.AsyncClient`):
        - Phase 1: injects transient 429 (with Retry-After) + 503 (recovered via retries), then a fatal 401 on call #12.
        - Phase 2: fixes API key and calls `/api/eval-runs/{id}/resume` with tuned concurrency/retries to finish all 30 items.
        """
        lock = threading.Lock()
        server_state = {'requests': 0, 'flaky_429_done': False, 'flaky_503_done': False, 'fail_401_after': 10}

        class MockVlmHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_POST(self):
                length = int(self.headers.get('Content-Length', '0'))
                _ = self.rfile.read(length)
                auth = self.headers.get('Authorization', '')
                with lock:
                    server_state['requests'] += 1
                    req_no = server_state['requests']
                    if auth != 'Bearer sk-valid-token':
                        code, hdrs, payload = 401, {}, {'error': 'invalid_api_key'}
                    elif not server_state['flaky_429_done'] and req_no >= 2:
                        server_state['flaky_429_done'] = True
                        code, hdrs, payload = 429, {'Retry-After': '0.04'}, {'error': 'rate_limit'}
                    elif not server_state['flaky_503_done'] and req_no >= 5:
                        server_state['flaky_503_done'] = True
                        code, hdrs, payload = 503, {}, {'error': 'overloaded'}
                    elif server_state['fail_401_after'] is not None and req_no >= server_state['fail_401_after']:
                        code, hdrs, payload = 401, {}, {'error': 'token_expired_mid_run'}
                    else:
                        code, hdrs = 200, {}
                        payload = {
                            'model': 'qwen-vl-mock',
                            'choices': [{'message': {'content': 'ship'}, 'finish_reason': 'stop'}],
                            'usage': {'prompt_tokens': 50, 'completion_tokens': 2, 'total_tokens': 52},
                        }
                raw = json.dumps(payload).encode('utf-8')
                self.send_response(code)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(raw)))
                for hk, hv in hdrs.items():
                    self.send_header(hk, hv)
                self.end_headers()
                self.wfile.write(raw)

        httpd = ThreadingHTTPServer(('127.0.0.1', 0), MockVlmHandler)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        app = fastapi_app.create_app(db_path=self.db_path, allow_testclient=True)
        client = TestClient(app)
        headers = {'Origin': 'http://testserver', 'Content-Type': 'application/json'}
        endpoint_url = f'http://127.0.0.1:{port}/v1/chat/completions'

        try:
            create_resp = client.post(
                '/api/eval-runs',
                json={
                    'backend': 'api',
                    'url': endpoint_url,
                    'model': 'qwen-vl-mock',
                    'api_key': 'sk-valid-token',
                    'suites': ['natural_corruption'],
                    'count': 6,
                    'dataset_mode': 'synthetic_smoke',
                    'api_concurrency': 1,
                    'api_max_retries': 2,
                },
                headers=headers,
            )
            self.assertEqual(create_resp.status_code, 202, create_resp.text)
            run_id = create_resp.json()['id']
            mid_run = _wait_terminal(run_id, self.db_path)

            # Transient 429 and 503 were retried and recovered, then fatal 401 failed fast without retrying 401!
            self.assertEqual(mid_run['status'], 'failed')
            self.assertGreater(mid_run['completed_calls'], 0)
            self.assertLess(mid_run['completed_calls'], 30)
            self.assertEqual(mid_run['telemetry']['retries']['total_retries'], 2)
            self.assertEqual(mid_run['telemetry']['retries']['reasons'], {'rate_limited': 1, 'http_503': 1})

            # Lift the simulated mid-run 401 block and resume with higher concurrency=4 & RPM limit
            with lock:
                server_state['fail_401_after'] = None
            resume_resp = client.post(
                f'/api/eval-runs/{run_id}/resume',
                json={
                    'url': endpoint_url,
                    'api_key': 'sk-valid-token',
                    'api_concurrency': 4,
                    'api_max_retries': 3,
                    'api_rpm_limit': 1200,
                },
                headers=headers,
            )
            self.assertEqual(resume_resp.status_code, 202, resume_resp.text)
            final_run = _wait_terminal(run_id, self.db_path)
            self.assertEqual(final_run['status'], 'completed')
            self.assertEqual(final_run['completed_calls'], 30)
            self.assertEqual(len(final_run['items']), 30)
            self.assertEqual(final_run['options']['api_concurrency'], 4)
            self.assertEqual(final_run['options']['api_max_retries'], 3)
            self.assertEqual(final_run['telemetry']['token_usage']['total_tokens'], 30 * 52)
            self.assertNotIn(b'sk-valid-token', self.db_path.read_bytes())
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == '__main__':
    unittest.main()
