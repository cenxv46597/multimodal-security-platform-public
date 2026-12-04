"""Integration tests for the React + TypeScript + FastAPI + Pydantic v2 + SSE full-stack architecture."""

from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'platform_app'))

from fastapi.testclient import TestClient  # noqa: E402
import eval_suites  # noqa: E402
import fastapi_app  # noqa: E402


class FullStackFastApiAndSseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / 'fullstack.sqlite3'
        eval_suites.seed_demo_runs(db_path=self.db_path)
        self.app = fastapi_app.create_app(db_path=self.db_path, allow_testclient=True)
        self.client = TestClient(self.app)
        self.local_headers = {
            'Origin': 'http://testserver',
            'Content-Type': 'application/json',
        }

    def tearDown(self):
        self.tmp.cleanup()

    def test_health_openapi_and_csrf_protection(self):
        health = self.client.get('/api/health')
        self.assertEqual(health.status_code, 200)
        h_json = health.json()
        self.assertEqual(h_json['engine'], 'FastAPI + Pydantic v2')
        self.assertTrue(h_json['sse_supported'])
        self.assertEqual(h_json['openapi_url'], '/api/docs')

        openapi = self.client.get('/api/openapi.json')
        self.assertEqual(openapi.status_code, 200)
        paths = openapi.json()['paths']
        self.assertIn('/api/eval-runs/{run_id}/events', paths)
        self.assertIn('/api/eval-runs/{run_id}/llm-report/stream', paths)

        docs = self.client.get('/api/docs')
        self.assertEqual(docs.status_code, 200)
        self.assertIn('swagger-ui', docs.text.lower())

        # Foreign origin POST must be blocked with 403
        blocked = self.client.post(
            '/api/eval-runs',
            json={'suites': ['natural_corruption'], 'count': 6},
            headers={'Origin': 'http://evil.example', 'Content-Type': 'application/json'},
        )
        self.assertEqual(blocked.status_code, 403)

        # Pydantic extra='forbid' must reject unexpected fields with 400
        invalid = self.client.post(
            '/api/eval-runs/readiness',
            json={'suites': ['natural_corruption'], 'count': 6, 'unexpected_field': 123},
            headers=self.local_headers,
        )
        self.assertEqual(invalid.status_code, 400)
        self.assertIn('error', invalid.json())

    def test_dev_cors_allows_vite_localhost_origin_when_enabled(self):
        dev_app = fastapi_app.create_app(db_path=self.db_path, dev_cors=True, allow_testclient=True)
        dev_client = TestClient(dev_app)
        resp = dev_client.post(
            '/api/eval-runs/readiness',
            json={
                'backend': 'api',
                'url': 'https://api.example.com/v1/chat/completions',
                'model': 'demo-vlm',
                'api_key': 'sk-test-only',
                'suites': ['natural_corruption'],
                'count': 6,
                'dataset_mode': 'synthetic_smoke',
            },
            headers={'Origin': 'http://127.0.0.1:5173', 'Content-Type': 'application/json'},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(resp.json()['ready'])
        self.assertNotIn('sk-test-only', resp.text)

    def test_sse_run_events_stream_live_progress_to_completion(self):
        with patch.object(
            eval_suites,
            'call_vision_api',
            side_effect=lambda *a, **kw: {'answer': '这是一艘船舶', 'finish_reason': 'stop', 'model_returned': 'cn-vlm'},
        ):
            ok_resp = self.client.post(
                '/api/eval-runs',
                json={
                    'backend': 'api',
                    'url': 'https://api.example.com/v1/chat/completions',
                    'model': 'cn-sse-vlm',
                    'api_key': 'sk-sse-secret-2',
                    'suites': ['natural_corruption'],
                    'count': 6,
                    'dataset_mode': 'synthetic_smoke',
                    'input_defense': 'jpeg_q75',
                    'enable_guardrail': True,
                },
                headers=self.local_headers,
            )
            self.assertEqual(ok_resp.status_code, 202)
            rid = ok_resp.json()['id']
            sse_resp = self.client.get(f'/api/eval-runs/{rid}/events')
            self.assertEqual(sse_resp.status_code, 200)
            self.assertIn('text/event-stream', sse_resp.headers['content-type'])
            self.assertIn('event: snapshot', sse_resp.text)
            self.assertIn('event: done', sse_resp.text)
            self.assertNotIn('sk-sse-secret-2', sse_resp.text)
            run = self.client.get(f'/api/eval-runs/{rid}').json()['run']
            self.assertEqual(run['provenance']['returned_model_labels'], ['cn-vlm'])
            self.assertRegex(run['provenance']['scoring_sha256'], r'^[0-9a-f]{64}$')
            self.assertRegex(run['provenance']['category_parser_sha256'], r'^[0-9a-f]{64}$')
            self.assertIn(run['provenance']['scoring_sha256'], eval_suites.export_audit_html(rid, self.db_path))

    def test_sse_llm_report_streams_deltas_and_persists_without_key(self):
        runs = self.client.get('/api/eval-runs').json()['runs']
        run_id = runs[0]['id']

        def fake_stream(_url, _model, _key, _messages):
            yield {'type': 'delta', 'text': '## 1. 总体安全画像\n'}
            yield {'type': 'delta', 'text': '- **流式分片验证通过**。'}
            yield {
                'type': 'complete',
                'content': '## 1. 总体安全画像\n- **流式分片验证通过**。',
                'finish_reason': 'stop',
                'model_returned': 'deepseek-chat',
                'usage': {'total_tokens': 128},
            }

        with patch.object(eval_suites, 'stream_llm_report', wraps=lambda rid, payload, db_path=None: eval_suites.stream_llm_report.__wrapped__(rid, payload, stream_fn=fake_stream, db_path=db_path) if hasattr(eval_suites.stream_llm_report, '__wrapped__') else None):
            pass

        orig_stream = eval_suites.stream_llm_report
        with patch.object(
            eval_suites,
            'stream_llm_report',
            side_effect=lambda rid, payload, db_path=None: orig_stream(rid, payload, stream_fn=fake_stream, db_path=db_path),
        ):
            resp = self.client.post(
                f'/api/eval-runs/{run_id}/llm-report/stream',
                json={
                    'url': 'https://api.deepseek.com/chat/completions',
                    'model': 'deepseek-chat',
                    'api_key': 'sk-llm-stream-secret',
                    'use_kb': True,
                    'custom_instruction': '重点关注越狱拒答',
                },
                headers=self.local_headers,
            )
        self.assertEqual(resp.status_code, 200)
        self.assertIn('text/event-stream', resp.headers['content-type'])
        self.assertIn('event: delta', resp.text)
        self.assertIn('流式分片验证通过', resp.text)
        self.assertIn('event: done', resp.text)
        self.assertNotIn('sk-llm-stream-secret', resp.text)

        saved = eval_suites.get_run(run_id, db_path=self.db_path)['llm_report']
        self.assertIsNotNone(saved)
        self.assertIn('流式分片验证通过', saved['markdown'])

    def test_static_spa_and_shared_sar_media_serving(self):
        root_resp = self.client.get('/')
        self.assertEqual(root_resp.status_code, 200)
        self.assertIn('text/html', root_resp.headers['content-type'])

        media_resp = self.client.get('/sar-coast.webp')
        self.assertEqual(media_resp.status_code, 200)

        legacy = self.client.get('/legacy/?tab=workspace&tools=1')
        self.assertEqual(legacy.status_code, 200)
        self.assertIn('id="external-form"', legacy.text)
        self.assertIn('id="job-progress"', legacy.text)

    def test_single_diagnosis_passes_selected_preset_to_engine(self):
        with patch.object(fastapi_app.transform_simulator, 'evaluate_transform', return_value={'status': 'completed'}) as evaluate:
            for key in ('redteam_preset', 'preset'):
                with self.subTest(key=key):
                    resp = self.client.post('/api/simulate-evaluate', json={key: 'anti_fabrication'}, headers=self.local_headers)
                    self.assertEqual(resp.status_code, 200)
                    engine_payload = evaluate.call_args.args[0]
                    self.assertEqual(engine_payload['redteam_preset'], 'anti_fabrication')
                    self.assertNotIn('preset', engine_payload)


if __name__ == '__main__':
    unittest.main()
