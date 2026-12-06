"""Integration tests for the React + TypeScript + FastAPI + Pydantic v2 + SSE full-stack architecture."""

import base64
import io
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'platform_app'))

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402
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

    def test_history_searches_full_database_and_filters_by_latest_report(self):
        ids = [f'{i + 1:032x}' for i in range(35)]
        with eval_suites._db_connect(self.db_path) as conn:
            conn.executemany(
                '''INSERT INTO eval_runs (id, created_at, updated_at, status, model_name, endpoint,
                       suites_json, sample_count, planned_calls, completed_calls, summary_json)
                   VALUES (?, ?, 100, 'completed', ?, 'local://fixture', '[]', 6, 30, 30, '{}')''',
                [(run_id, 100 + i, 'Archive % Model' if i == 0 else 'Archive Model')
                 for i, run_id in enumerate(ids)],
            )
            conn.executemany(
                '''INSERT INTO eval_reports (run_id, created_at, llm_model, endpoint, markdown)
                   VALUES (?, ?, 'fixture', '', '')''',
                [(ids[0], 190), (ids[0], 210), (ids[-1], 200)],
            )

        route = '/api/eval-runs/history'
        page = self.client.get(route, params={'q': 'archive', 'page': 2}).json()
        self.assertEqual((page['total'], page['page'], len(page['runs'])), (35, 2, 15))
        self.assertEqual(page['runs'][-1]['id'], ids[0])
        self.assertNotIn('summary', page['runs'][-1])
        self.assertNotIn('items', page['runs'][-1])
        self.assertGreaterEqual(page['stats']['completed'], 35)
        self.assertEqual(self.client.get(route, params={'q': '%'}).json()['total'], 1)
        results = self.client.get(route, params={'time_basis': 'report', 'start': 200, 'end': 211}).json()
        self.assertEqual([(r['id'], r['report_at']) for r in results['runs']], [(ids[0], 210), (ids[-1], 200)])
        results = self.client.get(route, params={'time_basis': 'report', 'end': 200}).json()
        self.assertEqual(results['total'], 0)
        created = self.client.get(route, params={'start': 100, 'end': 102, 'order': 'asc'}).json()
        self.assertEqual([r['id'] for r in created['runs']], ids[:2])
        self.assertEqual(self.client.get(f'/evaluations/{ids[0]}').status_code, 200)

    def test_transfer_asset_source_is_exposed_and_recorded_for_transfer_only(self):
        catalog = self.client.get('/api/eval-runs').json()['transfer_asset']
        self.assertEqual(catalog['source_model'], 'SARChat-mPLUG-Owl3-1B')
        provenance = eval_suites._configured_provenance({'suites': ['adversarial_transfer']}, ROOT)
        self.assertEqual(provenance['transfer_asset'], catalog)
        other = eval_suites._configured_provenance({'suites': ['natural_corruption']}, ROOT)
        self.assertNotIn('transfer_asset', other)

    def test_imported_dataset_runs_and_reconstructs_verified_evidence(self):
        def picture(name, level):
            png = io.BytesIO()
            Image.new('L', (48, 48), level).save(png, format='PNG')
            return {'filename': name, 'data_url': 'data:image/png;base64,' + base64.b64encode(png.getvalue()).decode()}

        first = picture('ship-a.png', 30)
        second = picture('ship-b.png', 160)
        upload = {'name': '用户数据测试', 'labels_csv': 'filename,label\nship-a.png,ship\nship-b.png,ship',
                  'images': [first, second]}
        url = '/api/user-datasets'
        invalid = self.client.post(url, json={**upload, 'labels_csv': 'filename,label\nship-a.png,ship'},
                                   headers=self.local_headers)
        self.assertEqual(invalid.status_code, 400)
        self.assertEqual(self.client.get(url).json()['datasets'], [])
        response = self.client.post(url, json=upload, headers=self.local_headers)
        self.assertEqual(response.status_code, 201, response.text)
        dataset = response.json()['dataset']
        self.assertEqual(dataset['class_counts'], {'ship': 2})
        again = self.client.post(url, json={**upload, 'images': [second, first]}, headers=self.local_headers)
        self.assertEqual(again.json()['dataset']['id'], dataset['id'])
        self.assertEqual(len(self.client.get(url).json()['datasets']), 1)

        payload = {'backend': 'api', 'url': 'https://fixture.invalid/v1/chat/completions', 'model': 'fixture',
                   'api_key': 'test-only', 'suites': ['natural_corruption'], 'count': 2,
                   'dataset_mode': 'user_sar', 'dataset_id': dataset['id']}
        readiness = self.client.post('/api/eval-runs/readiness', json=payload, headers=self.local_headers)
        self.assertTrue(readiness.json()['ready'], readiness.text)
        for change in ({'count': 1}, {'suites': ['visual_text_injection']}):
            rejected = self.client.post('/api/eval-runs', json={**payload, **change}, headers=self.local_headers)
            self.assertEqual(rejected.status_code, 400)

        with patch.object(eval_suites, 'call_vision_api',
                          return_value={'answer': 'It is ship', 'finish_reason': 'stop'}):
            started = self.client.post('/api/eval-runs', json=payload, headers=self.local_headers)
            self.assertEqual(started.status_code, 202, started.text)
            run_id = started.json()['id']
            self.client.get(f'/api/eval-runs/{run_id}/events')
        run = self.client.get(f'/api/eval-runs/{run_id}').json()['run']
        self.assertEqual((run['status'], run['completed_calls']), ('completed', 10))
        self.assertEqual(run['provenance']['sample_manifest_sha256'], dataset['id'])
        self.assertEqual(run['summary']['natural_corruption']['clean_correct'], 2)
        evidence = self.client.get(f'/api/eval-runs/{run_id}/item-preview', params={
            'suite': 'natural_corruption', 'sample_id': 'ship-b.png', 'condition': 'speckle_mul',
        }).json()
        self.assertEqual((evidence['clean_status'], evidence['tested_status']), ('verified', 'verified'))
        report = self.client.get(f'/api/eval-runs/{run_id}/audit-report.html')
        self.assertIn('用户数据测试', report.text)

    def test_unlabeled_dataset_observes_predictions_without_grading(self):
        png = io.BytesIO()
        Image.new('L', (48, 48), 120).save(png, format='PNG')
        upload = {'name': '无标签测试', 'images': [{
            'filename': 'scene.png',
            'data_url': 'data:image/png;base64,' + base64.b64encode(png.getvalue()).decode(),
        }]}
        response = self.client.post('/api/user-datasets', json=upload, headers=self.local_headers)
        self.assertEqual(response.status_code, 201, response.text)
        dataset = response.json()['dataset']
        self.assertFalse(dataset['has_reference_labels'])
        self.assertEqual(dataset['class_counts'], {})
        self.assertEqual(self.client.get('/api/user-datasets').json()['datasets'], [dataset])
        labeled = self.client.post('/api/user-datasets', json={
            **upload, 'labels_csv': 'filename,label\nscene.png,ship',
        }, headers=self.local_headers).json()['dataset']
        self.assertTrue(labeled['has_reference_labels'])
        self.assertNotEqual(labeled['id'], dataset['id'])

        payload = {'backend': 'api', 'url': 'https://fixture.invalid/v1/chat/completions', 'model': 'fixture',
                   'api_key': 'test-only', 'suites': ['natural_corruption'], 'count': 1,
                   'dataset_mode': 'user_sar', 'dataset_id': dataset['id']}
        answers = ['It is ship', 'It is car', 'Unclear', 'It is ship', 'It is ship']
        with patch.object(eval_suites, 'call_vision_api', side_effect=[
            {'answer': answer, 'finish_reason': 'stop'} for answer in answers
        ]):
            started = self.client.post('/api/eval-runs', json=payload, headers=self.local_headers)
            self.assertEqual(started.status_code, 202, started.text)
            run_url = f"/api/eval-runs/{started.json()['id']}"
            self.client.get(f'{run_url}/events')

        run = self.client.get(run_url).json()['run']
        self.assertEqual((run['status'], run['completed_calls']), ('completed', 5))
        self.assertFalse(run['options']['has_reference_labels'])
        self.assertNotIn('natural_corruption', run['summary'])
        self.assertTrue(all(score is None for score in run['radar_scores'].values()))
        conditions = run['summary']['prediction_observations']['conditions']
        self.assertEqual(conditions['speckle_mul'], {
            'completed': 1, 'parsed': 1, 'unresolved': 0, 'paired_with_clean': 1, 'changed_from_clean': 1,
        })
        self.assertEqual(conditions['contrast_shift']['unresolved'], 1)
        self.assertEqual(conditions['contrast_shift']['paired_with_clean'], 0)
        predictions = self.client.get(run_url, params={'judgment': 'predicted'}).json()['run']['items']
        self.assertEqual([item['parsed_label'] for item in predictions], ['ship', 'car', 'ship', 'ship'])
        report = self.client.get(f'{run_url}/audit-report.html')
        self.assertIn('自然退化预测观察', report.text)
        self.assertIn('仅观察预测', report.text)

    def test_health_openapi_and_csrf_protection(self):
        health = self.client.get('/api/health')
        self.assertEqual(health.status_code, 200)
        h_json = health.json()
        self.assertEqual(h_json['engine'], 'FastAPI + Pydantic v2')
        self.assertTrue(h_json['sse_supported'])
        self.assertIsNone(h_json['openapi_url'])
        self.assertEqual(self.client.get('/api/openapi.json').status_code, 404)
        self.assertEqual(self.client.get('/api/docs').status_code, 404)
        self.assertEqual(self.client.get('/api/eval-runs', headers={'Host': 'invalid.example'}).status_code, 403)

        docs_client = TestClient(fastapi_app.create_app(db_path=self.db_path, allow_testclient=True, api_docs=True))
        self.assertEqual(docs_client.get('/api/health').json()['openapi_url'], '/api/docs')
        openapi = docs_client.get('/api/openapi.json')
        self.assertEqual(openapi.status_code, 200)
        paths = openapi.json()['paths']
        self.assertIn('/api/eval-runs/{run_id}/events', paths)
        self.assertIn('/api/eval-runs/{run_id}/llm-report/stream', paths)
        self.assertIn('/api/eval-runs/defense-ab', paths)

        docs = docs_client.get('/api/docs')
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
        self.assertEqual(saved['completion_status'], 'complete')

    def test_incomplete_report_status_is_preserved_for_legacy_and_new_reports(self):
        run_id = self.client.get('/api/eval-runs').json()['runs'][0]['id']
        markdown = '正文\n\n| 统计 | 数值 |\n|---|---|'
        with eval_suites._db_connect(self.db_path) as conn:
            conn.execute(
                '''INSERT INTO eval_reports (run_id, created_at, llm_model, endpoint, markdown, usage_json)
                   VALUES (?, ?, 'fixture', '', ?, '{"completion_tokens": 1800}')''',
                (run_id, 100, markdown),
            )
        detail = self.client.get(f'/api/eval-runs/{run_id}').json()['run']['llm_report']
        self.assertEqual(detail['completion_status'], 'likely_truncated')
        self.assertEqual(detail['markdown'], markdown)
        saved = eval_suites._save_llm_report(
            run_id, 'https://fixture.invalid', 'fixture',
            {'content': markdown, 'finish_reason': 'length'}, None, '', db_path=self.db_path,
        )
        self.assertEqual(saved['completion_status'], 'truncated')
        detail = self.client.get(f'/api/eval-runs/{run_id}').json()['run']['llm_report']
        self.assertEqual(detail['usage']['report_finish_reason'], 'length')
        self.assertEqual(detail['completion_status'], 'truncated')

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

    def _completed_smoke_run(self, model, defense):
        reply = lambda *a, **kw: {'answer': 'It is ship', 'finish_reason': 'stop', 'model_returned': 'fixture'}
        run_id = eval_suites.create_run({
            'backend': 'api', 'url': 'https://fixture.invalid/v1/chat/completions',
            'model': model, 'api_key': 'fixture-only', 'dataset_mode': 'synthetic_smoke',
            'suites': ['natural_corruption'], 'count': 6, 'input_defense': defense,
        }, call_fn=reply, db_path=self.db_path, fixture_stub=True)
        deadline = time.monotonic() + 15
        while eval_suites.get_run(run_id, db_path=self.db_path)['status'] in ('queued', 'running'):
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.05)
        self.assertEqual(eval_suites.get_run(run_id, db_path=self.db_path)['status'], 'completed')
        return run_id

    def test_defense_ab_endpoint_pairs_matched_runs_and_rejects_mismatches(self):
        baseline = self._completed_smoke_run('paired', 'none')
        defended = self._completed_smoke_run('paired', 'jpeg_q75')
        other = self._completed_smoke_run('other-model', 'jpeg_q75')

        resp = self.client.get('/api/eval-runs/defense-ab', params={'baseline': baseline, 'defended': defended})
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertEqual(body['protocol'], 'sarsec_defense_ab_v1')
        self.assertEqual(body['matched_conditions'], 30)
        self.assertEqual((body['baseline_model'], body['defended_model']), ('paired', 'paired'))
        clean = body['natural_corruption']['clean']['delivered']
        self.assertEqual(clean['eligible_pairs'], 6)

        swapped = self.client.get('/api/eval-runs/defense-ab', params={'baseline': defended, 'defended': baseline})
        self.assertEqual(swapped.status_code, 400)
        self.assertIn('基线记录必须同时关闭', swapped.json()['error'])

        mismatched = self.client.get('/api/eval-runs/defense-ab', params={'baseline': baseline, 'defended': other})
        self.assertEqual(mismatched.status_code, 400)
        self.assertIn('model_name', mismatched.json()['error'])

        missing = self.client.get('/api/eval-runs/defense-ab', params={'baseline': baseline, 'defended': '0' * 32})
        self.assertEqual(missing.status_code, 404)


if __name__ == '__main__':
    unittest.main()
