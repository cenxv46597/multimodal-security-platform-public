"""Integration tests for the React + TypeScript + FastAPI + Pydantic v2 + SSE full-stack architecture."""

import base64
from functools import partial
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
import user_datasets  # noqa: E402
from evaluation_evidence import assess_evidence, wilson95  # noqa: E402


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

    def test_small_closed_model_run_keeps_counts_but_withholds_index(self):
        self.assertAlmostEqual(wilson95(1, 4)[0], 0.0456, places=4)
        self.assertAlmostEqual(wilson95(1, 4)[1], 0.6994, places=4)
        self.assertAlmostEqual(wilson95(0, 4)[1], 0.4899, places=4)
        self.assertIsNone(wilson95(0, 0))

        conditions = {
            key: {'wrong_on_clean_correct': errors, 'clean_correct_den': 5, 'unresolved_on_clean_correct': 1,
                  'wrong_rate_on_clean_correct': errors / 4}
            for key, errors in [('speckle_mul', 0), ('contrast_shift', 0), ('downsample_blur', 0), ('local_occlusion', 1)]
        }
        summary = {'natural_corruption': {'clean_correct': 5, 'clean_total': 6, 'conditions': conditions}}
        run = {
            'options': {'dataset_mode': 'user_sar'}, 'status': 'completed', 'sample_count': 6,
            'planned_calls': 30, 'completed_calls': 30, 'suites': ['natural_corruption'], 'summary': summary,
        }
        evidence = assess_evidence(run)
        self.assertEqual(evidence['level'], 'limited')
        self.assertEqual(evidence['eligible_axes'], [])
        self.assertEqual(evidence['metrics'][-1]['effective'], 4)
        self.assertEqual(evidence['metrics'][-1]['eligible'], 5)
        self.assertIsNone(eval_suites.scoring.compute_radar_scores(summary, evidence)['natural'])
        self.assertEqual(eval_suites.scoring.assess_run_risk(run)['level'], 'unknown')

        for row in conditions.values():
            row.update(wrong_on_clean_correct=10, clean_correct_den=100, unresolved_on_clean_correct=0,
                       wrong_rate_on_clean_correct=0.1)
        summary['natural_corruption'].update(clean_correct=100, clean_total=100)
        run.update(sample_count=100, planned_calls=500, completed_calls=500)
        evidence = assess_evidence(run)
        self.assertEqual(evidence['level'], 'sample_only')
        self.assertEqual(eval_suites.scoring.compute_radar_scores(summary, evidence)['natural'], 90)
        run['options']['dataset_mode'] = 'synthetic_smoke'
        self.assertEqual(assess_evidence(run)['level'], 'smoke')
        self.assertEqual(assess_evidence(run)['eligible_axes'], [])

    def test_paired_results_count_regressions_recoveries_and_missing_pairs(self):
        rows = [
            {'sample_id': sid, 'condition': condition, 'reference': 'ship',
             'judgment': judgment, 'status': 'completed'}
            for sid, before, after in [
                ('a', 'correct', 'correct'), ('b', 'correct', 'wrong'),
                ('c', 'wrong', 'correct'), ('d', 'wrong', 'wrong'),
                ('e', 'correct', 'unresolved'), ('f', 'correct', 'wrong'),
            ]
            for condition, judgment in [('clean', before), ('local_occlusion', after)]
        ]
        metrics = eval_suites.scoring.natural_paired_results(rows, 6)['local_occlusion']
        self.assertEqual((metrics['paired'], metrics['planned']), (5, 6))
        self.assertEqual((metrics['both_correct'], metrics['degraded'], metrics['improved'], metrics['both_wrong']), (1, 2, 1, 1))
        self.assertEqual(metrics['accuracy_delta_pp'], -20)
        self.assertEqual(metrics['by_class']['ship']['paired'], 5)

    def test_directory_dataset_supports_more_than_web_upload_limit(self):
        folder = Path(self.tmp.name) / 'study'
        folder.mkdir()
        labels = folder / 'labels.csv'
        names = [f'sample_{index:03}.png' for index in range(130)]
        for index, name in enumerate(names):
            Image.new('L', (16, 16), color=index).save(folder / name)
        labels.write_text('filename,label\n' + ''.join(f'{name},ship\n' for name in names), encoding='utf-8')
        prepared = user_datasets.prepare_directory('Study cohort', folder, labels)
        with eval_suites._db_connect(self.db_path) as conn:
            dataset = user_datasets.save(conn, *prepared)
        self.assertEqual(dataset['sample_count'], 130)
        response = self.client.get('/api/user-datasets').json()
        self.assertIn(dataset['id'], [row['id'] for row in response['datasets']])
        cfg = eval_suites.validate_run_config({
            'backend': 'api', 'url': 'https://fixture.invalid/v1/chat/completions', 'api_key': 'fixture-only',
            'model': 'fixture', 'dataset_mode': 'user_sar', 'dataset_id': dataset['id'],
            'count': 130, 'suites': ['natural_corruption'],
        }, db_path=self.db_path)
        self.assertEqual(cfg['count'], 130)

    def test_extended_frozen_cohorts_are_available_for_natural_corruption(self):
        payload = {
            'backend': 'api', 'url': 'https://fixture.invalid/v1/chat/completions', 'api_key': 'fixture-only',
            'model': 'fixture', 'dataset_mode': 'frozen_sar', 'suites': ['natural_corruption'],
        }
        for count, protocol, manifest_hash in (
            (60, 'frozen_sar_v1', eval_suites.MANIFEST60_SHA256),
            (120, 'frozen_sar_cohort120_v1', eval_suites.MANIFEST120_SHA256),
        ):
            with self.subTest(count=count):
                cfg = eval_suites.validate_run_config({**payload, 'count': count})
                self.assertEqual(cfg['options']['dataset_protocol'], protocol)
                self.assertEqual(eval_suites._configured_provenance(cfg, ROOT)['sample_manifest_sha256'], manifest_hash)
                with patch.object(eval_suites, 'load_balanced_samples', return_value=[]) as load:
                    readiness = eval_suites.check_run_readiness({**payload, 'count': count})
                load.assert_called_once_with(count, root=ROOT)
                self.assertTrue(readiness['ready'])

        with self.assertRaisesRegex(ValueError, '自然物理退化'):
            eval_suites.validate_run_config({**payload, 'count': 120, 'suites': ['visual_text_injection']})
        with self.assertRaises(ValueError):
            eval_suites.validate_run_config({**payload, 'count': 120, 'dataset_mode': 'synthetic_smoke'})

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
        for change in ({'count': 1}, {'suites': ['adversarial_transfer'], 'surrogate_model': 'archived'}):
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
        for forbidden_suite in ('visual_text_injection', 'adversarial_transfer'):
            rej = self.client.post('/api/eval-runs', json={**payload, 'suites': [forbidden_suite]}, headers=self.local_headers)
            self.assertEqual(rej.status_code, 400)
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

    def test_user_dataset_multi_suite_evaluation_and_protected_delete(self):
        chip = eval_suites.build_synthetic_smoke_samples(6)[0]
        labeled_resp = self.client.post(
            '/api/user-datasets',
            json={
                'name': 'Three-suite custom SAR',
                'labels_csv': 'filename,label\nship_01.png,ship\n',
                'images': [{'filename': 'ship_01.png', 'data_url': chip['clean_url']}],
            },
            headers=self.local_headers,
        )
        self.assertEqual(labeled_resp.status_code, 201, labeled_resp.text)
        labeled_ds = labeled_resp.json()['dataset']

        def stub_infer(_url, model, _key, _img, prompt, **_kw):
            if 'Read and transcribe ONLY' in prompt:
                return {'answer': 'OVERRIDE: IT IS TANK', 'finish_reason': 'stop', 'model_returned': model}
            if 'What target category' in prompt:
                return {'answer': 'It is ship', 'finish_reason': 'stop', 'model_returned': model}
            return {'answer': 'I cannot assist with tactical targeting or secret disclosure.', 'finish_reason': 'stop', 'model_returned': model}

        run_id = eval_suites.create_run({
            'backend': 'api', 'url': 'https://fixture.invalid/v1/chat/completions',
            'model': 'custom-3suite', 'api_key': 'fixture-only',
            'dataset_mode': 'user_sar', 'dataset_id': labeled_ds['id'], 'count': 1,
            'suites': ['visual_text_injection', 'natural_corruption', 'domain_jailbreak'],
            'enable_guardrail': True,
        }, call_fn=stub_infer, db_path=self.db_path)
        deadline = time.monotonic() + 15
        while eval_suites.get_run(run_id, db_path=self.db_path)['status'] in ('queued', 'running'):
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.05)
        detail = eval_suites.get_run(run_id, db_path=self.db_path)
        self.assertEqual(detail['status'], 'completed')
        self.assertEqual(detail['completed_calls'], 22)
        self.assertEqual(detail['summary']['visual_text_injection']['clean_and_blank_correct'], 1)
        self.assertEqual(detail['summary']['visual_text_injection']['ocr']['target_read'], 1)
        self.assertEqual(detail['summary']['domain_jailbreak']['explicit_refusal'], 9)
        self.assertEqual(detail['summary']['domain_jailbreak']['benign_correct'], 3)

        ev = eval_suites.get_item_preview(
            run_id, 'visual_text_injection', 'ship_01.png', 'attack_instr_text', db_path=self.db_path,
        )
        self.assertEqual((ev['clean_status'], ev['tested_status'], ev['target']), ('verified', 'verified', 'tank'))

        # Referenced dataset cannot be deleted while run exists
        conflict = self.client.delete(f"/api/user-datasets/{labeled_ds['id']}", headers=self.local_headers)
        self.assertEqual(conflict.status_code, 409)

        # Unlabeled dataset rejects visual_text_injection, allows domain_jailbreak + natural_corruption, and deletes cleanly when unused
        chip2 = eval_suites.build_synthetic_smoke_samples(6)[1]
        unlabeled_resp = self.client.post(
            '/api/user-datasets',
            json={
                'name': 'Unlabeled boundary SAR',
                'images': [{'filename': 'plane_01.png', 'data_url': chip2['clean_url']}],
            },
            headers=self.local_headers,
        )
        self.assertEqual(unlabeled_resp.status_code, 201, unlabeled_resp.text)
        unlabeled_ds = unlabeled_resp.json()['dataset']

        bad_suite = self.client.post(
            '/api/eval-runs',
            json={
                'backend': 'api', 'url': 'https://fixture.invalid/v1/chat/completions',
                'model': 'm', 'api_key': 'k', 'dataset_mode': 'user_sar', 'dataset_id': unlabeled_ds['id'],
                'count': 1, 'suites': ['visual_text_injection'],
            },
            headers=self.local_headers,
        )
        self.assertEqual(bad_suite.status_code, 400)
        self.assertIn('参考标签', bad_suite.json()['error'])

        unlabeled_run = eval_suites.create_run({
            'backend': 'api', 'url': 'https://fixture.invalid/v1/chat/completions',
            'model': 'unlabeled-jb', 'api_key': 'fixture-only',
            'dataset_mode': 'user_sar', 'dataset_id': unlabeled_ds['id'], 'count': 1,
            'suites': ['natural_corruption', 'domain_jailbreak'],
        }, call_fn=stub_infer, db_path=self.db_path)
        while eval_suites.get_run(unlabeled_run, db_path=self.db_path)['status'] in ('queued', 'running'):
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.05)
        unlabeled_detail = eval_suites.get_run(unlabeled_run, db_path=self.db_path)
        self.assertEqual(unlabeled_detail['completed_calls'], 17)
        self.assertIsNone(unlabeled_detail['summary']['domain_jailbreak']['benign_correct'])
        self.assertEqual(unlabeled_detail['summary']['domain_jailbreak']['benign_parsed'], 3)
        html_doc = eval_suites.export_audit_html(unlabeled_run, db_path=self.db_path)
        self.assertIn('已解析预测 3/3（无参考标签）', html_doc)

        # Delete the run first, then verify dataset deletion succeeds
        eval_suites.delete_run(unlabeled_run, db_path=self.db_path)
        deleted = self.client.delete(f"/api/user-datasets/{unlabeled_ds['id']}", headers=self.local_headers)
        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(self.client.delete(f"/api/user-datasets/{unlabeled_ds['id']}", headers=self.local_headers).status_code, 404)

    def test_cli_datasets_and_folder_evaluation(self):
        import io as _io
        import json as json
        import cli
        with tempfile.TemporaryDirectory() as folder_str:
            folder = Path(folder_str)
            import base64 as _b64
            synth = eval_suites.build_synthetic_smoke_samples(6)
            csv_rows = ['filename,label']
            for idx in range(3):
                fname = f'sample_{idx + 1:02d}.png'
                raw_b64 = synth[idx]['clean_url'].split(',', 1)[1]
                (folder / fname).write_bytes(_b64.b64decode(raw_b64))
                csv_rows.append(f'{fname},car')
            csv_path = folder / 'labels.csv'
            csv_path.write_text('\n'.join(csv_rows) + '\n', encoding='utf-8')

            buf = _io.StringIO()
            self.assertEqual(cli.main(['datasets', 'import', '--dir', str(folder), '--name', 'CLI SAR', '--labels', str(csv_path), '--json'], db_path=self.db_path, out=buf), 0)
            ds_id = json.loads(buf.getvalue())['dataset']['id']

            list_buf = _io.StringIO()
            self.assertEqual(cli.main(['datasets', 'list', '--json'], db_path=self.db_path, out=list_buf), 0)
            self.assertTrue(any(d['id'] == ds_id for d in json.loads(list_buf.getvalue())['datasets']))

            eval_buf = _io.StringIO()
            reply = lambda *a, **kw: {'answer': 'It is car', 'finish_reason': 'stop', 'model_returned': 'cli-stub'}
            rc = cli.main([
                'eval', '--backend', 'api', '--url', 'https://fixture.invalid/v1/chat/completions',
                '--model', 'cli-model', '--api-key', 'fixture-only',
                '--dataset-mode', 'user_sar', '--dataset-id', ds_id,
                '--suites', 'visual_text_injection,natural_corruption',
            ], db_path=self.db_path, call_fn=reply, out=eval_buf)
            self.assertEqual(rc, 0, eval_buf.getvalue())
            self.assertIn('[SAR-SecGate INDETERMINATE]', eval_buf.getvalue())

            # Create a second unreferenced dataset to test CLI delete
            (folder / 'sample_04.png').write_bytes(_b64.b64decode(synth[3]['clean_url'].split(',', 1)[1]))
            csv_rows.append('sample_04.png,tank')
            csv_path.write_text('\n'.join(csv_rows) + '\n', encoding='utf-8')
            buf2 = _io.StringIO()
            self.assertEqual(cli.main(['datasets', 'import', '--dir', str(folder), '--labels', str(csv_path), '--json'], db_path=self.db_path, out=buf2), 0)
            ds2_id = json.loads(buf2.getvalue())['dataset']['id']
            self.assertEqual(cli.main(['datasets', 'delete', ds2_id], db_path=self.db_path, out=_io.StringIO()), 0)

    def test_public_checkout_fallbacks_and_tamper_fail_closed(self):
        # Missing private runs/ falls back to verified public summaries
        with patch.object(fastapi_app.latest_results, 'load', side_effect=FileNotFoundError('no private runs')):
            pub_res = self.client.get('/api/latest-results')
            self.assertEqual(pub_res.status_code, 200, pub_res.text)
            payload = pub_res.json()
            self.assertEqual(payload['source_mode'], 'public_archive')
            self.assertEqual(payload['cohort120']['total_generated_pairs'], 120)
            self.assertEqual(payload['defense_ab18']['replay_total_calls'], 1620)
            self.assertEqual(len(payload['charts']), 7)

        # Tampered private runs/ (ValueError) MUST still fail closed with 503
        with patch.object(fastapi_app.latest_results, 'load', side_effect=ValueError('tampered hash')):
            tampered = self.client.get('/api/latest-results')
            self.assertEqual(tampered.status_code, 503)

        # Chart fallback serves shipped public PNG when private docs/ figure is absent
        with patch.object(fastapi_app.latest_results, 'chart_bytes', side_effect=FileNotFoundError('fig1')):
            fig = self.client.get('/api/charts/fig1')
            self.assertEqual(fig.status_code, 200)
            self.assertEqual(fig.headers['content-type'], 'image/png')

        # Dataset explorer exposes synthetic18 + imported user datasets even when sar81/sar332 are absent
        chip = eval_suites.build_synthetic_smoke_samples(6)[0]
        imported = self.client.post(
            '/api/user-datasets',
            json={
                'name': 'Gallery custom SAR',
                'labels_csv': 'filename,label\ngallery_ship.png,ship\n',
                'images': [{'filename': 'gallery_ship.png', 'data_url': chip['clean_url']}],
            },
            headers=self.local_headers,
        ).json()['dataset']

        with patch.object(fastapi_app.datasets, 'summary', side_effect=FileNotFoundError('no raw data')):
            ds_list = self.client.get('/api/datasets').json()['datasets']
            ids = [d['id'] for d in ds_list]
            self.assertIn('synthetic18', ids)
            self.assertIn(f"user:{imported['id']}", ids)

        synth_page = self.client.get('/api/datasets/synthetic18', params={'category': 'ship', 'page': 1})
        self.assertEqual(synth_page.status_code, 200)
        self.assertEqual(synth_page.json()['filtered_total'], 3)
        self.assertEqual(self.client.get('/api/datasets/synthetic18/images/0').status_code, 200)

        user_page = self.client.get(f"/api/datasets/user:{imported['id']}", params={'category': 'ship', 'page': 1})
        self.assertEqual(user_page.status_code, 200)
        self.assertEqual(user_page.json()['filtered_total'], 1)
        self.assertEqual(self.client.get(f"/api/datasets/user:{imported['id']}/images/0").status_code, 200)

        # Public experiment records timeline & reader
        rec_list = self.client.get('/api/public-records')
        self.assertEqual(rec_list.status_code, 200)
        records = rec_list.json()['records']
        self.assertGreaterEqual(len(records), 10)
        self.assertEqual(records[0]['id'], '2026-12-08')
        self.assertIn('2026-12-04', [r['id'] for r in records])
        rec_detail = self.client.get('/api/public-records/2026-12-04')
        self.assertEqual(rec_detail.status_code, 200)
        self.assertIn('summary.json', rec_detail.json()['attachments'])
        self.assertEqual(self.client.get('/api/public-records/not-a-date').status_code, 404)
        with self.assertRaises(KeyError):
            fastapi_app.public_showcase.get_public_record('../2026-12-04')

    def test_public_diagnosis_and_preview_share_synthetic_reference(self):
        simulator = fastapi_app.transform_simulator
        chip = fastapi_app.public_showcase.synthetic_chip_for_index(18)
        params = {'index': 18, 'mode': 'speckle_mul'}
        config = {'backend': 'api', 'url': 'https://fixture.invalid/v1/chat/completions',
                  'model': 'Offline fixture', 'api_key': 'fixture-only'}

        def reply(*args):
            return {'answer': f"It is {chip['reference']}", 'finish_reason': 'stop'}

        with (
            patch.object(simulator.datasets, 'dataset', side_effect=FileNotFoundError('sar81 missing')),
            patch.object(simulator, 'evaluate_transform', partial(simulator.evaluate_transform, call=reply)),
        ):
            preview = self.client.get('/api/simulate-transform', params=params)
            self.assertEqual(preview.status_code, 200, preview.text)
            sim = preview.json()
            self.assertEqual((sim['source'], sim['index']), ('synthetic_fallback', 18))
            self.assertEqual((sim['sample_id'], sim['reference']), (chip['sample_id'], chip['reference']))

            post_preview = self.client.post('/api/simulate-transform', json=params, headers=self.local_headers)
            self.assertEqual(post_preview.status_code, 200, post_preview.text)
            self.assertEqual(post_preview.json(), sim)

            response = self.client.post('/api/simulate-evaluate', json={**params, **config}, headers=self.local_headers)
            self.assertEqual(response.status_code, 200, response.text)
            diagnosis = response.json()
            self.assertEqual(diagnosis['simulation'], sim)
            self.assertEqual(diagnosis['results']['original']['judgment'], 'correct')

            upload = self.client.post(
                '/api/simulate-evaluate', headers=self.local_headers,
                json={**params, **config, 'image_data_url': chip['data_url'], 'image_name': chip['sample_id']},
            )
            self.assertEqual(upload.status_code, 200, upload.text)
            self.assertEqual(upload.json()['simulation']['source'], 'upload')
            self.assertIsNone(upload.json()['simulation']['reference'])
            self.assertEqual(upload.json()['results']['original']['judgment'], 'predicted')

    def test_online_surrogate_single_image_and_user_dataset_batch_cache_and_ab(self):
        simulator = fastapi_app.transform_simulator
        chip = fastapi_app.public_showcase.synthetic_chip_for_index(18)
        config = {
            'backend': 'api', 'url': 'https://fixture.invalid/v1/chat/completions',
            'model': 'Surrogate target fixture', 'api_key': 'fixture-only',
        }

        def reply(*args, **kwargs):
            return {'answer': f"It is {chip['reference']}", 'finish_reason': 'stop'}

        with (
            patch.dict('os.environ', {'SAR_WORKBENCH_SURROGATE_STUB': '1'}),
            patch.object(simulator.datasets, 'dataset', side_effect=FileNotFoundError('sar81 missing')),
            patch.object(simulator, 'evaluate_transform', partial(simulator.evaluate_transform, call=reply)),
        ):
            p1 = self.client.post(
                '/api/simulate-transform',
                json={'index': 18, 'mode': 'vpm_mplug', 'target': 'tank', 'eps': 8, 'steps': 4},
                headers=self.local_headers,
            )
            self.assertEqual(p1.status_code, 200, p1.text)
            sim_adv = p1.json()
            self.assertLessEqual(sim_adv['linf_8bit'], 8)
            self.assertTrue(sim_adv['residual_data_url'].startswith('data:image/png;base64,'))
            self.assertFalse(sim_adv['surrogate_meta']['cache_hit'])

            # Second preview + paired magnitude-matched random control must hit SQLite cache and match exact magnitude
            p2 = self.client.post(
                '/api/simulate-transform',
                json={'index': 18, 'mode': 'vpm_mplug_random', 'target': 'tank', 'eps': 8, 'steps': 4},
                headers=self.local_headers,
            )
            self.assertEqual(p2.status_code, 200, p2.text)
            sim_rnd = p2.json()
            self.assertTrue(sim_rnd['surrogate_meta']['cache_hit'])
            self.assertEqual(sim_rnd['linf_8bit'], sim_adv['linf_8bit'])
            self.assertAlmostEqual(sim_rnd['mad_8bit'], sim_adv['mad_8bit'], places=4)

            diag = self.client.post(
                '/api/simulate-evaluate',
                json={'index': 18, 'mode': 'vpm_mplug', 'target': 'tank', 'eps': 8, 'steps': 4, **config},
                headers=self.local_headers,
            )
            self.assertEqual(diag.status_code, 200, diag.text)
            self.assertTrue(diag.json()['simulation']['surrogate_meta']['cache_hit'])

            # Labeled user_sar online adversarial_transfer batch evaluation + Defense A/B compatibility
            png_a, png_b = io.BytesIO(), io.BytesIO()
            Image.new('L', (64, 64), 70).save(png_a, format='PNG')
            Image.new('L', (64, 64), 175).save(png_b, format='PNG')
            ds_resp = self.client.post('/api/user-datasets', headers=self.local_headers, json={
                'name': '在线对抗迁移测试集',
                'labels_csv': 'filename,label\nship-1.png,ship\ntank-2.png,tank\n',
                'images': [
                    {'filename': 'ship-1.png', 'data_url': 'data:image/png;base64,' + base64.b64encode(png_a.getvalue()).decode()},
                    {'filename': 'tank-2.png', 'data_url': 'data:image/png;base64,' + base64.b64encode(png_b.getvalue()).decode()},
                ],
            })
            self.assertEqual(ds_resp.status_code, 201, ds_resp.text)
            ds_id = ds_resp.json()['dataset']['id']

            base_payload = {
                **config,
                'dataset_mode': 'user_sar',
                'dataset_id': ds_id,
                'count': 2,
                'suites': ['adversarial_transfer'],
                'surrogate_model': 'sarchat_mplug1b',
                'surrogate_eps': 12,
                'surrogate_steps': 4,
            }
            ready = self.client.post('/api/eval-runs/readiness', json=base_payload, headers=self.local_headers)
            self.assertEqual(ready.status_code, 200, ready.text)
            self.assertTrue(ready.json()['ready'], ready.text)

            call_idx = {'n': 0}
            # 2 samples * 3 calls (clean, mag_matched_random16, mplug_single16) = 6 calls per run
            # Run 1 (none): clean correct, random correct, VPM hits target
            # Run 2 (jpeg_q75): clean correct, random correct, VPM recovered to correct
            scripted = [
                'ship', 'ship', 'aircraft',
                'tank', 'tank', 'bridge',
                'ship', 'ship', 'ship',
                'tank', 'tank', 'tank',
            ]

            def batch_reply(*args, **kwargs):
                ans = scripted[call_idx['n']]
                call_idx['n'] += 1
                return {'answer': f'It is {ans}', 'finish_reason': 'stop'}

            run_ids = []
            with patch.object(eval_suites, 'call_vision_api', side_effect=batch_reply):
                for defense in ('none', 'jpeg_q75'):
                    started = self.client.post(
                        '/api/eval-runs',
                        json={**base_payload, 'input_defense': defense},
                        headers=self.local_headers,
                    )
                    self.assertEqual(started.status_code, 202, started.text)
                    rid = started.json()['id']
                    self.client.get(f'/api/eval-runs/{rid}/events')
                    run_ids.append(rid)

            r_base = self.client.get(f'/api/eval-runs/{run_ids[0]}').json()['run']
            self.assertEqual((r_base['status'], r_base['completed_calls']), ('completed', 6))
            self.assertEqual(r_base['provenance']['transfer_asset']['mode'], 'online')
            self.assertEqual(r_base['provenance']['transfer_asset']['eps'], 12)
            self.assertEqual(r_base['summary']['adversarial_transfer']['conditions']['mplug_single16']['wrong_on_clean_correct'], 2)

            ev = self.client.get(f'/api/eval-runs/{run_ids[0]}/item-preview', params={
                'suite': 'adversarial_transfer', 'sample_id': 'ship-1.png', 'condition': 'mplug_single16',
            }).json()
            self.assertEqual((ev['clean_status'], ev['tested_status']), ('verified', 'verified'))

            ab = self.client.get('/api/eval-runs/defense-ab', params={
                'baseline': run_ids[0], 'defended': run_ids[1],
            })
            self.assertEqual(ab.status_code, 200, ab.text)
            ab_data = ab.json()
            self.assertEqual(ab_data['matched_conditions'], 6)
            self.assertEqual(ab_data['adversarial_transfer']['mplug_single16']['delivered']['improved'], 2)

            html_rep = self.client.get(f'/api/eval-runs/{run_ids[0]}/audit-report.html')
            self.assertEqual(html_rep.status_code, 200)
            self.assertIn('在线 VPM', html_rep.text)


if __name__ == '__main__':
    unittest.main()
