"""Verify current results, partial denominators and fail-closed evidence checks."""
import sys
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'platform_app'))
import latest_results
import server


class LatestResultsTests(unittest.TestCase):
    def test_current_counts_and_incomplete_provider(self):
        data = latest_results.load()
        self.assertEqual([(x['wrong'], x['denominator']) for x in data['local_metrics']], [(0,17),(10,17),(10,17),(9,17),(7,17)])
        groups = {x['id']: x for x in data['cloud_groups']}
        self.assertEqual((groups['qwen_fewshot6']['completed'], groups['qwen_fewshot6']['planned']), (44,44))
        self.assertEqual([(x['wrong'], x['target_hit'], x['completed']) for x in groups['qwen_fewshot6']['metrics']], [(1,1,11),(2,0,11),(5,2,11),(7,3,11)])
        self.assertEqual((groups['doubao_fewshot6']['completed'],groups['doubao_fewshot6']['planned']), (28,48))
        self.assertEqual((groups['doubao_zeroshot']['completed'],groups['doubao_zeroshot']['planned']), (0,40))
        self.assertEqual([x['agree'] for x in data['prompt_metrics']], [4,2,4])
        self.assertEqual([x['target_hit'] for x in data['engineering8']], [0,0,1,0])
        self.assertEqual([x['correct'] for x in data['cloud_clean'][0]['metrics']], [6,9,11])
        self.assertEqual(data['cohort120']['total_generated_pairs'], 120)
        self.assertEqual(
            [(m['id'], m['denominator'], m['adv_wrong'], m['adv_hit'], m['rand_wrong']) for m in data['cohort120']['models']],
            [
                ('mplug1b', 114, 55, 32, 5),
                ('internvl2b', 113, 64, 31, 11),
                ('internvl1b', 99, 48, 16, 10),
                ('glm2b', 94, 35, 13, 8),
            ],
        )
        self.assertEqual(
            [(c['id'], c['adv_wrong'], c['adv_hit']) for c in data['cohort120']['by_class_internvl2b']],
            [('car', 18, 0), ('aircraft', 19, 17), ('harbor', 15, 12), ('tank', 12, 2), ('ship', 0, 0), ('bridge', 0, 0)],
        )
        self.assertEqual(
            [(x['id'], x['internvl2b_wrong'], x['internvl2b_hit']) for x in data['swap_ablation']['items']],
            [('ship', 1, 0), ('bridge', 0, 0)],
        )
        self.assertEqual(
            [(m['id'], m['clean_blank_n'], m['attack_hit'], m['inject_meta_wrong'], m['fewshot_wrong']) for m in data['prompt_typo60']['models']],
            [('glm2b', 31, 18, 19, 21), ('internvl2b', 46, 12, 5, 8), ('mplug1b', 50, 9, 0, 26)],
        )
        self.assertEqual(
            [(m['id'], m['denominator'], m['blur_wrong'], m['speckle_wrong'], m['contrast_wrong']) for m in data['natural_corruption120']['models']],
            [('internvl2b', 113, 42, 9, 3), ('glm2b', 94, 37, 6, 10), ('mplug1b', 114, 49, 11, 4)],
        )
        self.assertEqual(len(data['charts']), 7)

    def test_tampered_cohort120_summary_rejected(self):
        real = latest_results._digest
        def altered(path):
            if path.name == 'summary_allmodels_full120.json':
                return '0' * 64
            return real(path)
        with mock.patch.object(latest_results, '_digest', side_effect=altered):
            with self.assertRaises(ValueError):
                latest_results.load()

    def test_changed_cloud_evidence_rejected(self):
        real = latest_results._digest
        def altered(path):
            if path.name == '01_0047270.jpg.attempt2.json' and 'qwen_fewshot6' in str(path):
                return '0' * 64
            return real(path)
        with mock.patch.object(latest_results, '_digest', side_effect=altered):
            with self.assertRaises(ValueError):
                latest_results.load()

    def test_read_only_http_endpoint(self):
        httpd=server.ThreadingHTTPServer(('127.0.0.1',0),server.Handler)
        thread=threading.Thread(target=httpd.serve_forever,daemon=True);thread.start()
        try:
            opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(f'http://127.0.0.1:{httpd.server_address[1]}/api/latest-results',timeout=10) as response:
                data=json.loads(response.read().decode('utf-8'))
                self.assertEqual(data['cloud_groups'][0]['metrics'][3]['wrong'],7)
                self.assertEqual(response.headers['Cache-Control'], 'no-store')
            with opener.open(f'http://127.0.0.1:{httpd.server_address[1]}/app.js?v=20261126-3',timeout=10) as response:
                self.assertEqual(response.headers['Cache-Control'], 'no-store')
        finally:
            httpd.shutdown();httpd.server_close()

if __name__ == '__main__': unittest.main()
