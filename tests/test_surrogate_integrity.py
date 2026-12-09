"""Regression checks for online surrogate evidence and cache identity."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'platform_app'))

import evaluation_evidence
import eval_suites
import surrogate_vpm


class SurrogateIntegrityTests(unittest.TestCase):
    def test_seed_and_attack_fingerprint_are_part_of_cache_key(self):
        args = (b'image', 'sarchat_mplug1b', 8, 4, 'ship', 'tank')
        with patch.object(surrogate_vpm, 'attack_fingerprint', return_value='version-a'):
            first = surrogate_vpm.make_cache_key(*args, seed=1)
            self.assertNotEqual(first, surrogate_vpm.make_cache_key(*args, seed=2))
        with patch.object(surrogate_vpm, 'attack_fingerprint', return_value='version-b'):
            self.assertNotEqual(first, surrogate_vpm.make_cache_key(*args, seed=1))

    def test_batch_seed_does_not_change_when_earlier_sample_is_cached(self):
        samples = [dict(sample_id=str(i), clean_arr=np.full((4, 4), i, dtype=np.uint8),
                        target='tank', reference='ship') for i in (1, 2)]
        seeds = []
        def generate(image, target, eps, steps, seed):
            seeds.append(seed)
            return b'adv', b'rnd', {}
        with patch.object(surrogate_vpm, 'get_cached_pair', side_effect=[{'adv_png': b'a', 'rnd_png': b'r', 'meta': {}}, None]), \
             patch.object(surrogate_vpm, 'save_cached_pair'), \
             patch.object(surrogate_vpm, 'deterministic_stub_pair', side_effect=generate):
            surrogate_vpm.ensure_batch_pairs(samples, fixture_stub=True)
        self.assertEqual(seeds, [2026120802])

    def test_surrogate_stub_disqualifies_real_dataset_evidence(self):
        result = evaluation_evidence.assess_evidence({
            'status': 'completed', 'completed_calls': 1, 'planned_calls': 1,
            'options': {'dataset_mode': 'user_sar', 'surrogate_stub': True},
            'suites': [], 'summary': {},
        })
        self.assertTrue(any('模拟' in reason for reason in result['reasons']))
        self.assertEqual(result['eligible_axes'], [])

    def test_provenance_tracks_attack_identity_and_stub(self):
        cfg = {'suites': ['adversarial_transfer'], 'options': {
            'dataset_mode': 'synthetic_smoke', 'surrogate_model': 'sarchat_mplug1b',
            'surrogate_stub': True,
        }}
        with patch.object(surrogate_vpm, 'attack_fingerprint', return_value='attack-hash'):
            provenance = eval_suites._configured_provenance(cfg, ROOT)
        self.assertEqual(provenance['transfer_attack_sha256'], 'attack-hash')
        self.assertTrue(provenance['transfer_asset']['stub'])


if __name__ == '__main__':
    unittest.main()
