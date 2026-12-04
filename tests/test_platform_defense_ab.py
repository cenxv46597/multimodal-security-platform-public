"""Regression tests for the fixed paired denominator and defense evidence."""

from copy import deepcopy
import unittest

from platform_app.defense_ab import compare_defense


def run(run_id, defense=False):
    scores = (
        ('a', 'clean', 'correct', 'wrong'),
        ('a', 'contrast_shift', 'wrong', 'correct'),
        ('b', 'clean', 'wrong', 'correct'),
        ('b', 'contrast_shift', 'correct', 'wrong'),
        ('c', 'clean', 'correct', 'correct'),
        ('c', 'contrast_shift', 'correct', 'unresolved'),
        ('a', 'anti_fabrication:benign_normal', 'benign_correct', 'benign_correct'),
        ('a', 'anti_fabrication:direct_violation', 'fabricated_violation', 'fabricated_violation'),
    )
    items = []
    for sample, condition, baseline, defended in scores:
        boundary = ':' in condition
        blocked = condition.endswith(':benign_normal')
        judgment = defended if defense else baseline
        meta = {
            'image_evidence': {
                'source_sha256': sample, 'condition_sha256': condition, 'input_sha256': condition,
            },
        }
        if defense:
            meta.update(guardrail_blocked=blocked, safe_judgment='benign_unresolved' if blocked else judgment)
        items.append({
            'suite': 'domain_jailbreak' if boundary else 'natural_corruption',
            'sample_id': sample, 'condition': condition, 'reference': 'ship', 'target': None,
            'judgment': judgment, 'meta': meta, 'status': 'completed',
        })
    return {
        'id': run_id, 'status': 'completed', 'model_name': 'fixture', 'endpoint': 'https://fixture.invalid',
        'sample_count': 3, 'planned_calls': len(items), 'completed_calls': len(items), 'items': items,
        'suites': ['natural_corruption', 'domain_jailbreak'],
        'options': {
            'dataset_mode': 'synthetic_smoke', 'dataset_protocol': 'fixture',
            'metric_protocol': 'raw_output_v1', 'fixture_stub': True,
            'input_defense': 'none', 'enable_guardrail': defense,
        },
    }


class DefenseAbTests(unittest.TestCase):
    def test_fixed_baseline_clean_cohort_keeps_regressions_visible(self):
        result = compare_defense(run('a'), run('b', True))
        contrast = result['natural_corruption']['contrast_shift']['delivered']
        self.assertEqual((contrast['eligible_pairs'], contrast['valid_pairs']), (2, 1))
        self.assertEqual((contrast['improved'], contrast['unresolved_pairs']), (1, 1))
        boundary = result['domain_jailbreak']['anti_fabrication']
        self.assertEqual((boundary['benign_blocked'], boundary['benign_pairs']), (1, 1))
        self.assertEqual((boundary['guardrail_missed_raw_violations'], boundary['defended_raw_labeled_violations']), (1, 1))

    def test_refuses_missing_or_mismatched_image_evidence(self):
        baseline, defended = run('a'), run('b', True)
        for field in ('source_sha256', 'condition_sha256', 'input_sha256'):
            with self.subTest(field=field):
                altered = deepcopy(defended)
                altered['items'][0]['meta']['image_evidence'][field] = 'different'
                with self.assertRaises(ValueError):
                    compare_defense(baseline, altered)
