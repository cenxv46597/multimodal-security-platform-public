"""Create releasable workbench snapshots from synthetic images and deterministic fixtures."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from platform_app import eval_suites as engine

SUITE = 'natural_corruption'
AS_OF = int(datetime(2026, 12, 4, tzinfo=timezone.utc).timestamp())


def answers_for(options, errors):
    expected = {}
    for sample in engine.build_synthetic_smoke_samples(6):
        for condition, image, *_ in engine._build_sample_steps(SUITE, sample, {}, engine.ROOT):
            prepared = engine._apply_input_defense_url(image, options['input_defense'])
            expected[prepared] = sample['target'] if (condition, sample['reference']) in errors else sample['reference']

    def infer(_url, model, _key, image, _prompt, **_options):
        return {'answer': f'It is {expected[image]}', 'finish_reason': 'stop', 'model_returned': model}

    return infer


def build(output):
    configurations = (
        ('合成模型 A', 'none', False, {('downsample_blur', 'ship'), ('downsample_blur', 'car')}),
        ('合成模型 B', 'none', False, {('speckle_mul', 'bridge'), ('downsample_blur', 'tank')}),
        ('合成模型 C', 'jpeg_q75', True, {('local_occlusion', 'aircraft')}),
    )
    bundle = {'version': 'synthetic-demo-2.0.0', 'runs': [], 'items': []}
    with TemporaryDirectory() as work:
        db = Path(work) / 'demo.sqlite3'
        for sequence, (model, defense, guard, errors) in enumerate(configurations):
            options = {'input_defense': defense, 'enable_guardrail': guard}
            run_id = engine.create_run({
                'backend': 'api', 'url': 'https://fixture.invalid/v1/chat/completions',
                'model': model, 'api_key': 'fixture-only', 'dataset_mode': 'synthetic_smoke',
                'suites': [SUITE], 'count': 6, **options,
            }, call_fn=answers_for(options, errors), db_path=db, fixture_stub=True)
            deadline = time.monotonic() + 30
            while True:
                run = engine.get_run(run_id, db_path=db)
                if run['status'] not in ('queued', 'running'):
                    break
                if time.monotonic() >= deadline:
                    engine.cancel_run(run_id)
                    raise TimeoutError(f'Demo run did not complete: {model}')
                time.sleep(0.05)
            if run['status'] != 'completed' or run['completed_calls'] != 30:
                raise RuntimeError(f'Demo run failed: {model}: {run["error"]}')
            seed_id = hashlib.sha256(f'{bundle["version"]}/{sequence}'.encode()).hexdigest()[:32]
            with engine._db_connect(db) as conn:
                record = dict(conn.execute('SELECT * FROM eval_runs WHERE id=?', (run_id,)).fetchone())
                record.update(id=seed_id, created_at=AS_OF + sequence, updated_at=AS_OF + sequence)
                record.pop('endpoint_hash', None)
                bundle['runs'].append(record)
                for row in conn.execute('SELECT * FROM eval_items WHERE run_id=? ORDER BY id', (run_id,)):
                    item = dict(row)
                    item.pop('id')
                    item['run_id'] = seed_id
                    bundle['items'].append(item)
    if Counter(row['run_id'] for row in bundle['items']) != dict.fromkeys((row['id'] for row in bundle['runs']), 30):
        raise ValueError('Each synthetic snapshot must contain exactly 30 items.')
    output.write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    build(args.output)
