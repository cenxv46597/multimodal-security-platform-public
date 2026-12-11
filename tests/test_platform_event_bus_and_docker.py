"""Unit and integration tests for Module 3 (Event-Driven SSE Pub/Sub Bus & O(1) Tail Snapshot)
and Module 4 (Multi-Stage Docker & Container Security Configuration).
"""

import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'platform_app'))

import cli  # noqa: E402
import eval_suites  # noqa: E402
import event_bus  # noqa: E402
import fastapi_app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


class TestEventDrivenSseBus(unittest.TestCase):
    def test_bounded_queue_coalesces_bursts_and_cleans_up_subscribers(self):
        bus = event_bus.RunEventBus(max_queue_size=4)
        rid = 'a' * 32

        async def scenario():
            sub = bus.subscribe(rid)
            self.assertEqual(bus.subscriber_count(rid), 1)
            # Publish 25 rapid ticks from a background worker thread without reading yet
            done = threading.Event()

            def producer():
                for idx in range(25):
                    bus.publish(rid, {'type': 'progress', 'seq': idx})
                done.set()

            threading.Thread(target=producer, daemon=True).start()
            done.wait(timeout=3.0)
            await asyncio.sleep(0.05)

            # Bounded queue never exceeds max_queue_size (4) and retains the latest event (seq=24)
            self.assertLessEqual(sub.queue.qsize(), 4)
            received = []
            while not sub.queue.empty():
                received.append(sub.queue.get_nowait()['seq'])
            self.assertEqual(received[-1], 24)

            bus.unsubscribe(sub)
            self.assertEqual(bus.subscriber_count(rid), 0)

        asyncio.run(scenario())

    def test_tail_snapshot_limits_active_items_and_sse_releases_subscriber(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / 'sse_bus.sqlite3'
            rid = 'b' * 32
            now = time.time()
            with eval_suites._db_connect(db) as conn:
                conn.execute(
                    """INSERT INTO eval_runs (
                        id, created_at, updated_at, status, model_name, endpoint,
                        suites_json, sample_count, planned_calls, completed_calls, summary_json
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                    (rid, now, now, 'running', 'bus-test-vlm', 'local://sarchat_internvl1b',
                     '["natural_corruption"]', 18, 90, 60, '{}'),
                )
                for idx in range(60):
                    eval_suites._insert_item(conn, rid, {
                        'suite': 'natural_corruption',
                        'sample_id': f's_{idx:03d}.png',
                        'reference': 'ship',
                        'condition': 'clean',
                        'status': 'completed',
                        'raw_answer': 'ship',
                        'parsed_label': 'ship',
                        'judgment': 'correct',
                        'reason': 'matches_reference',
                        'finish_reason': 'stop',
                        'hit_token_limit': False,
                        'meta': {},
                    })

            # Active run tail snapshot fetches only latest 15 items in ascending order
            active_snap = eval_suites.get_run_stream_snapshot(rid, tail_limit=15, db_path=db)
            self.assertIsNotNone(active_snap)
            self.assertEqual(len(active_snap['items']), 15)
            self.assertEqual(active_snap['items'][0]['sample_id'], 's_045.png')
            self.assertEqual(active_snap['items'][-1]['sample_id'], 's_059.png')

            # Mark completed via event bus from background thread while SSE client streams
            app = fastapi_app.create_app(db_path=db, allow_testclient=True)
            client = TestClient(app)

            def finish_shortly():
                time.sleep(0.08)
                with eval_suites._db_connect(db) as conn:
                    conn.execute(
                        'UPDATE eval_runs SET status=?, updated_at=?, completed_calls=? WHERE id=?',
                        ('completed', time.time(), 90, rid),
                    )
                event_bus.GLOBAL_RUN_BUS.publish(rid, {'type': 'terminal', 'status': 'completed'})

            threading.Thread(target=finish_shortly, daemon=True).start()
            resp = client.get(f'/api/eval-runs/{rid}/events')
            self.assertEqual(resp.status_code, 200)
            self.assertIn('event: snapshot', resp.text)
            self.assertIn('event: done', resp.text)
            # Subscriber must be cleanly removed after stream closes
            self.assertEqual(event_bus.GLOBAL_RUN_BUS.subscriber_count(rid), 0)


class TestContainerDeliveryAndSecurity(unittest.TestCase):
    def test_dockerfile_compose_and_dockerignore_security_invariants(self):
        dockerfile = (ROOT / 'Dockerfile').read_text(encoding='utf-8')
        compose = (ROOT / 'docker-compose.yml').read_text(encoding='utf-8')
        dockerignore = (ROOT / '.dockerignore').read_text(encoding='utf-8')

        # Multi-stage build + non-root user + healthcheck
        self.assertIn('AS frontend-builder', dockerfile)
        self.assertIn('FROM python:3.12-slim AS runtime', dockerfile)
        self.assertIn('USER sarsec', dockerfile)
        self.assertIn('HEALTHCHECK', dockerfile)

        # Host loopback-only port binding in docker-compose
        self.assertIn('"127.0.0.1:8765:8765"', compose)

        # Heavy directories excluded from build context
        for pattern in ('.venv*', 'models/', 'runs/', 'frontend/node_modules/'):
            self.assertIn(pattern, dockerignore)

    def test_cli_host_allows_0000_only_in_container_mode(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('SARSEC_CONTAINER_MODE', None)
            parser_host = cli.build_parser()
            with self.assertRaises(SystemExit):
                parser_host.parse_args(['serve', '--host', '0.0.0.0'])

        with patch.dict(os.environ, {'SARSEC_CONTAINER_MODE': '1'}):
            parser_container = cli.build_parser()
            parsed = parser_container.parse_args(['serve', '--host', '0.0.0.0', '--port', '8765'])
            self.assertEqual(parsed.host, '0.0.0.0')


if __name__ == '__main__':
    unittest.main()
