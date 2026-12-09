"""Loopback-only FastAPI server with a temporary DB and deterministic model replies."""

from functools import partial
import os
from pathlib import Path
import socket
import sys
import threading
import time
from unittest.mock import patch

import uvicorn
from fastapi.responses import JSONResponse

os.environ['SAR_WORKBENCH_SURROGATE_STUB'] = '1'

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'platform_app'))
import eval_suites
import fastapi_app
import transform_simulator


def reply(*args, **kwargs):
    return {'answer': 'It is ship', 'finish_reason': 'stop', 'model_returned': 'Offline browser fixture'}


class FixtureSession:
    infer = staticmethod(reply)

    def __init__(self, model):
        pass

    def close(self):
        pass


def main(db_path):
    release = threading.Event()

    def pending_reply(*args, **kwargs):
        if not release.wait(45):
            raise TimeoutError('Browser fixture was not released')
        return reply()

    def create(model, defense, infer, suite='natural_corruption'):
        return eval_suites.create_run({
            'backend': 'api', 'url': 'https://fixture.invalid/v1/chat/completions',
            'model': model, 'api_key': 'fixture-only', 'dataset_mode': 'synthetic_smoke',
            'suites': [suite], 'count': 6, 'input_defense': defense,
        }, call_fn=infer, db_path=db_path, fixture_stub=True)

    for model, defense, suite in (
        ('Browser paired model', 'none', 'natural_corruption'),
        ('Browser paired model', 'jpeg_q75', 'natural_corruption'),
        ('Browser text model', 'none', 'visual_text_injection'),
    ):
        run_id = create(model, defense, reply, suite)
        deadline = time.monotonic() + 15
        while True:
            status = eval_suites.get_run(run_id, db_path=db_path)['status']
            if status not in ('queued', 'running'):
                if status != 'completed':
                    raise RuntimeError(f'Browser fixture evaluation {status}')
                break
            if time.monotonic() >= deadline:
                raise TimeoutError('Browser fixture startup')
            time.sleep(0.05)

    active = create('Browser polling model', 'none', pending_reply)
    app = fastapi_app.create_app(db_path=db_path)

    @app.middleware('http')
    async def release_run(request, call_next):
        if request.url.path == '/__browser_fixture/release':
            release.set()
            return JSONResponse({'run_id': active})
        return await call_next(request)

    fixture_model = {
        'id': 'sarchat_internvl2b', 'label': 'Offline browser fixture', 'available': True, 'vram_est_gb': 0,
    }
    with (
        socket.socket() as listener,
        patch.object(eval_suites, 'local_models_catalog', return_value=[fixture_model]),
        patch.object(eval_suites, 'call_vision_api', side_effect=reply),
        patch.object(fastapi_app.latest_results, 'load', side_effect=FileNotFoundError('no local experiment records')),
        patch.object(transform_simulator.datasets, 'dataset', side_effect=FileNotFoundError('no local development images')),
        patch.object(
            transform_simulator, 'evaluate_transform',
            partial(transform_simulator.evaluate_transform, local_session_factory=FixtureSession),
        ),
    ):
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]
        print(f'BROWSER_FIXTURE {port} {active}', flush=True)
        uvicorn.Server(uvicorn.Config(app, log_level='warning', ws='none')).run(sockets=[listener])


if __name__ == '__main__':
    main(Path(sys.argv[1]))
