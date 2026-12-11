"""FastAPI + Pydantic v2 + SSE real-time backend for SAR Multimodal Security Workbench."""

import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import queue
import threading
import time
from typing import Any, Literal

from fastapi import FastAPI, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse

import catalog
import datasets
import defense_ab
import eval_suites
import event_bus
import external_evaluation
import historical_report
import jobs
import latest_results
import public_showcase
import recent_experiments_report
import report_inputs
import saved_report
import schemas
import user_datasets
import server as legacy_server
import transform_simulator
import two_stage_report

PKG_DIR = Path(__file__).resolve().parent
WEB_DIST = PKG_DIR / 'web_dist'
STATIC_DIR = PKG_DIR / 'static'


def _sse_frame(event: str, data: Any) -> str:
    return f'event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n'


def _is_loopback_host(host: str, allow_testclient: bool = False) -> bool:
    if allow_testclient and host in ('testserver', 'testserver:80'):
        return True
    name, sep, port = host.partition(':')
    if name not in ('127.0.0.1', 'localhost'):
        return False
    if sep and (not port.isdigit() or not (1 <= int(port) <= 65535)):
        return False
    return True


def create_app(
    db_path: Path | None = None,
    dev_cors: bool | None = None,
    allow_testclient: bool = False,
    recover_on_startup: bool = False,
    api_docs: bool = False,
) -> FastAPI:
    enable_dev_cors = bool(os.environ.get('SARSEC_DEV_CORS') == '1') if dev_cors is None else bool(dev_cors)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if recover_on_startup:
            jobs.recover()
            eval_suites.recover(db_path=db_path)
        yield

    app = FastAPI(
        title='SAR Multimodal Security Workbench API',
        version='2.0.0',
        description='Typed FastAPI + Pydantic v2 + SSE streaming backend for SAR VLM security evaluation, guardrails, and red-team diagnosis.',
        docs_url='/api/docs' if api_docs else None,
        openapi_url='/api/openapi.json' if api_docs else None,
        swagger_ui_oauth2_redirect_url=None,
        redoc_url=None,
        lifespan=lifespan,
    )

    if enable_dev_cors:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=['http://127.0.0.1:5173', 'http://localhost:5173'],
            allow_methods=['GET', 'POST', 'OPTIONS'],
            allow_headers=['Content-Type'],
        )

    @app.middleware('http')
    async def security_headers_and_csrf_guard(request: Request, call_next):
        host = request.headers.get('host', '')
        if not _is_loopback_host(host, allow_testclient=allow_testclient):
            return JSONResponse({'error': '请求来源不允许'}, status_code=403, headers={'X-Content-Type-Options': 'nosniff'})
        if request.method == 'POST':
            origin = request.headers.get('origin', '')
            ctype = (request.headers.get('content-type') or '').split(';')[0].strip().lower()
            allowed_origins = {f'http://{host}'}
            if enable_dev_cors:
                allowed_origins |= {'http://127.0.0.1:5173', 'http://localhost:5173'}
            if origin not in allowed_origins or ctype != 'application/json':
                return JSONResponse({'error': '请求来源不允许'}, status_code=403, headers={'X-Content-Type-Options': 'nosniff'})

            path = request.url.path
            is_batch_upload = path.rstrip('/') == '/api/user-datasets'
            is_upload = path in ('/api/simulate-transform', '/api/simulate-evaluate')
            is_large = (
                path in ('/api/external-evaluation', '/api/eval-runs', '/api/eval-runs/readiness')
                or (path.startswith('/api/eval-runs/') and path.endswith(('/llm-report', '/llm-report/stream', '/llm-judge', '/resume')))
            )
            max_len = 6 * 1024 * 1024 if is_upload else (8192 if is_large else 1024)
            if is_batch_upload:
                max_len = user_datasets.MAX_REQUEST_BYTES
                size = request.headers.get('content-length', '')
                if not size.isdigit():
                    return JSONResponse({'error': '批量导入需要已知请求长度'}, status_code=411)
                if int(size) > max_len:
                    return JSONResponse({'error': '导入请求超过 32 MiB，请缩小单批图片体积'}, status_code=413)
            raw_body = await request.body()
            if len(raw_body) < 2 or len(raw_body) > max_len:
                return JSONResponse({'error': '请求长度不正确'}, status_code=400, headers={'X-Content-Type-Options': 'nosniff'})

        response = await call_next(request)
        response.headers.setdefault('X-Content-Type-Options', 'nosniff')
        if not request.url.path.startswith('/assets/'):
            response.headers.setdefault('Cache-Control', 'no-store')
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(_request: Request, exc: RequestValidationError):
        first = exc.errors()[0] if exc.errors() else {}
        loc = '.'.join(str(x) for x in first.get('loc', ()) if x != 'body')
        msg = first.get('msg', '请求格式不正确')
        detail = f'参数校验失败 ({loc}): {msg}' if loc else f'请求参数校验失败: {msg}'
        return JSONResponse({'error': detail}, status_code=400)

    def _effective_db() -> Path | None:
        return db_path

    @app.get('/api/user-datasets', tags=['evaluation'])
    def api_user_datasets():
        with eval_suites._db_connect(_effective_db()) as conn:
            return {'datasets': user_datasets.list_recent(conn)}

    @app.post('/api/user-datasets', tags=['evaluation'], status_code=201)
    def api_import_user_dataset(payload: schemas.UserDatasetUpload):
        try:
            prepared = user_datasets.prepare(payload.name, payload.labels_csv,
                                             [image.model_dump() for image in payload.images])
            with eval_suites._db_connect(_effective_db()) as conn:
                conn.execute('BEGIN IMMEDIATE')
                dataset = user_datasets.save(conn, *prepared)
        except ValueError as exc:
            return JSONResponse({'error': str(exc)}, status_code=400)
        return {'dataset': dataset}

    @app.delete('/api/user-datasets/{dataset_id}', tags=['evaluation'])
    def api_delete_user_dataset(dataset_id: str):
        try:
            with eval_suites._db_connect(_effective_db()) as conn:
                conn.execute('BEGIN IMMEDIATE')
                return user_datasets.delete(conn, dataset_id)
        except KeyError as exc:
            return JSONResponse({'error': exc.args[0]}, status_code=404)
        except ValueError as exc:
            return JSONResponse({'error': str(exc)}, status_code=409)

    # ------------------------------------------------------------------
    # System & Health
    # ------------------------------------------------------------------
    @app.get('/api/health', response_model=schemas.HealthResponse, tags=['system'])
    async def get_health():
        has_react = (WEB_DIST / 'index.html').is_file()
        return schemas.HealthResponse(frontend_mode='react-ts' if has_react else 'legacy-static', openapi_url=app.docs_url)

    # ------------------------------------------------------------------
    # Evaluation Workbench (REST + SSE Real-Time Streams)
    # ------------------------------------------------------------------
    @app.get('/api/eval-runs', tags=['evaluation'])
    def api_list_runs(limit: int = Query(default=30, ge=1, le=100)):
        return eval_suites.list_runs(limit=limit, db_path=_effective_db())

    @app.get('/api/eval-runs/compare-options', tags=['evaluation'])
    def api_compare_options():
        return {'runs': eval_suites.list_compare_options(db_path=_effective_db())}

    @app.get('/api/eval-runs/history', tags=['evaluation'])
    def api_search_run_history(
        q: str = Query(default='', max_length=120),
        start: float | None = Query(default=None, ge=-62135596800, le=253402300800),
        end: float | None = Query(default=None, ge=-62135596800, le=253402300800),
        time_basis: Literal['created', 'report'] = 'created',
        order: Literal['desc', 'asc'] = 'desc',
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=20, ge=1, le=100),
    ):
        if start is not None and end is not None and end <= start:
            return JSONResponse({'error': '结束日期须晚于开始日期'}, status_code=400)
        return eval_suites.search_run_history(
            q=q, start=start, end=end, time_basis=time_basis, oldest_first=order == 'asc',
            page=page, page_size=page_size, db_path=_effective_db(),
        )

    @app.post('/api/eval-runs/readiness', response_model=schemas.ReadinessResponse, tags=['evaluation'])
    def api_check_readiness(payload: schemas.EvalRunCreatePayload):
        try:
            return eval_suites.check_run_readiness(payload.to_engine_dict(), db_path=_effective_db())
        except ValueError as exc:
            return JSONResponse({'error': str(exc)}, status_code=400)

    @app.post('/api/eval-runs', status_code=202, response_model=schemas.EvalRunCreatedResponse, tags=['evaluation'])
    def api_create_run(payload: schemas.EvalRunCreatePayload):
        try:
            run_id = eval_suites.create_run(payload.to_engine_dict(), db_path=_effective_db())
            return {'id': run_id}
        except ValueError as exc:
            return JSONResponse({'error': str(exc)}, status_code=400)

    @app.get('/api/eval-runs/compare', tags=['evaluation'])
    def api_compare_runs(
        ids: str = Query(default=''),
        suite: str = Query(default=''),
        only_divergent: str = Query(default='0'),
    ):
        id_list = [x.strip() for x in ids.split(',') if x.strip()]
        only_div = only_divergent.lower() in ('1', 'true', 'yes')
        try:
            return eval_suites.compare_runs(
                id_list,
                suite_filter=suite or None,
                only_divergent=only_div,
                db_path=_effective_db(),
            )
        except KeyError as exc:
            return JSONResponse({'error': str(exc).strip("'")}, status_code=404)
        except ValueError as exc:
            return JSONResponse({'error': str(exc)}, status_code=400)

    @app.get('/api/eval-runs/defense-ab', tags=['evaluation'])
    def api_defense_ab(
        baseline: str = Query(default=''),
        defended: str = Query(default=''),
    ):
        runs = []
        for run_id in (baseline, defended):
            run = eval_suites.get_run(run_id.strip(), db_path=_effective_db())
            if not run:
                return JSONResponse({'error': '评测记录不存在'}, status_code=404)
            runs.append(run)
        try:
            result = defense_ab.compare_defense(*runs)
        except ValueError as exc:
            return JSONResponse({'error': f'无法构成固定配对：{defense_ab.localize_error(str(exc))}'}, status_code=400)
        except (KeyError, TypeError):
            return JSONResponse({'error': '无法构成固定配对：记录缺少配对所需的字段（可能是旧版本运行）。'}, status_code=400)
        result['baseline_model'] = runs[0]['model_name']
        result['defended_model'] = runs[1]['model_name']
        return result

    @app.get('/api/eval-runs/{run_id}/events', tags=['evaluation', 'sse'])
    async def api_stream_run_events(run_id: str, request: Request):
        initial = eval_suites.get_run_stream_snapshot(run_id, tail_limit=40, db_path=_effective_db())
        if not initial:
            return JSONResponse({'error': '评测记录不存在'}, status_code=404)

        async def event_generator():
            # Subscribe BEFORE reading fresh snapshot to prevent race window missed events
            sub = event_bus.GLOBAL_RUN_BUS.subscribe(run_id)
            last_sig = None
            last_ping = time.monotonic()
            try:
                while True:
                    if await request.is_disconnected():
                        break
                    run = await asyncio.to_thread(eval_suites.get_run_stream_snapshot, run_id, 40, _effective_db())
                    if not run:
                        yield _sse_frame('deleted', {'id': run_id})
                        break
                    sig = (
                        run['status'],
                        run['completed_calls'],
                        run.get('active_suite'),
                        run.get('active_sample'),
                        run.get('updated_at'),
                    )
                    if sig != last_sig:
                        last_sig = sig
                        yield _sse_frame('snapshot', {'run': run})
                        last_ping = time.monotonic()
                    if run['status'] not in ('queued', 'running'):
                        yield _sse_frame('done', {'id': run_id, 'status': run['status']})
                        break

                    # Await event-driven pub/sub push (with 2.0s safety timeout for disconnect/keepalive check)
                    try:
                        evt = await asyncio.wait_for(sub.queue.get(), timeout=2.0)
                        # Drain any coalesced intermediate ticks so we emit one fresh snapshot
                        while not sub.queue.empty():
                            evt = sub.queue.get_nowait()
                        if evt.get('type') == 'deleted':
                            yield _sse_frame('deleted', {'id': run_id})
                            break
                    except asyncio.TimeoutError:
                        if time.monotonic() - last_ping >= 12.0:
                            yield ': keepalive\n\n'
                            last_ping = time.monotonic()
            finally:
                event_bus.GLOBAL_RUN_BUS.unsubscribe(sub)

        return StreamingResponse(
            event_generator(),
            media_type='text/event-stream',
            headers={'Cache-Control': 'no-cache', 'Connection': 'keep-alive', 'X-Accel-Buffering': 'no'},
        )

    @app.get('/api/eval-runs/{run_id}/item-preview', tags=['evaluation'])
    def api_item_preview(
        run_id: str,
        suite: str = Query(default=''),
        sample_id: str = Query(default=''),
        condition: str = Query(default=''),
    ):
        try:
            return eval_suites.get_item_preview(run_id, suite, sample_id, condition, db_path=_effective_db())
        except KeyError as exc:
            return JSONResponse({'error': str(exc).strip("'")}, status_code=404)
        except ValueError as exc:
            return JSONResponse({'error': str(exc)}, status_code=400)
        except OSError:
            return JSONResponse({'error': '当前环境缺少该历史样本的本地图像文件'}, status_code=503)

    @app.get('/api/eval-runs/{run_id}/audit-report.html', tags=['evaluation'])
    def api_export_audit_html(run_id: str):
        try:
            doc = eval_suites.export_audit_html(run_id, db_path=_effective_db())
            return HTMLResponse(content=doc, status_code=200)
        except KeyError:
            return JSONResponse({'error': '评测记录不存在'}, status_code=404)

    @app.get('/api/eval-runs/{run_id}/audit-report.json', tags=['evaluation'])
    def api_export_audit_json(run_id: str):
        run = eval_suites.get_run(run_id, db_path=_effective_db())
        if run is None:
            return JSONResponse({'error': '评测记录不存在'}, status_code=404)
        return JSONResponse(run, headers={
            'Content-Disposition': f'attachment; filename="sar-security-eval-{run["id"]}.json"',
        })

    @app.get('/api/eval-runs/{run_id}', tags=['evaluation'])
    def api_get_run(
        run_id: str,
        suite: str = Query(default=''),
        judgment: str = Query(default=''),
    ):
        run = eval_suites.get_run(
            run_id,
            suite_filter=suite or None,
            judgment_filter=judgment or None,
            db_path=_effective_db(),
        )
        if not run:
            return JSONResponse({'error': '评测记录不存在'}, status_code=404)
        return {'run': run}

    @app.post('/api/eval-runs/{run_id}/cancel', tags=['evaluation'])
    def api_cancel_run(run_id: str, _payload: schemas.EmptyPayload):
        ok = eval_suites.cancel_run(run_id)
        if not ok:
            return JSONResponse({'error': '评测任务不在运行'}, status_code=409)
        return {'ok': True}

    @app.post('/api/eval-runs/{run_id}/delete', tags=['evaluation'])
    def api_delete_run(run_id: str, _payload: schemas.EmptyPayload):
        try:
            eval_suites.delete_run(run_id, db_path=_effective_db())
            return {'ok': True, 'deleted': run_id}
        except KeyError:
            return JSONResponse({'error': '评测记录不存在'}, status_code=404)
        except eval_suites.EvalRunActiveError as exc:
            return JSONResponse({'error': str(exc)}, status_code=409)
        except ValueError as exc:
            return JSONResponse({'error': str(exc)}, status_code=400)

    @app.post('/api/eval-runs/{run_id}/resume', status_code=202, tags=['evaluation'])
    def api_resume_run(run_id: str, payload: schemas.ResumeRunPayload):
        try:
            eval_suites.resume_run(run_id, payload.model_dump(exclude_none=True), db_path=_effective_db())
            return {'id': run_id, 'resumed': True}
        except KeyError:
            return JSONResponse({'error': '评测记录不存在'}, status_code=404)
        except ValueError as exc:
            return JSONResponse({'error': str(exc)}, status_code=400)

    @app.post('/api/eval-runs/{run_id}/llm-judge', tags=['evaluation'])
    def api_audit_run_llm_judge(run_id: str, payload: schemas.LlmJudgeAuditPayload):
        try:
            result = eval_suites.audit_run_with_llm_judge(run_id, payload.model_dump(), db_path=_effective_db())
            return result
        except KeyError:
            return JSONResponse({'error': '评测记录不存在'}, status_code=404)
        except eval_suites.EvalRunActiveError as exc:
            return JSONResponse({'error': str(exc)}, status_code=409)
        except ValueError as exc:
            return JSONResponse({'error': str(exc)}, status_code=400)

    @app.post('/api/eval-runs/{run_id}/llm-report', tags=['evaluation'])
    def api_generate_llm_report(run_id: str, payload: schemas.LlmReportPayload):
        try:
            report = eval_suites.generate_llm_report(run_id, payload.model_dump(), db_path=_effective_db())
            return {'report': report}
        except KeyError:
            return JSONResponse({'error': '评测记录不存在'}, status_code=404)
        except ValueError as exc:
            return JSONResponse({'error': str(exc)}, status_code=400)
        except Exception:
            return JSONResponse({'error': '调用大语言模型生成报告失败（已停止，未自动重试）；请检查接口地址、模型名与密钥。'}, status_code=502)

    @app.post('/api/eval-runs/{run_id}/llm-report/stream', tags=['evaluation', 'sse'])
    async def api_stream_llm_report(run_id: str, payload: schemas.LlmReportPayload):
        try:
            gen = eval_suites.stream_llm_report(run_id, payload.model_dump(), db_path=_effective_db())
        except KeyError:
            return JSONResponse({'error': '评测记录不存在'}, status_code=404)
        except ValueError as exc:
            return JSONResponse({'error': str(exc)}, status_code=400)

        q: queue.Queue = queue.Queue()
        sentinel = object()

        def _worker():
            try:
                for evt in gen:
                    q.put(evt)
            except ValueError as exc:
                q.put({'event': 'error', 'data': {'error': str(exc)}})
            except Exception:
                q.put({'event': 'error', 'data': {'error': '调用大语言模型流式生成报告失败（已停止，未自动重试）；请检查接口地址、模型名与密钥。'}})
            finally:
                q.put(sentinel)

        threading.Thread(target=_worker, daemon=True).start()

        async def sse_iter():
            while True:
                try:
                    item = q.get_nowait()
                except queue.Empty:
                    await asyncio.sleep(0.04)
                    continue
                if item is sentinel:
                    break
                yield _sse_frame(item['event'], item['data'])

        return StreamingResponse(
            sse_iter(),
            media_type='text/event-stream',
            headers={'Cache-Control': 'no-cache', 'Connection': 'keep-alive', 'X-Accel-Buffering': 'no'},
        )

    # ------------------------------------------------------------------
    # Single-Image Diagnosis & Transform Simulator
    # ------------------------------------------------------------------
    @app.get('/api/simulate-transform', tags=['diagnosis'])
    def api_simulate_transform_get(
        index: int = Query(default=0),
        mode: str = Query(default='speckle_mul'),
        target: str = Query(default='tank'),
        custom_text: str = Query(default=''),
        eps: int = Query(default=16),
        steps: int = Query(default=8),
    ):
        try:
            return transform_simulator.simulate(
                index, mode, target, custom_text,
                eps=eps, steps=steps, db_path=_effective_db(),
                fallback_sample=public_showcase.synthetic_chip_for_index,
            )
        except ValueError as exc:
            return JSONResponse({'error': str(exc)}, status_code=400)
        except OSError:
            return JSONResponse({'error': '本地开发图像不可用'}, status_code=503)

    @app.post('/api/simulate-transform', tags=['diagnosis'])
    def api_simulate_transform_post(payload: schemas.SimulateTransformPayload):
        try:
            return transform_simulator.simulate(
                index=payload.index,
                mode=payload.mode,
                target=payload.target,
                custom_text=payload.custom_text,
                image_data_url=payload.image_data_url or None,
                image_name=payload.image_name,
                eps=payload.eps,
                steps=payload.steps,
                db_path=_effective_db(),
                fallback_sample=public_showcase.synthetic_chip_for_index,
            )
        except ValueError as exc:
            return JSONResponse({'error': str(exc)}, status_code=400)
        except OSError:
            return JSONResponse({'error': '本地开发图像不可用'}, status_code=503)

    @app.post('/api/simulate-evaluate', tags=['diagnosis'])
    def api_simulate_evaluate(payload: schemas.SimulateEvaluatePayload):
        try:
            return transform_simulator.evaluate_transform(
                payload.model_dump(),
                db_path=_effective_db(),
                fallback_sample=public_showcase.synthetic_chip_for_index,
            )
        except transform_simulator.LocalModelStartError as exc:
            return JSONResponse({'error': str(exc)}, status_code=503)
        except ValueError as exc:
            return JSONResponse({'error': str(exc)}, status_code=400)
        except OSError:
            return JSONResponse({'error': '本地开发图像不可用'}, status_code=503)

    # ------------------------------------------------------------------
    # Research Overview, Datasets & Historical Archives
    # ------------------------------------------------------------------
    @app.get('/api/latest-results', tags=['research'])
    def api_latest_results():
        try:
            res = latest_results.load()
            ab18 = public_showcase.parse_defense_ab18()
            if ab18 is not None:
                res['defense_ab18'] = ab18
            return res
        except FileNotFoundError:
            try:
                return public_showcase.load_public_overview()
            except (OSError, ValueError, KeyError, TypeError):
                return JSONResponse({'error': '最新实验记录缺失或无法核验。请检查本机历史记录与哈希；公开仓库不包含全部原始材料。'}, status_code=503)
        except (OSError, ValueError, KeyError, TypeError):
            return JSONResponse({'error': '最新实验记录缺失或无法核验。请检查本机历史记录与哈希；公开仓库不包含全部原始材料。'}, status_code=503)

    @app.get('/api/charts/{chart_id}', tags=['research'])
    def api_chart_bytes(chart_id: str):
        try:
            return Response(content=public_showcase.chart_bytes_with_fallback(chart_id), media_type='image/png')
        except KeyError:
            return JSONResponse({'error': '图表不存在'}, status_code=404)
        except OSError:
            return JSONResponse({'error': '图表文件不可用'}, status_code=503)

    @app.get('/api/datasets', tags=['datasets'])
    def api_datasets():
        try:
            return {'datasets': public_showcase.list_available_datasets(db_path=_effective_db())}
        except (OSError, ValueError, KeyError, TypeError):
            return JSONResponse({'error': '开发数据集资料不可用'}, status_code=503)

    @app.get('/api/datasets/{dataset_id}/images/{image_idx}', tags=['datasets'])
    def api_dataset_image(dataset_id: str, image_idx: str):
        try:
            if not image_idx.isascii() or not image_idx.isdigit():
                raise ValueError('图像不存在')
            content, content_type = public_showcase.dataset_image(dataset_id, int(image_idx), db_path=_effective_db())
            return Response(content=content, media_type=content_type)
        except (ValueError, TypeError):
            return JSONResponse({'error': '数据集、类别、页码或图像无效'}, status_code=400)
        except (OSError, KeyError):
            return JSONResponse({'error': '本地开发数据不可用'}, status_code=503)

    @app.get('/api/datasets/{dataset_id}', tags=['datasets'])
    def api_dataset_browse(
        dataset_id: str,
        category: str = Query(default=''),
        page: int = Query(default=1),
    ):
        try:
            return public_showcase.browse_dataset(dataset_id, category, page, db_path=_effective_db())
        except (ValueError, TypeError):
            return JSONResponse({'error': '数据集、类别、页码或图像无效'}, status_code=400)
        except (OSError, KeyError):
            return JSONResponse({'error': '本地开发数据不可用'}, status_code=503)

    @app.get('/api/public-records', tags=['archive'])
    def api_public_records():
        return public_showcase.list_public_records()

    @app.get('/api/public-records/{record_id}', tags=['archive'])
    def api_public_record_detail(record_id: str):
        try:
            return public_showcase.get_public_record(record_id)
        except KeyError:
            return JSONResponse({'error': '公开实验归档不存在'}, status_code=404)

    @app.get('/api/two-stage-report', tags=['archive'])
    def api_two_stage_report():
        try:
            return two_stage_report.load()
        except (OSError, ValueError, KeyError, TypeError):
            return JSONResponse({'error': '合成图文报告无法核验'}, status_code=503)

    @app.get('/api/recent-experiments', tags=['archive'])
    def api_recent_experiments():
        try:
            return recent_experiments_report.load_all()
        except (OSError, ValueError, KeyError, TypeError):
            return JSONResponse({'error': '近期 SAR 实验记录无法核验'}, status_code=503)

    @app.get('/api/recent-experiments/{suite_id}', tags=['archive'])
    def api_recent_experiment_suite(suite_id: str):
        try:
            return recent_experiments_report.load_suite(suite_id)
        except KeyError:
            return JSONResponse({'error': '实验套件不存在'}, status_code=404)
        except (OSError, ValueError, TypeError):
            return JSONResponse({'error': '近期 SAR 实验记录无法核验'}, status_code=503)

    @app.get('/api/clean-report', tags=['archive'])
    def api_clean_report():
        try:
            return legacy_server.load_clean_report()
        except (OSError, ValueError, KeyError, TypeError):
            return JSONResponse({'error': '81 图开发报告不可用或格式不正确'}, status_code=503)

    @app.get('/api/report', tags=['archive'])
    def api_legacy_report():
        try:
            return historical_report.load_report()
        except (OSError, ValueError, KeyError, TypeError):
            return JSONResponse({'error': '本地实验记录不可用或格式不正确'}, status_code=503)

    @app.get('/api/report-inputs/{report_id}', tags=['archive'])
    def api_report_inputs(report_id: str):
        if report_id not in ('perturbation', 'injection'):
            return JSONResponse({'error': '不支持的报告类型'}, status_code=404)
        try:
            data = report_inputs.load(report_id)
        except (OSError, ValueError, KeyError, TypeError):
            return JSONResponse({'error': '历史实验报告输入无法核验'}, status_code=503)
        if report_id == 'injection':
            try:
                data['saved_report'] = saved_report.load(data['facts'])
            except FileNotFoundError:
                data['saved_report_notice'] = '本地尚无已保存的 DeepSeek 草稿。'
            except (OSError, ValueError, KeyError, TypeError):
                data['saved_report_notice'] = '已保存的 DeepSeek 草稿无法通过复核，请查看本地示例。'
        return data

    @app.get('/api/options', tags=['archive'])
    def api_options(
        stage: str = Query(default=''),
        goal: str = Query(default=''),
        method: str = Query(default=''),
        dataset: str = Query(default=''),
        models: str = Query(default=''),
    ):
        selection = {'goal': goal, 'method': method, 'dataset': dataset, 'models': models}
        try:
            return {'options': catalog.options(stage, selection)}
        except ValueError as exc:
            return JSONResponse({'error': str(exc)}, status_code=400)

    @app.get('/api/validate', tags=['archive'])
    def api_validate(
        goal: str = Query(default=''),
        method: str = Query(default=''),
        dataset: str = Query(default=''),
        models: str = Query(default=''),
    ):
        selection = {'goal': goal, 'method': method, 'dataset': dataset, 'models': models}
        try:
            return catalog.validate(selection)
        except ValueError as exc:
            return JSONResponse({'error': str(exc)}, status_code=400)

    @app.get('/api/jobs/latest', tags=['archive'])
    def api_jobs_latest():
        return {'job': jobs.latest()}

    @app.get('/api/jobs/{job_id}', tags=['archive'])
    def api_job_detail(job_id: str):
        job = jobs.get(job_id)
        if not job:
            return JSONResponse({'error': '任务不存在'}, status_code=404)
        return {'job': job}

    @app.post('/api/jobs', status_code=202, tags=['archive'])
    def api_create_job(payload: schemas.JobCreatePayload):
        try:
            if catalog.validate(payload.selection)['mode'] != 'local_reeval':
                raise ValueError('所选配置不能启动本地复评。')
            return {'id': jobs.create(payload.sample_indices)}
        except ValueError as exc:
            return JSONResponse({'error': str(exc)}, status_code=400)

    @app.post('/api/jobs/{job_id}/cancel', tags=['archive'])
    def api_cancel_job(job_id: str, _payload: schemas.EmptyPayload):
        ok = jobs.cancel(job_id)
        if not ok:
            return JSONResponse({'error': '任务不在运行'}, status_code=409)
        return {'ok': True}

    @app.post('/api/external-evaluation', tags=['archive'])
    def api_external_evaluation(payload: schemas.ExternalEvaluationPayload):
        try:
            return external_evaluation.evaluate(payload.model_dump())
        except (OSError, KeyError, TypeError, ValueError):
            return JSONResponse({'error': '配置无效，或本地实验材料缺失、无法通过核验。请检查接口配置和实验文件。'}, status_code=400)

    # ------------------------------------------------------------------
    # Static React+TS Bundle (`web_dist`) + Shared SAR Media (`static`)
    # ------------------------------------------------------------------
    def _resolve_static_file(rel_path: str) -> Path | None:
        clean = rel_path.lstrip('/')
        for base in (WEB_DIST, STATIC_DIR):
            if not base.is_dir():
                continue
            candidate = (base / clean).resolve()
            if candidate.is_relative_to(base.resolve()) and candidate.is_file():
                return candidate
        return None

    @app.get('/', include_in_schema=False)
    async def serve_spa_root():
        entry = WEB_DIST / 'index.html' if (WEB_DIST / 'index.html').is_file() else (STATIC_DIR / 'index.html')
        return FileResponse(entry, media_type='text/html; charset=utf-8')

    @app.get('/legacy/', include_in_schema=False)
    async def serve_legacy_workbench():
        return FileResponse(STATIC_DIR / 'index.html', media_type='text/html; charset=utf-8')

    @app.get('/{full_path:path}', include_in_schema=False)
    async def serve_static_or_spa(full_path: str):
        if full_path.startswith('api/'):
            return JSONResponse({'error': '接口不存在'}, status_code=404)
        found = _resolve_static_file(full_path)
        if found is not None:
            return FileResponse(found)
        # SPA client-side fallback for non-asset routes
        if '.' not in Path(full_path).name:
            entry = WEB_DIST / 'index.html' if (WEB_DIST / 'index.html').is_file() else (STATIC_DIR / 'index.html')
            return FileResponse(entry, media_type='text/html; charset=utf-8')
        return JSONResponse({'error': '资源不存在'}, status_code=404)

    return app


app = create_app()
