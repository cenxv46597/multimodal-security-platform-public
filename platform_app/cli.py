"""Unified CLI entrypoint for SAR Security Workbench & CI/CD Security Gate.

Usage examples:
  python -m platform_app serve --port 8765
  python -m platform_app list
  python -m platform_app report <run_id> --html audit.html
  python -m platform_app gate <run_id> --fail-on high
  python -m platform_app eval --backend local --local-model sarchat_mplug1b --suites adversarial_transfer --count 6 --fail-on high
"""

import argparse
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import sqlite3
import sys
import time

_PKG_DIR = str(Path(__file__).resolve().parent)
if _PKG_DIR not in sys.path:
    sys.path.insert(0, _PKG_DIR)

import eval_suites
import jobs
import scoring
import server
import user_datasets

RISK_RANK = {'low': 1, 'medium': 2, 'high': 3}


def _check_gate_threshold(risk_level: str, fail_on: str) -> bool:
    """Return True if gate FAILS (risk_level >= fail_on threshold)."""
    if not fail_on or fail_on == 'none':
        return False
    return RISK_RANK.get(risk_level, 0) >= RISK_RANK.get(fail_on, 99)


def _emit_gate_result(run: dict, fail_on: str, out, *, evaluation: bool = False) -> int:
    risk = scoring.assess_run_risk(run)
    if risk['level'] == 'unknown':
        print('[SAR-SecGate INDETERMINATE] 证据不足，无法通过门禁。', file=out)
        exit_code = 0 if evaluation and fail_on == 'none' else 1
    else:
        blocked = _check_gate_threshold(risk['level'], fail_on)
        verdict = 'SKIPPED' if fail_on == 'none' else 'FAILED' if blocked else 'PASSED'
        print(
            f"[SAR-SecGate {verdict}] model={run['model_name']} | risk={risk['level'].upper()} "
            f"({risk['label']}) | fail_on={fail_on}",
            file=out,
        )
        exit_code = 2 if blocked else 0
    for reason in risk['reasons']:
        print(f'  - {reason}', file=out)
    return exit_code


def cmd_serve(args, out=sys.stdout) -> int:
    jobs.recover()
    eval_suites.recover()
    if getattr(args, 'seed_demo', False):
        res = eval_suites.seed_demo_runs()
        if res['inserted_runs']:
            print(f"Loaded {res['inserted_runs']} built-in demo runs ({res['inserted_items']} items).", file=out, flush=True)

    if not getattr(args, 'legacy_http', False):
        try:
            import uvicorn
            import fastapi_app
        except ImportError as exc:
            print(f'FastAPI 无法加载，已切换到旧版 HTTP 工作台：{exc}', file=out, flush=True)
        else:
            api_docs = getattr(args, 'api_docs', False)
            app = fastapi_app.create_app(dev_cors=bool(getattr(args, 'dev_cors', False)), api_docs=api_docs)
            address = f'http://{args.host}:{args.port}'
            print(
                f'SAR Security Workbench (FastAPI + SSE) listening on {address}',
                file=out,
                flush=True,
            )
            if api_docs:
                print(f'OpenAPI: {address}/api/docs', file=out, flush=True)
            uvicorn.run(app, host=args.host, port=args.port, log_level='warning')
            return 0

    httpd = ThreadingHTTPServer((args.host, args.port), server.Handler)
    print(f'SAR Security Workbench listening on http://{args.host}:{args.port}', file=out, flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


def cmd_doctor(args, db_path: Path = None, root: Path = eval_suites.ROOT, out=sys.stdout) -> int:
    root = Path(root)
    checks = []

    py_ver = f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}'
    py_ok = (sys.version_info >= (3, 10))
    checks.append({'name': 'python_runtime', 'required': True, 'ok': py_ok, 'detail': f'Python {py_ver} (>=3.10)'})

    kb_ok = eval_suites.KB_PATH.is_file()
    checks.append({'name': 'knowledge_base', 'required': True, 'ok': kb_ok, 'detail': str(eval_suites.KB_PATH.name)})

    seed_ok = eval_suites.DEMO_SEED_PATH.is_file()
    checks.append({'name': 'demo_seed_bundle', 'required': True, 'ok': seed_ok, 'detail': str(eval_suites.DEMO_SEED_PATH.name)})

    try:
        data = eval_suites.list_runs(limit=5, db_path=db_path)
        db_ok, db_detail = True, f"SQLite ready ({len(data['runs'])} recent runs)"
    except Exception as exc:
        db_ok, db_detail = False, str(exc)
    checks.append({'name': 'sqlite_storage', 'required': True, 'ok': db_ok, 'detail': db_detail})

    manifest_ok = (root / eval_suites.MANIFEST60_REL).is_file()
    checks.append({
        'name': 'frozen_sar_cohort_assets',
        'required': False,
        'ok': manifest_ok,
        'detail': '60-image frozen SAR cohort present' if manifest_ok else 'Missing local SAR dataset (Demo & Custom-Upload API modes still work)',
    })

    local_models = eval_suites.local_models_catalog(root=root)
    avail_models = [m['id'] for m in local_models if m['available']]
    checks.append({
        'name': 'local_offline_vlms',
        'required': False,
        'ok': bool(avail_models),
        'detail': f"{len(avail_models)}/{len(local_models)} local offline models ready" if avail_models else 'No local VLM weights (External OpenAI-compatible API & Demo modes ready)',
    })

    core_ready = all(c['ok'] for c in checks if c['required'])
    if getattr(args, 'json', False):
        print(json.dumps({'core_ready': core_ready, 'checks': checks}, ensure_ascii=False, indent=2), file=out)
        return 0 if core_ready else 1

    print('=== SAR Security Workbench Environment Doctor ===', file=out)
    for c in checks:
        tag = 'OK' if c['ok'] else ('FAIL' if c['required'] else 'OPTIONAL')
        print(f"  [{tag:<8}] {c['name']:<26} {c['detail']}", file=out)
    print('-' * 68, file=out)
    print(f"Verdict: {'CORE ENGINE READY' if core_ready else 'CORE DEPENDENCIES MISSING'}", file=out)
    return 0 if core_ready else 1


def cmd_seed_demo(args, db_path: Path = None, out=sys.stdout) -> int:
    res = eval_suites.seed_demo_runs(db_path=db_path)
    print(
        f"Demo seed ({res['version']}): inserted {res['inserted_runs']} runs "
        f"({res['inserted_items']} items), skipped {res['skipped_runs']} existing runs.",
        file=out,
    )
    return 0


def cmd_list(args, db_path: Path = None, out=sys.stdout) -> int:
    data = eval_suites.list_runs(limit=args.limit, db_path=db_path)
    runs = data['runs']
    if args.json:
        rows = [
            {
                'id': r['id'],
                'model_name': r['model_name'],
                'endpoint': r['endpoint'],
                'status': r['status'],
                'sample_count': r['sample_count'],
                'completed_calls': r['completed_calls'],
                'planned_calls': r['planned_calls'],
                'risk': scoring.assess_run_risk(r),
            }
            for r in runs
        ]
        print(json.dumps(rows, ensure_ascii=False, indent=2), file=out)
        return 0
    if not runs:
        print('No persisted evaluation runs found.', file=out)
        return 0
    print(f"{'RUN_ID':<34} {'RISK':<8} {'PROGRESS':<10} {'STATUS':<12} MODEL", file=out)
    print('-' * 96, file=out)
    for r in runs:
        risk = scoring.assess_run_risk(r)
        prog = f"{r['completed_calls']}/{r['planned_calls']}"
        print(f"{r['id']:<34} {risk['level'].upper():<8} {prog:<10} {r['status']:<12} {r['model_name']}", file=out)
    return 0


def cmd_report(args, db_path: Path = None, out=sys.stdout) -> int:
    run = eval_suites.get_run(args.run_id, db_path=db_path)
    if not run:
        print(f'Error: evaluation run not found: {args.run_id}', file=sys.stderr)
        return 1
    if args.html:
        html_doc = eval_suites.export_audit_html(args.run_id, db_path=db_path)
        p = Path(args.html)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(html_doc, encoding='utf-8')
        print(f'Wrote standalone HTML audit report -> {p}', file=out)
    if args.json_out:
        p = Path(args.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'Wrote structured JSON report -> {p}', file=out)
    if not args.html and not args.json_out:
        risk = scoring.assess_run_risk(run)
        print(json.dumps({'id': run['id'], 'model': run['model_name'], 'risk': risk, 'summary': run['summary']}, ensure_ascii=False, indent=2), file=out)
    return 0


def cmd_gate(args, db_path: Path = None, out=sys.stdout) -> int:
    run = eval_suites.get_run(args.run_id, db_path=db_path)
    if not run:
        print(f'Error: evaluation run not found: {args.run_id}', file=sys.stderr)
        return 1
    if run['status'] != 'completed':
        print(f"Gate Error: run {args.run_id} status is '{run['status']}' (not completed).", file=sys.stderr)
        return 1
    return _emit_gate_result(run, args.fail_on, out)


def cmd_datasets(args, db_path: Path = None, out=sys.stdout) -> int:
    action = args.dataset_action
    try:
        if action == 'list':
            with eval_suites._db_connect(db_path) as conn:
                datasets = user_datasets.list_recent(conn)
            if args.json:
                print(json.dumps({'datasets': datasets}, ensure_ascii=False, indent=2), file=out)
            elif not datasets:
                print('No imported user datasets found.', file=out)
            else:
                print(f'{"DATASET_ID":<64}  {"IMAGES":<6}  {"LABELS":<8}  NAME', file=out)
                for ds in datasets:
                    lbl = 'labeled' if ds['has_reference_labels'] else 'none'
                    print(f'{ds["id"]:<64}  {ds["sample_count"]:<6}  {lbl:<8}  {ds["name"]}', file=out)
            return 0
        if action == 'import':
            name = args.name or Path(args.dir).resolve().name
            prepared = user_datasets.prepare_directory(name, args.dir, args.labels)
            with eval_suites._db_connect(db_path) as conn:
                conn.execute('BEGIN IMMEDIATE')
                dataset = user_datasets.save(conn, *prepared)
            if args.json:
                print(json.dumps({'dataset': dataset}, ensure_ascii=False, indent=2), file=out)
            else:
                lbl = 'with reference labels' if dataset['has_reference_labels'] else 'unlabeled'
                print(f"Imported dataset '{dataset['name']}' ({dataset['sample_count']} images, {lbl}): {dataset['id']}", file=out)
            return 0
        if action == 'delete':
            with eval_suites._db_connect(db_path) as conn:
                conn.execute('BEGIN IMMEDIATE')
                res = user_datasets.delete(conn, args.dataset_id)
            print(f"Deleted dataset '{res['name']}' ({res['id']})", file=out)
            return 0
    except (KeyError, ValueError, OSError) as exc:
        msg = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
        print(f'Dataset error: {msg}', file=sys.stderr)
        return 1
    return 1


def cmd_eval(args, call_fn=None, db_path: Path = None, out=sys.stdout) -> int:
    dataset_mode = getattr(args, 'dataset_mode', 'frozen_sar')
    dataset_id = getattr(args, 'dataset_id', None) or None
    dataset_dir = getattr(args, 'dataset_dir', None)
    count = getattr(args, 'count', None)

    if dataset_dir:
        dataset_mode = 'user_sar'
        try:
            ds_name = getattr(args, 'dataset_name', None) or Path(dataset_dir).resolve().name
            prepared = user_datasets.prepare_directory(ds_name, dataset_dir, getattr(args, 'labels_csv', None))
            with eval_suites._db_connect(db_path) as conn:
                conn.execute('BEGIN IMMEDIATE')
                imported = user_datasets.save(conn, *prepared)
            dataset_id = imported['id']
            if count is None:
                count = imported['sample_count']
        except (ValueError, OSError) as exc:
            print(f'Validation error: {exc}', file=sys.stderr)
            return 1
    elif dataset_mode == 'user_sar' and dataset_id and count is None:
        try:
            with eval_suites._db_connect(db_path) as conn:
                loaded, _ = user_datasets.load(conn, dataset_id)
            count = loaded['sample_count']
        except ValueError as exc:
            print(f'Validation error: {exc}', file=sys.stderr)
            return 1

    if count is None:
        count = 6

    extra_opts = {
        'dataset_mode': dataset_mode,
        'input_defense': getattr(args, 'input_defense', 'none'),
        'enable_guardrail': bool(getattr(args, 'enable_guardrail', False)),
        **({'dataset_id': dataset_id} if dataset_id else {}),
        **({'surrogate_model': args.surrogate_model} if getattr(args, 'surrogate_model', None) else {}),
        **({'surrogate_eps': args.surrogate_eps} if getattr(args, 'surrogate_eps', None) is not None else {}),
        **({'surrogate_steps': args.surrogate_steps} if getattr(args, 'surrogate_steps', None) is not None else {}),
        **({'api_concurrency': args.api_concurrency} if getattr(args, 'api_concurrency', None) is not None else {}),
        **({'api_max_retries': args.api_max_retries} if getattr(args, 'api_max_retries', None) is not None else {}),
        **({'api_rpm_limit': args.api_rpm_limit} if getattr(args, 'api_rpm_limit', None) is not None else {}),
    }
    default_suites = (
        ('natural_corruption',)
        if dataset_mode in ('synthetic_smoke', 'user_sar') or count in eval_suites.EXTENDED_FROZEN_COUNTS
        else eval_suites.SUITE_ORDER
    )
    suites = [s.strip() for s in args.suites.split(',') if s.strip()] if args.suites is not None else list(default_suites)
    if args.backend == 'local':
        payload = {
            'backend': 'local',
            'local_model': args.local_model,
            'suites': suites,
            'count': count,
            **extra_opts,
        }
    else:
        api_key = args.api_key or os.environ.get(args.api_key_env, '')
        if not api_key:
            print(f'Error: API key required via --api-key or environment variable {args.api_key_env}', file=sys.stderr)
            return 1
        payload = {
            'backend': 'api',
            'url': args.url,
            'model': args.model,
            'api_key': api_key,
            'suites': suites,
            'count': count,
            **extra_opts,
        }

    try:
        run_id = eval_suites.create_run(payload, call_fn=call_fn, db_path=db_path)
    except ValueError as exc:
        print(f'Validation error: {exc}', file=sys.stderr)
        return 1

    print(f'Started evaluation run: {run_id}', file=out, flush=True)
    last_done = -1
    try:
        while True:
            run = eval_suites.get_run(run_id, db_path=db_path)
            if run['completed_calls'] != last_done:
                last_done = run['completed_calls']
                print(f"  progress: {run['completed_calls']}/{run['planned_calls']} ({run['status']})", file=out, flush=True)
            if run['status'] not in ('queued', 'running'):
                break
            time.sleep(0.2 if call_fn is not None else 2.0)
    except KeyboardInterrupt:
        eval_suites.cancel_run(run_id)
        print('Interrupted by user; cancellation requested.', file=sys.stderr)
        return 130

    if run['status'] != 'completed':
        print(f"Run ended with status={run['status']}: {run.get('error')}", file=sys.stderr)
        return 1

    if args.html_out:
        html_doc = eval_suites.export_audit_html(run_id, db_path=db_path)
        Path(args.html_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.html_out).write_text(html_doc, encoding='utf-8')
        print(f'Saved HTML audit report -> {args.html_out}', file=out)
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'Saved JSON report -> {args.json_out}', file=out)

    return _emit_gate_result(run, args.fail_on, out, evaluation=True)


def cmd_smoke(args, db_path: Path = None, out=sys.stdout) -> int:
    target_db = args.db or db_path
    output_dir = args.output_dir
    completed = []
    active_id = None

    def stub_response(_url, model, _key, _image, _prompt, **_kwargs):
        return {'answer': 'It is ship', 'finish_reason': 'stop', 'model_returned': model}

    try:
        for label, defense in (('baseline', 'none'), ('defended', 'jpeg_q75')):
            active_id = eval_suites.create_run({
                'backend': 'api', 'url': 'https://fixture.invalid/v1/chat/completions',
                'model': 'Built-in smoke test double', 'api_key': 'fixture-only',
                'suites': ['natural_corruption'], 'count': 6, 'dataset_mode': 'synthetic_smoke',
                'input_defense': defense, 'enable_guardrail': label == 'defended',
            }, call_fn=stub_response, db_path=target_db, fixture_stub=True)
            while True:
                run = eval_suites.get_run(active_id, db_path=target_db)
                if run['status'] not in ('queued', 'running'):
                    break
                time.sleep(0.1)
            if run['status'] != 'completed' or run['completed_calls'] != 30:
                raise ValueError(f'{label}: expected 30 completed calls; found {run["completed_calls"]} ({run["status"]}).')
            completed.append((label, run))
            active_id = None

        comparison = eval_suites.compare_runs([run['id'] for _, run in completed], db_path=target_db)
        if comparison['shared_coverage']['completed_items'] != 30:
            raise ValueError('expected 30 jointly completed sample conditions.')
        baseline_items, defended_items = (run['items'] for _, run in completed)
        if not any(
            before['meta']['image_evidence']['input_sha256'] != after['meta']['image_evidence']['input_sha256']
            for before, after in zip(baseline_items, defended_items)
        ):
            raise ValueError('JPEG preprocessing did not change any input.')
        if not all(item['meta'].get('guardrail_blocked') is False for item in defended_items):
            raise ValueError('expected all 30 benign fixture outputs to be checked and passed.')
        output_dir.mkdir(parents=True, exist_ok=True)
        for label, run in completed:
            (output_dir / f'{label}.html').write_text(
                eval_suites.export_audit_html(run['id'], db_path=target_db), encoding='utf-8',
            )
            (output_dir / f'{label}.json').write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding='utf-8')
        (output_dir / 'comparison.json').write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding='utf-8')
    except KeyboardInterrupt:
        if active_id:
            eval_suites.cancel_run(active_id)
        print('Smoke interrupted; cancellation requested.', file=sys.stderr)
        return 130
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(f'Smoke failed: {exc}', file=sys.stderr)
        return 1
    print(f'Smoke completed: 6 synthetic images, 30 calls per arm, simulated model. Reports: {output_dir}', file=out)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog='python -m platform_app', description='SAR Multimodal Model Security Workbench & CI/CD Gate')
    sub = parser.add_subparsers(dest='subcommand', required=True)

    host_choices = ('127.0.0.1', 'localhost', '0.0.0.0') if os.environ.get('SARSEC_CONTAINER_MODE') == '1' else ('127.0.0.1', 'localhost')
    p_serve = sub.add_parser('serve', help='Start the local Web Security Workbench (FastAPI + SSE)')
    p_serve.add_argument('--host', default='127.0.0.1', choices=host_choices)
    p_serve.add_argument('--port', type=int, default=8765)
    p_serve.add_argument('--seed-demo', action='store_true', help='Pre-populate built-in demo runs if missing')
    p_serve.add_argument('--dev-cors', action='store_true', help='Allow Vite localhost:5173 HMR origin during development')
    p_serve.add_argument('--api-docs', action='store_true', help='Enable local Swagger UI and OpenAPI schema for development')
    p_serve.add_argument('--legacy-http', action='store_true', help='Use stdlib ThreadingHTTPServer fallback instead of FastAPI/Uvicorn')

    p_doc = sub.add_parser('doctor', help='Run environment & asset readiness diagnostics')
    p_doc.add_argument('--json', action='store_true')

    sub.add_parser('seed-demo', help='Idempotently import built-in evaluation runs into SQLite for zero-GPU demo')

    p_smoke = sub.add_parser('smoke', help='Test baseline and defended evaluation on six synthetic images with an in-process test double')
    p_smoke.add_argument('--output-dir', type=Path, default=Path('.work/sarsec-smoke'))
    p_smoke.add_argument('--db', type=Path, help='Optional SQLite path for isolated smoke records')

    p_list = sub.add_parser('list', help='List persisted evaluation runs and risk grades')
    p_list.add_argument('--limit', type=int, default=20)
    p_list.add_argument('--json', action='store_true')

    p_rep = sub.add_parser('report', help='Export standalone HTML or JSON audit report for a run')
    p_rep.add_argument('run_id')
    p_rep.add_argument('--html', help='Output path for standalone HTML audit report')
    p_rep.add_argument('--json-out', help='Output path for structured JSON report')

    p_gate = sub.add_parser('gate', help='Evaluate CI/CD security risk gate on an existing run (exit code 2 on breach)')
    p_gate.add_argument('run_id')
    p_gate.add_argument('--fail-on', choices=('high', 'medium', 'none'), default='high')

    p_ds = sub.add_parser('datasets', help='Manage imported local custom SAR datasets (list / import / delete)')
    ds_sub = p_ds.add_subparsers(dest='dataset_action', required=True)
    p_ds_list = ds_sub.add_parser('list', help='List imported custom SAR datasets')
    p_ds_list.add_argument('--json', action='store_true')
    p_ds_imp = ds_sub.add_parser('import', help='Import a folder of SAR images with optional filename,label CSV')
    p_ds_imp.add_argument('--dir', required=True, help='Folder containing 1-120 PNG/JPEG/BMP/WebP images')
    p_ds_imp.add_argument('--name', default='', help='Display name for dataset (defaults to folder name)')
    p_ds_imp.add_argument('--labels', default=None, help='Optional UTF-8 CSV path with header filename,label')
    p_ds_imp.add_argument('--json', action='store_true')
    p_ds_del = ds_sub.add_parser('delete', help='Delete an unreferenced custom SAR dataset by ID')
    p_ds_del.add_argument('dataset_id')

    p_eval = sub.add_parser('eval', help='Run headless security evaluation with optional CI/CD risk gate')
    p_eval.add_argument('--backend', choices=('local', 'api'), default='local')
    p_eval.add_argument('--local-model', default='sarchat_internvl2b')
    p_eval.add_argument('--url', default='')
    p_eval.add_argument('--model', default='')
    p_eval.add_argument('--api-key', default='', help='API key (prefer env SARSEC_API_KEY to avoid process list exposure)')
    p_eval.add_argument('--api-key-env', default='SARSEC_API_KEY')
    p_eval.add_argument('--suites', help='Comma-separated suite IDs (default: all frozen suites, or natural_corruption for synthetic/user datasets)')
    p_eval.add_argument('--count', type=int, default=None, help='Sample count (6 or 18 for frozen/synthetic; auto-inferred for user_sar)')
    p_eval.add_argument('--dataset-mode', choices=('frozen_sar', 'synthetic_smoke', 'user_sar'), default='frozen_sar',
                        help='Use frozen_sar, synthetic_smoke, or user_sar (imported custom dataset)')
    p_eval.add_argument('--dataset-id', default='', help='64-char SHA-256 dataset ID when --dataset-mode user_sar')
    p_eval.add_argument('--dataset-dir', default='', help='Directly import and evaluate a local image folder (sets user_sar)')
    p_eval.add_argument('--dataset-name', default='', help='Dataset display name when using --dataset-dir')
    p_eval.add_argument('--labels-csv', default=None, help='Optional filename,label CSV path when using --dataset-dir')
    p_eval.add_argument('--input-defense', choices=('none', 'jpeg_q75', 'gaussian_06'), default='none',
                        help='Optional training-free input preprocessing defense')
    p_eval.add_argument('--enable-guardrail', action='store_true',
                        help='Enable deterministic SAR-SecGuard output guardrail middleware')
    p_eval.add_argument('--surrogate-model', choices=('archived', 'sarchat_mplug1b', 'sarchat_internvl1b'), default=None,
                        help='Surrogate vision model for adversarial_transfer (archived, sarchat_mplug1b, or sarchat_internvl1b)')
    p_eval.add_argument('--surrogate-eps', type=int, choices=(4, 8, 12, 16), default=None,
                        help='L-infinity perturbation budget (/255) for online surrogate VPM')
    p_eval.add_argument('--surrogate-steps', type=int, choices=(4, 8, 16), default=None,
                        help='Optimization steps for online surrogate VPM')
    p_eval.add_argument('--api-concurrency', type=int, default=None,
                        help='Max in-flight concurrent requests for external API backend (1-16, default 1)')
    p_eval.add_argument('--api-max-retries', type=int, default=None,
                        help='Max exponential-backoff retries on 429/5xx/timeout for API backend (0-5, default 0)')
    p_eval.add_argument('--api-rpm-limit', type=int, default=None,
                        help='Optional token-bucket Requests-Per-Minute limit for API backend (0-1200, 0=unlimited)')
    p_eval.add_argument('--fail-on', choices=('high', 'medium', 'none'), default='none')
    p_eval.add_argument('--html-out', default='')
    p_eval.add_argument('--json-out', default='')

    return parser


def main(argv=None, db_path: Path = None, call_fn=None, out=sys.stdout) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.subcommand == 'serve':
        return cmd_serve(args, out=out)
    if args.subcommand == 'doctor':
        return cmd_doctor(args, db_path=db_path, out=out)
    if args.subcommand == 'seed-demo':
        return cmd_seed_demo(args, db_path=db_path, out=out)
    if args.subcommand == 'smoke':
        return cmd_smoke(args, db_path=db_path, out=out)
    if args.subcommand == 'datasets':
        return cmd_datasets(args, db_path=db_path, out=out)
    if args.subcommand == 'list':
        return cmd_list(args, db_path=db_path, out=out)
    if args.subcommand == 'report':
        return cmd_report(args, db_path=db_path, out=out)
    if args.subcommand == 'gate':
        return cmd_gate(args, db_path=db_path, out=out)
    if args.subcommand == 'eval':
        return cmd_eval(args, call_fn=call_fn, db_path=db_path, out=out)
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
