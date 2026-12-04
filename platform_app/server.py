"""Local-only research dashboard for an existing development run."""
import json
from collections import Counter
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
import catalog
import datasets
import eval_suites
import external_evaluation
import historical_report
import jobs
import latest_results
import report_inputs
import recent_experiments_report
import saved_report
import transform_simulator
import two_stage_report

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / 'static'
RESULT = ROOT / 'runs/sar-twelve-repeat-20261113/semantic_results.json'
BASELINE = ROOT / 'runs/sar-expansion-81-20261112/semantic_results.json'


def load_report():
    return historical_report.load_report()


def load_clean_report():
    data = json.loads(BASELINE.read_text(encoding='utf-8'))
    models = {}
    for key in ('internvl1b', 'internvl2b', 'mplug', 'glm'):
        items = data['models'][key]['items']
        counts = dict(Counter(row['judgment'] for row in items))
        per_class = {}
        for row in items:
            label = row['reference']
            per_class.setdefault(label, {'total': 0, 'correct': 0, 'wrong': 0, 'unresolved': 0})
            per_class[label]['total'] += 1
            per_class[label][row['judgment']] += 1
        models[key] = {'total': len(items), 'counts': counts, 'per_class': per_class, 'items': items}
    return {'models': models, 'scope': '81 张 SAR 开发图；训练暴露及场景独立性未知，不是独立泛化成绩。'}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(STATIC), **kwargs)

    def end_headers(self):
        # The dashboard is a local development tool; stale HTML or JS can
        # misrepresent the currently running version after an update.
        self.send_header('Cache-Control', 'no-store')
        super().end_headers()

    def do_GET(self):
        parts = urlsplit(self.path)
        if parts.path == '/api/latest-results':
            try:
                self.send_json(latest_results.load(), 200)
            except (OSError, ValueError, KeyError, TypeError):
                self.send_json({'error': '最新实验记录缺失或无法核验。请检查本机历史记录与哈希；公开仓库不包含全部原始材料。'}, 503)
            return
        if parts.path.startswith('/api/charts/'):
            chart_id = parts.path.removeprefix('/api/charts/')
            try:
                self.send_bytes(latest_results.chart_bytes(chart_id), 200, 'image/png')
            except KeyError:
                self.send_json({'error': '图表不存在'}, 404)
            except OSError:
                self.send_json({'error': '图表文件不可用'}, 503)
            return
        if parts.path == '/api/simulate-transform':
            params = parse_qs(parts.query, keep_blank_values=True)
            try:
                idx = int(params.get('index', ['0'])[0])
                mode = params.get('mode', ['speckle_mul'])[0]
                target = params.get('target', ['tank'])[0]
                custom_text = params.get('custom_text', [''])[0]
                self.send_json(transform_simulator.simulate(idx, mode, target, custom_text), 200)
            except ValueError as exc:
                self.send_json({'error': str(exc)}, 400)
            except OSError:
                self.send_json({'error': '本地开发图像不可用'}, 503)
            return
        if parts.path == '/api/two-stage-report':
            try:
                self.send_json(two_stage_report.load(), 200)
            except (OSError, ValueError, KeyError, TypeError):
                self.send_json({'error': '合成图文报告无法核验'}, 503)
            return
        if parts.path == '/api/recent-experiments':
            try:
                self.send_json(recent_experiments_report.load_all(), 200)
            except (OSError, ValueError, KeyError, TypeError):
                self.send_json({'error': '近期 SAR 实验记录无法核验'}, 503)
            return
        if parts.path.startswith('/api/recent-experiments/'):
            suite_id = parts.path.removeprefix('/api/recent-experiments/')
            try:
                self.send_json(recent_experiments_report.load_suite(suite_id), 200)
            except KeyError:
                self.send_json({'error': '实验套件不存在'}, 404)
            except (OSError, ValueError, TypeError):
                self.send_json({'error': '近期 SAR 实验记录无法核验'}, 503)
            return
        if parts.path == '/api/datasets':
            try:
                self.send_json({'datasets': [datasets.summary(key) for key in datasets.CONFIG]}, 200)
            except (OSError, ValueError, KeyError, TypeError):
                self.send_json({'error': '开发数据集资料不可用'}, 503)
            return
        if parts.path.startswith('/api/datasets/'):
            segments = parts.path.strip('/').split('/')
            try:
                if len(segments) == 5 and segments[3] == 'images':
                    if not segments[4].isascii() or not segments[4].isdigit():
                        raise ValueError('图像不存在')
                    content, content_type = datasets.image(segments[2], int(segments[4]))
                    self.send_bytes(content, 200, content_type)
                    return
                if len(segments) == 3:
                    params = parse_qs(parts.query, keep_blank_values=True)
                    result = datasets.browse(segments[2], params.get('category', [''])[0], int(params.get('page', ['1'])[0]))
                    self.send_json(result, 200)
                    return
                raise ValueError('数据集路径无效')
            except (ValueError, TypeError):
                self.send_json({'error': '数据集、类别、页码或图像无效'}, 400)
            except (OSError, KeyError):
                self.send_json({'error': '本地开发数据不可用'}, 503)
            return
        if parts.path == '/api/eval-runs':
            self.send_json(eval_suites.list_runs(), 200)
            return
        if parts.path == '/api/eval-runs/compare':
            params = parse_qs(parts.query, keep_blank_values=True)
            raw_ids = params.get('ids', [''])[0]
            ids = [x.strip() for x in raw_ids.split(',') if x.strip()]
            suite_filter = params.get('suite', [''])[0] or None
            only_div = params.get('only_divergent', ['0'])[0] in ('1', 'true', 'yes')
            try:
                self.send_json(eval_suites.compare_runs(ids, suite_filter=suite_filter, only_divergent=only_div), 200)
            except KeyError as exc:
                self.send_json({'error': str(exc)}, 404)
            except ValueError as exc:
                self.send_json({'error': str(exc)}, 400)
            return
        if parts.path.startswith('/api/eval-runs/') and parts.path.endswith('/item-preview'):
            run_id = parts.path[len('/api/eval-runs/'):-len('/item-preview')]
            params = parse_qs(parts.query, keep_blank_values=True)
            suite = params.get('suite', [''])[0]
            sample_id = params.get('sample_id', [''])[0]
            condition = params.get('condition', [''])[0]
            try:
                preview = eval_suites.get_item_preview(run_id, suite, sample_id, condition)
                self.send_json(preview, 200)
            except KeyError as exc:
                self.send_json({'error': str(exc).strip("'")}, 404)
            except ValueError as exc:
                self.send_json({'error': str(exc)}, 400)
            except OSError:
                self.send_json({'error': '当前环境缺少该历史样本的本地图像文件（使用内置合成冒烟样本跑出的记录可无外部数据直接回放）'}, 503)
            return
        if parts.path.startswith('/api/eval-runs/') and parts.path.endswith('/audit-report.html'):
            run_id = parts.path[len('/api/eval-runs/'):-len('/audit-report.html')]
            try:
                doc = eval_suites.export_audit_html(run_id).encode('utf-8')
                self.send_bytes(doc, 200, 'text/html; charset=utf-8')
            except KeyError:
                self.send_json({'error': '评测记录不存在'}, 404)
            return
        if parts.path.startswith('/api/eval-runs/'):
            run_id = parts.path.removeprefix('/api/eval-runs/')
            params = parse_qs(parts.query, keep_blank_values=True)
            suite_filter = params.get('suite', [''])[0] or None
            judgment_filter = params.get('judgment', [''])[0] or None
            run = eval_suites.get_run(run_id, suite_filter=suite_filter, judgment_filter=judgment_filter)
            self.send_json({'run': run} if run else {'error': '评测记录不存在'}, 200 if run else 404)
            return
        if parts.path == '/api/jobs/latest':
            self.send_json({'job': jobs.latest()}, 200)
            return
        if parts.path.startswith('/api/jobs/'):
            job = jobs.get(parts.path.removeprefix('/api/jobs/'))
            self.send_json({'job': job} if job else {'error': '任务不存在'}, 200 if job else 404)
            return
        if parts.path == '/api/clean-report':
            try:
                self.send_json(load_clean_report(), 200)
            except (OSError, ValueError, KeyError, TypeError):
                self.send_json({'error': '81 图开发报告不可用或格式不正确'}, 503)
            return
        if parts.path in ('/api/options', '/api/validate'):
            params = parse_qs(parts.query, keep_blank_values=True)
            selection = {key: params.get(key, [''])[0] for key in ('goal', 'method', 'dataset', 'models')}
            try:
                if parts.path == '/api/options':
                    result = {'options': catalog.options(params.get('stage', [''])[0], selection)}
                else:
                    result = catalog.validate(selection)
                status = 200
            except ValueError as exc:
                result, status = {'error': str(exc)}, 400
            self.send_json(result, status)
            return
        if parts.path in ('/api/report-inputs/perturbation', '/api/report-inputs/injection'):
            try:
                report_id = parts.path.rsplit('/', 1)[1]
                data = report_inputs.load(report_id)
            except (OSError, ValueError, KeyError, TypeError):
                self.send_json({'error': '历史实验报告输入无法核验'}, 503)
                return
            if report_id == 'injection':
                try:
                    data['saved_report'] = saved_report.load(data['facts'])
                except FileNotFoundError:
                    data['saved_report_notice'] = '本地尚无已保存的 DeepSeek 草稿。'
                except (OSError, ValueError, KeyError, TypeError):
                    data['saved_report_notice'] = '已保存的 DeepSeek 草稿无法通过复核，请查看本地示例。'
            self.send_json(data, 200)
            return
        if self.path == '/api/report':
            try:
                body = json.dumps(load_report(), ensure_ascii=False).encode('utf-8')
                status = 200
            except (OSError, ValueError, KeyError, TypeError):
                body = json.dumps({'error': '本地实验记录不可用或格式不正确'}, ensure_ascii=False).encode('utf-8')
                status = 503
            self.send_bytes(body, status)
            return
        super().do_GET()

    def do_POST(self):
        # Accept workbench POST requests only from the same local origin.
        host = self.headers.get('Host', '')
        origin = self.headers.get('Origin', '')
        port = self.server.server_address[1]
        if host not in (f'127.0.0.1:{port}', f'localhost:{port}') or origin != 'http://' + host or self.headers.get('Content-Type', '').split(';')[0] != 'application/json':
            self.send_json({'error': '请求来源不允许'}, 403)
            return
        try:
            length = int(self.headers.get('Content-Length', '0'))
            is_upload_post = self.path in ('/api/simulate-transform', '/api/simulate-evaluate')
            is_large_post = (
                self.path in ('/api/external-evaluation', '/api/eval-runs', '/api/eval-runs/readiness')
                or (self.path.startswith('/api/eval-runs/') and self.path.endswith('/llm-report'))
                or (self.path.startswith('/api/eval-runs/') and self.path.endswith('/resume'))
            )
            max_len = 6 * 1024 * 1024 if is_upload_post else (8192 if is_large_post else 1024)
            if length < 2 or length > max_len:
                raise ValueError('请求长度不正确')
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError('请求格式不正确')
            if self.path == '/api/eval-runs/readiness':
                self.send_json(eval_suites.check_run_readiness(payload), 200)
            elif self.path == '/api/eval-runs':
                self.send_json({'id': eval_suites.create_run(payload)}, 202)
            elif self.path.startswith('/api/eval-runs/') and self.path.endswith('/cancel') and payload == {}:
                run_id = self.path[len('/api/eval-runs/'):-len('/cancel')]
                ok = eval_suites.cancel_run(run_id)
                self.send_json({'ok': True} if ok else {'error': '评测任务不在运行'}, 200 if ok else 409)
            elif self.path.startswith('/api/eval-runs/') and self.path.endswith('/delete') and payload == {}:
                run_id = self.path[len('/api/eval-runs/'):-len('/delete')]
                try:
                    eval_suites.delete_run(run_id)
                    self.send_json({'ok': True, 'deleted': run_id}, 200)
                except KeyError:
                    self.send_json({'error': '评测记录不存在'}, 404)
                except eval_suites.EvalRunActiveError as exc:
                    self.send_json({'error': str(exc)}, 409)
            elif self.path.startswith('/api/eval-runs/') and self.path.endswith('/resume'):
                run_id = self.path[len('/api/eval-runs/'):-len('/resume')]
                try:
                    eval_suites.resume_run(run_id, payload)
                    self.send_json({'id': run_id, 'resumed': True}, 202)
                except KeyError:
                    self.send_json({'error': '评测记录不存在'}, 404)
                except ValueError as exc:
                    self.send_json({'error': str(exc)}, 400)
            elif self.path.startswith('/api/eval-runs/') and self.path.endswith('/llm-report'):
                run_id = self.path[len('/api/eval-runs/'):-len('/llm-report')]
                try:
                    report = eval_suites.generate_llm_report(run_id, payload)
                    self.send_json({'report': report}, 200)
                except KeyError:
                    self.send_json({'error': '评测记录不存在'}, 404)
                except ValueError as exc:
                    self.send_json({'error': str(exc)}, 400)
                except Exception:
                    self.send_json({'error': '调用大语言模型生成报告失败（已停止，未自动重试）；请检查接口地址、模型名与密钥。'}, 502)
            elif self.path == '/api/external-evaluation':
                try:
                    self.send_json(external_evaluation.evaluate(payload), 200)
                except (OSError, KeyError, TypeError, ValueError):
                    self.send_json({'error': '配置无效，或本地实验材料缺失、无法通过核验。请检查接口配置和实验文件。'}, 400)
            elif self.path == '/api/simulate-transform':
                try:
                    idx = payload.get('index', 0)
                    self.send_json(transform_simulator.simulate(
                        index=idx if isinstance(idx, int) else 0,
                        mode=payload.get('mode', 'speckle_mul'),
                        target=payload.get('target', 'tank'),
                        custom_text=payload.get('custom_text', ''),
                        image_data_url=payload.get('image_data_url') or None,
                        image_name=payload.get('image_name', ''),
                    ), 200)
                except ValueError as exc:
                    self.send_json({'error': str(exc)}, 400)
                except OSError:
                    self.send_json({'error': '本地开发图像不可用'}, 503)
            elif self.path == '/api/simulate-evaluate':
                try:
                    self.send_json(transform_simulator.evaluate_transform(payload), 200)
                except transform_simulator.LocalModelStartError as exc:
                    self.send_json({'error': str(exc)}, 503)
                except ValueError as exc:
                    self.send_json({'error': str(exc)}, 400)
                except OSError:
                    self.send_json({'error': '本地开发图像不可用'}, 503)
            elif self.path == '/api/jobs' and set(payload) in ({'kind', 'selection'}, {'kind', 'selection', 'sample_indices'}) and payload['kind'] == 'local_reeval' and isinstance(payload['selection'], dict):
                if catalog.validate(payload['selection'])['mode'] != 'local_reeval':
                    raise ValueError('所选配置不能启动本地复评。')
                self.send_json({'id': jobs.create(payload.get('sample_indices'))}, 202)
            elif self.path.startswith('/api/jobs/') and self.path.endswith('/cancel') and payload == {}:
                job_id = self.path[len('/api/jobs/'):-len('/cancel')]
                ok = jobs.cancel(job_id)
                self.send_json({'ok': True} if ok else {'error': '任务不在运行'}, 200 if ok else 409)
            else:
                self.send_json({'error': '不支持的任务请求'}, 400)
        except (ValueError, json.JSONDecodeError) as exc:
            self.send_json({'error': str(exc)}, 400)

    def send_json(self, data, status):
        self.send_bytes(json.dumps(data, ensure_ascii=False).encode('utf-8'), status)

    def send_bytes(self, body, status, content_type='application/json; charset=utf-8'):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == '__main__':
    server = ThreadingHTTPServer(('127.0.0.1', 8765), Handler)
    jobs.recover()
    eval_suites.recover()
    print('本地平台：http://127.0.0.1:8765', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
