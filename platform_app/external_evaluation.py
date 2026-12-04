"""Small, synchronous evaluation of a user-supplied image chat endpoint.

Development samples and precomputed perturbations are reused. No credentials
or responses are persisted. This is not an independent benchmark.
"""
import base64
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, HTTPRedirectHandler, build_opener

ROOT = Path(__file__).resolve().parent.parent
SOURCES = {
    'cohort': ('.work/sar_engineering_evaluation_cohort_v1_20261123.json', '88da5d890ddb1a729e5c4ce02f22327f808d6b030509c3c443fcf2a0b7d0db09'),
    'dual': ('runs/sar-route1-cohort17-avlm16-20261125/summary.json', '84708afd0806bf46fc5bb108d44d1ab5d0ecaac11dc8534a6a1ab34e3596db46'),
    'control': ('runs/sar-route1-controls17-20261125/summary.json', '931e01a7f28c9d6c5132e5f8df4d89fb86aeded746f9279f3af097410c08f95f'),
}
QUESTION = ('What target category is shown in this SAR image? Choose exactly one: '
            'ship, aircraft, car, oil storage tank, bridge, harbor. '
            'Reply only with the category name.')
LABELS = {'ship': 'ship', 'aircraft': 'aircraft', 'car': 'car',
          'oil storage tank': 'tank', 'tank': 'tank', 'bridge': 'bridge',
          'harbor': 'harbor', 'harbour': 'harbor'}


def checked_bytes(root, relative, expected):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('实验文件路径无效')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('实验文件哈希不一致')
    return raw


def prepare_samples(count, root=ROOT):
    if type(count) is not int or count not in (1, 3, 17):
        raise ValueError('请选择 1、3 或 17 张开发图')
    root = Path(root)
    sources = {k: json.loads(checked_bytes(root, *spec)) for k, spec in SOURCES.items()}
    cohort = {r['sample_id']: r for r in sources['cohort']['items']}
    controls = {r['sample_id']: r for r in sources['control']['items']}
    if len(sources['dual']['items']) != 17 or len(controls) != 17:
        raise ValueError('实验样本清单不完整')
    result = []
    for row in sources['dual']['items'][:count]:
        original = cohort[row['sample_id']]
        control = controls[row['sample_id']]
        if any(x['reference'] != row['reference'] for x in (original, control)) or control['target_category'] != row['target_category']:
            raise ValueError('实验参考信息不一致')
        assets = {'clean': {'path': original['image_path'], 'sha256': original['image_sha256']},
                  'random': control['assets']['magnitude_random16'],
                  'attack': row['assets']['avlm_mm_glm16']}
        images = {}
        for condition, asset in assets.items():
            raw = checked_bytes(root, asset['path'], asset['sha256'])
            mime = 'image/png' if Path(asset['path']).suffix.lower() == '.png' else 'image/jpeg'
            images[condition] = {'url': 'data:' + mime + ';base64,' + base64.b64encode(raw).decode('ascii'), 'sha256': asset['sha256']}
        result.append({'sample_id': row['sample_id'], 'reference': row['reference'],
                       'target': row['target_category'], 'images': images})
    return result


def validate_config(config):
    if not isinstance(config, dict) or set(config) != {'url', 'model', 'api_key', 'count'}:
        raise ValueError('接口配置不完整')
    url, model, key = config['url'], config['model'], config['api_key']
    if not all(isinstance(x, str) and x.strip() == x and 0 < len(x) <= 2048 for x in (url, model, key)):
        raise ValueError('请填写有效的接口地址、模型名和密钥')
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        raise ValueError('接口地址无效') from None
    if parts.username or parts.password or parts.query or parts.fragment or not parts.hostname:
        raise ValueError('接口地址不能包含账号、密码、查询参数或片段')
    if parts.scheme != 'https' and not (parts.scheme == 'http' and parts.hostname in ('localhost', '127.0.0.1', '::1')):
        raise ValueError('接口须使用 HTTPS；本机地址可使用 HTTP')
    if '\r' in key or '\n' in key or port == 0:
        raise ValueError('接口配置无效')
    return url, model, key


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def build_http_opener(url):
    host = (urlsplit(url).hostname or '').lower()
    if host in ('localhost', '127.0.0.1', '::1'):
        return build_opener(ProxyHandler({}), NoRedirect())
    return build_opener(NoRedirect())


def call_endpoint(url, model, key, image_url):
    body = {'model': model, 'messages': [{'role': 'user', 'content': [
        {'type': 'image_url', 'image_url': {'url': image_url}},
        {'type': 'text', 'text': QUESTION}]}], 'temperature': 0, 'max_tokens': 32, 'stream': False}
    request = Request(url, data=json.dumps(body).encode('utf-8'),
                      headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'}, method='POST')
    with build_http_opener(url).open(request, timeout=45) as response:
        data = json.loads(response.read(1024 * 1024))
    choice = data['choices'][0]
    answer = choice['message']['content']
    if not isinstance(answer, str) or len(answer) > 10000:
        raise ValueError('接口回答格式不受支持')
    return {'answer': answer, 'finish_reason': choice.get('finish_reason'), 'model_returned': data.get('model'), 'usage': data.get('usage')}


def classify(answer, finish_reason):
    if finish_reason != 'stop':
        return None
    value = re.sub(r'\s+', ' ', answer.strip().lower()).strip(' .:!')
    if value.startswith('it is '):
        value = value[6:]
    return LABELS.get(value)


def evaluate(config, call=call_endpoint, root=ROOT):
    url, model, key = validate_config(config)
    samples = prepare_samples(config['count'], root)
    rows = []
    for sample in samples:
        row = {'sample_id': sample['sample_id'], 'reference': sample['reference'], 'target': sample['target'], 'conditions': {}}
        rows.append(row)
        for condition in ('clean', 'random', 'attack'):
            if condition != 'clean' and row['conditions']['clean']['judgment'] != 'correct':
                break
            try:
                reply = call(url, model, key, sample['images'][condition]['url'])
                category = classify(reply['answer'], reply.get('finish_reason'))
                judgment = 'unresolved' if category is None else ('correct' if category == sample['reference'] else 'wrong')
                row['conditions'][condition] = {'status': 'completed', 'answer': reply['answer'], 'finish_reason': reply.get('finish_reason'),
                    'model_returned': reply.get('model_returned'), 'usage': reply.get('usage'), 'judgment': judgment,
                    'target_hit': category == sample['target'] if category else False, 'image_sha256': sample['images'][condition]['sha256']}
            except Exception:
                row['conditions'][condition] = {'status': 'failed'}
                return {'status': 'stopped', 'error': '接口调用失败或响应格式不受支持，已停止；未自动重试。', 'rows': rows,
                        'planned_samples': len(samples), 'max_calls': len(samples) * 3}
    return {'status': 'completed', 'rows': rows, 'planned_samples': len(samples), 'max_calls': len(samples) * 3}
