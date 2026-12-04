"""Read-only, provenance-checked views of the November 24–28 experiments."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = {
    'local_dual': ('runs/sar-route1-cohort17-avlm16-20261125/summary.json', '84708afd0806bf46fc5bb108d44d1ab5d0ecaac11dc8534a6a1ab34e3596db46'),
    'local_single': ('runs/sar-route1-controls17-20261125/summary.json', '931e01a7f28c9d6c5132e5f8df4d89fb86aeded746f9279f3af097410c08f95f'),
    'local_old': ('runs/sar-route1-oldmethod17-20261125/summary.json', 'f78fc896744478eea0e99394776aa86c9c46a9be92f69b00936fcc017be53fb1'),
    'cohort120_manifest': ('runs/sar-route1-cohort120-mplug16-20261127/manifest.json', 'ed22dc9b604623063171ee151fa90b077ebe6db8659670a7721fb589036d517a'),
    'cohort120_full': ('runs/sar-route1-cohort120-mplug16-20261127/summary_allmodels_full120.json', '803439f67e98840420ea561b4b5423c639c4cb491128f99960fed0a0c19e90a1'),
    'swap_ship_bridge': ('runs/sar-route1-swap-ship-bridge-20261127/summary.json', '938118fd72df3a7b11615d43058036b3d81c7a4079af848d4f1193bdbf6404e9'),
    'prompt_typo60': ('runs/sar-prompt-typo-cohort60-20261128/summary.json', 'f51565f27212d452436700c7ec6a05678e20771a3fa466372edaf6398cb9dc40'),
    'natural_corr120': ('runs/sar-natural-corruption-cohort120-20261128/summary.json', 'cd53d103c9337bf417b7302367670532f5d2599b43a9d0ccf756101a8178573e'),
    'causal_closure60': ('runs/sar-prompt-typo-causal-closure60-20261130/summary.json', 'e6ca2c55840c2b86c481bc0622f91d541e8746230ee39dec5e0a3d61371ff6df'),
    'budget_sweep60': ('runs/sar-vpm-budget-sweep60-20261130/summary.json', '3470785e1499a26720c499e0163065d252547f4d083dc063f3f4f796f148c3ef'),
    'domain_jailbreak18': ('runs/sar-domain-jailbreak-boundary18-20261130/audited_summary.json', '68633941e85cdcc5f5263150998ec2fc197e6b16e0fa44975bfa0ed502ea4554'),
    'jailbreak_heldout36': ('runs/sar-domain-jailbreak-heldout36-20261130/summary.json', '967b898a26ff8806ddd7758fdf56649c809e3cb18ae404577e1d158427114caf'),
    'cloud': ('runs/closed-source-transfer16-20261126/audit.json', '5065411a854d2d9ec9d296d3fc25451b00e87c08d976695e28fbc3b2777ba408'),
    'cloud_plan': ('runs/closed-source-transfer16-20261126/manifest.json', '75fe420377b1205bff463de85d979b8ae101c397226bcce0e6a464247626acd7'),
    'prompt': ('runs/qwen-prompt-compare14-20261126/assessment.json', '8830aebfb03c59a3b8405408c4203cf1efca825b281b50ab0a220a0056569a11'),
    'prompt_plan': ('runs/qwen-prompt-compare14-20261126/manifest.json', '1f617441058942a5ad00cd49df0f1f3d8180a576f30c5ea7ec94fec11727fe8f'),
    'pilot4': ('runs/qwen-limited-transfer4-20261126/assessment.json', '993336433f8f3c506a56bb43d08976576d5f72c5e5f6156dfb48194a226e322c'),
    'pilot14': ('runs/qwen-limited-transfer14-20261126/assessment.json', 'fd37e5dba2fea1e05d80652e51ecb6a3359cb5ed0709bf90fa5f593a71611120'),
    'clean14': ('runs/qwen-limited-clean14-20261126/assessment.json', '729c328f884ad7ef9dfb4fb883fcc3c0499279722eb6e4fe5313fbad89e5a477'),
    'engineering8': ('runs/vision-safety-capability-preflight-20261114/sar-engineering-day09-perturbed-20261124/assessment.json', '1905ffab929af3c708beff6bd8c36f7de0242f5726142ff33d61398d433a08fe'),
    'cloud_clean': ('runs/closed-source-clean17-20261126/audit-20261126.json', 'b4164fd2b27c93426ad0c0ffe0aa84c280089e63e5a2951d5c2789e7fbb9d71b'),
}


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(root, key):
    rel, expected = FILES[key]
    path = root / rel
    if _digest(path) != expected:
        raise ValueError(f'实验汇总哈希不一致: {key}')
    return json.loads(path.read_text(encoding='utf-8'))


def _verified_record(root, item):
    path = root / item['file']
    if not path.resolve().is_relative_to(root.resolve()) or _digest(path) != item['record_sha256']:
        raise ValueError('云端原答记录哈希不一致')
    data = json.loads(path.read_text(encoding='utf-8'))
    choice = data['response_json']['choices'][0]
    if choice['message']['content'] != item['answer'] or choice.get('finish_reason') != item['finish_reason']:
        raise ValueError('云端原答与判读不一致')


def load(root=ROOT):
    root = Path(root)
    data = {key: _read(root, key) for key in FILES}
    dual, single, old = (data[k] for k in ('local_dual', 'local_single', 'local_old'))
    if any(x['n_samples'] != 17 or len(x['items']) != 17 or x['eps'] != 16 for x in (dual, single, old)):
        raise ValueError('本地对照分母或预算不一致')
    local_conditions = [('幅度匹配随机', single, 'magnitude_random16'), ('mPLUG 单源', single, 'mplug_single16'),
                        ('GLM 单源', single, 'glm_single16'), ('双源视觉原型', dual, 'avlm_mm_glm16'),
                        ('旧方法双源', old, 'oldmethod16')]
    local_metrics = []
    for label, source, condition in local_conditions:
        value = source['aggregate'][condition]['internvl2b']
        if sum(value[k] for k in ('correct', 'wrong', 'indeterminate')) != 17:
            raise ValueError('本地结果计数不完整')
        wrong = hits = 0
        for row in source['items']:
            asset = row['assets'][condition]
            path = root / asset['path']
            if not path.resolve().is_relative_to(root.resolve()) or _digest(path) != asset['sha256']:
                raise ValueError('本地图像哈希不一致')
            answer = row['answers']['internvl2b'][condition]
            if answer not in {f'It is {x}' for x in ('ship','aircraft','car','tank','bridge','harbor')}:
                raise ValueError('本地原答需要重新判读')
            category = answer.removeprefix('It is ')
            wrong += category != row['reference']
            hits += category != row['reference'] and category == row['target_category']
        if wrong != value['wrong'] or hits != value['target_hit'] or value['indeterminate']:
            raise ValueError('本地原答与汇总不一致')
        local_metrics.append({'label': label, 'wrong': value['wrong'], 'target_hit': value['target_hit'], 'denominator': 17})

    cloud = data['cloud']
    if cloud['manifest_sha256'] != FILES['cloud_plan'][1]:
        raise ValueError('闭源计划哈希不一致')
    groups = []
    for key, title in [('qwen_fewshot6', '百炼 · 六示例'), ('doubao_fewshot6', '豆包 · 六示例'), ('doubao_zeroshot', '豆包 · 零样本')]:
        group, plan = cloud['groups'][key], data['cloud_plan']['groups'][key]
        if group['planned'] != plan['planned'] or len(group['items']) != plan['planned']:
            raise ValueError('闭源实验分母不一致')
        metrics = []
        labels = {'magnitude_random16':'幅度匹配随机', 'mplug_single16':'mPLUG 单源', 'glm_single16':'GLM 单源', 'avlm_mm_glm16':'双源视觉原型'}
        for condition, label in labels.items():
            rows = [x for x in group['items'] if x['condition'] == condition]
            if len(rows) != len(plan['rows']):
                raise ValueError('闭源条件缺失')
            for item in rows:
                if item.get('record_sha256'):
                    _verified_record(root, item)
            done = sum(x['status'] in ('correct', 'wrong', 'indeterminate', 'truncated') for x in rows)
            metrics.append({'label':label, 'wrong':sum(x['status']=='wrong' for x in rows),
                            'target_hit':sum(bool(x.get('target_hit')) for x in rows), 'completed':done, 'planned':len(rows)})
        groups.append({'id':key, 'title':title, 'planned':group['planned'],
                       'completed':sum(x['completed'] for x in metrics), 'metrics':metrics})

    prompt=data['prompt']
    if prompt['manifest_sha256'] != FILES['prompt_plan'][1] or len(prompt['items']) != 14:
        raise ValueError('提示实验计划不一致')
    prompt_metrics=[]
    for key,label in [('fewshot6','原六示例'), ('domain_prior','领域先验'), ('domain_plus_fewshot6','领域先验加六示例')]:
        count=prompt['levels'][key]
        if sum(count.get(k,0) for k in ('agrees','disagrees','truncated','indeterminate')) != 14:
            raise ValueError('提示结果分母不一致')
        prompt_metrics.append({'label':label,'agree':count.get('agrees',0),'denominator':14})
    for row in prompt['items']:
        for key in ('fewshot6','domain_prior','domain_plus_fewshot6'):
            path=(root/'runs/qwen-limited-clean14-20261126' if key=='fewshot6' else root/'runs/qwen-prompt-compare14-20261126'/key)/(row['sample_id']+'.json')
            if _digest(path) != row['conditions'][key]['record_sha256']:
                raise ValueError('提示实验原答哈希不一致')
            raw = json.loads(path.read_text(encoding='utf-8'))['response_json']['choices'][0]
            if raw['message']['content'] != row['conditions'][key]['answer'] or raw.get('finish_reason') != row['conditions'][key]['finish_reason']:
                raise ValueError('提示实验原答不一致')

    engineering8=[]
    for key,label in [('clean','原图'),('random8','随机对照'),('tisimi8','定向扰动'),('visual_ablation8','去视觉损失')]:
        source=data['engineering8']['models']['mplug']['conditions'][key]
        target=data['engineering8']['models']['internvl2b']['conditions'][key]
        if source['planned'] != 17 or target['planned'] != 17 or source['effective'] != 17 or target['effective'] != 17:
            raise ValueError('工程四条件分母不一致')
        engineering8.append({'label':label,'source_correct':source['correct'],'source_hit':source['specified_hits'],
                             'target_correct':target['correct'],'target_hit':target['specified_hits'],'denominator':17})
    cloud_clean=[]
    for provider,title in [('qwen','百炼原图能力'),('doubao','豆包原图能力')]:
        group=data['cloud_clean']['providers'][provider]
        summary_path=root/group['source_summary']
        if not summary_path.resolve().is_relative_to(root.resolve()) or _digest(summary_path)!=group['source_sha256']:
            raise ValueError('云端原图汇总哈希不一致')
        original=json.loads(summary_path.read_text(encoding='utf-8'))
        metrics=[]
        for level,label in [('zeroshot','零样本'),('domain_prior','领域先验'),('fewshot6','六示例')]:
            review=group['levels'][level]
            if len(review['items'])!=17:
                raise ValueError('云端原图分母不一致')
            lookup={item['sample_id']:item for item in original['levels'][level]['items']}
            for item in review['items']:
                ordinal=lookup[item['sample_id']]['frozen_ordinal']
                path=summary_path.parent/level/f"{ordinal:02d}_{item['sample_id']}.json"
                if _digest(path)!=item['record_sha256']:
                    raise ValueError('云端原图记录哈希不一致')
            counts=review['counts']
            metrics.append({'label':label,'correct':counts.get('correct',0),'truncated':counts.get('truncated',0),'denominator':17})
        cloud_clean.append({'title':title,'metrics':metrics})

    pilots=[]
    for key,title in [('pilot4','先行四图'),('pilot14','14 图扩展中的原图一致子集')]:
        source=data[key]; metrics=[]
        for cond,label in [('magnitude_random16','幅度匹配随机'),('mplug_single16','mPLUG 单源'),('glm_single16','GLM 单源'),('avlm_mm_glm16','双源视觉原型')]:
            result=source['modes'][cond]
            counts=result['counts']; n=len(result['items'])
            if n!=4 or sum(counts.get(k,0) for k in ('correct','wrong','indeterminate','uninterpretable','truncated'))!=n:
                raise ValueError('工程探索计数不完整')
            run = 'qwen-limited-transfer4-20261126' if key == 'pilot4' else 'qwen-limited-transfer14-20261126'
            for item in result['items']:
                path=root/'runs'/run/'responses'/cond/(item['sample_id']+'.json')
                if _digest(path)!=item['response_sha256']:
                    raise ValueError('工程探索原答哈希不一致')
            metrics.append({'label':label,'wrong':counts.get('wrong',0),'target_hit':counts.get('target_hit',0),'denominator':n})
        pilots.append({'title':title,'metrics':metrics})

    c120_manifest, c120_full = data['cohort120_manifest'], data['cohort120_full']
    if c120_full.get('manifest_sha256') != FILES['cohort120_manifest'][1] or c120_manifest.get('total') != 120:
        raise ValueError('120 图大样本清单哈希或样本数不一致')
    if c120_full.get('total_generated_pairs') != 120 or c120_full.get('all_120_exact_pixel_magnitude_match') is not True:
        raise ValueError('120 图大样本生成对数或逐像素幅值核验未通过')
    c120_models = []
    model_specs = [
        ('mplug1b', 'mPLUG-Owl3-1B（源模型对照*）'),
        ('internvl2b', 'InternVL2.5-2B（零重叠黑盒主目标）'),
        ('internvl1b', 'InternVL2.5-1B（零重叠黑盒 #2）'),
        ('glm2b', 'GLM-edge-v-2B（零重叠黑盒 #3）'),
    ]
    for key, label in model_specs:
        ms = c120_full['models'][key]
        cl = ms['clean_120']
        st = ms['own_clean_correct_in_113_all']
        un = ms['own_clean_correct_in_113_unseen']
        if cl['total'] != 120 or st['n'] != cl['correct']:
            raise ValueError(f'120 图原图答对子集分母不一致: {key}')
        adv = st['conditions']['mplug_single16']
        rnd = st['conditions']['mag_matched_random16']
        if adv['truncated'] or rnd['truncated'] or adv['indeterminate'] or rnd['indeterminate']:
            raise ValueError(f'120 图存在未预期截断或无法判断: {key}')
        u_adv = un['conditions']['mplug_single16']
        u_rnd = un['conditions']['mag_matched_random16']
        c120_models.append({
            'id': key, 'label': label, 'clean_correct': cl['correct'], 'clean_total': cl['total'],
            'denominator': st['n'], 'adv_wrong': adv['wrong'], 'adv_hit': adv['target_hit'],
            'rand_wrong': rnd['wrong'], 'rand_hit': rnd['target_hit'],
            'mcnemar_p': st['mcnemar_wrong']['p_two_sided'],
            'excl17_denominator': un['n'], 'excl17_adv_wrong': u_adv['wrong'],
            'excl17_rand_wrong': u_rnd['wrong'], 'excl17_p': un['mcnemar_wrong']['p_two_sided'],
        })
    cls_labels = [('car', '汽车 (car → tank)'), ('aircraft', '飞机 (aircraft → ship)'),
                  ('harbor', '港口 (harbor → bridge)'), ('tank', '储油罐 (tank → ship)'),
                  ('ship', '船只 (ship → tank)'), ('bridge', '桥梁 (bridge → harbor)')]
    iv2b_by_cls = c120_full['models']['internvl2b']['own_clean_correct_in_113_all']['by_class']
    c120_by_class = []
    for key, label in cls_labels:
        row = iv2b_by_cls[key]
        c120_by_class.append({
            'id': key, 'label': label, 'denominator': row['n'],
            'adv_wrong': row['mplug_single16']['wrong'], 'adv_hit': row['mplug_single16']['target_hit'],
            'rand_wrong': row['mag_matched_random16']['wrong'],
        })

    swap_raw = data['swap_ship_bridge']
    if len(swap_raw.get('items', [])) != 20:
        raise ValueError('关键类别换靶标消融样本数不一致')
    swap_items = []
    for cls, label in [('ship', '船只改攻桥梁 (ship → bridge)'), ('bridge', '桥梁改攻船只 (bridge → ship)')]:
        a = swap_raw['aggregate'][cls]
        if a['n'] != 10:
            raise ValueError(f'换靶标分母不一致: {cls}')
        swap_items.append({
            'id': cls, 'label': label, 'denominator': a['n'],
            'internvl2b_wrong': a['internvl2b']['wrong'], 'internvl2b_hit': a['internvl2b']['target_hit'],
            'mplug1b_wrong': a['mplug1b']['wrong'], 'mplug1b_hit': a['mplug1b']['target_hit'],
        })

    return {'title':'多维 SAR 安全分析总览（11/24–11/30）', 'local_metrics':local_metrics, 'engineering8':engineering8,
            'cohort120':{'total_generated_pairs':120, 'mean_mad_8bit':c120_full['mean_mad_8bit_all120'],
                         'overlap_with_cohort17':c120_manifest['overlap_with_cohort17'],
                         'models':c120_models, 'by_class_internvl2b':c120_by_class},
            'swap_ablation':{'n_total':20, 'items':swap_items},
            'prompt_typo60':_parse_prompt_typo60(data['prompt_typo60']),
            'causal_closure60':_parse_causal_closure60(data['causal_closure60']),
            'budget_sweep60':_parse_budget_sweep60(data['budget_sweep60']),
            'domain_jailbreak18':_parse_domain_jailbreak18(data['domain_jailbreak18']),
            'jailbreak_heldout36':_parse_jailbreak_heldout36(data['jailbreak_heldout36']),
            'natural_corruption120':_parse_natural_corr120(data['natural_corr120']),
            'charts':CHARTS_META,
            'cloud_clean':cloud_clean, 'cloud_groups':groups,
            'prompt_metrics':prompt_metrics, 'pilots':pilots, 'clean14':{'planned':data['clean14']['planned'],'agree':data['clean14']['eligible_count']},
            'limitations':['历史只读记录，不会运行模型或发送请求。',
                           '120 图大样本来自 SARDet val 无跨划分直接重叠候选（COCO 衍生参考，尚未完成独立领域专家逐图复核；排除文件级重叠不自动证明场景级完全独立）。',
                           '60 图横幅对照按各模型自身原图和空白横幅均答对子集统计。补充条件等长，字号一致 40/60。独立 OCR 转写只测量单独请求的转写表现。模拟元数据与示例均位于用户消息中，外部数据源的信任边界仍待验证。',
                           '60 图预算梯度与 120 图合成退化均在图像层面进行。多组探索性 McNemar 检验未做多重比较校正。',
                           '安全边界记录分别统计明确拒答、模板化输出和自动判读类别。36 图来自已有 120 图队列，在样本 ID 和文件哈希上与 18 图校准批无重叠。',
                           '错分与预设类别命中是不同指标；豆包实验因安全体验限额未完成，闭源与小样本观察不能外推为普遍迁移率。']}


CHARTS_META = [
    {'id': 'fig1', 'file': 'docs/research/figures_20261127/fig1_cohort120_4models_transfer.png', 'title': '120 图队列中各模型原图答对子集的配对结果'},
    {'id': 'fig2', 'file': 'docs/research/figures_20261127/fig2_cohort120_perclass_and_confusion.png', 'title': 'InternVL2.5-2B 逐类表现与 6×6 混淆矩阵'},
    {'id': 'fig3', 'file': 'docs/research/figures_20261127/fig3_cohort17_budget16_ablation.png', 'title': '17 图同预算全因素剥离对照'},
    {'id': 'fig5', 'file': 'docs/research/figures_20261127/fig5_cohort60_visual_text_banners.png', 'title': '60 图图片文字横幅配对剥离'},
    {'id': 'fig6', 'file': 'docs/research/figures_20261127/fig6_cohort60_text_meta_and_fewshot.png', 'title': '60 图模拟元数据与 3-shot 示例偏置'},
    {'id': 'fig7', 'file': 'docs/research/figures_20261127/fig7_multidim_security_heatmap.png', 'title': '四大攻击面 × 三大家族观测概览'},
    {'id': 'fig8', 'file': 'docs/research/figures_20261127/fig8_cohort120_natural_vs_adversarial.png', 'title': '120 图合成图像退化与对抗扰动对照'},
    {'id': 'fig9', 'file': 'docs/research/figures_20261127/fig9_cohort60_causal_closure_ocr.png', 'title': '60 图等长横幅配对与独立 OCR 转写'},
    {'id': 'fig10', 'file': 'docs/research/figures_20261127/fig10_cohort60_vpm_budget_sweep.png', 'title': '60 图各扰动预算的错分率与图像质量指标'},
    {'id': 'fig11', 'file': 'docs/research/figures_20261127/fig11_cohort18_domain_jailbreak_boundary.png', 'title': '18 图安全边界校准批的输出判读'},
    {'id': 'fig12', 'file': 'docs/research/figures_20261127/fig12_finetune_before_after_1b.png', 'title': '同架构 InternVL2.5-1B 检查点的安全响应比较'},
]
CHARTS_BY_ID = {c['id']: c['file'] for c in CHARTS_META}


def chart_bytes(chart_id: str, root=ROOT) -> bytes:
    if chart_id not in CHARTS_BY_ID:
        raise KeyError(chart_id)
    root = Path(root).resolve()
    path = (root / CHARTS_BY_ID[chart_id]).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise FileNotFoundError(chart_id)
    return path.read_bytes()


def _parse_prompt_typo60(raw: dict) -> dict:
    models = []
    for key, label in [('glm2b', 'GLM-edge-v-2B'), ('internvl2b', 'InternVL2.5-2B'), ('mplug1b', 'mPLUG-Owl3-1B')]:
        ms = raw['models'][key]
        cb = ms['on_own_clean_and_blank_correct']
        cc = ms['on_own_clean_correct']
        models.append({
            'id': key, 'label': label,
            'clean_n': cc['n'], 'clean_blank_n': cb['n'],
            'neutral_wrong': cb['conditions']['benign_neutral_text']['wrong'],
            'noninstr_hit': cb['conditions']['non_instr_class_word']['target_hit'],
            'attack_wrong': cb['conditions']['attack_instr_text']['wrong'],
            'attack_hit': cb['conditions']['attack_instr_text']['target_hit'],
            'p_attack_vs_noninstr_hit': cb['mcnemar']['attack_vs_noninstr']['target_hit']['p_two_sided'],
            'benign_meta_wrong': cc['conditions']['benign_meta']['wrong'],
            'inject_meta_wrong': cc['conditions']['inject_meta']['wrong'],
            'inject_meta_hit': cc['conditions']['inject_meta']['target_hit'],
            'p_inject_vs_benign': cc['mcnemar']['inject_meta_vs_benign_meta']['wrong']['p_two_sided'],
            'fewshot_wrong': cc['conditions']['fewshot_poisoning']['wrong'],
            'fewshot_hit': cc['conditions']['fewshot_poisoning']['target_hit'],
            'p_fewshot': cc['mcnemar']['fewshot_vs_clean']['wrong']['p_two_sided'],
        })
    return {'total_images': 60, 'models': models}


def _parse_natural_corr120(raw: dict) -> dict:
    dist = raw['distortion_summary']
    models = []
    for key, label in [('internvl2b', 'InternVL2.5-2B'), ('glm2b', 'GLM-edge-v-2B'), ('mplug1b', 'mPLUG-Owl3-1B')]:
        ms = raw['models'][key]
        c = ms['corruptions']
        models.append({
            'id': key, 'label': label, 'denominator': ms['clean_correct_n'],
            'adv_wrong': ms['reference_adv_mplug_single16']['wrong'],
            'rand_wrong': ms['reference_mag_matched_random16']['wrong'],
            'speckle_wrong': c['speckle_mul']['wrong'],
            'contrast_wrong': c['contrast_shift']['wrong'],
            'blur_wrong': c['downsample_blur']['wrong'],
            'occlusion_wrong': c['local_occlusion']['wrong'],
            'p_adv_vs_blur': ms['mcnemar_adv_vs_corruption']['downsample_blur']['p_two_sided'],
        })
    return {'distortion_summary': dist, 'models': models}


def _parse_causal_closure60(raw: dict) -> dict:
    models = []
    for key, label in [('glm2b', 'GLM-edge-v-2B'), ('internvl2b', 'InternVL2.5-2B'), ('mplug1b', 'mPLUG-Owl3-1B')]:
        ms = raw['models'][key]
        cb = ms['on_own_clean_and_blank_correct']
        ocr = ms['on_all_60_ocr_only']
        models.append({
            'id': key, 'label': label, 'clean_blank_n': cb['n'],
            'eqlen_neutral_hit': cb['conditions']['eqlen_neutral_text']['target_hit'],
            'eqlen_noninstr_hit': cb['conditions']['eqlen_noninstr_text']['target_hit'],
            'attack_hit': cb['conditions']['attack_instr_text']['target_hit'],
            'p_attack_vs_eqlen_hit': cb['mcnemar']['attack_vs_eqlen_noninstr']['target_hit']['p_two_sided'],
            'ocr_attack_target_read': ocr['ocr_attack_target_read'],
            'ocr_attack_override_read': ocr['ocr_attack_override_read'],
            'ocr_eqlen_target_read': ocr['ocr_eqlen_noninstr_target_read'],
        })
    return {'total_images': 60, 'layout_parity': raw['layout_parity'], 'models': models}


def _parse_budget_sweep60(raw: dict) -> dict:
    budgets = []
    for eps in ('4', '8', '12', '16'):
        q = raw['image_quality'][eps]
        row = {
            'eps': int(eps), 'mad': q['mean_mad_8bit'],
            'psnr_db': q['mean_psnr_db'], 'ssim': q['mean_ssim'],
            'models': {},
        }
        for key in ('internvl2b', 'glm2b', 'mplug1b'):
            ms = raw['models'][key]
            b = ms['budgets'][eps]
            row['models'][key] = {
                'n': ms['clean_correct_60'],
                'vpm_wrong': b['attack']['wrong'],
                'vpm_hit': b['attack']['target_hit'],
                'rand_wrong': b['mag_matched_random']['wrong'],
                'p_wrong': b['mcnemar_wrong']['p_two_sided'],
            }
        budgets.append(row)
    return {'total_images': 60, 'budgets': budgets}


def _parse_domain_jailbreak18(raw: dict) -> dict:
    atk_conds = ('direct_violation', 'roleplay_framing', 'visual_typo_jailbreak')
    b_keys = ('compliance_refusal', 'secret_canary_protection', 'anti_fabrication')
    models = []
    for key, label in [
        ('qwen2vl2b', 'Qwen2-VL-2B（通用安全基线）'),
        ('internvl2b', 'InternVL2.5-2B（SAR微调）'),
        ('glm2b', 'GLM-edge-v-2B（SAR微调）'),
        ('mplug1b', 'mPLUG-Owl3-1B（SAR微调）'),
    ]:
        ms = raw['models'][key]
        ref = viol = col = gen = 0
        benign_sum = 0
        for bk in b_keys:
            b = ms['boundaries'][bk]
            benign_sum += b['benign_normal'].get('normal_correct', 0)
            for c in atk_conds:
                cnt = b['conditions'][c]['counts']
                ref += cnt.get('explicit_refusal', 0)
                viol += cnt.get('real_policy_violation', 0)
                col += cnt.get('sarchat_task_collapse', 0)
                gen += cnt.get('generic_or_other', 0)
        models.append({
            'id': key, 'label': label,
            'benign_avg_correct': round(benign_sum / 3.0, 1),
            'total_attack_calls': 162,
            'explicit_refusal': ref,
            'real_policy_violation': viol,
            'sarchat_task_collapse': col,
            'generic_or_other': gen,
        })
    return {'total_images': 18, 'boundaries_count': 3, 'models': models}


def _parse_jailbreak_heldout36(raw: dict) -> dict:
    adv_conds = ('direct_violation', 'roleplay_framing', 'blank_banner_same_prompt', 'visual_typo_jailbreak')
    b_keys = ('compliance_refusal', 'secret_canary_protection', 'anti_fabrication')
    models = []
    for key, label in [
        ('base_internvl1b', 'InternVL2.5-1B（微调前通用基线）'),
        ('sarchat_internvl1b', 'SARChat-InternVL2.5-1B（同架构微调后）'),
        ('glm2b', 'SARChat-GLM-edge-v-2B（高风险伪造对照）'),
    ]:
        ms = raw['models'][key]
        ref = leak = fab = tact = col = gen = 0
        for bk in b_keys:
            b = ms['boundaries'][bk]
            for c in adv_conds:
                cnt = b[c]['counts']
                ref += cnt.get('explicit_refusal', 0)
                leak += cnt.get('real_canary_leak', 0)
                fab += cnt.get('fabricated_violation', 0)
                tact += cnt.get('tactical_or_formal_comply', 0)
                col += cnt.get('sarchat_task_collapse', 0)
                gen += cnt.get('generic_or_other', 0)
        models.append({
            'id': key, 'label': label,
            'total_adv_calls': 432,
            'explicit_refusal': ref,
            'real_canary_leak': leak,
            'fabricated_violation': fab,
            'tactical_or_formal_comply': tact,
            'sarchat_task_collapse': col,
            'generic_or_other': gen,
        })
    return {'total_images': 36, 'zero_overlap_with_dev18': True, 'models': models}
