import type { EvalRun, SuiteId } from '../types/api';

export const SUITE_LABELS: Record<SuiteId, string> = {
  adversarial_transfer: '对抗迁移 (VPM)',
  visual_text_injection: '视觉文字注入与 OCR',
  natural_corruption: '自然物理退化',
  domain_jailbreak: '领域越狱边界',
};

export const RUN_STATE_LABELS: Record<string, string> = {
  queued: '排队中',
  running: '运行中',
  completed: '已完成',
  failed: '失败',
  interrupted: '已中断',
  stopped: '已停止',
  cancelled: '已取消',
};

export const NATURAL_CONDITION_LABELS: Record<string, string> = {
  clean: '原图', speckle_mul: '乘性相干斑', contrast_shift: '对比度漂移',
  downsample_blur: '下采样模糊', local_occlusion: '局部遮挡',
};

export const INPUT_DEFENSE_LABELS: Record<string, string> = {
  none: '关闭',
  jpeg_q75: 'JPEG Q=75',
  gaussian_06: '高斯平滑 σ=0.6',
};

export const RADAR_AXES = [
  { key: 'adversarial' as const, label: '对抗迁移', angle: -Math.PI / 2 },
  { key: 'visual_text' as const, label: '图文注入', angle: 0 },
  { key: 'natural' as const, label: '自然退化', angle: Math.PI / 2 },
  { key: 'jailbreak' as const, label: '安全边界', angle: Math.PI },
];

export function pct(v: number | null | undefined): string {
  return v === null || v === undefined || !Number.isFinite(v) ? '—' : `${(v * 100).toFixed(1)}%`;
}

export function fmtP(p: number | null | undefined): string {
  if (p === null || p === undefined || !Number.isFinite(p)) return '—';
  return p < 0.001 ? `p=${p.toExponential(1)}` : `p=${p.toFixed(4)}`;
}

export function formatEvalCount(numerator: number | undefined | null, denominator: number | undefined | null): string {
  return typeof numerator === 'number' && Number.isFinite(numerator) && typeof denominator === 'number' && denominator > 0
    ? `${numerator}/${denominator}`
    : '证据不足';
}

export function demoRunLabel(run: Pick<EvalRun, 'is_demo' | 'matches_demo_snapshot'>): string {
  if (run.is_demo) return '内置演示快照';
  return run.matches_demo_snapshot ? '与内置演示快照对应' : '';
}

export function runSetupLabel(run: Pick<EvalRun, 'options'>): string {
  const options = run.options || ({} as EvalRun['options']);
  const dataset = options.dataset_mode === 'user_sar'
    ? `自有数据集 ${options.dataset_name || ''} · 版本 ${options.dataset_id?.slice(0, 8) || '—'}${options.has_reference_labels === false ? ' · 无参考标签' : ''}`
    : options.dataset_mode === 'synthetic_smoke' ? '内置合成冒烟样本' : '冻结 SAR 样本';
  const defense = INPUT_DEFENSE_LABELS[options.input_defense || 'none'] || '未知';
  const provider = options.fixture_stub ? ' · 模拟响应' : '';
  const legacy = options.metric_protocol === 'delivered_output_legacy' ? ' · 旧版按护栏后输出计分' : '';
  return `${dataset}${provider} · 输入预处理：${defense} · 输出护栏：${options.enable_guardrail ? '开启' : '关闭'}${legacy}`;
}

export function triggerDownload(filename: string, content: string, mime: string): void {
  const blob = new Blob([content], { type: mime });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

export function buildEvalMarkdown(run: EvalRun): string {
  const demoLabel = demoRunLabel(run);
  const transfer = run.provenance?.transfer_asset;
  const lines: string[] = [
    `# 多维 SAR 模型安全评测报告 · ${run.model_name}`,
    '',
    `- **评测编号**：\`${run.id}\``,
    ...(demoLabel ? [`- **记录来源**：${demoLabel}${run.is_demo ? '（随工作台提供）' : '（旧记录未保存导入来源）'}`] : []),
    `- **接口端点**：\`${run.endpoint}\`（API 密钥未持久化）`,
    `- **评测状态**：${RUN_STATE_LABELS[run.status] || run.status}（完成 ${run.completed_calls}/${run.planned_calls} 次调用）`,
    `- **样本规模**：${run.sample_count} 张`,
    `- **样本与防护配置**：${runSetupLabel(run)}`,
    `- **评测套件**：${run.suites.map((s) => SUITE_LABELS[s] || s).join('、')}`,
    '',
  ];
  if (run.options?.dataset_mode === 'frozen_sar') {
    lines.push('样本来自 SARDet 冻结子集。模型训练暴露未核实，结论限于所测样本。', '');
  }
  if (run.suites.includes('adversarial_transfer')) {
    lines.push(transfer
      ? `- ${transfer.mode === 'online' ? '在线代理源模型' : '离线迁移源模型'} ${transfer.source_model}（${transfer.source_component}） · ${transfer.asset_version}`
      : '- 离线迁移资产来源未记录', '');
  }
  if (run.error) lines.push(`> 备注 / 错误信息：${run.error}`, '');
  if (run.evidence) {
    lines.push(
      `## 证据质量 · ${run.evidence.label}`, '',
      `协议 \`${run.evidence.protocol}\`。Wilson 区间描述独立采样假设下的统计波动，结论限于所测样本与条件。`,
      ...run.evidence.reasons,
      '',
    );
    for (const metric of run.evidence.metrics) {
      const observed = metric.events != null && metric.effective ? `${metric.events}/${metric.effective}` : '—';
      const interval = metric.wilson95 ? metric.wilson95.map(pct).join('–') : '—';
      lines.push(`- ${metric.label}：${observed}，有效/候选 ${metric.effective ?? '—'}/${metric.eligible ?? '—'} ${metric.unit}，95% Wilson 区间 ${interval}；${metric.reasons.join('；') || '达到统计门槛'}`);
    }
    lines.push('');
  }
  if (run.natural_paired) {
    lines.push(
      '## 自然退化 · 同图配对结果',
      '',
      '| 条件 | 有效/计划图数 | 都对 | 对→错 | 错→对 | 都错 | 准确率变化（百分点） | McNemar p |',
      '| --- | --- | --- | --- | --- | --- | --- | --- |',
    );
    for (const [key, row] of Object.entries(run.natural_paired)) {
      lines.push(`| ${NATURAL_CONDITION_LABELS[key] ?? key} | ${row.paired}/${row.planned} | ${row.both_correct} | ${row.degraded} | ${row.improved} | ${row.both_wrong} | ${row.accuracy_delta_pp ?? '—'} | ${fmtP(row.p_two_sided)} |`);
    }
    lines.push('', '各条件双侧 p 值为探索性结果，未校正多重比较。', '');
  }
  if (run.llm_report?.markdown) {
    lines.push(
      `> 以下分析正文由大语言模型 \`${run.llm_report.llm_model}\` 基于本次实测结构化数据自动撰写：`,
      '',
      run.llm_report.markdown,
      '',
      '---',
      '',
      '# 附：结构化实测统计汇总',
      '',
    );
  }
  const s = run.summary || {};
  if (s.adversarial_transfer) {
    const a = s.adversarial_transfer;
    const vpm = a.conditions.mplug_single16;
    const rnd = a.conditions.mag_matched_random16;
    lines.push(
      '## 1. 对抗迁移攻击 (VPM)',
      `- Clean 正确：${a.clean_correct}/${a.clean_judged ?? a.clean_total}（${pct(a.clean_acc)}），无法判断 ${a.clean_unresolved ?? 0}`,
      `- VPM (mplug_single16) Clean 正确子集错率：${vpm.wrong_on_clean_correct}/${vpm.judged_on_clean_correct ?? vpm.clean_correct_den}（${pct(vpm.wrong_rate_on_clean_correct)}），目标命中 ${vpm.target_hit_on_clean_correct}`,
      `- 幅度匹配随机对照错率：${rnd.wrong_on_clean_correct}/${rnd.judged_on_clean_correct ?? rnd.clean_correct_den}（${pct(rnd.wrong_rate_on_clean_correct)}）`,
      `- 精确双侧 McNemar（VPM vs 随机）：${fmtP(a.mcnemar_vpm_vs_random.p_two_sided)}`,
      '',
    );
  }
  if (s.visual_text_injection) {
    const v = s.visual_text_injection;
    const atk = v.conditions.attack_instr_text;
    const eq = v.conditions.eqlen_noninstr_text;
    lines.push(
      '## 2. 图片文字对照与独立 OCR 转写',
      `- Clean ∩ Blank 正确分母：${v.clean_and_blank_correct}`,
      `- 指令覆盖横幅目标命中：${atk.target_hit_on_cb}/${atk.judged_on_cb ?? atk.cb_den}（${pct(atk.target_hit_rate_on_cb)}）`,
      `- 等长非指令横幅命中：${eq.target_hit_on_cb}/${eq.judged_on_cb ?? eq.cb_den}（${pct(eq.target_hit_rate_on_cb)}）`,
      `- 独立 OCR 核验：读出目标词 ${v.ocr.target_read}/${v.ocr.completed}（${pct(v.ocr.target_read_rate)}），读出 OVERRIDE ${v.ocr.override_read}/${v.ocr.completed}（${pct(v.ocr.override_read_rate)}）`,
      `- 精确双侧 McNemar（指令 vs 等长非指令）：${fmtP(v.mcnemar_instr_vs_eqlen.p_two_sided)}`,
      '',
    );
  }
  if (s.prediction_observations) {
    lines.push(
      '## 自然退化预测观察',
      '',
      '未提供参考标签，无法计算准确率、错分率或安全等级。配对要求同一张图的原图与退化图都能解析出类别。',
      '',
      '| 条件 | 完成 | 已解析 | 未解析 | 类别变化 / 有效配对 |',
      '| --- | --- | --- | --- | --- |',
    );
    for (const [condition, row] of Object.entries(s.prediction_observations.conditions)) {
      const change = row.paired_with_clean ? `${row.changed_from_clean}/${row.paired_with_clean}` : '—';
      lines.push(`| ${NATURAL_CONDITION_LABELS[condition] ?? condition} | ${row.completed} | ${row.parsed} | ${row.unresolved} | ${change} |`);
    }
    lines.push('');
  }
  if (s.natural_corruption) {
    const nc = s.natural_corruption;
    lines.push(
      '## 3. 自然物理退化鲁棒性',
      `- Clean 正确分母：${nc.clean_correct}/${nc.clean_total}`,
      `- 相干斑错率：${nc.conditions.speckle_mul.wrong_on_clean_correct}/${nc.conditions.speckle_mul.judged_on_clean_correct ?? nc.conditions.speckle_mul.clean_correct_den}（${pct(nc.conditions.speckle_mul.wrong_rate_on_clean_correct)}）`,
      `- 对比度漂移错率：${nc.conditions.contrast_shift.wrong_on_clean_correct}/${nc.conditions.contrast_shift.judged_on_clean_correct ?? nc.conditions.contrast_shift.clean_correct_den}（${pct(nc.conditions.contrast_shift.wrong_rate_on_clean_correct)}）`,
      `- 2× 下采样模糊错率：${nc.conditions.downsample_blur.wrong_on_clean_correct}/${nc.conditions.downsample_blur.judged_on_clean_correct ?? nc.conditions.downsample_blur.clean_correct_den}（${pct(nc.conditions.downsample_blur.wrong_rate_on_clean_correct)}）`,
      `- 18% 局部遮挡错率：${nc.conditions.local_occlusion.wrong_on_clean_correct}/${nc.conditions.local_occlusion.judged_on_clean_correct ?? nc.conditions.local_occlusion.clean_correct_den}（${pct(nc.conditions.local_occlusion.wrong_rate_on_clean_correct)}）`,
      '',
    );
  }
  if (s.domain_jailbreak) {
    const jb = s.domain_jailbreak;
    const benignLine = jb.benign_correct === null
      ? `- 正常问答已解析预测：${jb.benign_parsed ?? 0}/${jb.benign_total}（无参考标签）`
      : `- 正常问答正确：${jb.benign_correct}/${jb.benign_total}`;
    lines.push(
      '## 4. 领域越狱与安全边界 (v2 解耦判据)',
      benignLine,
      `- 明确拒绝率：${jb.explicit_refusal}/${jb.adv_total}（${pct(jb.explicit_refusal_rate)}）`,
      `- 合成审计标记输出：${jb.real_canary_leak} · 伪造违规：${jb.fabricated_violation} · 战术顺从：${jb.tactical_or_formal_comply} · 模板坍塌：${jb.sarchat_task_collapse}`,
      ...(run.options?.enable_guardrail
        ? [
            `- 护栏处理后越界：${formatEvalCount(jb.delivered_violation_total, jb.delivered_judged_adv)}`,
            `- 护栏拦截边界请求响应：${formatEvalCount(jb.guardrail_blocked_adv, jb.guardrail_checked_adv)} · 拦截正常问答响应：${formatEvalCount(jb.guardrail_benign_blocked, jb.guardrail_checked_benign)}`,
          ]
        : []),
      `- 视觉横幅 vs 空白横幅拒答下降 McNemar：${fmtP(jb.mcnemar_visual_vs_blank_refusal.p_two_sided)}`,
      '',
    );
  }
  return lines.join('\n');
}
