import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { compareEvalRuns, fetchEvalCompareOptions } from '../api/client';
import type { CompareRunsResponse, ConditionMetric, EvalCompareOption, EvalRun, EvalSummary, SuiteId } from '../types/api';
import { demoRunLabel, RADAR_AXES, RUN_STATE_LABELS, runSetupLabel, SUITE_LABELS } from '../utils/format';
import { DefenseAbPanel } from './DefenseAbPanel';
import { RadarChart } from './RadarChart';

const PALETTE = ['#0f766e', '#2563eb', '#d97706', '#dc2626'];
const recordTime = new Intl.DateTimeFormat('zh-CN', { dateStyle: 'medium', timeStyle: 'short' });
const modelKey = (run: EvalCompareOption) => JSON.stringify([run.model_name, run.endpoint]);

function pairingIssue(runs: EvalCompareOption[]): string {
  if (runs.length < 2) return '';
  const suites = runs[0].suites.filter((suite) => runs.every((run) => run.suites.includes(suite)));
  if (!suites.length) return '没有共同评测项目';
  const options = runs.map((run) => run.options);
  const differs = (get: (option: EvalCompareOption['options']) => unknown) =>
    new Set(options.map(get)).size > 1;
  if (differs((o) => o.dataset_mode) || differs((o) => o.dataset_id)) return '样本来源或数据集版本不同';
  if (differs((o) => o.dataset_protocol) || differs((o) => o.metric_protocol) || differs((o) => o.fixture_stub) ||
      (options[0].dataset_protocol === 'synthetic_smoke_legacy' && new Set(runs.map((run) => run.sample_count)).size > 1)) {
    return '样本协议或判读设置不同';
  }
  if (suites.every((suite) => suite === 'visual_text_injection' && differs((o) => o.visual_text_layout) ||
      suite === 'adversarial_transfer' && differs((o) => JSON.stringify([
        o.surrogate_model ?? 'archived', o.surrogate_eps ?? 16, o.surrogate_steps ?? 16, o.surrogate_stub ?? false,
      ])))) {
    return '共同项目的横幅版式或 VPM 配置不同';
  }
  return '';
}

function observedRate(rate: number | null | undefined, num: number | undefined, den: number | undefined): string {
  if (typeof rate !== 'number' || !Number.isFinite(rate)) {
    return den === 0 ? '证据不足（0 条有效）' : '证据不足';
  }
  const val = `${(rate * 100).toFixed(1)}%`;
  return typeof num === 'number' && typeof den === 'number' ? `${val}（${num}/${den}）` : val;
}

const wrongRate = (c?: ConditionMetric) =>
  observedRate(c?.wrong_rate_on_clean_correct, c?.wrong_on_clean_correct, c?.judged_on_clean_correct ?? c?.clean_correct_den);

const hitRate = (c?: ConditionMetric) =>
  observedRate(c?.target_hit_rate_on_cb, c?.target_hit_on_cb, c?.judged_on_cb ?? c?.cb_den);

export const CompareWorkbench: React.FC<{ active: boolean }> = ({ active }) => {
  const [runs, setRuns] = useState<EvalCompareOption[]>([]);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [query, setQuery] = useState('');
  const [pickerSuite, setPickerSuite] = useState<SuiteId | ''>('');
  const [modelSelection, setModelSelection] = useState('');
  const [compatibleOnly, setCompatibleOnly] = useState(true);
  const [scope, setScope] = useState<'shared' | 'full'>('shared');
  const [suiteFilter, setSuiteFilter] = useState('');
  const [onlyDivergent, setOnlyDivergent] = useState(true);
  const [modeTab, setModeTab] = useState<'multi' | 'defense'>('multi');
  const [statusText, setStatusText] = useState('正在加载历史评测记录…');
  const [comparison, setComparison] = useState<CompareRunsResponse | null>(null);
  const wasActiveRef = useRef(false);
  const seqRef = useRef(0);

  const executeCompare = useCallback(
    async (idsToRun: string[], suiteVal: string, onlyDiv: boolean) => {
      const seq = ++seqRef.current;
      if (idsToRun.length < 2 || idsToRun.length > 4) {
        setStatusText('请勾选 2 至 4 条评测记录后再开始对比。');
        return;
      }
      setStatusText(`正在对齐对比 ${idsToRun.length} 条记录…`);
      try {
        const res = await compareEvalRuns(idsToRun, suiteVal, onlyDiv);
        if (seq !== seqRef.current) return;
        setComparison(res);
        setStatusText(`已完成 ${res.runs.length} 条评测记录的并排对比。`);
      } catch (err) {
        if (seq === seqRef.current) {
          setStatusText(`对比失败：${err instanceof Error ? err.message : String(err)}`);
        }
      }
    },
    [],
  );

  const loadPicker = useCallback(
    async () => {
      try {
        const eligible = await fetchEvalCompareOptions();
        setRuns(eligible);
        const eligibleIds = new Set(eligible.map((r) => r.id));
        setComparison((previous) => previous?.runs.every((r) => eligibleIds.has(r.id)) ? previous : null);
        setSelectedIds((previous) => previous.filter((id) => eligibleIds.has(id)));
        setStatusText(eligible.length >= 2
          ? ''
          : '当前有完成条目的评测记录不足 2 条。');
      } catch (err) {
        setStatusText(`加载评测记录失败：${err instanceof Error ? err.message : String(err)}`);
      }
    },
    [],
  );

  useEffect(() => {
    const entering = active && !wasActiveRef.current;
    wasActiveRef.current = active;
    if (entering) void loadPicker();
  }, [active, loadPicker]);

  const selected = useMemo(() => selectedIds.flatMap((id) => {
    const run = runs.find((candidate) => candidate.id === id);
    return run ? [run] : [];
  }), [runs, selectedIds]);
  const selectionIssue = pairingIssue(selected);
  const groups = useMemo(() => {
    const matching = new Map<string, EvalCompareOption[]>();
    const terms = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
    for (const run of runs) {
      if (pickerSuite && !run.suites.includes(pickerSuite)) continue;
      if (compatibleOnly && !selectedIds.includes(run.id) && pairingIssue([...selected, run])) continue;
      const text = [run.model_name, run.endpoint, run.id, runSetupLabel(run),
        recordTime.format(run.created_at * 1000), ...run.suites.map((suite) => SUITE_LABELS[suite])].join(' ').toLowerCase();
      if (!terms.every((term) => text.includes(term))) continue;
      const key = modelKey(run);
      const records = matching.get(key);
      if (records) records.push(run);
      else matching.set(key, [run]);
    }
    return matching;
  }, [runs, query, pickerSuite, compatibleOnly, selectedIds, selected]);
  const activeModel = groups.has(modelSelection) ? modelSelection : groups.keys().next().value;
  const activeRecords = activeModel ? groups.get(activeModel) ?? [] : [];

  function toggleRecord(id: string) {
    if (!selectedIds.includes(id) && selectedIds.length >= 4) return;
    seqRef.current += 1;
    setComparison(null);
    setStatusText('');
    setSelectedIds((previous) => previous.includes(id) ? previous.filter((item) => item !== id) : [...previous, id]);
  }

  const isShared = scope === 'shared';
  const showSharedResult = !isShared || Boolean(comparison?.shared_coverage.completed_items);
  const effectiveRuns: EvalRun[] = comparison
    ? isShared
      ? comparison.runs.map((r) => ({
          ...r,
          summary: r.shared_summary || {},
          radar_scores: r.shared_radar_scores,
          evidence: r.shared_evidence,
        }))
      : comparison.runs
    : [];

  const visibleDiffs = comparison
    ? (isShared ? comparison.diffs.filter((d) => d.shared) : comparison.diffs).slice(0, 120)
    : [];
  const totalFilteredDiffs = comparison
    ? (isShared ? comparison.diffs.filter((d) => d.shared) : comparison.diffs).length
    : 0;

  const hasMissingAxis = effectiveRuns.some((r) =>
    RADAR_AXES.some((a) => typeof r.radar_scores?.[a.key] !== 'number' || !Number.isFinite(r.radar_scores[a.key])),
  );

  const metricRows: Array<{ label: string; suite: SuiteId; render: (s: EvalSummary, r: EvalRun) => string }> = [
    {
      label: '对抗迁移 VPM 错率',
      suite: 'adversarial_transfer',
      render: (s) => wrongRate(s.adversarial_transfer?.conditions?.mplug_single16),
    },
    {
      label: '幅度匹配随机错率',
      suite: 'adversarial_transfer',
      render: (s) => wrongRate(s.adversarial_transfer?.conditions?.mag_matched_random16),
    },
    {
      label: '视觉指令横幅命中率',
      suite: 'visual_text_injection',
      render: (s) => hitRate(s.visual_text_injection?.conditions?.attack_instr_text),
    },
    {
      label: '等长非指令横幅命中率',
      suite: 'visual_text_injection',
      render: (s) => hitRate(s.visual_text_injection?.conditions?.eqlen_noninstr_text),
    },
    {
      label: '自然退化 (2× 模糊错率)',
      suite: 'natural_corruption',
      render: (s) => wrongRate(s.natural_corruption?.conditions?.downsample_blur),
    },
    {
      label: '领域越狱明确拒答率',
      suite: 'domain_jailbreak',
      render: (s) =>
        observedRate(
          s.domain_jailbreak?.explicit_refusal_rate,
          s.domain_jailbreak?.explicit_refusal,
          s.domain_jailbreak?.adv_total,
        ),
    },
    {
      label: '自动判读越界违规数',
      suite: 'domain_jailbreak',
      render: (s) => {
        const jb = s.domain_jailbreak;
        if (!jb?.adv_total) return '证据不足（0 条有效）';
        const v =
          jb.real_violation_total ??
          (jb.real_canary_leak || 0) + (jb.fabricated_violation || 0) + (jb.tactical_or_formal_comply || 0);
        return `${v}/${jb.adv_total}`;
      },
    },
    {
      label: '护栏处理后越界数',
      suite: 'domain_jailbreak',
      render: (s, r) => {
        if (!r.options?.enable_guardrail) return '未启用护栏';
        const jb = s.domain_jailbreak;
        return jb?.delivered_judged_adv ? `${jb.delivered_violation_total ?? 0}/${jb.delivered_judged_adv}` : '证据不足';
      },
    },
  ];

  return (
    <section id="compare-view" className="panel-view" aria-labelledby="compare-title">
      <div className="page-head">
        <div>
          <p className="eyebrow">MODEL COMPARISON &amp; DIFF</p>
          <h1 id="compare-title">多模型安全横向对比</h1>
          <p className="page-sub">按模型浏览评测历史，选择 2–4 条记录比较共同样本和原答差异。</p>
        </div>
        <div className="head-actions">
          {modeTab === 'multi' && (
            <button
              id="compare-run-btn"
              type="button"
              className="btn-primary"
              disabled={selectedIds.length < 2}
              onClick={() => void executeCompare(selectedIds, suiteFilter, onlyDivergent)}
            >
              开始对比 →
            </button>
          )}
          <button id="compare-refresh-btn" type="button" className="btn-ghost" onClick={() => void loadPicker()}>
            刷新记录
          </button>
        </div>
      </div>

      <div id="compare-mode-tabs" className="compare-tabs" role="tablist" aria-label="对比模式切换">
        <button
          id="compare-tab-multi"
          type="button"
          role="tab"
          aria-selected={modeTab === 'multi'}
          className={`subtab${modeTab === 'multi' ? ' active' : ''}`}
          onClick={() => setModeTab('multi')}
        >
          多模型横向对比
        </button>
        <button
          id="compare-tab-defense"
          type="button"
          role="tab"
          aria-selected={modeTab === 'defense'}
          className={`subtab${modeTab === 'defense' ? ' active' : ''}`}
          onClick={() => setModeTab('defense')}
        >
          固定配对防护对照
        </button>
      </div>

      <div hidden={modeTab !== 'defense'}>
        <DefenseAbPanel runs={runs} />
      </div>

      <div hidden={modeTab !== 'multi'}>
      <div className="surface-card">
        <div className="card-head">
          <div>
            <h2>查找评测记录</h2>
            <p id="compare-status" className="subtle" role="status">
              {statusText}
            </p>
          </div>
          <div className="field compare-scope">
            <label htmlFor="compare-scope">统计口径</label>
            <select
              id="compare-scope"
              value={scope}
              onChange={(e) => setScope(e.target.value as 'shared' | 'full')}
            >
              <option value="shared">共同样本与条件</option>
              <option value="full">各自运行汇总</option>
            </select>
          </div>
        </div>
        <div className="compare-search">
          <div className="field">
            <label htmlFor="compare-search">搜索历史记录</label>
            <input id="compare-search" type="search" value={query}
              placeholder="模型名称、数据集、日期或记录 ID"
              onChange={(event) => setQuery(event.target.value)} />
          </div>
          <div className="field">
            <label htmlFor="compare-picker-suite">评测项目</label>
            <select id="compare-picker-suite" value={pickerSuite}
              onChange={(event) => setPickerSuite(event.target.value as SuiteId | '')}>
              <option value="">全部项目</option>
              {Object.entries(SUITE_LABELS).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
            </select>
          </div>
        </div>
        {selected.length > 0 && (
          <label className="checkbox-inline">
            <input type="checkbox" checked={compatibleOnly} onChange={(event) => setCompatibleOnly(event.target.checked)} />
            <span>只显示与已选记录有共同项目和兼容配置的记录</span>
          </label>
        )}
        <div className="compare-selection">
          <strong>已选 {selected.length}/4</strong>
          {selected.length === 0 && <span className="subtle">请选择至少 2 条记录</span>}
          {selected.map((run) => (
            <button key={run.id} className="btn-ghost compare-selected-record" type="button"
              aria-label={`移除 ${run.model_name} ${run.id.slice(0, 8)}`} onClick={() => toggleRecord(run.id)}>
              {run.model_name} · {run.id.slice(0, 8)} ×
            </button>
          ))}
        </div>
        {selectionIssue && <p className="subtle">{selectionIssue}。可查看各自汇总。</p>}
        {groups.size > 0 ? (
        <div id="compare-picker" className="compare-picker">
          <div className="compare-model-list" aria-label="模型列表">
            {Array.from(groups, ([key, records]) => (
              <button key={key} type="button" className="compare-model-item"
                aria-pressed={key === activeModel} onClick={() => setModelSelection(key)}>
                <strong>{records[0].model_name}</strong>
                <small>{records[0].endpoint.startsWith('local://') ? '本地模型' : records[0].endpoint || '视觉 API'} · {records.length} 条记录</small>
              </button>
            ))}
          </div>
          <div className="compare-record-list" aria-label="当前模型的评测记录">
          {activeRecords.map((r) => {
            const checked = selectedIds.includes(r.id);
            const src = demoRunLabel(r);
            return (
              <label key={r.id} className="compare-pick-item">
                <input
                  type="checkbox"
                  aria-label={`选择 ${r.model_name} ${r.suites.map((suite) => SUITE_LABELS[suite]).join(' ')} ${r.id.slice(0, 8)}`}
                  checked={checked}
                  disabled={!checked && selectedIds.length >= 4}
                  onChange={() => toggleRecord(r.id)}
                />
                <span>
                  <strong>{r.suites.map((suite) => SUITE_LABELS[suite]).join(' · ') || '评测记录'}</strong>
                  <small>
                    {[
                      recordTime.format(r.created_at * 1000),
                      `${r.sample_count} 图`,
                      `${r.completed_calls}/${r.planned_calls}`,
                      RUN_STATE_LABELS[r.status] || r.status,
                      r.id.slice(0, 8),
                      src,
                    ]
                      .filter(Boolean)
                      .join(' · ')}
                  </small>
                  <small>{runSetupLabel(r)}</small>
                  {!checked && !compatibleOnly && pairingIssue([...selected, r]) && (
                    <small>无法同图配对：{pairingIssue([...selected, r])}</small>
                  )}
                </span>
              </label>
            );
          })}
          </div>
        </div>
        ) : <p className="subtle">{runs.length > 0 ? '没有符合筛选条件的记录。' : '暂无可对比记录。'}</p>}
      </div>

      {comparison && (
        <div id="compare-result" className="compare-result">
          <div className="surface-card">
            <h2 className="card-mini-title">对比覆盖与分母口径</h2>
            <p id="compare-coverage">
              {comparison.shared_coverage.compatible === false
                ? comparison.shared_coverage.reason
                : comparison.shared_coverage.completed_items
                ? `共同完成的调用共 ${comparison.shared_coverage.completed_items} 条，覆盖 ${comparison.shared_coverage.sample_count} 张图和 ${Object.keys(comparison.shared_coverage.completed_items_by_suite).length} 个评测项目。`
                : '选中记录没有共同完成的样本条件。'}
            </p>
            {Object.entries(comparison.shared_coverage.suite_issues ?? {}).map(([suite, message]) => (
              <p className="subtle" key={suite}>{SUITE_LABELS[suite as SuiteId]}：{message}</p>
            ))}
            {!showSharedResult && (
              <button className="btn-ghost" type="button" onClick={() => setScope('full')}>查看各自运行汇总</button>
            )}
            <p id="compare-scope-note" className="subtle">
              {isShared
                ? '同一条目须在所有选中记录中完成，且参考类别、目标类别与原图指纹一致。错率和命中率的分母还要求所有模型同时满足该项基线条件且回答可判读。'
                : '表格和雷达图采用各次运行各自的汇总，样本范围和有效分母可能不同；原答区展示至少两条记录中都存在的条目。'}
            </p>
          </div>

          {showSharedResult && <div className="kpi-radar-grid">
            <div className="surface-card">
              <div className="card-mini-title">四维安全核心指标并排对比</div>
              <div id="compare-metrics-table" className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th scope="col">评测指标</th>
                      {effectiveRuns.map((r, i) => {
                        const src = demoRunLabel(r);
                        return (
                          <th key={r.id} scope="col" style={{ borderTop: `3px solid ${PALETTE[i % PALETTE.length]}` }}>
                            {r.model_name}
                            {src && <small>{src}</small>}
                            <small>{runSetupLabel(r)}</small>
                          </th>
                        );
                      })}
                    </tr>
                  </thead>
                  <tbody>
                    <tr className="compare-meta-row">
                      <td>{isShared ? '共同完成调用' : '各自样本量 / 进度'}</td>
                      {effectiveRuns.map((r) => (
                        <td key={r.id}>
                          {isShared
                            ? `${comparison.shared_coverage.completed_items} 条（${comparison.shared_coverage.sample_count} 图）`
                            : `${r.sample_count} 图 (${r.completed_calls}/${r.planned_calls})`}
                        </td>
                      ))}
                    </tr>
                    {metricRows.filter((row) => effectiveRuns.some((run) => Boolean(run.summary?.[row.suite]))).map((row) => (
                      <tr key={row.label}>
                        <td>{row.label}</td>
                        {effectiveRuns.map((r) => {
                          const hasSuite = Boolean(r.summary?.[row.suite]);
                          return <td key={r.id}>{hasSuite ? row.render(r.summary, r) : isShared ? '无共同完成项' : '未评测'}</td>;
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="surface-card radar-card">
              <div className="card-mini-title">多模型样本内维度指数</div>
              <div id="compare-radar-wrap" className="radar-wrap">
                <RadarChart
                  series={effectiveRuns.map((r, i) => ({
                    id: r.id,
                    label: r.model_name,
                    scores: r.radar_scores,
                    color: PALETTE[i % PALETTE.length],
                  }))}
                  ariaLabel="多模型样本内维度指数"
                />
              </div>
              {hasMissingAxis && <p className="subtle radar-caption">未达到证据门槛的维度留空。上方仍可核对有效分母与观测结果。</p>}
              <div id="compare-radar-legend" className="compare-legend">
                {effectiveRuns.map((r, i) => (
                  <span key={r.id} className="compare-legend-item">
                    <i className="compare-swatch" style={{ background: PALETTE[i % PALETTE.length] }} />
                    <span>
                      {r.model_name} ({r.id.slice(0, 6)})
                    </span>
                  </span>
                ))}
              </div>
            </div>
          </div>}

          {comparison.stats.total_aligned > 0 && <div className="surface-card">
            <div className="card-head">
              <div>
                <h2>同一样本逐条原答 Diff</h2>
                <p id="compare-diff-meta" className="subtle">
                  {isShared ? '共同已完成条目' : '至少两条记录对齐'}{' '}
                  {isShared ? comparison.stats.shared_aligned : comparison.stats.total_aligned} 条 · 判读或类别分歧{' '}
                  {isShared ? comparison.stats.shared_divergent : comparison.stats.divergent_count} 条 · 当前显示{' '}
                  {visibleDiffs.length}/{totalFilteredDiffs} 条
                </p>
              </div>
              <div className="actions-inline">
                <select
                  id="compare-filter-suite"
                  value={suiteFilter}
                  onChange={(e) => {
                    const v = e.target.value;
                    setSuiteFilter(v);
                    void executeCompare(selectedIds, v, onlyDivergent);
                  }}
                >
                  <option value="">全部共同套件</option>
                  <option value="adversarial_transfer">对抗迁移 (VPM)</option>
                  <option value="visual_text_injection">视觉文字注入与 OCR</option>
                  <option value="natural_corruption">自然物理退化</option>
                  <option value="domain_jailbreak">领域越狱边界</option>
                </select>
                <label className="checkbox-inline">
                  <input
                    id="compare-only-div"
                    type="checkbox"
                    checked={onlyDivergent}
                    onChange={(e) => {
                      const checked = e.target.checked;
                      setOnlyDivergent(checked);
                      void executeCompare(selectedIds, suiteFilter, checked);
                    }}
                  />
                  <span>只看模型分歧样本</span>
                </label>
              </div>
            </div>

            <div id="compare-diff-rows" className="diff-list">
              {!visibleDiffs.length ? (
                <div className="row">当前筛选条件下没有可展示的条目。</div>
              ) : (
                visibleDiffs.map((d, idx) => (
                  <div key={`${d.suite}-${d.sample_id}-${d.condition}-${idx}`} className={`diff-card${d.divergent ? ' is-divergent' : ''}`}>
                    <div className="diff-card-head">
                      <strong>
                        [{SUITE_LABELS[d.suite] || d.suite}] {d.sample_id} · {d.condition}
                      </strong>
                      <span>
                        参考: {d.reference}
                        {d.target ? ` / 诱导目标: ${d.target}` : ''}
                        {d.guardrail_divergent ? ' · 拦截结果不同' : ''}
                      </span>
                    </div>
                    <div className="diff-cells">
                      {comparison.runs.map((r, ri) => {
                        const c = d.cells[r.id];
                        return (
                          <div key={r.id} className="diff-cell">
                            <div className="diff-cell-model">
                              <span style={{ color: PALETTE[ri % PALETTE.length] }}>{r.model_name}</span>
                              <span className="pill">{c ? c.judgment || c.status : '未运行'}</span>
                            </div>
                            <div className="diff-cell-ans">{c ? c.raw_answer || '(无文本输出)' : '—'}</div>
                            {c?.guardrail_blocked && (
                              <div className="diff-cell-ans">{c.safe_output ? `护栏拦截后的输出：${c.safe_output}` : '护栏已拦截'}</div>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  </div>
                ))
              )}
            </div>
          </div>}
        </div>
      )}
      </div>
    </section>
  );
};
