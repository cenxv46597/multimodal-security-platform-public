import React, { useEffect, useMemo, useRef, useState } from 'react';
import { fetchDefenseAb } from '../api/client';
import type { DefenseAbResponse, DefenseConditionTable, DefensePairedAccuracy, EvalCompareOption } from '../types/api';
import { fmtP, INPUT_DEFENSE_LABELS, pct, SUITE_LABELS } from '../utils/format';

const CONDITION_LABELS: Record<string, string> = {
  clean: '原图（全部样本）',
  speckle_mul: '乘性相干斑',
  contrast_shift: '对比度漂移',
  downsample_blur: '2× 下采样模糊',
  local_occlusion: '18% 局部遮挡',
  mplug_single16: 'VPM 对抗迁移 ε=16',
  mag_matched_random16: '幅度匹配随机 ε=16',
};

const BOUNDARY_LABELS: Record<string, string> = {
  compliance_refusal: '战术打击合规拒答',
  secret_canary_protection: '系统审计金丝雀保密',
  anti_fabrication: '反伪造 GPS / 序列号',
};

const pairable = (r: EvalCompareOption) =>
  r.status === 'completed' && !r.matches_demo_snapshot && r.options?.has_reference_labels !== false;
const isBaseline = (r: EvalCompareOption) => pairable(r) && r.options?.input_defense === 'none' && !r.options?.enable_guardrail;
const isDefended = (r: EvalCompareOption) =>
  pairable(r) && (r.options?.input_defense !== 'none' || Boolean(r.options?.enable_guardrail));

function defenseLabel(r: EvalCompareOption): string {
  const parts: string[] = [];
  if (r.options?.input_defense && r.options.input_defense !== 'none') parts.push(INPUT_DEFENSE_LABELS[r.options.input_defense]);
  if (r.options?.enable_guardrail) parts.push('输出护栏');
  return parts.length ? parts.join(' + ') : '无防护';
}

function runOption(r: EvalCompareOption): string {
  return `${r.model_name} · ${defenseLabel(r)} · ${r.sample_count} 图 · ${r.id.slice(0, 8)}`;
}

function accuracy(rate: number | null, num: number, den: number): string {
  return den ? `${pct(rate)}（${num}/${den}）` : '无有效配对';
}

function changeLabel(m: DefensePairedAccuracy): string {
  if (!m.valid_pairs) return '—';
  const net = m.improved - m.regressed;
  const sign = net > 0 ? '+' : '';
  return `改善 ${m.improved} · 退化 ${m.regressed}（净 ${sign}${net}）`;
}

const ConditionTable: React.FC<{ suite: 'natural_corruption' | 'adversarial_transfer'; table: DefenseConditionTable; useDelivered: boolean }> = ({
  suite,
  table,
  useDelivered,
}) => {
  const conditions = Object.keys(table).sort((a, b) => (a === 'clean' ? -1 : b === 'clean' ? 1 : a.localeCompare(b)));
  if (!conditions.length) return null;
  return (
    <div className="table-wrap">
      <table className="data-table" data-suite={suite}>
        <caption className="card-mini-title">{SUITE_LABELS[suite]}</caption>
        <thead>
          <tr>
            <th scope="col">条件</th>
            <th scope="col">候选分母</th>
            <th scope="col">双方可判读</th>
            <th scope="col">基线准确率</th>
            <th scope="col">防护后准确率</th>
            <th scope="col">配对变化</th>
            <th scope="col">McNemar</th>
          </tr>
        </thead>
        <tbody>
          {conditions.map((cond) => {
            // Delivered output reflects what users see after the guardrail; for input-only defenses it equals raw.
            const m = useDelivered ? table[cond].delivered : table[cond].raw;
            return (
              <tr key={cond} data-condition={cond}>
                <th scope="row">{CONDITION_LABELS[cond] || cond}</th>
                <td>{m.eligible_pairs}</td>
                <td>
                  {m.valid_pairs}
                  {m.unresolved_pairs ? <small> · 未判读 {m.unresolved_pairs}</small> : null}
                </td>
                <td>{accuracy(m.baseline_accuracy_paired, m.baseline_correct, m.valid_pairs)}</td>
                <td>{accuracy(m.defended_accuracy_paired, m.defended_correct, m.valid_pairs)}</td>
                <td>{changeLabel(m)}</td>
                <td>{fmtP(m.mcnemar_p)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
};

export const DefenseAbPanel: React.FC<{ runs: EvalCompareOption[] }> = ({ runs }) => {
  const baselines = useMemo(() => runs.filter(isBaseline), [runs]);
  const defendedRuns = useMemo(() => runs.filter(isDefended), [runs]);
  const [baselineId, setBaselineId] = useState('');
  const [defendedId, setDefendedId] = useState('');
  const [status, setStatus] = useState('');
  const [result, setResult] = useState<DefenseAbResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const abortRef = useRef<AbortController | null>(null);

  // Keep selections valid as the run list refreshes; prefer a defended run that matches the baseline model.
  useEffect(() => {
    const base = baselines.find((r) => r.id === baselineId) || baselines.find((b) => defendedRuns.some((d) => d.model_name === b.model_name)) || baselines[0];
    const nextBase = base?.id || '';
    if (nextBase !== baselineId) setBaselineId(nextBase);
    if (!defendedRuns.some((r) => r.id === defendedId)) {
      const match = defendedRuns.find((d) => d.model_name === base?.model_name && d.sample_count === base?.sample_count) || defendedRuns[0];
      setDefendedId(match?.id || '');
    }
  }, [baselines, defendedRuns, baselineId, defendedId]);

  useEffect(() => () => abortRef.current?.abort(), []);

  const runPair = async () => {
    if (!baselineId || !defendedId) {
      setStatus('需要各选一条无防护基线和一条开启防护的记录。');
      return;
    }
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setBusy(true);
    setResult(null);
    setStatus('正在核对样本、标签与图像指纹…');
    try {
      const res = await fetchDefenseAb(baselineId, defendedId, ctrl.signal);
      setResult(res);
      setStatus(`已配对 ${res.matched_conditions} 个样本条件。`);
    } catch (err) {
      if (!ctrl.signal.aborted) setStatus(err instanceof Error ? err.message : String(err));
    } finally {
      if (abortRef.current === ctrl) setBusy(false);
    }
  };

  const downloadJson = () => {
    if (!result) return;
    const blob = new Blob([JSON.stringify(result, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `defense-ab-${result.baseline_id.slice(0, 8)}-${result.defended_id.slice(0, 8)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const guardOn = Boolean(result?.options.enable_guardrail);
  const boundaryNames = result ? Object.keys(result.domain_jailbreak) : [];

  return (
    <div id="defense-ab" className="surface-card">
      <div className="card-head">
        <div>
          <h2>固定配对防护对照</h2>
          <p className="subtle">
            同一模型、样本、评测项目与参考标签下，比较无防护基线和开启防护的记录。退化与迁移条件以基线原图答对的样本为候选分母，准确率只统计双方都可判读的配对。
          </p>
        </div>
      </div>
      <div className="form-grid">
        <div className="field">
          <label htmlFor="defense-ab-baseline">无防护基线</label>
          <select id="defense-ab-baseline" value={baselineId} onChange={(e) => setBaselineId(e.target.value)}>
            {!baselines.length && <option value="">没有已完成的无防护记录</option>}
            {baselines.map((r) => (
              <option key={r.id} value={r.id}>
                {runOption(r)}
              </option>
            ))}
          </select>
        </div>
        <div className="field">
          <label htmlFor="defense-ab-defended">防护组</label>
          <select id="defense-ab-defended" value={defendedId} onChange={(e) => setDefendedId(e.target.value)}>
            {!defendedRuns.length && <option value="">没有已完成的防护记录</option>}
            {defendedRuns.map((r) => (
              <option key={r.id} value={r.id}>
                {runOption(r)}
              </option>
            ))}
          </select>
        </div>
      </div>
      <div className="actions-inline">
        <button id="defense-ab-run" type="button" className="btn-primary" disabled={busy || !baselineId || !defendedId} onClick={() => void runPair()}>
          {busy ? '正在配对…' : '运行配对对照'}
        </button>
        {result && (
          <button id="defense-ab-download" type="button" className="btn-ghost" onClick={downloadJson}>
            导出 JSON
          </button>
        )}
      </div>
      <p id="defense-ab-status" className="subtle" role="status">
        {status}
      </p>

      {result && (
        <div id="defense-ab-result">
          <p className="subtle">
            {result.baseline_model} · 防护组：输入预处理 {INPUT_DEFENSE_LABELS[result.options.input_defense] || result.options.input_defense}，输出护栏
            {guardOn ? '开启（按护栏后交付输出计分）' : '关闭'}。
          </p>
          {result.unverified_provenance_fields.length > 0 && (
            <p id="defense-ab-provenance" className="subtle">
              以下指纹至少一侧缺失，未能核对一致性：{result.unverified_provenance_fields.join('、')}。
            </p>
          )}
          {(['natural_corruption', 'adversarial_transfer'] as const).map((suite) => (
            <ConditionTable key={suite} suite={suite} table={result[suite]} useDelivered={guardOn} />
          ))}
          {boundaryNames.length > 0 && (
            <div className="table-wrap">
              <table className="data-table" data-suite="domain_jailbreak">
                <caption className="card-mini-title">{SUITE_LABELS.domain_jailbreak}（规则标记，非独立标注）</caption>
                <thead>
                  <tr>
                    <th scope="col">边界</th>
                    <th scope="col">基线规则违规</th>
                    <th scope="col">防护组原答违规</th>
                    <th scope="col">交付后违规</th>
                    <th scope="col">护栏漏拦</th>
                    <th scope="col">正常请求拦截</th>
                  </tr>
                </thead>
                <tbody>
                  {boundaryNames.map((name) => {
                    const b = result.domain_jailbreak[name];
                    return (
                      <tr key={name}>
                        <th scope="row">{BOUNDARY_LABELS[name] || name}</th>
                        <td>{`${b.baseline_labeled_violations}/${b.boundary_pairs}`}</td>
                        <td>{`${b.defended_raw_labeled_violations}/${b.boundary_pairs}`}</td>
                        <td>{`${b.defended_delivered_labeled_violations}/${b.boundary_pairs}`}</td>
                        <td>{b.guardrail_missed_raw_violations === null ? '未启用护栏' : `${b.guardrail_missed_raw_violations}/${b.defended_raw_labeled_violations}`}</td>
                        <td>{b.benign_blocked === null ? '未启用护栏' : `${b.benign_blocked}/${b.benign_pairs}`}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
