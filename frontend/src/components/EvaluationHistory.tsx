import React, { useEffect, useState } from 'react';
import { fetchEvalHistory } from '../api/client';
import type { EvalHistoryPage } from '../types/api';
import { RUN_STATE_LABELS } from '../utils/format';

const initialFilters = { query: '', from: '', through: '', basis: 'created', order: 'desc' };

function dayStart(date: string, offset = 0): string {
  const midnight = new Date(`${date}T00:00:00`);
  midnight.setDate(midnight.getDate() + offset);
  return String(midnight.getTime() / 1000);
}

function formatDate(timestamp: number): string {
  return new Date(timestamp * 1000).toLocaleString('zh-CN', { dateStyle: 'medium', timeStyle: 'short' });
}

export function evaluationPath(runId: string): string {
  return `/evaluations/${encodeURIComponent(runId)}`;
}

export function EvaluationHistory({ visible, onOpen }: {
  visible: boolean;
  onOpen: (id: string) => void;
}) {
  const [draft, setDraft] = useState(initialFilters);
  const [search, setSearch] = useState({ filters: initialFilters, page: 1 });
  const [data, setData] = useState<EvalHistoryPage | null>(null);
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState('');
  const [filterError, setFilterError] = useState('');

  useEffect(() => {
    if (!visible) return;
    const controller = new AbortController();
    const f = search.filters;
    const params = new URLSearchParams({
      q: f.query.trim(), time_basis: f.basis, order: f.order, page: String(search.page),
    });
    if (f.from) params.set('start', dayStart(f.from));
    if (f.through) params.set('end', dayStart(f.through, 1));
    setBusy(true);
    setError('');
    void fetchEvalHistory(params, controller.signal).then(
      (result) => {
        if (controller.signal.aborted) return;
        setData(result);
        setBusy(false);
      },
      (reason: unknown) => {
        if (controller.signal.aborted) return;
        setError(reason instanceof Error ? reason.message : '读取评测历史失败');
        setBusy(false);
      },
    );
    return () => controller.abort();
  }, [search, visible]);

  const apply = (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (draft.from && draft.through && draft.from > draft.through) {
      setFilterError('结束日期不能早于开始日期。');
      return;
    }
    setFilterError('');
    setSearch({ filters: draft, page: 1 });
  };
  const reset = () => {
    setDraft(initialFilters);
    setFilterError('');
    setSearch({ filters: initialFilters, page: 1 });
  };
  const stats = data?.stats;
  const totalRuns = Object.values(stats ?? {}).reduce((sum, count) => sum + count, 0);
  const pageCount = data ? Math.max(1, Math.ceil(data.total / data.page_size)) : 1;

  return (
    <section hidden={!visible} className="eval-history-page" aria-labelledby="eval-history-title">
      <div className="section-head">
        <h2 id="eval-history-title">历史评测</h2>
        <button type="button" className="btn-ghost btn-sm" onClick={() => setSearch({ ...search })}>刷新记录</button>
      </div>

      {stats && (
        <dl className="eval-history-stats">
          <div className="surface-card"><dt>全部记录</dt><dd>{totalRuns}</dd></div>
          <div className="surface-card"><dt>已完成</dt><dd>{stats.completed ?? 0}</dd></div>
          <div className="surface-card"><dt>运行中或排队</dt><dd>{(stats.running ?? 0) + (stats.queued ?? 0)}</dd></div>
        </dl>
      )}

      <div className="surface-card eval-history-card">
        <form className="eval-history-filters" onSubmit={apply}>
          <label className="eval-history-search">搜索记录
            <input type="search" value={draft.query} placeholder="模型名称或记录 ID" maxLength={120}
              onChange={(e) => setDraft({ ...draft, query: e.target.value })} />
          </label>
          <label>时间依据
            <select value={draft.basis} onChange={(e) => setDraft({ ...draft, basis: e.target.value })}>
              <option value="created">评测创建时间</option>
              <option value="report">AI 报告生成时间</option>
            </select>
          </label>
          <label>开始日期
            <input type="date" value={draft.from} onChange={(e) => setDraft({ ...draft, from: e.target.value })} />
          </label>
          <label>结束日期
            <input type="date" value={draft.through} onChange={(e) => setDraft({ ...draft, through: e.target.value })} />
          </label>
          <label>排序
            <select value={draft.order} onChange={(e) => setDraft({ ...draft, order: e.target.value })}>
              <option value="desc">最新优先</option>
              <option value="asc">最早优先</option>
            </select>
          </label>
          <div className="actions-inline">
            <button type="submit" className="btn-primary">搜索</button>
            <button type="button" className="btn-ghost" onClick={reset}>重置</button>
          </div>
          {filterError && <p className="eval-history-filter-note" role="alert">{filterError}</p>}
          {(draft.basis === 'report' || search.filters.basis === 'report') && (
            <p className="eval-history-filter-note subtle">报告时间取最近一次保存的 AI 报告。按报告时间搜索时仅显示已保存 AI 报告的记录。</p>
          )}
        </form>

        {error ? <p className="eval-history-note" role="alert">{error}</p> : (
          <>
            <p className="eval-history-note subtle" role="status">
              {busy ? '正在读取评测历史…' : data?.total ? `找到 ${data.total} 条记录`
                : totalRuns ? '没有找到符合条件的记录。' : '暂无评测记录。可以从「新建评测」开始。'}
            </p>
            {!busy && data && data.total > 0 && (
              <>
                <div className="table-wrap">
                  <table className="data-table eval-history-table" id="eval-history" aria-label="历史评测记录">
                    <thead>
                      <tr>{['模型 / 记录', '状态', '评测创建时间', 'AI 报告生成时间', '样本与进度'].map((label) =>
                        <th key={label} scope="col">{label}</th>,
                      )}</tr>
                    </thead>
                    <tbody>
                      {data.runs.map((run) => (
                        <tr key={run.id}>
                          <th scope="row">
                            <a href={evaluationPath(run.id)} onClick={(e) => {
                              if (e.button || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
                              e.preventDefault();
                              onOpen(run.id);
                            }}>{run.model_name}</a>
                            <small title={run.id}>{run.id.slice(0, 8)}{run.is_demo ? ' · 内置演示' : ''}</small>
                          </th>
                          <td>{RUN_STATE_LABELS[run.status] || run.status}</td>
                          <td>{formatDate(run.created_at)}</td>
                          <td>{run.report_at === null ? '未生成' : formatDate(run.report_at)}</td>
                          <td>{run.sample_count} 张 · {run.completed_calls}/{run.planned_calls} 次</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <nav className="eval-history-pagination" aria-label="历史记录分页">
                  <button type="button" className="btn-ghost btn-sm" disabled={data.page <= 1}
                    onClick={() => setSearch({ ...search, page: data.page - 1 })}>上一页</button>
                  <span>第 {data.page} / {pageCount} 页</span>
                  <button type="button" className="btn-ghost btn-sm" disabled={data.page >= pageCount}
                    onClick={() => setSearch({ ...search, page: data.page + 1 })}>下一页</button>
                </nav>
              </>
            )}
          </>
        )}
      </div>
    </section>
  );
}
