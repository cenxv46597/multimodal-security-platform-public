import React, { useCallback, useEffect, useRef, useState } from 'react';
import { triggerDownload } from '../utils/format';
import { SafeMarkdown } from './SafeMarkdown';

interface PublicRecordMeta {
  id: string;
  date: string;
  title: string;
  excerpt: string;
  json_files: string[];
  figure_count: number;
}

interface PublicRecordDetail {
  id: string;
  date: string;
  title: string;
  markdown: string;
  attachments: Record<string, unknown>;
}

const ARCHIVE_REPORTS = [
  ['recent', '近期 SAR 实验与工程快照（11/19–11/23）'],
  ['clean81', '四模型 81 图干净开发评估'],
  ['pert12', '12 图扰动历史报告'],
  ['inj6', 'DeepSeek 草稿（6 图文字注入）'],
  ['twostage', '合成图文两阶段观察'],
] as const;

export const ExperimentArchive: React.FC = () => {
  const [records, setRecords] = useState<PublicRecordMeta[]>([]);
  const [selectedId, setSelectedId] = useState('');
  const [detail, setDetail] = useState<PublicRecordDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const detailRequest = useRef<AbortController | null>(null);

  const openRecord = useCallback(async (id: string) => {
    detailRequest.current?.abort();
    const controller = new AbortController();
    detailRequest.current = controller;
    setSelectedId(id);
    setDetail(null);
    setError('');
    try {
      const resp = await fetch(`/api/public-records/${encodeURIComponent(id)}`, { signal: controller.signal });
      const body = await resp.json().catch(() => ({}));
      if (!resp.ok) throw new Error(body.error || '读取实验记录失败');
      if (!controller.signal.aborted) setDetail(body as PublicRecordDetail);
    } catch (err) {
      if (!controller.signal.aborted) setError(err instanceof Error ? err.message : String(err));
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    fetch('/api/public-records')
      .then(async (resp) => {
        const body = await resp.json().catch(() => ({}));
        if (!resp.ok) throw new Error(body.error || '读取公开实验索引失败');
        const list = (body.records || []) as PublicRecordMeta[];
        if (cancelled) return;
        setRecords(list);
        if (list.length > 0) {
          void openRecord(list[0].id);
        }
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
      detailRequest.current?.abort();
    };
  }, [openRecord]);

  return (
    <section id="experiment-archive" className="panel-view" aria-labelledby="workspace-title">
      <div className="page-head">
        <div>
          <p className="eyebrow">EXPERIMENT RECORDS · REPRODUCIBLE ARCHIVE</p>
          <h1 id="workspace-title">实验归档</h1>
          <p className="page-sub">按日期查阅随仓公开的阶段性实验汇总、对照设计与结构化 JSON 回执（共 {records.length} 期记录）。</p>
        </div>
      </div>

      {error && (
        <div className="surface-card note-callout" role="alert">
          <p>{error}</p>
        </div>
      )}

      {loading ? (
        <div className="surface-card">
          <p className="subtle">正在读取实验归档目录…</p>
        </div>
      ) : records.length > 0 ? (
        <div className="archive-browser">
          <aside className="surface-card archive-timeline" aria-label="阶段实验日期索引">
            <h2 className="card-mini-title">阶段记录时间线</h2>
            <div className="archive-list">
              {records.map((rec) => {
                const isSelected = rec.id === selectedId;
                return (
                  <button
                    key={rec.id}
                    type="button"
                    data-record-id={rec.id}
                    className={`archive-item${isSelected ? ' active' : ''}`}
                    aria-pressed={isSelected}
                    onClick={() => void openRecord(rec.id)}
                  >
                    <span className="archive-date">{rec.date}</span>
                    <strong>{rec.title}</strong>
                    <small>
                      {[
                        rec.json_files.length ? `${rec.json_files.length} 份 JSON` : '',
                        rec.figure_count ? `${rec.figure_count} 张图表` : '',
                      ]
                        .filter(Boolean)
                        .join(' · ') || '研究纪要'}
                    </small>
                  </button>
                );
              })}
            </div>
          </aside>

          <article id="archive-reader" className="surface-card archive-reader" aria-live="polite">
            {detail ? (
              <>
                <div className="archive-reader-head">
                  <span className="pill">{detail.date}</span>
                  {Object.entries(detail.attachments).map(([fname, content]) => (
                    <button
                      key={fname}
                      type="button"
                      className="btn-ghost btn-sm"
                      onClick={() =>
                        triggerDownload(`${detail.date}-${fname}`, JSON.stringify(content, null, 2), 'application/json')
                      }
                    >
                      下载 {fname}
                    </button>
                  ))}
                </div>
                <div className="llm-report-prose archive-prose">
                  <SafeMarkdown markdown={detail.markdown} />
                </div>
              </>
            ) : !error && <p className="subtle">正在读取实验记录…</p>}
          </article>
        </div>
      ) : null}

      <details className="surface-card archive-legacy-box">
        <summary>早期本机开发报告与复评工具（需挂载本机原始运行目录）</summary>
        <p className="subtle" style={{ marginTop: 8 }}>
          以下旧版视图直接读取本机 <code>runs/</code> 目录中的逐样本原始文件，公开轻量检出默认不包含上述私有产物。
        </p>
        <div className="archive-links" style={{ marginTop: 10 }}>
          {ARCHIVE_REPORTS.map(([id, title]) => (
            <a key={id} className="btn-ghost btn-sm" href={`/legacy/?tab=workspace&archive=${id}`} target="_blank" rel="noopener">
              {title}
            </a>
          ))}
          <a className="btn-ghost btn-sm" href="/legacy/?tab=workspace&tools=1" target="_blank" rel="noopener">
            本地单图复评与 1／3 图 API 试测
          </a>
        </div>
      </details>
    </section>
  );
};
