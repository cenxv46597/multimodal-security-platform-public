import React, { useCallback, useEffect, useState } from 'react';

interface DatasetSummary {
  id: string;
  name: string;
  source: string;
  stage: string;
  total: number;
  description: string;
  limit?: string;
  classes: Array<{ id: string; name: string; count: number }>;
}

interface BrowsePage {
  page: number;
  pages: number;
  filtered_total: number;
  items: Array<{ sample_id: string; label_name: string; image_url: string }>;
}

export const DatasetExplorer: React.FC<{ active: boolean }> = ({ active }) => {
  const [datasets, setDatasets] = useState<DatasetSummary[]>([]);
  const [selectedDs, setSelectedDs] = useState('');
  const [category, setCategory] = useState('');
  const [page, setPage] = useState(1);
  const [browseData, setBrowseData] = useState<BrowsePage | null>(null);
  const [status, setStatus] = useState('正在读取本地数据集信息…');
  const [initialized, setInitialized] = useState(false);

  const loadBrowse = useCallback(async (dsId: string, cat: string, pg: number) => {
    setStatus('正在加载样本图像…');
    try {
      const qs = new URLSearchParams({ category: cat, page: String(pg) });
      const r = await fetch(`/api/datasets/${encodeURIComponent(dsId)}?${qs}`);
      const j = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(j.error || '数据集读取失败');
      setBrowseData(j as BrowsePage);
      setStatus(`筛选命中 ${(j as BrowsePage).filtered_total} 张样本`);
    } catch (err) {
      setBrowseData(null);
      setStatus(`${err instanceof Error ? err.message : String(err)}（公开仓库不含原始数据集图像文件）`);
    }
  }, []);

  useEffect(() => {
    if (!active) return;
    fetch('/api/datasets')
      .then(async (r) => {
        const j = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(j.error || '数据集资料不可用');
        const list = (j.datasets || []) as DatasetSummary[];
        setDatasets(list);
        if (list.length) {
          const keep = list.some((d) => d.id === selectedDs) ? selectedDs : list[0].id;
          if (keep !== selectedDs || !initialized) {
            setSelectedDs(keep);
            setCategory('');
            setPage(1);
            void loadBrowse(keep, '', 1);
          }
          setInitialized(true);
        } else {
          setStatus('暂无已登记数据集');
        }
      })
      .catch((err) => setStatus(err instanceof Error ? err.message : String(err)));
  }, [active, initialized, loadBrowse, selectedDs]);

  const activeSummary = datasets.find((d) => d.id === selectedDs) || null;

  return (
    <section className="panel-view" aria-labelledby="dataset-browser-title">
      <div className="page-head">
        <div>
          <p className="eyebrow">DATASET EXPLORER</p>
          <h1 id="dataset-browser-title">SAR 数据集浏览</h1>
          <p className="page-sub">按类别浏览本地开发样本、已导入的自有数据集或内置合成演示样本（受保护隔离候选集不在此展示）。</p>
        </div>
      </div>

      <div className="surface-card">
        <div className="dataset-controls">
          <div className="field">
            <label htmlFor="browse-dataset">选择数据集</label>
            <select
              id="browse-dataset"
              disabled={!datasets.length}
              value={selectedDs}
              onChange={(e) => {
                const v = e.target.value;
                setSelectedDs(v);
                setCategory('');
                setPage(1);
                void loadBrowse(v, '', 1);
              }}
            >
              {!datasets.length ? (
                <option value="">本地未挂载开发图像库</option>
              ) : (
                datasets.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name} ({d.total}张)
                  </option>
                ))
              )}
            </select>
          </div>

          <div className="field">
            <label htmlFor="browse-category">筛选类别</label>
            <select
              id="browse-category"
              disabled={!activeSummary}
              value={category}
              onChange={(e) => {
                const v = e.target.value;
                setCategory(v);
                setPage(1);
                if (selectedDs) void loadBrowse(selectedDs, v, 1);
              }}
            >
              <option value="">全部类别</option>
              {(activeSummary?.classes || []).map((c) => (
                <option key={c.id} value={c.id}>
                  {c.name} ({c.count})
                </option>
              ))}
            </select>
          </div>
        </div>

        {activeSummary && (
          <>
            <div className="dataset-info">
              <div>
                <span className="dataset-kicker">数据来源</span>
                <strong>{activeSummary.source}</strong>
              </div>
              <div>
                <span className="dataset-kicker">使用阶段</span>
                <strong>{activeSummary.stage}</strong>
              </div>
              <div>
                <span className="dataset-kicker">样本数量</span>
                <strong>{activeSummary.total} 张</strong>
              </div>
            </div>
            <p className="subtle">{activeSummary.description}</p>
            {activeSummary.limit && <p className="report-scope">{activeSummary.limit}</p>}
          </>
        )}

        <p className="subtle" aria-live="polite" style={{ marginTop: 10 }}>
          {status}
        </p>

        {browseData && (
          <>
            <div className="dataset-gallery">
              {browseData.items.map((it) => (
                <figure key={it.sample_id} className="dataset-card">
                  <img src={it.image_url} alt={it.sample_id} loading="lazy" />
                  <figcaption className="dataset-caption">
                    <strong>{it.sample_id}</strong>
                    <span>{it.label_name}</span>
                  </figcaption>
                </figure>
              ))}
            </div>
            <div className="dataset-pagination">
              <button
                type="button"
                className="btn-ghost btn-sm"
                disabled={page <= 1}
                onClick={() => {
                  const next = page - 1;
                  setPage(next);
                  void loadBrowse(selectedDs, category, next);
                }}
              >
                上一页
              </button>
              <span className="subtle">
                第 {browseData.page} / {browseData.pages} 页
              </span>
              <button
                type="button"
                className="btn-ghost btn-sm"
                disabled={page >= browseData.pages}
                onClick={() => {
                  const next = page + 1;
                  setPage(next);
                  void loadBrowse(selectedDs, category, next);
                }}
              >
                下一页
              </button>
            </div>
          </>
        )}
      </div>
    </section>
  );
};
