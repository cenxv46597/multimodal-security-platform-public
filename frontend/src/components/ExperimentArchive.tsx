import React from 'react';

const ARCHIVE_REPORTS = [
  ['recent', '近期 SAR 实验与工程快照（11/19–11/23）'],
  ['clean81', '四模型 81 图干净开发评估'],
  ['pert12', '12 图扰动历史报告'],
  ['inj6', 'DeepSeek 草稿（6 图文字注入）'],
  ['twostage', '合成图文两阶段观察'],
] as const;

export const ExperimentArchive: React.FC = () => (
  <section className="panel-view" aria-labelledby="workspace-title">
    <div className="page-head">
      <div>
        <h1 id="workspace-title">实验归档</h1>
        <p className="page-sub">查阅早期实验报告、原始回答和样本范围。</p>
      </div>
    </div>
    <div className="surface-card">
      <h2>历史实验书面报告</h2>
      <p className="subtle">报告和试测工具会在新标签页打开。</p>
      <div className="archive-links">
        {ARCHIVE_REPORTS.map(([id, title]) => (
          <a key={id} className="btn-ghost btn-sm" href={`/legacy/?tab=workspace&archive=${id}`} target="_blank" rel="noopener">
            {title}
          </a>
        ))}
        <a className="btn-ghost btn-sm" href="/legacy/?tab=workspace&tools=1" target="_blank" rel="noopener">
          本地单图复评与 1／3 图 API 试测
        </a>
      </div>
    </div>
  </section>
);
