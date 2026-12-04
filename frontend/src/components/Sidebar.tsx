import React from 'react';
import type { HealthInfo } from '../types/api';

export type TabKey = 'eval-center' | 'compare' | 'overview' | 'datasets' | 'simulator' | 'workspace';

interface SidebarProps {
  activeTab: TabKey;
  onSelectTab: (tab: TabKey) => void;
  health: HealthInfo | null;
}

const WORKSPACE_TABS: Array<{ id: TabKey; icon: string; label: string }> = [
  { id: 'eval-center', icon: '⊞', label: '模型安全评测' },
  { id: 'compare', icon: '⇄', label: '多模型对比' },
];

const TOOL_TABS: Array<{ id: TabKey; icon: string; label: string }> = [
  { id: 'overview', icon: '▤', label: '研究成果' },
  { id: 'datasets', icon: '▧', label: 'SAR 图像库' },
  { id: 'simulator', icon: '◎', label: '单图诊断' },
  { id: 'workspace', icon: '▱', label: '实验归档' },
];

export const Sidebar: React.FC<SidebarProps> = ({ activeTab, onSelectTab, health }) => {
  return (
    <aside className="sidebar" aria-label="主导航">
      <div className="sidebar-brand">
        <span className="brand-mark" aria-hidden="true" />
        <div>
          <strong>多模态安全平台</strong>
          <small>SAR Security Workbench</small>
        </div>
      </div>

      <nav id="nav-tabs" className="sidebar-nav" aria-label="功能模块导航">
        <div className="nav-group-label">评测工作区</div>
        {WORKSPACE_TABS.map((t) => (
          <button
            key={t.id}
            type="button"
            className={`nav-tab${activeTab === t.id ? ' active' : ''}`}
            data-tab={t.id}
            aria-current={activeTab === t.id ? 'page' : undefined}
            onClick={() => onSelectTab(t.id)}
          >
            <span className="nav-icon" aria-hidden="true">
              {t.icon}
            </span>
            {t.label}
          </button>
        ))}

        <div className="nav-group-label">资料与辅助工具</div>
        {TOOL_TABS.map((t) => (
          <button
            key={t.id}
            type="button"
            className={`nav-tab${activeTab === t.id ? ' active' : ''}`}
            data-tab={t.id}
            aria-current={activeTab === t.id ? 'page' : undefined}
            onClick={() => onSelectTab(t.id)}
          >
            <span className="nav-icon" aria-hidden="true">
              {t.icon}
            </span>
            {t.label}
          </button>
        ))}
      </nav>

      <div className="sidebar-footer-stack">
        <div className="sidebar-footer">
          <span className="status-dot" />
          <span>{health?.sse_supported ? 'FastAPI · 支持实时进度' : '本机安全工作台'}</span>
        </div>
        {health?.openapi_url && (
          <a
            href={health.openapi_url}
            target="_blank"
            rel="noopener noreferrer"
            className="sidebar-api-link"
          >
            OpenAPI 接口契约 ↗
          </a>
        )}
      </div>
    </aside>
  );
};
