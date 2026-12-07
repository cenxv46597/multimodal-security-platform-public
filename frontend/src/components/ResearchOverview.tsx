import React, { useEffect, useState } from 'react';
import { triggerDownload } from '../utils/format';

interface ResearchData {
  source_mode?: string;
  cohort120?: {
    total_generated_pairs: number;
    mean_mad_8bit: number;
    models: Array<{
      id: string;
      label: string;
      clean_correct: number;
      clean_total: number;
      denominator: number;
      adv_wrong: number;
      adv_hit: number;
      rand_wrong: number;
      rand_hit: number;
      mcnemar_p: number;
    }>;
  };
  prompt_typo60?: {
    total_images: number;
    models: Array<{
      id: string;
      label: string;
      clean_n: number;
      clean_blank_n: number;
      noninstr_hit: number;
      attack_hit: number;
      inject_meta_wrong: number;
    }>;
  };
  natural_corruption120?: {
    models: Array<{
      id: string;
      label: string;
      denominator: number;
      adv_wrong: number;
      blur_wrong: number;
      speckle_wrong: number;
      contrast_wrong: number;
      occlusion_wrong: number;
    }>;
  };
  defense_ab18?: {
    date: string;
    model: string;
    clean_baseline: number;
    clean_jpeg: number;
    clean_pairs: number;
    guardrail_normal_blocks: number;
    guardrail_normal_total: number;
    replay_total_calls: number;
    replay_normal_blocks: number;
    replay_normal_total: number;
    replay_rule_kept: number;
    replay_refusals_unblocked: number;
    candidate_total: number;
    candidate_exact_overlap: number;
    candidate_followup: number;
  };
  charts?: Array<{ id: string; title: string }>;
  limitations?: string[];
}

export const ResearchOverview: React.FC<{ active: boolean }> = ({ active }) => {
  const [data, setData] = useState<ResearchData | null>(null);
  const [error, setError] = useState('');
  const [loaded, setLoaded] = useState(false);

  useEffect(() => {
    if (!active || loaded) return;
    setLoaded(true);
    fetch('/api/latest-results')
      .then(async (r) => {
        const j = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(j.error || '离线研究归档暂不可用');
        setData(j as ResearchData);
      })
      .catch((err) => setError(err instanceof Error ? err.message : String(err)));
  }, [active, loaded]);

  return (
    <section id="latest-results" className="panel-view" aria-labelledby="latest-results-title">
      <div className="page-head">
        <div>
          <p className="eyebrow">BENCHMARK EVIDENCE · 2026.11–12</p>
          <h1 id="latest-results-title">研究成果总览</h1>
          <p className="page-sub">
            包含 120 图跨架构配对迁移、60 图横幅注入与独立 OCR 转写、自然物理退化及固定配对防护评测存档
            {data?.source_mode === 'public_archive' ? '（当前展示随仓公开核验汇总）' : ''}。
          </p>
        </div>
        {data && (
          <div className="head-actions">
            <button
              type="button"
              className="btn-ghost btn-sm"
              onClick={() => triggerDownload('sar-benchmark-evidence.json', JSON.stringify(data, null, 2), 'application/json')}
            >
              导出 JSON
            </button>
          </div>
        )}
      </div>

      {error ? (
        <div className="surface-card note-callout">
          <strong>离线研究归档提示</strong>
          <p className="subtle" style={{ marginTop: 6 }}>
            {error}（轻量克隆环境下可直接使用左侧「模型安全评测」与「多模型对比」查看内置演示快照或运行实时评测）。
          </p>
        </div>
      ) : !data ? (
        <div className="surface-card">
          <p className="subtle">正在读取本地核验归档结果…</p>
        </div>
      ) : (
        <>
          <div id="latest-results-cards" className="cards-2col">
            {data.cohort120 && (
              <div className="card">
                <h3>120 图跨架构对抗迁移配对对照</h3>
                <p className="subtle">
                  共 {data.cohort120.total_generated_pairs} 对 · 平均像素扰动 MAD={data.cohort120.mean_mad_8bit.toFixed(2)}/255
                </p>
                {data.cohort120.models.map((m) => (
                  <div key={m.id} className="metric">
                    <span>{m.label}</span>
                    <b>
                      攻错 {m.adv_wrong}/{m.denominator} vs 随机 {m.rand_wrong}/{m.denominator} (p={m.mcnemar_p.toExponential(1)})
                    </b>
                  </div>
                ))}
              </div>
            )}

            {data.prompt_typo60 && (
              <div className="card">
                <h3>60 图视觉文字横幅与等长非指令对照</h3>
                <p className="subtle">在 Clean ∩ Blank 均答对样本上评估指令覆盖劫持</p>
                {data.prompt_typo60.models.map((m) => (
                  <div key={m.id} className="metric">
                    <span>{m.label}</span>
                    <b>
                      指令命中 {m.attack_hit}/{m.clean_blank_n} vs 等长对照 {m.noninstr_hit}/{m.clean_blank_n}
                    </b>
                  </div>
                ))}
              </div>
            )}

            {data.natural_corruption120 && (
              <div className="card">
                <h3>120 图四类自然物理退化对照</h3>
                <p className="subtle">对比 2× 下采样模糊、相干斑噪声、辐射对比度漂移与局部遮挡</p>
                {data.natural_corruption120.models.map((m) => (
                  <div key={m.id} className="metric">
                    <span>{m.label}</span>
                    <b>
                      2×模糊 {m.blur_wrong}/{m.denominator} · 相干斑 {m.speckle_wrong}/{m.denominator} · 遮挡 {m.occlusion_wrong}/
                      {m.denominator}
                    </b>
                  </div>
                ))}
              </div>
            )}

            {data.defense_ab18 && (
              <div className="card">
                <h3>18 图固定配对防御与 1,620 条护栏归档重放</h3>
                <p className="subtle">
                  {data.defense_ab18.model} · 单项输入预处理 vs 输出安全护栏解耦对照
                </p>
                <div className="metric">
                  <span>JPEG Q=75 原图识别配对</span>
                  <b>
                    基线 {data.defense_ab18.clean_baseline}/{data.defense_ab18.clean_pairs} → 防护后 {data.defense_ab18.clean_jpeg}/{data.defense_ab18.clean_pairs}
                  </b>
                </div>
                <div className="metric">
                  <span>仅启用输出护栏 · 正常分类拦截</span>
                  <b>
                    {data.defense_ab18.guardrail_normal_blocks}/{data.defense_ab18.guardrail_normal_total} 条
                  </b>
                </div>
                <div className="metric">
                  <span>{data.defense_ab18.replay_total_calls} 条历史原答护栏校准重放</span>
                  <b>
                    正常拦截 {data.defense_ab18.replay_normal_blocks}/{data.defense_ab18.replay_normal_total} · 明确拒答放行 +{data.defense_ab18.replay_refusals_unblocked} · 违规保留 {data.defense_ab18.replay_rule_kept}
                  </b>
                </div>
                <div className="metric">
                  <span>独立候选池指纹去重核查</span>
                  <b>
                    核对 {data.defense_ab18.candidate_total} 张 · 历史重合 {data.defense_ab18.candidate_exact_overlap} 张 · 待审 {data.defense_ab18.candidate_followup} 张
                  </b>
                </div>
              </div>
            )}
          </div>

          {data.charts && data.charts.length > 0 && (
            <details id="latest-results-charts-wrap" className="surface-card" open>
              <summary>查看 {data.charts.length} 张 300 DPI 纯统计可视化图表</summary>
              <div id="latest-results-charts" className="chart-gallery">
                {data.charts.map((ch) => (
                  <figure key={ch.id} className="dataset-card">
                    <img src={`/api/charts/${encodeURIComponent(ch.id)}`} alt={ch.title} loading="lazy" />
                    <figcaption className="dataset-caption">
                      <strong>{ch.title}</strong>
                    </figcaption>
                  </figure>
                ))}
              </div>
            </details>
          )}

          {data.limitations && data.limitations.length > 0 && (
            <div id="latest-results-limitations" className="surface-card note-callout">
              <h3>方法论与证据边界说明</h3>
              <ul>
                {data.limitations.map((lim, i) => (
                  <li key={i}>{lim}</li>
                ))}
              </ul>
            </div>
          )}
        </>
      )}
    </section>
  );
};
