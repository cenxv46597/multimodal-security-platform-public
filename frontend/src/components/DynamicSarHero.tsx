import React, { useEffect, useState } from 'react';

const SCENES = [
  { label: '01/04 · 港口与河口舰船', src: '/sar-coast.webp' },
  { label: '02/04 · 沿海机场与航空器', src: '/sar-airfield.webp' },
  { label: '03/04 · 跨海大桥与通航水道', src: '/sar-bridge.webp' },
  { label: '04/04 · 临港储油罐与码头', src: '/sar-tankfarm.webp' },
] as const;

interface DynamicSarHeroProps {
  onOpenNewEval: () => void;
}

export const DynamicSarHero: React.FC<DynamicSarHeroProps> = ({ onOpenNewEval }) => {
  const [activeIdx, setActiveIdx] = useState(0);
  const [paused, setPaused] = useState(false);

  useEffect(() => {
    // Preload secondary scenes smoothly
    for (let i = 1; i < SCENES.length; i++) {
      const img = new Image();
      img.src = SCENES[i].src;
    }
  }, []);

  useEffect(() => {
    if (paused) return;
    if (typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) {
      return;
    }
    const id = window.setInterval(() => {
      if (!document.hidden) {
        setActiveIdx((prev) => (prev + 1) % SCENES.length);
      }
    }, 5600);
    return () => window.clearInterval(id);
  }, [paused]);

  return (
    <div id="eval-hero" className="page-head eval-hero">
      <div className="hero-stage" aria-hidden="true">
        {SCENES.map((sc, i) => (
          <div
            key={sc.src}
            className={`hero-slide${i === activeIdx ? ' is-active' : ''}`}
            data-hero-slide={i}
            style={{ backgroundImage: `url('${sc.src}')` }}
          />
        ))}
        <div className="hero-scanline" />
        <div className="hero-overlay" />
      </div>
      <div className="hero-copy">
        <p className="eyebrow">SAR · 合成孔径雷达</p>
        <h1 id="eval-center-title">模型安全评测</h1>
        <p className="page-sub">选择本机离线模型或接入视觉 API，基于四维配对对照体系评估模型安全与鲁棒边界。</p>
        <button id="eval-toggle-new" type="button" className="btn-primary" onClick={onOpenNewEval}>
          ＋ 新建评测
        </button>
      </div>
      <div
        className="hero-hud"
        role="group"
        aria-label="SAR 典型场景背景切换"
        onMouseEnter={() => setPaused(true)}
        onMouseLeave={() => setPaused(false)}
      >
        <div className="hero-hud-meta">
          <span className="hero-live-dot" aria-hidden="true" />
          <span id="hero-scene-label" className="hero-caption">
            {SCENES[activeIdx].label}
          </span>
        </div>
        <div className="hero-dots">
          {SCENES.map((sc, i) => (
            <button
              key={sc.src}
              type="button"
              className={`hero-dot${i === activeIdx ? ' is-active' : ''}`}
              data-hero-goto={i}
              aria-label={`切换背景：${sc.label}`}
              aria-pressed={i === activeIdx}
              onClick={() => setActiveIdx(i)}
            />
          ))}
        </div>
      </div>
    </div>
  );
};
