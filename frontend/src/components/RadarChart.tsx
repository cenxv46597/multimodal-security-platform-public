import React from 'react';
import { RADAR_AXES } from '../utils/format';
import type { RadarScores } from '../types/api';

const PALETTE = ['#0f766e', '#2563eb', '#d97706', '#dc2626'];

export interface RadarSeries {
  id: string;
  label: string;
  scores: RadarScores | undefined;
  color?: string;
}

interface RadarChartProps {
  series: RadarSeries[];
  showScoresOnAxes?: boolean;
  ariaLabel?: string;
}

export const RadarChart: React.FC<RadarChartProps> = ({
  series,
  showScoresOnAxes = false,
  ariaLabel = '安全评测四维雷达图',
}) => {
  const W = 320;
  const H = 220;
  const cx = 160;
  const cy = 110;
  const R = 64;

  const pt = (val: number, ang: number): string => {
    const r = (Math.max(0, Math.min(100, val)) / 100) * R;
    return `${(cx + r * Math.cos(ang)).toFixed(1)},${(cy + r * Math.sin(ang)).toFixed(1)}`;
  };

  const singleScores = series.length === 1 ? series[0].scores : undefined;

  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={ariaLabel}>
      {[0.25, 0.5, 0.75, 1.0].map((ring) => (
        <polygon
          key={ring}
          points={RADAR_AXES.map((a) => pt(ring * 100, a.angle)).join(' ')}
          fill="none"
          stroke="#e2e8f0"
          strokeWidth="1"
        />
      ))}
      {RADAR_AXES.map((a) => {
        const cosA = Math.cos(a.angle);
        const sinA = Math.sin(a.angle);
        const lx = cx + (R + 10) * cosA;
        const ly = cy + (R + 16) * sinA + 3;
        const anchor = cosA > 0.5 ? 'start' : cosA < -0.5 ? 'end' : 'middle';
        const val = singleScores ? singleScores[a.key] : undefined;
        const text = showScoresOnAxes
          ? `${a.label} ${typeof val === 'number' && Number.isFinite(val) ? val : '—'}`
          : a.label;
        return (
          <g key={a.key}>
            <line
              x1={cx}
              y1={cy}
              x2={(cx + R * cosA).toFixed(1)}
              y2={(cy + R * sinA).toFixed(1)}
              stroke="#e2e8f0"
              strokeWidth="1"
            />
            <text x={lx.toFixed(1)} y={ly.toFixed(1)} textAnchor={anchor} fontSize="11" fill="#475569" fontWeight="600">
              {text}
            </text>
          </g>
        );
      })}
      {series.map((s, idx) => {
        const col = s.color || PALETTE[idx % PALETTE.length];
        const sc = s.scores;
        const points = RADAR_AXES.map((a) => {
          const v = sc?.[a.key];
          return typeof v === 'number' && Number.isFinite(v) ? pt(v, a.angle) : null;
        });
        if (points.every((p): p is string => p !== null)) {
          return (
            <g key={s.id}>
              <polygon points={points.join(' ')} fill={col} fillOpacity={0.18} stroke={col} strokeWidth="2.1" />
              {points.map((p, pi) => {
                const [x, y] = p.split(',');
                return <circle key={pi} cx={x} cy={y} r="3" fill={col} />;
              })}
            </g>
          );
        }
        return (
          <g key={s.id}>
            {points.map((p, pi) => {
              if (!p) return null;
              const [x, y] = p.split(',');
              const next = points[(pi + 1) % points.length];
              return (
                <React.Fragment key={pi}>
                  <circle cx={x} cy={y} r="3" fill={col} />
                  {next && <polyline points={`${p} ${next}`} fill="none" stroke={col} strokeWidth="2.1" />}
                </React.Fragment>
              );
            })}
          </g>
        );
      })}
    </svg>
  );
};
