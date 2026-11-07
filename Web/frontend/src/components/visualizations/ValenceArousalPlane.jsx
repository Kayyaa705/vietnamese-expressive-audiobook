import React from 'react';
import {
  Chart as ChartJS,
  LinearScale,
  PointElement,
  Tooltip,
  Legend
} from 'chart.js';
import { Scatter } from 'react-chartjs-2';
import { api } from '../../services/api';

ChartJS.register(LinearScale, PointElement, Tooltip, Legend);

// Tọa độ chuẩn & Bảng màu nhận diện 7 cảm xúc trên Không gian Russell's Circumplex
export const EMO_COORDS = {
  happy: { v: 0.75, a: 0.65, label: 'Vui vẻ', color: '#f59e0b' },
  angry: { v: -0.70, a: 0.75, label: 'Giận dữ', color: '#ef4444' },
  surprise: { v: 0.25, a: 0.80, label: 'Ngạc nhiên', color: '#f97316' },
  fear: { v: -0.65, a: 0.60, label: 'Sợ hãi', color: '#a855f7' },
  disgust: { v: -0.60, a: -0.15, label: 'Ghê tởm', color: '#10b981' },
  sad: { v: -0.75, a: -0.55, label: 'Buồn bã', color: '#3b82f6' },
  neutral: { v: 0.00, a: 0.00, label: 'Trung tính', color: '#6b7280' },
};

export default function ValenceArousalPlane({ segments = [] }) {
  if (!segments || segments.length === 0) {
    return <div className="text-xs text-gray-400 p-4 text-center">Chưa có dữ liệu phân đoạn.</div>;
  }

  // Chuyển đổi từng segment thành 1 điểm tọa độ 2D thực nghiệm từ Gating & Contrastive Layer
  const points = segments.map((seg, idx) => {
    const base = EMO_COORDS[seg.emotion] || EMO_COORDS.neutral;
    const intensity = seg.intensity || 1.0;
    // Tinh chỉnh nhẹ nếu không có tọa độ tính toán sẵn
    const jitterV = ((idx % 3) - 1) * 0.03;
    const jitterA = (((idx * 2) % 3) - 1) * 0.03;

    const x = (seg.valence !== undefined && seg.valence !== null)
      ? Number(seg.valence)
      : Math.max(-1, Math.min(1, base.v * (0.8 + 0.2 * intensity) + jitterV));
    const y = (seg.arousal !== undefined && seg.arousal !== null)
      ? Number(seg.arousal)
      : Math.max(-1, Math.min(1, base.a * (0.8 + 0.2 * intensity) + jitterA));

    return {
      x: Number(x.toFixed(2)),
      y: Number(y.toFixed(2)),
      segment: seg,
      duration: seg.duration_s || 2.0,
      char: seg.character,
      text: seg.text,
      emotion: seg.fused_emotion || seg.emotion,
      confidence: seg.confidence,
      gateWeight: seg.gating_weight,
      order: seg.segment_order,
      clip: seg.clip_filename
    };
  });

  const data = {
    datasets: [
      {
        label: 'Phân đoạn câu thoại',
        data: points,
        backgroundColor: (ctx) => {
          const raw = ctx.raw;
          if (!raw) return '#6b7280';
          return EMO_COORDS[raw.emotion]?.color || '#6b7280';
        },
        borderColor: (ctx) => {
          const raw = ctx.raw;
          return raw?.char === 'Người dẫn chuyện' ? '#111827' : '#ffffff';
        },
        borderWidth: 1.5,
        pointRadius: (ctx) => {
          const raw = ctx.raw;
          if (!raw) return 5;
          return Math.max(4, Math.min(12, 4 + (raw.duration || 1) * 1.5));
        },
        pointHoverRadius: 10,
      },
    ],
  };

  const options = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
      legend: { display: false },
      tooltip: {
        backgroundColor: '#111827',
        titleFont: { size: 11, weight: 'bold' },
        bodyFont: { size: 10 },
        padding: 10,
        callbacks: {
          title: (items) => {
            const raw = items[0]?.raw;
            return `#${raw?.order} [${raw?.char}] — ${EMO_COORDS[raw?.emotion]?.label || raw?.emotion}`;
          },
          label: (item) => {
            const raw = item.raw;
            const snippet = raw.text.length > 50 ? raw.text.substring(0, 50) + '...' : raw.text;
            const lines = [
              `Lời thoại: "${snippet}"`,
              `Thời lượng: ${raw.duration}s | Tọa độ (V, A): (${raw.x}, ${raw.y})`
            ];
            if (raw.confidence) {
              lines.push(`Độ tin cậy: ${raw.confidence}% | Gating g(L): ${raw.gateWeight !== undefined ? raw.gateWeight : '--'}`);
            }
            return lines;
          },
        },
      },
    },
    scales: {
      x: {
        min: -1.1,
        max: 1.1,
        grid: {
          color: (ctx) => (ctx.tick.value === 0 ? '#9ca3af' : '#f3f4f6'),
          lineWidth: (ctx) => (ctx.tick.value === 0 ? 1.5 : 1),
        },
        ticks: { stepSize: 0.5, font: { size: 9 } },
        title: {
          display: true,
          text: '← Tiêu cực (Negative) | Valence | Tích cực (Positive) →',
          font: { size: 10, weight: '600' },
          color: '#4b5563'
        },
      },
      y: {
        min: -1.1,
        max: 1.1,
        grid: {
          color: (ctx) => (ctx.tick.value === 0 ? '#9ca3af' : '#f3f4f6'),
          lineWidth: (ctx) => (ctx.tick.value === 0 ? 1.5 : 1),
        },
        ticks: { stepSize: 0.5, font: { size: 9 } },
        title: {
          display: true,
          text: '↑ Hưng phấn (High Arousal) | Arousal | Trầm tĩnh (Low) ↓',
          font: { size: 10, weight: '600' },
          color: '#4b5563'
        },
      },
    },
    onClick: (e, elements) => {
      if (elements.length > 0) {
        const idx = elements[0].index;
        const pt = points[idx];
        if (pt && pt.clip) {
          const audio = new Audio(api.getAudioUrl(pt.clip));
          audio.play().catch(() => {});
        }
      }
    }
  };

  return (
    <div className="border border-gray-200 rounded-lg p-5 bg-white shadow-sm space-y-3">
      <div className="flex items-center justify-between">
        <h4 className="text-xs font-bold uppercase text-gray-800">
          5. Mặt Phẳng Cảm Xúc 2D Valence – Arousal (Russell Circumplex)
        </h4>
        <span className="text-[11px] text-gray-400">
          Nhấp điểm để nghe câu thoại
        </span>
      </div>

      <div className="h-64 relative">
        <Scatter data={data} options={options} />
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 text-[10px] border-t border-gray-100 pt-2.5">
        {Object.entries(EMO_COORDS).map(([key, info]) => {
          const count = segments.filter((s) => (s.fused_emotion || s.emotion) === key).length;
          return (
            <span key={key} className="inline-flex items-center space-x-1.5 bg-gray-50 px-2 py-0.5 rounded border border-gray-100">
              <span className="w-2.5 h-2.5 rounded-full inline-block shrink-0 shadow-xs" style={{ backgroundColor: info.color }}></span>
              <span className="text-gray-700 font-medium">{info.label}:</span>
              <strong className="text-gray-900 font-bold">{count}</strong>
            </span>
          );
        })}
      </div>

      <div className="flex justify-between items-center text-[10px] text-gray-400 border-t border-gray-100 pt-1.5">
        <span>Góc Q1: Vui vẻ, hào hứng</span>
        <span>Góc Q2: Giận dữ, sợ hãi</span>
        <span>Góc Q3: Buồn bã, ghê tởm</span>
        <span>Trung tâm: Trung tính</span>
      </div>
    </div>
  );
}

