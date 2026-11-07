import React from 'react';
import {
  Chart as ChartJS,
  RadialLinearScale,
  PointElement,
  LineElement,
  Filler,
  Tooltip,
  Legend
} from 'chart.js';
import { Radar } from 'react-chartjs-2';

ChartJS.register(
  RadialLinearScale,
  PointElement,
  LineElement,
  Filler,
  Tooltip,
  Legend
);

export default function EmotionRadarChart({ distribution }) {
  const categories = ['neutral', 'happy', 'sad', 'angry', 'fear', 'disgust', 'surprise'];
  const viLabels = ['Trung tính', 'Vui vẻ', 'Buồn bã', 'Giận dữ', 'Sợ hãi', 'Ghê tởm', 'Ngạc nhiên'];
  const colors = ['#6b7280', '#f59e0b', '#3b82f6', '#ef4444', '#a855f7', '#10b981', '#f97316'];
  const dataVals = categories.map((c) => distribution?.[c] || 0);
  const total = dataVals.reduce((a, b) => a + b, 0);

  const data = {
    labels: viLabels,
    datasets: [
      {
        label: 'Số phân đoạn',
        data: dataVals,
        backgroundColor: 'rgba(59, 130, 246, 0.12)',
        borderColor: '#111827',
        borderWidth: 1.5,
        pointBackgroundColor: colors,
        pointBorderColor: '#ffffff',
        pointBorderWidth: 1.5,
        pointRadius: 5,
        pointHoverRadius: 8,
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
        callbacks: {
          label: (item) => {
            const val = item.raw;
            const pct = total > 0 ? ((val / total) * 100).toFixed(1) : 0;
            return `Số câu: ${val} (${pct}%)`;
          },
        },
      },
    },
    scales: {
      r: {
        ticks: { display: false, stepSize: Math.max(1, Math.ceil(Math.max(...dataVals, 5) / 4)) },
        grid: { color: '#e5e7eb' },
        pointLabels: { font: { size: 10, weight: '600' } },
      },
    },
  };

  return (
    <div className="border border-gray-200 rounded-lg p-5 bg-white shadow-sm space-y-3">
      <div className="flex items-center justify-between">
        <h4 className="text-xs font-bold uppercase text-gray-800">
          2. Đồ Thị Radar Phân Bố 7 Cảm Xúc
        </h4>
        <span className="text-xs text-gray-500">
          Tổng số: {total} câu
        </span>
      </div>

      <div className="h-56 relative flex items-center justify-center">
        <Radar data={data} options={options} />
      </div>

      {/* Colorful Badges for 7 Emotions */}
      <div className="flex flex-wrap gap-1.5 pt-2 border-t border-gray-100 text-[10px]">
        {categories.map((c, i) => {
          const val = distribution?.[c] || 0;
          const pct = total > 0 ? ((val / total) * 100).toFixed(1) : 0;
          return (
            <span key={c} className={`px-2 py-0.5 rounded border badge-${c} flex items-center space-x-1`}>
              <span className="w-1.5 h-1.5 rounded-full inline-block" style={{ backgroundColor: colors[i] }}></span>
              <span>{viLabels[i]}:</span>
              <strong>{val} ({pct}%)</strong>
            </span>
          );
        })}
      </div>
    </div>
  );
}

