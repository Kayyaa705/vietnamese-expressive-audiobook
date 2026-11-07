import React from 'react';
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  BarElement,
  PointElement,
  LineElement,
  Title,
  Tooltip,
  Legend
} from 'chart.js';
import { Bar } from 'react-chartjs-2';

ChartJS.register(
  CategoryScale,
  LinearScale,
  BarElement,
  PointElement,
  LineElement,
  Title,
  Tooltip,
  Legend
);

export default function MultimodalGatingFlowChart({ segments = [] }) {
  if (!segments || segments.length === 0) {
    return <div className="text-xs text-gray-400 p-4 text-center">Chưa có dữ liệu phân đoạn kịch bản.</div>;
  }

  const labels = segments.map((s) => `#${s.segment_order}`);
  
  // Tính toán tỷ trọng Gating cho từng câu:
  // g(L) là trọng số Âm học (Acoustic), (1 - g) là trọng số Ngữ nghĩa (Semantic)
  const semanticWeights = segments.map((s) => {
    const g = s.gating_weight !== undefined && s.gating_weight !== null ? s.gating_weight : 0.50;
    return Number(((1.0 - g) * 100).toFixed(1));
  });

  const acousticWeights = segments.map((s) => {
    const g = s.gating_weight !== undefined && s.gating_weight !== null ? s.gating_weight : 0.50;
    return Number((g * 100).toFixed(1));
  });

  const durations = segments.map((s) => Number((s.duration_s || 2.0).toFixed(1)));

  const data = {
    labels,
    datasets: [
      {
        label: 'Tỷ trọng Ngữ nghĩa kịch bản (1 - g)',
        data: semanticWeights,
        backgroundColor: '#111827', // Đen monochrome
        stack: 'Stack 0',
        borderRadius: 2,
      },
      {
        label: 'Tỷ trọng Sắc thái Âm thanh g(L)',
        data: acousticWeights,
        backgroundColor: '#9ca3af', // Xám sáng monochrome
        stack: 'Stack 0',
        borderRadius: 2,
      },
      {
        type: 'line',
        label: 'Thời lượng câu L (giây)',
        data: durations,
        borderColor: '#000000',
        backgroundColor: '#000000',
        borderWidth: 2,
        pointRadius: 3,
        pointHoverRadius: 6,
        yAxisID: 'y1',
        tension: 0.2,
      }
    ],
  };

  const options = {
    responsive: true,
    maintainAspectRatio: false,
    interaction: {
      mode: 'index',
      intersect: false,
    },
    plugins: {
      legend: {
        display: true,
        position: 'top',
        labels: {
          font: { size: 10 },
          boxWidth: 12,
          padding: 8,
        },
      },
      tooltip: {
        backgroundColor: '#111827',
        titleFont: { size: 11, weight: 'bold' },
        bodyFont: { size: 10 },
        padding: 10,
        callbacks: {
          title: (items) => {
            const idx = items[0]?.dataIndex;
            const seg = segments[idx];
            return `#${seg?.segment_order} [${seg?.character}] — ${seg?.fused_emotion || seg?.emotion}`;
          },
          label: (item) => {
            const idx = item.dataIndex;
            const seg = segments[idx];
            if (item.dataset.type === 'line') {
              return `Thời lượng L: ${seg?.duration_s || 0}s (${seg?.text?.split(' ').length || 0} từ)`;
            }
            const g = seg?.gating_weight !== undefined ? seg.gating_weight : 0.5;
            const isShort = (seg?.duration_s || 0) <= 1.5;
            return [
              `${item.dataset.label}: ${item.raw}%`,
              isShort ? '⚡ Trạng thái: Neo Nhận Thức (Cognitive Anchor Active)' : '🎵 Trạng thái: Ưu tiên Âm sắc Hội thoại'
            ];
          },
        },
      },
    },
    scales: {
      x: {
        grid: { display: false },
        ticks: { font: { size: 9 } },
        title: {
          display: true,
          text: 'Thứ tự phân đoạn câu thoại kịch bản sách nói (Timeline Segments)',
          font: { size: 10, weight: '600' },
          color: '#4b5563',
        },
      },
      y: {
        stacked: true,
        min: 0,
        max: 100,
        ticks: {
          stepSize: 25,
          callback: (val) => `${val}%`,
          font: { size: 9 },
        },
        title: {
          display: true,
          text: 'Tỷ lệ quyết định (%)',
          font: { size: 10, weight: '600' },
          color: '#4b5563',
        },
        grid: { color: '#f3f4f6' },
      },
      y1: {
        type: 'linear',
        position: 'right',
        min: 0,
        max: Math.max(...durations, 6) + 1,
        grid: { display: false },
        ticks: {
          stepSize: 2,
          callback: (val) => `${val}s`,
          font: { size: 9 },
        },
        title: {
          display: true,
          text: 'Thời lượng L (s)',
          font: { size: 10, weight: '600' },
          color: '#4b5563',
        },
      },
    },
  };

  return (
    <div className="border border-gray-200 rounded-lg p-5 bg-white shadow-sm space-y-3">
      <div className="flex items-center justify-between">
        <div>
          <h4 className="text-xs font-bold uppercase text-gray-800">
            1. Dòng Chảy Cổng Thích Ứng Đa Phương Thức (Multimodal Gating Flow)
          </h4>
          <p className="text-[11px] text-gray-500">
            Điều phối thích ứng giữa Ngữ nghĩa kịch bản và Âm sắc giọng nói theo thời lượng câu L.
          </p>
        </div>
        <span className="text-[10px] font-mono px-2 py-0.5 bg-gray-100 rounded border border-gray-200 text-gray-700">
          g(L) = 0.30 + 0.35 / (1 + e^-1.2(L-2.0))
        </span>
      </div>

      <div className="h-64 relative">
        <Bar data={data} options={options} />
      </div>

      <div className="flex justify-between items-center text-[10px] text-gray-500 border-t border-gray-100 pt-2">
        <span className="flex items-center space-x-1">
          <span className="w-2.5 h-2.5 bg-[#111827] inline-block rounded-xs"></span>
          <span>Ngữ nghĩa (Cognitive Anchor: L &le; 1.5s chiếm 65%)</span>
        </span>
        <span className="flex items-center space-x-1">
          <span className="w-2.5 h-2.5 bg-[#9ca3af] inline-block rounded-xs"></span>
          <span>Âm sắc âm thanh (Acoustic: L &gt; 2.5s chiếm 65%)</span>
        </span>
        <span className="font-semibold text-black">
          Triệt tiêu điểm mù trung tính (Neutral Collapse)
        </span>
      </div>
    </div>
  );
}

