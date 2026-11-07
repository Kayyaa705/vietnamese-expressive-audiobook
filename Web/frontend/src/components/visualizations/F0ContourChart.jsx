import React from 'react';
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Title,
  Tooltip,
  Filler,
  Legend
} from 'chart.js';
import { Line } from 'react-chartjs-2';

ChartJS.register(
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Title,
  Tooltip,
  Filler,
  Legend
);

export default function F0ContourChart({ f0Points, f0Stats }) {
  if (!f0Points || f0Points.length === 0) {
    return <div className="text-xs text-gray-400 p-4 text-center">Chưa có dữ liệu cao độ F0.</div>;
  }

  const labels = f0Points.map((p) => `${p[0]}s`);
  const values = f0Points.map((p) => p[1]);

  const data = {
    labels,
    datasets: [
      {
        label: 'Cao độ F0 (Hz)',
        data: values,
        borderColor: '#111827',
        backgroundColor: 'rgba(17, 24, 39, 0.05)',
        borderWidth: 1.5,
        pointRadius: 0,
        pointHoverRadius: 4,
        spanGaps: false,
        fill: true,
      },
    ],
  };

  const options = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
      legend: { display: false },
      tooltip: {
        callbacks: {
          label: (c) => `${c.parsed.y} Hz`,
        },
      },
    },
    scales: {
      x: {
        grid: { display: false },
        ticks: { maxTicksLimit: 8, font: { size: 10 } },
      },
      y: {
        grid: { color: '#f3f4f6' },
        ticks: { font: { size: 10 } },
        title: { display: true, text: 'Tần số (Hz)', font: { size: 10 } },
      },
    },
  };

  return (
    <div className="border border-gray-200 rounded-lg p-5 bg-white shadow-sm space-y-3">
      <div className="flex items-center justify-between">
        <h4 className="text-xs font-bold uppercase text-gray-800">
          1. Dải Biến Thiên Cao Độ Pitch F₀ (Hz)
        </h4>
        <span className="text-xs text-gray-500 font-mono">
          Range: {f0Stats?.f0_range || '--'} Hz
        </span>
      </div>
      <div className="h-64 relative">
        <Line data={data} options={options} />
      </div>
      <p className="text-xs text-gray-400">
        Rê chuột trên đồ thị để xem chi tiết tần số cao độ tại từng phân đoạn 50ms.
      </p>
    </div>
  );
}

