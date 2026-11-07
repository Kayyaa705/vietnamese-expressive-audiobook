import React from 'react';
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Filler,
  Tooltip,
  Legend
} from 'chart.js';
import { Line } from 'react-chartjs-2';

ChartJS.register(
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Filler,
  Tooltip,
  Legend
);

export default function RMSDynamicChart({ rmsProfile, dynamicRangeDb }) {
  if (!rmsProfile || rmsProfile.length === 0) {
    return <div className="text-xs text-gray-400 p-4 text-center">Chưa có dữ liệu năng lượng RMS.</div>;
  }

  const labels = rmsProfile.map((p) => `${p[0]}s`);
  const values = rmsProfile.map((p) => p[1]);

  const data = {
    labels,
    datasets: [
      {
        label: 'Mức năng lượng RMS (dB)',
        data: values,
        borderColor: '#4b5563',
        backgroundColor: 'rgba(75, 85, 99, 0.08)',
        borderWidth: 1.5,
        pointRadius: 0,
        fill: true,
      },
    ],
  };

  const options = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: { legend: { display: false } },
    scales: {
      x: {
        grid: { display: false },
        ticks: { maxTicksLimit: 8, font: { size: 10 } },
      },
      y: {
        grid: { color: '#f3f4f6' },
        ticks: { font: { size: 10 } },
        title: { display: true, text: 'Năng lượng (dB)', font: { size: 10 } },
      },
    },
  };

  return (
    <div className="border border-gray-200 rounded-lg p-5 bg-white shadow-sm space-y-3">
      <div className="flex items-center justify-between">
        <h4 className="text-xs font-bold uppercase text-gray-800">
          3. Dải Động Âm Lượng RMS Energy (dB)
        </h4>
        <span className="text-xs text-gray-500 font-mono">
          Dải động: {dynamicRangeDb || '--'} dB
        </span>
      </div>
      <div className="h-64 relative">
        <Line data={data} options={options} />
      </div>
      <p className="text-xs text-gray-400">
        Thể hiện sự tương phản năng lượng giữa đoạn thì thầm nghẹn ngào và thét lớn.
      </p>
    </div>
  );
}

