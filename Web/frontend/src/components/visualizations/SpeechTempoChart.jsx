import React from 'react';
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  BarElement,
  Title,
  Tooltip,
  Legend
} from 'chart.js';
import { Bar } from 'react-chartjs-2';

ChartJS.register(
  CategoryScale,
  LinearScale,
  BarElement,
  Title,
  Tooltip,
  Legend
);

const EMO_COLORS = {
  happy: '#f59e0b',
  angry: '#ef4444',
  surprise: '#f97316',
  fear: '#a855f7',
  disgust: '#10b981',
  sad: '#3b82f6',
  neutral: '#6b7280'
};

const EMO_VIETNAMESE = {
  neutral: 'Trung tính',
  happy: 'Vui vẻ',
  sad: 'Buồn bã',
  angry: 'Giận dữ',
  fear: 'Sợ hãi',
  disgust: 'Ghê tởm',
  surprise: 'Ngạc nhiên'
};

export default function SpeechTempoChart({ segments = [] }) {
  if (!segments || segments.length === 0) {
    return <div className="text-xs text-gray-400 p-4 text-center">Chưa có dữ liệu phân đoạn.</div>;
  }

  // Thống kê tốc độ nói (từ/giây) theo từng cảm xúc
  const emoTempoMap = {};
  segments.forEach((seg) => {
    const emo = seg.fused_emotion || seg.emotion || 'neutral';
    const dur = seg.duration_s || 0.1;
    const words = seg.text ? seg.text.trim().split(/\s+/).length : 0;

    if (!emoTempoMap[emo]) {
      emoTempoMap[emo] = { totalWords: 0, totalDuration: 0, count: 0 };
    }
    emoTempoMap[emo].totalWords += words;
    emoTempoMap[emo].totalDuration += dur;
    emoTempoMap[emo].count += 1;
  });

  const emoOrder = ['angry', 'happy', 'surprise', 'fear', 'neutral', 'disgust', 'sad'];
  const labels = [];
  const rates = [];
  const backgroundColors = [];

  emoOrder.forEach((emo) => {
    if (emoTempoMap[emo]) {
      const stat = emoTempoMap[emo];
      const rate = stat.totalDuration > 0 ? stat.totalWords / stat.totalDuration : 0;
      labels.push(`${EMO_VIETNAMESE[emo] || emo} (${stat.count} câu)`);
      rates.push(Number(rate.toFixed(2)));
      backgroundColors.push(EMO_COLORS[emo] || '#6b7280');
    }
  });

  const data = {
    labels,
    datasets: [
      {
        label: 'Tốc độ phát âm (từ / giây)',
        data: rates,
        backgroundColor: backgroundColors,
        borderRadius: 4,
        barThickness: 22,
      },
    ],
  };

  const options = {
    indexAxis: 'y', // Biểu đồ thanh ngang so sánh nhịp điệu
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
          label: (item) => {
            const val = item.raw;
            let note = 'Tốc độ chuẩn mực';
            if (val >= 4.0) note = '⚡ Nhịp điệu dồn dập, kích động';
            else if (val <= 2.8) note = '⏳ Nhịp điệu chậm rãi, ngắt quãng';
            return [`Tốc độ: ${val} từ/giây`, `Sắc thái: ${note}`];
          },
        },
      },
    },
    scales: {
      x: {
        min: 0,
        max: Math.max(...rates, 5) + 0.8,
        ticks: {
          stepSize: 1,
          callback: (val) => `${val} từ/s`,
          font: { size: 9 },
        },
        title: {
          display: true,
          text: 'Tốc độ nói trung bình (Từ / Giây)',
          font: { size: 10, weight: '600' },
          color: '#4b5563',
        },
        grid: { color: '#f3f4f6' },
      },
      y: {
        grid: { display: false },
        ticks: { font: { size: 10, weight: '500' } },
      },
    },
  };

  return (
    <div className="border border-gray-200 rounded-lg p-5 bg-white shadow-sm space-y-3">
      <div className="flex items-center justify-between">
        <div>
          <h4 className="text-xs font-bold uppercase text-gray-800">
            2. Biến Thiên Nhịp Điệu & Tốc Độ Nói (Speech Tempo & Prosody Dynamics)
          </h4>
          <p className="text-[11px] text-gray-500">
            Khả năng điều chế nhịp điệu thời gian (Temporal Modulation) theo sắc thái cảm xúc kịch bản.
          </p>
        </div>
        <span className="text-[10px] text-gray-400">
          Chuẩn sách nói: 3.0 - 3.4 từ/s
        </span>
      </div>

      <div className="h-64 relative">
        <Bar data={data} options={options} />
      </div>

      <div className="flex justify-between items-center text-[10px] text-gray-500 border-t border-gray-100 pt-2">
        <span>Kích động (Angry/Happy): &gt; 4.0 từ/s</span>
        <span>Chuẩn dẫn chuyện: ~3.2 từ/s</span>
        <span>Buồn bã/Trầm ngâm: &le; 2.5 từ/s</span>
      </div>
    </div>
  );
}

