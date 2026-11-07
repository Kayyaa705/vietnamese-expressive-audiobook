import React, { useEffect, useRef, useState } from 'react';
import { api } from '../../services/api';

export default function MelSpectrogramChart({ filename, duration = 0, currentTime = 0, onSeek }) {
  const canvasRef = useRef(null);
  const containerRef = useRef(null);
  const [specData, setSpecData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [hoverTime, setHoverTime] = useState(null);

  useEffect(() => {
    if (!filename) return;
    let isMounted = true;
    setLoading(true);

    api.getSpectrogram(filename).then((data) => {
      if (isMounted && data) {
        setSpecData(data);
        setLoading(false);
      }
    }).catch(() => {
      if (isMounted) setLoading(false);
    });

    return () => { isMounted = false; };
  }, [filename]);

  // Vẽ Mel-Spectrogram lên Canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !specData || !specData.matrix) return;

    const ctx = canvas.getContext('2d');
    const width = canvas.width;
    const height = canvas.height;
    const matrix = specData.matrix; // [48 x frames]
    const nMels = specData.n_mels || 48;
    const frames = specData.frames;

    // Xóa nền
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, width, height);

    // Vẽ từng cột phổ
    const colWidth = width / frames;
    const rowHeight = height / nMels;

    for (let f = 0; f < frames; f++) {
      for (let m = 0; m < nMels; m++) {
        // Mel bins: m = 0 là fmin (0Hz), m = 47 là fmax (6000Hz)
        // Canvas Y: 0 ở trên đỉnh (tần số cao nhất), height ở đáy (tần số thấp)
        const energy = matrix[m][f]; // 0.0 -> 1.0
        const y = height - (m + 1) * rowHeight;

        // Monochrome Inverted Palette: Silence = trắng (#fafafa), High energy = Đen than (#111827)
        if (energy > 0.05) {
          const darkness = Math.floor(255 - energy * 230);
          ctx.fillStyle = `rgb(${darkness}, ${darkness}, ${darkness})`;
          ctx.fillRect(f * colWidth, y, Math.max(1, colWidth), rowHeight + 0.5);
        }
      }
    }

    // Vẽ kim Playhead đồng bộ vị trí phát hiện tại
    if (duration > 0) {
      const playX = (currentTime / duration) * width;
      ctx.strokeStyle = '#000000';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(playX, 0);
      ctx.lineTo(playX, height);
      ctx.stroke();

      // Tam giác nhỏ định vị đỉnh kim
      ctx.fillStyle = '#000000';
      ctx.beginPath();
      ctx.moveTo(playX - 4, 0);
      ctx.lineTo(playX + 4, 0);
      ctx.lineTo(playX, 6);
      ctx.fill();
    }
  }, [specData, currentTime, duration]);

  const handleCanvasClick = (e) => {
    if (!duration || !onSeek) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const clickX = e.clientX - rect.left;
    const targetSec = (clickX / rect.width) * duration;
    onSeek(Math.max(0, Math.min(duration, targetSec)));
  };

  const handleMouseMove = (e) => {
    if (!duration) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const hoverX = e.clientX - rect.left;
    const sec = (hoverX / rect.width) * duration;
    setHoverTime(Math.max(0, Math.min(duration, sec)));
  };

  return (
    <div className="border border-gray-200 rounded-lg p-5 bg-white shadow-sm space-y-3">
      <div className="flex items-center justify-between">
        <div>
          <h4 className="text-xs font-bold uppercase text-gray-800">
            Quang Phổ Tần Số Âm Học Mel-Spectrogram (0 – 6.000 Hz)
          </h4>
          <p className="text-[11px] text-gray-400">
            Màu đậm thể hiện vùng cộng hưởng Formant (F1, F2) và hài âm thanh môn độ nét cao
          </p>
        </div>
        <div className="text-right text-xs font-mono text-gray-500">
          {hoverTime !== null ? (
            <span className="text-black font-semibold">Tọa độ: {hoverTime.toFixed(2)}s</span>
          ) : (
            <span>Tần số trần: 6.0 kHz</span>
          )}
        </div>
      </div>

      <div ref={containerRef} className="relative w-full">
        {/* Nhãn trục tần số bên trái */}
        <div className="absolute -left-0 top-0 bottom-0 flex flex-col justify-between text-[9px] font-mono text-gray-400 pointer-events-none select-none px-1 py-1 z-10 bg-white/70 rounded">
          <span>6.0k</span>
          <span>4.5k</span>
          <span>3.0k</span>
          <span>1.5k</span>
          <span>0 Hz</span>
        </div>

        {loading && (
          <div className="absolute inset-0 flex items-center justify-center bg-white/80 z-20 text-xs font-medium text-gray-500">
            Đang trích xuất ma trận phổ âm học...
          </div>
        )}

        <canvas
          ref={canvasRef}
          width={900}
          height={140}
          onClick={handleCanvasClick}
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setHoverTime(null)}
          className="w-full h-36 border border-gray-200 rounded bg-[#fafafa] cursor-crosshair block"
        />

        {/* Nhãn trục thời gian ở đáy */}
        <div className="flex justify-between items-center text-[10px] font-mono text-gray-400 mt-1 px-1">
          <span>0.00s</span>
          <span>{(duration * 0.25).toFixed(1)}s</span>
          <span>{(duration * 0.50).toFixed(1)}s</span>
          <span>{(duration * 0.75).toFixed(1)}s</span>
          <span>{duration.toFixed(1)}s</span>
        </div>
      </div>
    </div>
  );
}

