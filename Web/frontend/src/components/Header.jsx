import React, { useEffect, useState } from 'react';
import { api } from '../services/api';

export default function Header() {
  const [gpuStatus, setGpuStatus] = useState('Đang kết nối...');
  const [memoryInfo, setMemoryInfo] = useState(null);

  useEffect(() => {
    // Health check
    api.getHealth()
      .then((data) => {
        if (data.status === 'online') {
          setGpuStatus(`${data.device} — Trực tuyến`);
        }
      })
      .catch(() => setGpuStatus('Ngoại tuyến (Chưa bật Backend)'));

    // Memory polling loop
    const fetchMem = () => {
      api.getSystemMemory()
        .then((res) => {
          if (res.status === 'online' && res.memory) {
            setMemoryInfo(res.memory);
          }
        })
        .catch(() => {});
    };

    fetchMem();
    const interval = setInterval(fetchMem, 3500);
    return () => clearInterval(interval);
  }, []);

  return (
    <header className="border-b border-gray-200 bg-white sticky top-0 z-40">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
        <div className="flex items-center space-x-3">
          <div className="w-8 h-8 bg-black text-white rounded flex items-center justify-center font-bold text-sm tracking-tighter">
            AS
          </div>
          <div>
            <h1 className="text-base font-bold tracking-tight text-gray-900 leading-tight">
              AUDIOBOOK STUDIO
            </h1>
            <p className="text-xs text-gray-500 font-medium">
              Hệ Thống Tổng Hợp Truyện Nói Biểu Cảm Đa Nhân Vật Tiếng Việt
            </p>
          </div>
        </div>

        <div className="flex items-center space-x-3 text-xs">
          {/* Live RAM & Dynamic Buffer Monitor */}
          {memoryInfo && (
            <div 
              className="hidden lg:flex items-center space-x-2 bg-gray-50 border border-gray-200 px-3 py-1.5 rounded-full font-mono text-[11px]"
              title={`Bộ điều tốc RAM Thích ứng (Adaptive Governor):\n- Trống: ${memoryInfo.available_ram_gb} GB\n- Bảo lưu an toàn Windows: ${memoryInfo.safety_margin_gb} GB\n- Cấp cho Bộ đệm: ${memoryInfo.allocated_buffer_ram_gb} GB\n- Cửa sổ trượt gối đầu K: ${memoryInfo.optimal_window_size} câu thoại`}
            >
              <span className="w-2 h-2 rounded-full bg-blue-500 animate-pulse"></span>
              <span className="text-gray-700">
                RAM: {memoryInfo.used_ram_gb}/{memoryInfo.total_ram_gb} GB ({memoryInfo.used_ram_percent}%)
              </span>
              <span className="text-gray-300">|</span>
              <span className="text-emerald-700 font-semibold">
                Đệm RAM: {memoryInfo.allocated_buffer_ram_gb} GB (K={memoryInfo.optimal_window_size} câu)
              </span>
            </div>
          )}

          {/* GPU Pill */}
          <div className="flex items-center space-x-2 bg-gray-50 border border-gray-200 px-3 py-1.5 rounded-full">
            <span className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse"></span>
            <span className="text-gray-800 font-medium">{gpuStatus}</span>
          </div>

          <span className="bg-black text-white px-2.5 py-1 rounded font-semibold tracking-wider text-[11px]">
            v4.0 LOCKED
          </span>
        </div>
      </div>
    </header>
  );
}

