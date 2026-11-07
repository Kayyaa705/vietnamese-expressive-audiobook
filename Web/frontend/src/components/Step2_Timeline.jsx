import React, { useState } from 'react';
import { api } from '../services/api';

export default function Step2_Timeline({ project, segments, onBack, onComplete }) {
  const [segList, setSegList] = useState(segments || []);
  const [isSynthesizing, setIsSynthesizing] = useState(false);
  const [progressPct, setProgressPct] = useState(0);
  const [progressText, setProgressText] = useState('Đang tổng hợp...');

  const updateField = (idx, field, value) => {
    const updated = [...segList];
    updated[idx][field] = value;
    setSegList(updated);
  };

  const updateVoice = (idx, voice) => {
    const updated = [...segList];
    updated[idx].voice_name = voice;
    updated[idx].archetype = voice === 'Mai Anh' ? 'Melodic Mezzo / Soprano' : 'Resonant Tenor';
    setSegList(updated);
  };

  const handleSynthesize = async () => {
    if (!project) return alert('Dự án chưa được khởi tạo.');
    setIsSynthesizing(true);
    setProgressPct(5);
    setProgressText('Đang nạp mô hình VieNeu-TTS & Hàng đợi Đệm RAM Động...');

    let pollTimer = null;

    try {
      // 1. Cập nhật các thay đổi của người dùng lên server
      await api.updateSegments(project.id, segList);

      // 2. Bắt đầu lắng nghe tiến độ thời gian thực từ Backend
      pollTimer = setInterval(async () => {
        try {
          const prog = await api.getSynthesisProgress(project.id);
          if (prog && prog.percent !== undefined) {
            setProgressPct(prog.percent);
            if (prog.message) setProgressText(prog.message);
          }
        } catch (e) {
          // Bỏ qua lỗi polling mạng tạm thời
        }
      }, 700);

      // 3. Kích hoạt tổng hợp âm thanh
      const res = await api.synthesizeProject(project.id);
      if (pollTimer) clearInterval(pollTimer);
      setProgressPct(100);
      setProgressText('Hoàn tất tổng hợp sách nói! Đang chuyển sang Phòng thu âm học...');

      setTimeout(() => {
        setIsSynthesizing(false);
        onComplete(res.master);
      }, 600);
    } catch (err) {
      if (pollTimer) clearInterval(pollTimer);
      alert(`Lỗi tổng hợp: ${err.message}`);
      setIsSynthesizing(false);
    }
  };

  return (
    <section className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-lg font-bold text-gray-900 uppercase">
            BƯỚC 2: BIÊN TẬP TIMELINE & HIỆU CHỈNH THAM SỐ CẢM XÚC
          </h2>
          <p className="text-sm text-gray-500">
            Hệ thống đã nhận diện phân vai và cảm xúc. Bạn có thể kéo thanh trượt cường độ và gain theo ý muốn.
          </p>
        </div>

        <div className="flex space-x-3 text-xs">
          <button
            onClick={onBack}
            className="px-4 py-2 border border-gray-300 text-gray-700 font-semibold rounded hover:bg-gray-50"
          >
            &larr; Quay lại Bước 1
          </button>
          <button
            onClick={handleSynthesize}
            disabled={isSynthesizing}
            className="px-6 py-2 bg-black text-white font-semibold rounded hover:bg-gray-800 disabled:opacity-50 flex items-center space-x-2"
          >
            <span>{isSynthesizing ? 'Đang tổng hợp...' : 'Bắt Đầu Tổng Hợp Sách Nói'}</span>
            <span>&rarr;</span>
          </button>
        </div>
      </div>

      {/* Progress container */}
      {isSynthesizing && (
        <div className="p-5 border border-gray-900 rounded-lg bg-gray-50 space-y-3">
          <div className="flex items-center justify-between text-xs">
            <div className="flex items-center space-x-2">
              <span className="w-2.5 h-2.5 rounded-full bg-black animate-ping"></span>
              <span className="font-semibold text-gray-900">{progressText}</span>
            </div>
            <span className="font-mono font-bold text-sm text-gray-900">{progressPct}%</span>
          </div>
          <div className="w-full bg-gray-200 h-2.5 rounded-full overflow-hidden">
            <div
              className="bg-black h-2.5 transition-all duration-500 ease-out"
              style={{ width: `${progressPct}%` }}
            ></div>
          </div>
          <div className="flex justify-between items-center text-[11px] text-gray-500">
            <span>Tiến trình GPU RTX 2050 & Hàng đợi RAM Động</span>
            <span>Mỗi câu thoại ~10-12s để tạo dải biểu cảm cao độ và ngữ điệu tự nhiên</span>
          </div>
        </div>
      )}

      {/* Segment Table */}
      <div className="border border-gray-200 rounded-lg overflow-hidden bg-white shadow-sm">
        <div className="overflow-x-auto">
          <table className="min-w-full divide-y divide-gray-200 text-left text-xs">
            <thead className="bg-gray-50 text-gray-500 font-semibold uppercase tracking-wider">
              <tr>
                <th className="px-4 py-3 w-12 text-center">#</th>
                <th className="px-4 py-3 w-36">Nhân vật</th>
                <th className="px-4 py-3 w-32">Giọng đọc</th>
                <th className="px-4 py-3 w-28">Cảm xúc</th>
                <th className="px-4 py-3 w-36">Cường độ (0 - 1)</th>
                <th className="px-4 py-3 w-36">Gain (1.0 - 1.5)</th>
                <th className="px-4 py-3">Nội dung câu thoại</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-gray-100 bg-white font-normal text-gray-900">
              {segList.map((seg, idx) => (
                <tr key={idx} className="hover:bg-gray-50 transition border-b border-gray-100">
                  <td className="px-4 py-3 text-center font-mono text-gray-400 font-bold">{idx + 1}</td>
                  <td className="px-4 py-3">
                    <input
                      type="text"
                      value={seg.character}
                      onChange={(e) => updateField(idx, 'character', e.target.value)}
                      className="w-full px-2 py-1 text-xs border border-gray-200 rounded focus:border-black font-semibold text-gray-800"
                    />
                  </td>
                  <td className="px-4 py-3">
                    <select
                      value={seg.voice_name}
                      onChange={(e) => updateVoice(idx, e.target.value)}
                      className="w-full px-2 py-1 text-xs border border-gray-200 rounded focus:border-black text-gray-700 bg-white"
                    >
                      <option value="Minh Quân">Minh Quân (Nam)</option>
                      <option value="Mai Anh">Mai Anh (Nữ)</option>
                    </select>
                  </td>
                  <td className="px-4 py-3">
                    <select
                      value={seg.emotion}
                      onChange={(e) => updateField(idx, 'emotion', e.target.value)}
                      className={`px-2 py-1 text-xs font-semibold rounded badge-${seg.emotion} focus:border-black`}
                    >
                      <option value="neutral">Trung tính</option>
                      <option value="happy">Vui vẻ</option>
                      <option value="sad">Buồn bã</option>
                      <option value="angry">Giận dữ</option>
                      <option value="fear">Sợ hãi</option>
                      <option value="disgust">Ghê tởm</option>
                      <option value="surprise">Ngạc nhiên</option>
                    </select>
                  </td>
                  <td className="px-4 py-3">
                    <div className="flex items-center space-x-2">
                      <input
                        type="range"
                        min="0"
                        max="1"
                        step="0.05"
                        value={seg.intensity}
                        onChange={(e) => updateField(idx, 'intensity', parseFloat(e.target.value))}
                        className="w-20 accent-black cursor-pointer"
                      />
                      <span className="text-xs font-mono text-gray-600">{seg.intensity}</span>
                    </div>
                  </td>
                  <td className="px-4 py-3">
                    <div className="flex items-center space-x-2">
                      <input
                        type="range"
                        min="1.0"
                        max="1.5"
                        step="0.05"
                        value={seg.calibrated_gain}
                        onChange={(e) => updateField(idx, 'calibrated_gain', parseFloat(e.target.value))}
                        className="w-20 accent-black cursor-pointer"
                      />
                      <span className="text-xs font-mono text-gray-600">{seg.calibrated_gain}</span>
                    </div>
                  </td>
                  <td className="px-4 py-3">
                    <input
                      type="text"
                      value={seg.text}
                      onChange={(e) => updateField(idx, 'text', e.target.value)}
                      className="w-full px-2 py-1 text-xs border border-gray-200 rounded focus:border-black text-gray-900"
                    />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
}

