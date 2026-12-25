import React, { useState } from 'react';
import { api } from '../services/api';

export default function Step2_Timeline({ project, segments, onBack, onComplete }) {
  const [selectedTechnique, setSelectedTechnique] = useState('orthogonal_adapter');
  const [segList, setSegList] = useState(
    (segments || []).map(s => ({
      ...s,
      conditioning_mode: s.conditioning_mode || 'orthogonal_adapter'
    }))
  );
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
    updated[idx].archetype = voice === 'Thùy Dung' ? 'Bright High Soprano' : 'Resonant Tenor';
    setSegList(updated);
  };

  const handleTechniqueChange = (techKey) => {
    setSelectedTechnique(techKey);
    // Batch apply to all segments
    const updated = segList.map(s => ({ ...s, conditioning_mode: techKey }));
    setSegList(updated);
  };

  const handleSynthesize = async () => {
    if (!project) return alert('Dự án chưa được khởi tạo.');
    setIsSynthesizing(true);
    setProgressPct(5);
    setProgressText(`Đang nạp mô hình VieNeu-TTS & Kỹ thuật [${selectedTechnique}]...`);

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

      // 3. Kích hoạt tổng hợp âm thanh với kỹ thuật đã chọn
      const res = await api.synthesizeProject(project.id, { conditioning_mode: selectedTechnique });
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
            BƯỚC 2: BIÊN TẬP TIMELINE & LỰA CHỌN KỸ THUẬT CẢM XÚC
          </h2>
          <p className="text-sm text-gray-500">
            Hệ thống đã nhận diện phân vai và cảm xúc. Bạn có thể chọn kỹ thuật điều khiển biểu cảm và kéo thanh trượt cường độ theo ý muốn.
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
            <span>Kỹ thuật: <strong>{selectedTechnique}</strong> | Mỗi câu thoại ~10-12s</span>
          </div>
        </div>
      )}

      {/* Technique Selector Panel */}
      <div className="bg-white border border-gray-200 rounded-lg p-4 shadow-sm space-y-3">
        <div className="flex items-center justify-between">
          <div className="flex items-center space-x-2">
            <span className="w-2.5 h-2.5 rounded-full bg-indigo-600"></span>
            <h3 className="text-xs font-bold uppercase tracking-wider text-gray-900">
              Bộ Chọn Kỹ Thuật Điều Khiển Biểu Cảm (Conditioning Technique)
            </h3>
          </div>
          <span className="text-[11px] text-gray-500 font-medium">
            Nhấp chọn để áp dụng toàn bộ kịch bản, hoặc tùy biến từng câu ở bảng bên dưới
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-5 gap-3">
          {/* Option 1: Orthogonal Residual Adapter */}
          <div
            onClick={() => handleTechniqueChange('orthogonal_adapter')}
            className={`p-3 rounded-lg border-2 cursor-pointer transition flex flex-col justify-between ${
              selectedTechnique === 'orthogonal_adapter'
                ? 'border-indigo-600 bg-indigo-50/50 shadow-xs ring-1 ring-indigo-500/20'
                : 'border-gray-200 bg-white hover:border-gray-300'
            }`}
          >
            <div>
              <div className="flex items-center justify-between mb-1.5">
                <span className="font-bold text-xs text-indigo-950">
                  Zero-Init Orthogonal Residual Adapter
                </span>
                <span className="px-1.5 py-0.5 rounded text-[10px] font-bold bg-indigo-600 text-white">
                  Đề xuất M2
                </span>
              </div>
              <p className="text-[11px] text-gray-600 leading-relaxed">
                Dùng checkpoint Orthogonal Residual Adapter đã huấn luyện và cắm vào Layer [4,5,6]. SVD là mục tiêu huấn luyện; chế độ này không chạy verifier SVD riêng ở inference.
              </p>
            </div>
            <div className="mt-2 text-[10px] text-indigo-700 font-semibold flex items-center space-x-1">
              <span>● Ổn định: 0 lỗi mất EOS (α ≤ 0,55)</span>
            </div>
          </div>

          {/* Option 2: v4 Temporal FiLM */}
          <div
            onClick={() => handleTechniqueChange('v4_temporal_film')}
            className={`p-3 rounded-lg border-2 cursor-pointer transition flex flex-col justify-between ${
              selectedTechnique === 'v4_temporal_film'
                ? 'border-black bg-gray-50 shadow-xs ring-1 ring-black/20'
                : 'border-gray-200 bg-white hover:border-gray-300'
            }`}
          >
            <div>
              <div className="flex items-center justify-between mb-1.5">
                <span className="font-bold text-xs text-gray-900">
                  Temporal FiLM (đối chứng cũ)
                </span>
                <span className="px-1.5 py-0.5 rounded text-[10px] font-bold bg-gray-600 text-white">
                  Thử nghiệm cũ
                </span>
              </div>
              <p className="text-[11px] text-gray-600 leading-relaxed">
                Nhánh điều biến FiLM thử nghiệm nội bộ trước khi chốt phương pháp đề xuất. Chỉ giữ để đối chứng, không dùng làm đóng góp chính trong KLTN.
              </p>
            </div>
            <div className="mt-2 text-[10px] text-gray-600 font-semibold">
              <span>● Trạng thái: Không sử dụng trong mô hình chính</span>
            </div>
          </div>

          {/* Option 4: Neuro-Symbolic Closed-Loop */}
          <div
            onClick={() => handleTechniqueChange('neuro_symbolic_closed_loop')}
            className={`p-3 rounded-lg border-2 cursor-pointer transition flex flex-col justify-between ${
              selectedTechnique === 'neuro_symbolic_closed_loop'
                ? 'border-emerald-600 bg-emerald-50/50 shadow-xs ring-1 ring-emerald-500/20'
                : 'border-gray-200 bg-white hover:border-gray-300'
            }`}
          >
            <div>
              <div className="flex items-center justify-between mb-1.5">
                <span className="font-bold text-xs text-emerald-950">
                  Neuro-Symbolic Closed-Loop
                </span>
                <span className="px-1.5 py-0.5 rounded text-[10px] font-bold bg-emerald-700 text-white">
                  Verifier + retry
                </span>
              </div>
              <p className="text-[11px] text-gray-600 leading-relaxed">
                Kết hợp kiểm tra kịch bản với ASR/CER và peak sau khi sinh. Nếu phát hiện lỗi, giảm cường độ và thử lại tối đa 2 lượt.
              </p>
            </div>
            <div className="mt-2 text-[10px] text-emerald-800 font-semibold">
              Không có Whisper thì báo “chưa xác minh”, không tự nhận đạt.
            </div>
          </div>

          {/* Option 5: Experimental BF16 micro-batching */}
          <div
            onClick={() => handleTechniqueChange('batch_bf16_experimental')}
            className={`p-3 rounded-lg border-2 cursor-pointer transition flex flex-col justify-between ${
              selectedTechnique === 'batch_bf16_experimental'
                ? 'border-amber-600 bg-amber-50/50 shadow-xs ring-1 ring-amber-500/20'
                : 'border-gray-200 bg-white hover:border-gray-300'
            }`}
          >
            <div>
              <div className="flex items-center justify-between mb-1.5">
                <span className="font-bold text-xs text-amber-950">
                  BF16 Micro-batch (thử nghiệm)
                </span>
                <span className="px-1.5 py-0.5 rounded text-[10px] font-bold bg-amber-600 text-white">
                  Chưa batch song song
                </span>
              </div>
              <p className="text-[11px] text-gray-600 leading-relaxed">
                Gom tối đa 4 câu thành nhóm để theo dõi tiến độ; hiện vẫn sinh tuần tự từng câu. BF16 chỉ áp dụng ở semantic backbone, codec giải mã giữ ngoài autocast.
              </p>
            </div>
            <div className="mt-2 text-[10px] text-amber-900 font-semibold">
              Thử nghiệm, chưa cam kết tăng tốc hay chất lượng tương đương.
            </div>
          </div>

          {/* Option 3: Baseline */}
          <div
            onClick={() => handleTechniqueChange('baseline')}
            className={`p-3 rounded-lg border-2 cursor-pointer transition flex flex-col justify-between ${
              selectedTechnique === 'baseline'
                ? 'border-gray-900 bg-gray-50 shadow-xs ring-1 ring-gray-900/20'
                : 'border-gray-200 bg-white hover:border-gray-300'
            }`}
          >
            <div>
              <div className="flex items-center justify-between mb-1.5">
                <span className="font-bold text-xs text-gray-900">
                  VieNeu-TTS Baseline
                </span>
                <span className="px-1.5 py-0.5 rounded text-[10px] font-bold bg-gray-200 text-gray-800">
                  Trung Tính Gốc
                </span>
              </div>
              <p className="text-[11px] text-gray-600 leading-relaxed">
                Mô hình gốc 24 lớp (Qwen3Model) không kích hoạt bộ can thiệp cảm xúc. Giữ nguyên ngữ điệu đọc sách chuẩn mực trung tính.
              </p>
            </div>
            <div className="mt-2 text-[10px] text-gray-500 font-semibold">
              <span>● Ngữ điệu: Chuẩn phòng thu trung tính</span>
            </div>
          </div>
        </div>
      </div>

      {/* Segment Table */}
      <div className="border border-gray-200 rounded-lg overflow-hidden bg-white shadow-sm">
        <div className="overflow-x-auto">
          <table className="min-w-full divide-y divide-gray-200 text-left text-xs">
            <thead className="bg-gray-50 text-gray-500 font-semibold uppercase tracking-wider">
              <tr>
                <th className="px-4 py-3 w-12 text-center">#</th>
                <th className="px-4 py-3 w-32">Nhân vật</th>
                <th className="px-4 py-3 w-28">Giọng đọc</th>
                <th className="px-4 py-3 w-36">Kỹ thuật</th>
                <th className="px-4 py-3 w-28">Cảm xúc</th>
                <th className="px-4 py-3 w-32">Cường độ (0 - 1)</th>
                <th className="px-4 py-3 w-32">Gain (1.0 - 1.5)</th>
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
                      <option value="Thùy Dung">Thùy Dung (Nữ)</option>
                    </select>
                  </td>
                  <td className="px-4 py-3">
                    <select
                      value={seg.conditioning_mode || selectedTechnique}
                      onChange={(e) => updateField(idx, 'conditioning_mode', e.target.value)}
                      className="w-full px-2 py-1 text-xs border border-indigo-200 rounded focus:border-indigo-600 text-indigo-900 bg-indigo-50/40 font-semibold"
                    >
                      <option value="orthogonal_adapter">Adapter (M2)</option>
                      <option value="v4_temporal_film">FiLM (cũ)</option>
                      <option value="baseline">Baseline</option>
                      <option value="neuro_symbolic_closed_loop">Closed-Loop</option>
                      <option value="batch_bf16_experimental">BF16 Mẻ thử nghiệm</option>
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
                        className="w-16 accent-black cursor-pointer"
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
                        className="w-16 accent-black cursor-pointer"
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
