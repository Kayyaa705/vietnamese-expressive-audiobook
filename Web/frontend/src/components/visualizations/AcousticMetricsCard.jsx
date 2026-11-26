import React from 'react';
import { api } from '../../services/api';

const EMO_VIET = {
  neutral: 'Trung tính',
  happy: 'Vui vẻ',
  sad: 'Buồn bã',
  angry: 'Giận dữ',
  fear: 'Sợ hãi',
  disgust: 'Ghê tởm',
  surprise: 'Ngạc nhiên'
};

const TECH_LABELS = {
  orthogonal_adapter: 'Adapter M2',
  v4_temporal_film: 'v4 FiLM',
  baseline: 'Baseline',
  neuro_symbolic_closed_loop: 'Closed-Loop',
  batch_bf16_experimental: 'BF16 mẻ thử nghiệm'
};

export default function AcousticMetricsCard({ master }) {
  const stats = master?.acoustic_stats || {};
  const segments = master?.segments || [];
  const verification = master?.verification_summary;
  const techniqueLabels = [...new Set(segments.map((segment) => TECH_LABELS[segment.conditioning_mode]).filter(Boolean))];

  const playClip = (filename) => {
    const audio = new Audio(api.getAudioUrl(filename));
    audio.play();
  };

  return (
    <div className="border border-gray-200 rounded-lg p-5 bg-white shadow-sm space-y-4 flex flex-col justify-between">
      <div>
        <h4 className="text-xs font-bold uppercase text-gray-800 mb-3">
          4. Báo Cáo Nghiệm Thu Chỉ Số Kỹ Thuật
        </h4>

        <div className="grid grid-cols-2 md:grid-cols-3 gap-2.5 text-xs mb-3">
          <div className="bg-gray-50 p-2.5 rounded border border-gray-100">
            <p className="text-gray-500">Độ lệch F₀ (Std)</p>
            <p className="text-sm font-bold text-gray-900 font-mono">
              {stats.f0_std || '--'} Hz
            </p>
          </div>
          <div className="bg-gray-50 p-2.5 rounded border border-gray-100">
            <p className="text-gray-500">Độ sâu Cao độ</p>
            <p className="text-sm font-bold text-indigo-700 font-mono">
              {stats.pitch_depth_octaves ? `${stats.pitch_depth_octaves} oct` : '--'}
            </p>
          </div>
          <div className="bg-gray-50 p-2.5 rounded border border-gray-100">
            <p className="text-gray-500">Dải động RMS</p>
            <p className="text-sm font-bold text-gray-900 font-mono">
              {stats.dynamic_range_db || '--'} dB
            </p>
          </div>
          <div className="bg-gray-50 p-2.5 rounded border border-gray-100">
            <p className="text-gray-500">Điểm Biểu Cảm (AES)</p>
            <p className="text-sm font-bold text-amber-600 font-mono">
              {stats.acoustic_expressiveness_score ? `${stats.acoustic_expressiveness_score}/100` : '--'}
            </p>
          </div>
          <div className="bg-gray-50 p-2.5 rounded border border-gray-100">
            <p className="text-gray-500">Tốc độ (RTF)</p>
            <p className="text-sm font-bold text-gray-900 font-mono">
              {master?.rtf || '--'} x
            </p>
          </div>
          <div className="bg-gray-50 p-2.5 rounded border border-gray-100">
            <p className="text-gray-500">Độ rõ (CER)</p>
            <p className="text-sm font-bold text-emerald-700 font-mono">
              {verification
                ? `${verification.verified}/${verification.total_segments} xác minh`
                : 'Chưa đo'}
            </p>
          </div>
        </div>

        <div className="flex items-center justify-between bg-gray-50 px-3 py-2 rounded border border-gray-100 text-[11px] mb-4">
          <span className="text-gray-600 flex items-center space-x-1.5">
            <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 inline-block"></span>
            <span>Ampere Tensor Cores: <strong>TF32 enabled; chưa suy ra mức tăng tốc</strong></span>
          </span>
          <span className="text-gray-600">
            Kỹ thuật: <strong className="text-indigo-700">{techniqueLabels.join(', ') || 'Không rõ'}</strong>
          </span>
        </div>
        {verification && (
          <p className="text-[11px] text-gray-600 mb-3">
            Closed-Loop: {verification.verified} đạt
            {verification.failed > 0 ? `, ${verification.failed} chưa đạt` : ''}
            {verification.unverified > 0 ? `, ${verification.unverified} chưa xác minh (ASR không khả dụng)` : ''}.
          </p>
        )}
      </div>

      {/* Segment Click-to-Play List */}
      <div>
        <p className="text-xs font-semibold text-gray-700 mb-2">
          Danh sách Phân đoạn Thoại (Nhấp để phát riêng câu):
        </p>
        <div className="max-h-36 overflow-y-auto space-y-1.5 pr-2">
          {segments.map((seg, i) => (
            <div
              key={i}
              onClick={() => playClip(seg.clip_filename)}
              className="flex items-center justify-between p-2 bg-gray-50 hover:bg-gray-100 rounded text-xs transition cursor-pointer"
            >
              <div className="truncate mr-2">
                <span className="font-bold text-gray-800">[{seg.character}]</span>{' '}
                <span className="text-gray-600">{seg.text}</span>
              </div>
              <div className="flex items-center space-x-1.5 shrink-0">
                <span className="px-1.5 py-0.5 rounded text-[9px] font-bold bg-indigo-100 text-indigo-800 border border-indigo-200">
                  {TECH_LABELS[seg.conditioning_mode] || 'Adapter M2'}
                </span>
                {seg.verification && (
                  <span className={`px-1.5 py-0.5 rounded text-[9px] font-bold ${
                    seg.verification.final_status === 'FORMALLY_VERIFIED_SUCCESS'
                      ? 'bg-emerald-100 text-emerald-800'
                      : 'bg-amber-100 text-amber-900'
                  }`}>
                    {seg.verification.final_status === 'FORMALLY_VERIFIED_SUCCESS'
                      ? 'Đã xác minh'
                      : seg.verification.final_status === 'VERIFICATION_UNAVAILABLE'
                        ? 'Chưa xác minh'
                        : 'Cần kiểm tra'}
                  </span>
                )}
                <span className={`px-2 py-0.5 rounded text-[10px] font-semibold border badge-${seg.fused_emotion || seg.emotion}`}>
                  {EMO_VIET[seg.fused_emotion || seg.emotion] || seg.emotion} ({seg.duration_s}s)
                </span>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
