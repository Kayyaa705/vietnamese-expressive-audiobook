import React from 'react';

export default function CharacterPaceAllocationChart({ segments = [], totalDuration = 0 }) {
  if (!segments || segments.length === 0) {
    return <div className="text-xs text-gray-400 p-4 text-center">Chưa có dữ liệu phân đoạn.</div>;
  }

  // Tính toán thống kê theo từng nhân vật
  const charStats = {};
  const emoPace = {};

  segments.forEach((seg) => {
    const char = seg.character || 'Người dẫn chuyện';
    const dur = seg.duration_s || 0.1;
    const words = seg.text ? seg.text.trim().split(/\s+/).length : 0;
    const emo = seg.emotion || 'neutral';

    if (!charStats[char]) {
      charStats[char] = {
        name: char,
        voice: seg.voice_name || 'Minh Quân',
        totalDuration: 0,
        totalWords: 0,
        turnCount: 0,
      };
    }
    charStats[char].totalDuration += dur;
    charStats[char].totalWords += words;
    charStats[char].turnCount += 1;

    if (!emoPace[emo]) {
      emoPace[emo] = { totalWords: 0, totalDuration: 0 };
    }
    emoPace[emo].totalWords += words;
    emoPace[emo].totalDuration += dur;
  });

  const charList = Object.values(charStats).map((c) => {
    const rate = c.totalDuration > 0 ? (c.totalWords / c.totalDuration) : 0;
    const share = totalDuration > 0 ? (c.totalDuration / totalDuration) * 100 : 0;
    return {
      ...c,
      rate: Number(rate.toFixed(2)),
      share: Number(share.toFixed(1)),
    };
  });

  // Tốc độ theo cảm xúc
  const emoPaceList = Object.entries(emoPace).map(([emo, val]) => ({
    emotion: emo,
    pace: val.totalDuration > 0 ? Number((val.totalWords / val.totalDuration).toFixed(2)) : 0,
  })).sort((a, b) => b.pace - a.pace);

  // Bảng màu tối giản cho nhân vật
  const monochromeColors = ['#111827', '#4b5563', '#6b7280', '#9ca3af'];

  return (
    <div className="border border-gray-200 rounded-lg p-5 bg-white shadow-sm space-y-4 flex flex-col justify-between">
      <div>
        <div className="flex items-center justify-between mb-3">
          <h4 className="text-xs font-bold uppercase text-gray-800">
            6. Nhịp Điệu & Tỷ Trọng Đa Nhân Vật (Pace & Voice Share)
          </h4>
          <span className="text-xs text-gray-500 font-mono">
            {charList.length} Nhân vật
          </span>
        </div>

        {/* 1. Thanh Tỷ Trọng Thời Lượng Thoại (Voice Allocation Bar) */}
        <div className="space-y-1.5 mb-4">
          <div className="flex justify-between text-xs text-gray-600 font-medium">
            <span>Tỷ trọng thời lượng thoại (%):</span>
            <span>Tổng: {totalDuration}s</span>
          </div>
          <div className="w-full h-3 rounded-full bg-gray-100 flex overflow-hidden">
            {charList.map((c, i) => (
              <div
                key={c.name}
                style={{
                  width: `${c.share}%`,
                  backgroundColor: monochromeColors[i % monochromeColors.length],
                }}
                className="h-full transition-all duration-300"
                title={`${c.name}: ${c.share}% (${c.totalDuration.toFixed(1)}s)`}
              />
            ))}
          </div>

          <div className="flex flex-wrap gap-4 text-xs pt-1">
            {charList.map((c, i) => (
              <div key={c.name} className="flex items-center space-x-1.5">
                <span
                  className="w-2.5 h-2.5 rounded-full inline-block"
                  style={{ backgroundColor: monochromeColors[i % monochromeColors.length] }}
                />
                <span className="font-semibold text-gray-900">{c.name}:</span>
                <span className="text-gray-500">{c.share}% ({c.totalDuration.toFixed(1)}s)</span>
              </div>
            ))}
          </div>
        </div>

        {/* 2. So sánh Tốc độ Nói trung bình (Từ / Giây) */}
        <div className="space-y-2 mb-4">
          <p className="text-xs font-semibold text-gray-700">
            Tốc độ phát âm trung bình (Từ / Giây):
          </p>
          <div className="space-y-1.5">
            {charList.map((c) => {
              const barWidth = Math.min(100, (c.rate / 5.0) * 100);
              return (
                <div key={c.name} className="text-xs">
                  <div className="flex justify-between text-gray-600 mb-0.5">
                    <span>{c.name} ({c.turnCount} lượt thoại)</span>
                    <span className="font-bold text-gray-900 font-mono">{c.rate} từ/s</span>
                  </div>
                  <div className="w-full bg-gray-100 h-2 rounded-full overflow-hidden">
                    <div
                      className="bg-black h-2 rounded-full transition-all duration-300"
                      style={{ width: `${barWidth}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* 3. Tương quan Tốc độ theo Cảm xúc */}
      <div className="border-t border-gray-100 pt-3">
        <p className="text-[11px] font-semibold text-gray-500 mb-1.5">
          Biến thiên tốc độ nói theo Cảm xúc (Prosodic Tempo):
        </p>
        <div className="flex flex-wrap gap-1.5">
          {emoPaceList.map((ep) => (
            <span
              key={ep.emotion}
              className="px-2 py-0.5 rounded text-[10px] font-mono font-medium bg-gray-50 border border-gray-200 text-gray-700"
            >
              {ep.emotion}: <strong className="text-black">{ep.pace} w/s</strong>
            </span>
          ))}
        </div>
      </div>
    </div>
  );
}

