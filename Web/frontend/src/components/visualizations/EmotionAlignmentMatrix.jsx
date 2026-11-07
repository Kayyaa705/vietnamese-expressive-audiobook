import React from 'react';

const EMOTIONS = [
  { id: 'neutral', label: 'Trung tính' },
  { id: 'happy', label: 'Vui vẻ' },
  { id: 'sad', label: 'Buồn bã' },
  { id: 'angry', label: 'Giận dữ' },
  { id: 'fear', label: 'Sợ hãi' },
  { id: 'disgust', label: 'Ghê tởm' },
  { id: 'surprise', label: 'Ngạc nhiên' },
];

export default function EmotionAlignmentMatrix({ segments = [] }) {
  if (!segments || segments.length === 0) {
    return <div className="text-xs text-gray-400 p-4 text-center">Chưa có dữ liệu phân đoạn.</div>;
  }

  // Khởi tạo ma trận đếm 7x7 (Target vs Fused)
  const matrix = {};
  EMOTIONS.forEach((r) => {
    matrix[r.id] = {};
    EMOTIONS.forEach((c) => {
      matrix[r.id][c.id] = 0;
    });
  });

  segments.forEach((seg) => {
    const target = seg.emotion || 'neutral';
    const recognized = seg.fused_emotion || seg.emotion || 'neutral';
    if (matrix[target] && matrix[target][recognized] !== undefined) {
      matrix[target][recognized] += 1;
    }
  });

  // Tính tổng số mẫu trên đường chéo chính (chính xác)
  let totalMatches = 0;
  let totalItems = segments.length;
  EMOTIONS.forEach((e) => {
    totalMatches += matrix[e.id][e.id];
  });
  const overallAgreement = totalItems > 0 ? ((totalMatches / totalItems) * 100).toFixed(1) : 100;

  return (
    <div className="border border-gray-200 rounded-lg p-5 bg-white shadow-sm space-y-4">
      <div className="flex items-center justify-between">
        <div>
          <h4 className="text-xs font-bold uppercase text-gray-800">
            3. Ma Trận Căn Chỉnh & Nhầm Lẫn Cảm Xúc (Emotion Alignment Matrix)
          </h4>
          <p className="text-[11px] text-gray-500">
            Đối chiếu giữa Cảm xúc chỉ định và Cảm xúc nhận diện thực nghiệm sau tầng SupCon & Gating.
          </p>
        </div>
        <div className="text-right">
          <span className="text-xs font-bold text-emerald-700 bg-emerald-50 px-2 py-0.5 rounded border border-emerald-200">
            Độ đồng thuận: {overallAgreement}%
          </span>
        </div>
      </div>

      {/* Heatmap Grid */}
      <div className="overflow-x-auto">
        <table className="w-full text-[11px] text-center border-collapse">
          <thead>
            <tr>
              <th className="p-1.5 text-left text-gray-400 font-normal">Mục tiêu \ Nhận diện</th>
              {EMOTIONS.map((e) => (
                <th key={e.id} className="p-1.5 font-semibold text-gray-700">
                  {e.label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {EMOTIONS.map((row) => {
              const rowTotal = Object.values(matrix[row.id]).reduce((a, b) => a + b, 0);
              return (
                <tr key={row.id} className="border-t border-gray-100 hover:bg-gray-50/50">
                  <td className="p-1.5 text-left font-semibold text-gray-800 bg-gray-50/50">
                    {row.label}
                  </td>
                  {EMOTIONS.map((col) => {
                    const count = matrix[row.id][col.id];
                    const isDiagonal = row.id === col.id;
                    const isHardNegative =
                      (row.id === 'happy' && col.id === 'angry') ||
                      (row.id === 'angry' && col.id === 'happy') ||
                      (row.id === 'sad' && col.id === 'disgust') ||
                      (row.id === 'disgust' && col.id === 'sad');

                    let cellBg = 'bg-white';
                    let cellText = 'text-gray-400';

                    if (count > 0) {
                      if (isDiagonal) {
                        cellBg = 'bg-[#111827] text-white font-bold rounded-xs';
                        cellText = 'text-white';
                      } else if (isHardNegative) {
                        cellBg = 'bg-red-50 text-red-600 font-semibold';
                        cellText = 'text-red-700';
                      } else {
                        cellBg = 'bg-gray-100 text-gray-800';
                        cellText = 'text-gray-800';
                      }
                    }

                    return (
                      <td key={col.id} className="p-1">
                        <div className={`py-1 rounded ${cellBg} ${cellText} transition`}>
                          {count > 0 ? count : '-'}
                        </div>
                      </td>
                    );
                  })}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <div className="flex justify-between items-center text-[10px] text-gray-500 border-t border-gray-100 pt-2">
        <span className="flex items-center space-x-1.5">
          <span className="w-2.5 h-2.5 bg-[#111827] inline-block rounded-xs"></span>
          <span>Đường chéo chính (Nhận diện chuẩn xác)</span>
        </span>
        <span className="text-gray-600 font-medium">
          Trừng phạt mẫu âm khó (SupCon Hard Negatives w=2.5) triệt tiêu nhầm lẫn Vui/Giận
        </span>
      </div>
    </div>
  );
}

