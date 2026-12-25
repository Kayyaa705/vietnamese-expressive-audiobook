import React, { useState } from 'react';
import { api } from '../services/api';

const PRESETS = {
  demen: {
    title: 'Dế Mèn Phiêu Lưu Ký — Bài Học Đường Đời Đầu Tiên',
    content: `Người dẫn chuyện: Mặt trời lặn dần phía chân trời, gió chiều thổi hiu hiu trên những ngọn cỏ xanh mướt ven bờ đầm.
Dế Mèn: Ôi tuyệt vời làm sao! Tôi tự ngắm đôi càng mẫm bóng, cất tiếng gáy vang đầy kiêu hãnh và sung sướng!
Dế Mèn: Đồ hèn nhát! Mày sợ cái gì? Để tao cho mày xem tao trừng trị con Cốc kia ra sao!
Dế Mèn: Hát véo von: Vặt lông cái Cốc cho tao, tao nấu tao nướng tao xào tao ăn! Này, có giỏi thì bắt tao đi!
Người dẫn chuyện: Hả?! Con Cốc bỗng quay phắt lại, đôi mắt đỏ ngầu quắc lên, lao thẳng về phía bờ ruộng?!
Dế Mèn: Á... sợ quá! Tôi chui tọt vào tận đáy hang tối mịt, co quắp rụt cổ nín thở, run bắn cả người...
Dế Mèn: Kinh tởm thật đấy... Những tiếng mổ sầm sập đay nghiến dã man, sao tôi lại có thể hèn hạ đến mức này cơ chứ?!
Dế Mèn: Trời ơi... Choắt ơi... Tôi quỳ xuống ôm lấy bạn, nước mắt tuôn rơi ròng ròng trong nỗi ân hận tột cùng...
Người dẫn chuyện: Tôi đứng lặng trước nấm mồ bạn một hồi lâu, khắc sâu bài học đường đời đầu tiên cay đắng vào tâm can.`
  },
  laohac: {
    title: 'Lão Hạc — Nam Cao',
    content: `Lão Hạc: Cậu Vàng đi đời rồi, ông giáo ạ!
Người dẫn chuyện: Lão cố làm ra vui vẻ. Nhưng trông lão cười như mếu và đôi mắt lão ầng ậng nước.
Lão Hạc: Khốn nạn... Nhà cháu nó bắt mất rồi! Tôi già bằng này tuổi đầu rồi còn đánh lừa một con chó!`
  },
  thachsanh: {
    title: 'Thạch Sanh Chém Chằn Tinh',
    content: `Người dẫn chuyện: Đêm khuya thanh vắng, bỗng nghe tiếng gió rít ầm ầm, cây cối ngả nghiêng.
Thạch Sanh: Yêu quái phương nào dám đến đây tác oai tác quái! Mau nộp mạng!
Người dẫn chuyện: Thạch Sanh vung búa sáng loáng, chém đứt đầu Chằn tinh, cứu muôn dân thoát khỏi hiểm họa.`
  }
};

export default function Step1_Ingest({ onComplete }) {
  const [ingestMode, setIngestMode] = useState('url'); // 'url', 'file', 'direct'
  const [urlInput, setUrlInput] = useState('');
  const [title, setTitle] = useState(PRESETS.demen.title);
  const [content, setContent] = useState(PRESETS.demen.content);
  const [isScraping, setIsScraping] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [isFormatting, setIsFormatting] = useState(false);
  const [fileLabel, setFileLabel] = useState('Kéo thả tệp hoặc nhấp để chọn từ máy tính');

  const wordCount = content.trim() ? content.trim().split(/\s+/).length : 0;
  const charCount = content.length;

  const handleScrape = async () => {
    if (!urlInput.trim()) return alert('Vui lòng nhập đường link URL.');
    setIsScraping(true);
    try {
      const res = await api.scrapeUrl(urlInput.trim());
      if (res.success) {
        setTitle(res.data.title || 'Trích đoạn Web');
        setContent(res.data.content);
        alert(`Cào thành công ${res.data.word_count} từ!\n\nĐã tự động loại bỏ rác metadata/chân trang. Bạn có thể nhấn '⚡ Tự động Định Dạng Phân Vai' để chuyển đổi sang kịch bản phân vai.`);
      }
    } catch (err) {
      alert(`Lỗi cào URL: ${err.message}`);
    } finally {
      setIsScraping(false);
    }
  };

  const handleFormatScript = async () => {
    if (!content.trim()) return alert('Chưa có nội dung để định dạng.');
    setIsFormatting(true);
    try {
      const res = await api.formatScript(content);
      if (res.success && res.formatted_text) {
        setContent(res.formatted_text);
      }
    } catch (err) {
      alert(`Lỗi phân vai tự động: ${err.message}`);
    } finally {
      setIsFormatting(false);
    }
  };

  const handleFileChange = async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    setFileLabel(`Đang đọc tệp: ${file.name}...`);
    setIsUploading(true);
    try {
      const res = await api.uploadFile(file);
      if (res.success) {
        setTitle(res.data.title || file.name);
        setContent(res.data.content);
        setFileLabel(`Đã nạp: ${file.name} (${res.data.word_count} từ)`);
      }
    } catch (err) {
      alert(`Lỗi đọc file: ${err.message}`);
      setFileLabel('Kéo thả tệp hoặc nhấp để chọn từ máy tính');
    } finally {
      setIsUploading(false);
    }
  };

  const handleLoadPreset = (key) => {
    const p = PRESETS[key];
    if (p) {
      setTitle(p.title);
      setContent(p.content);
    }
  };

  const handleSubmit = async () => {
    if (!content.trim()) return alert('Nội dung kịch bản không được để trống.');
    setIsSubmitting(true);
    try {
      // 1. Tạo project
      const projRes = await api.createProject({
        title: title || 'Kịch bản Mới',
        content: content.trim(),
        source_type: ingestMode,
      });
      const project = projRes.project;

      // 2. Phân tích kịch bản
      const anRes = await api.analyzeProject(project.id);
      onComplete(project, anRes.segments);
    } catch (err) {
      alert(`Lỗi xử lý: ${err.message}`);
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <section className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-lg font-bold text-gray-900 uppercase">
            BƯỚC 1: NẠP KỊCH BẢN & TRÍCH XUẤT NỘI DUNG ĐA NGUỒN
          </h2>
          <p className="text-sm text-gray-500">
            Hỗ trợ 3 nguồn nhập: Cào trực tiếp từ link web, tải tệp tài liệu (Word/PDF/Text), hoặc gõ trực tiếp.
          </p>
        </div>
      </div>

      <div className="border border-gray-200 rounded-lg p-6 bg-white shadow-sm space-y-6">
        {/* Source Toggle Tabs */}
        <div className="flex border-b border-gray-100 pb-3 space-x-3 text-xs font-semibold">
          <button
            onClick={() => setIngestMode('url')}
            className={`px-3.5 py-1.5 rounded transition ${
              ingestMode === 'url' ? 'bg-black text-white' : 'bg-gray-100 text-gray-700 hover:bg-gray-200'
            }`}
          >
            1. Trích xuất từ liên kết (URL)
          </button>
          <button
            onClick={() => setIngestMode('file')}
            className={`px-3.5 py-1.5 rounded transition ${
              ingestMode === 'file' ? 'bg-black text-white' : 'bg-gray-100 text-gray-700 hover:bg-gray-200'
            }`}
          >
            2. Tải Tệp Lên (.docx / .pdf / .txt)
          </button>
          <button
            onClick={() => setIngestMode('direct')}
            className={`px-3.5 py-1.5 rounded transition ${
              ingestMode === 'direct' ? 'bg-black text-white' : 'bg-gray-100 text-gray-700 hover:bg-gray-200'
            }`}
          >
            3. Nhập Trực Tiếp & Mẫu Văn Học
          </button>
        </div>

        {/* 1. URL Mode */}
        {ingestMode === 'url' && (
          <div className="space-y-3">
            <label className="block text-xs font-bold uppercase tracking-wider text-gray-700">
              Dán Đường Link Bài Viết / Trang Truyện Chữ
            </label>
            <div className="flex space-x-2">
              <input
                type="url"
                value={urlInput}
                onChange={(e) => setUrlInput(e.target.value)}
                placeholder="https://vi.wikisource.org/... hoặc trang web bất kỳ"
                className="flex-1 px-4 py-2 text-sm border border-gray-300 rounded focus:outline-none focus:border-black"
              />
              <button
                onClick={handleScrape}
                disabled={isScraping}
                className="px-5 py-2 text-sm font-semibold bg-black text-white rounded hover:bg-gray-800 transition disabled:opacity-50"
              >
                {isScraping ? 'Đang trích xuất...' : 'Trích xuất nội dung'}
              </button>
            </div>

            {/* Quick Sample URL buttons */}
            <div className="flex flex-wrap items-center gap-2 pt-1">
              <span className="text-xs text-gray-500 font-medium">Link mẫu thử nghiệm:</span>
              <button
                type="button"
                onClick={() => setUrlInput('https://vi.wikisource.org/wiki/L%C3%A3o_H%E1%BA%A1c')}
                className="text-xs px-2.5 py-1 bg-gray-100 hover:bg-gray-200 text-gray-800 rounded font-medium transition cursor-pointer"
              >
                Lão Hạc (Wikisource)
              </button>
              <button
                type="button"
                onClick={() => setUrlInput('https://vi.wikisource.org/wiki/Ch%C3%AD_Ph%C3%A8o')}
                className="text-xs px-2.5 py-1 bg-gray-100 hover:bg-gray-200 text-gray-800 rounded font-medium transition cursor-pointer"
              >
                Chí Phèo (Wikisource)
              </button>
              <button
                type="button"
                onClick={() => setUrlInput('https://vi.wikisource.org/wiki/T%E1%BA%AFt_%C4%91%C3%A8n')}
                className="text-xs px-2.5 py-1 bg-gray-100 hover:bg-gray-200 text-gray-800 rounded font-medium transition cursor-pointer"
              >
                Tắt Đèn (Wikisource)
              </button>
              <button
                type="button"
                onClick={() => setUrlInput('https://vi.wikipedia.org/wiki/D%E1%BA%BF_M%C3%A8n_phi%C3%AAu_l%C6%B0u_k%C3%BD')}
                className="text-xs px-2.5 py-1 bg-gray-100 hover:bg-gray-200 text-gray-800 rounded font-medium transition cursor-pointer"
              >
                Dế Mèn (Wikipedia)
              </button>
            </div>

            <p className="text-xs text-gray-400">
              Hệ thống tự động loại bỏ menu, quảng cáo và trích xuất nội dung bài viết sạch sẽ.
            </p>
          </div>
        )}

        {/* 2. File Mode */}
        {ingestMode === 'file' && (
          <div className="space-y-3">
            <label className="block text-xs font-bold uppercase tracking-wider text-gray-700">
              Tải Lên Tệp Tài Liệu
            </label>
            <label className="border-2 border-dashed border-gray-300 rounded-lg p-8 block text-center hover:border-black transition cursor-pointer">
              <input
                type="file"
                accept=".docx,.pdf,.txt,.md"
                onChange={handleFileChange}
                className="hidden"
              />
              <p className="text-sm font-medium text-gray-800">{fileLabel}</p>
              <p className="text-xs text-gray-400 mt-1">
                Hỗ trợ: Microsoft Word (.docx), Adobe PDF (.pdf), Plain Text (.txt, .md)
              </p>
            </label>
          </div>
        )}

        {/* 3. Direct Preset Mode */}
        {ingestMode === 'direct' && (
          <div className="flex items-center justify-between">
            <span className="text-xs font-bold uppercase tracking-wider text-gray-700">
              Chọn Nhanh Trích Đoạn Mẫu:
            </span>
            <div className="flex space-x-2">
              <button
                onClick={() => handleLoadPreset('demen')}
                className="text-xs px-2.5 py-1 bg-gray-100 hover:bg-gray-200 text-gray-800 rounded font-medium"
              >
                Dế Mèn Phiêu Lưu Ký
              </button>
              <button
                onClick={() => handleLoadPreset('laohac')}
                className="text-xs px-2.5 py-1 bg-gray-100 hover:bg-gray-200 text-gray-800 rounded font-medium"
              >
                Lão Hạc (Nam Cao)
              </button>
              <button
                onClick={() => handleLoadPreset('thachsanh')}
                className="text-xs px-2.5 py-1 bg-gray-100 hover:bg-gray-200 text-gray-800 rounded font-medium"
              >
                Thạch Sanh
              </button>
            </div>
          </div>
        )}

        {/* Text Area & Title */}
        <div className="space-y-3 pt-2">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <input
              type="text"
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              placeholder="Tiêu đề Kịch bản Truyện"
              className="font-bold text-base text-gray-900 border-b border-gray-300 focus:outline-none focus:border-black flex-1 min-w-[200px] py-1"
            />
            <div className="flex items-center space-x-3">
              <button
                type="button"
                onClick={handleFormatScript}
                disabled={isFormatting || !content.trim()}
                className="inline-flex items-center space-x-1.5 px-3 py-1.5 text-xs font-semibold bg-gray-900 text-white rounded hover:bg-black transition disabled:opacity-40 cursor-pointer shadow-sm"
                title="Tự động nhận diện câu thoại và nhân vật (Lão Hạc, Ông giáo, Người dẫn chuyện...)"
              >
                <span>⚡</span>
                <span>{isFormatting ? 'Đang phân vai...' : 'Tự động Định Dạng Phân Vai (Format Script)'}</span>
              </button>
              <span className="text-xs text-gray-500 font-mono whitespace-nowrap">
                {wordCount} từ | {charCount} ký tự
              </span>
            </div>
          </div>

          <textarea
            rows={8}
            value={content}
            onChange={(e) => setContent(e.target.value)}
            placeholder="Nhập hoặc dán nội dung kịch bản văn học tại đây..."
            className="w-full p-4 text-sm border border-gray-300 rounded font-mono leading-relaxed focus:outline-none focus:border-black"
          />
        </div>

        {/* Submit Button */}
        <div className="flex justify-end pt-2">
          <button
            onClick={handleSubmit}
            disabled={isSubmitting}
            className="px-6 py-2.5 bg-black text-white text-sm font-semibold rounded hover:bg-gray-800 transition disabled:opacity-50 flex items-center space-x-2"
          >
            <span>{isSubmitting ? 'Đang phân tích...' : 'Tiến Hành Phân Tích Cảm Xúc Ngữ Cảnh'}</span>
            <span>&rarr;</span>
          </button>
        </div>
      </div>
    </section>
  );
}

