"""
Tạo tệp sơ đồ luồng thực tế (End-to-End Pipeline Data Flow):
So_Do_Luong_He_Thong_Pipeline_Thuc_Te.html
Hiển thị trực quan, sắc nét quy trình từ Văn bản kịch bản -> LLM Qwen2.5-0.5B LoRA ->
Activation Steering / FiLM Vector -> VieNeu-TTS v3 Turbo Backbone -> Neural Audio Codec MOSS -> Linear Limiter 0.92 -> Audio Output.
"""

from pathlib import Path

html_content = """<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<title>SƠ ĐỒ LUỒNG THỰC TẾ HỆ THỐNG TRUYỆN NÓI BIỂU CẢM ĐA NHÂN VẬT (VIENEU-TTS V5)</title>
<style>
  body {
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    background: #f4f7fa;
    color: #1a202c;
    margin: 0;
    padding: 24px;
    display: flex;
    flex-direction: column;
    align-items: center;
  }
  .card {
    background: white;
    border-radius: 12px;
    box-shadow: 0 8px 30px rgba(0,0,0,0.08);
    padding: 32px;
    max-width: 1100px;
    width: 100%;
  }
  h1 {
    font-size: 20px;
    color: #0f172a;
    text-align: center;
    margin-bottom: 8px;
    text-transform: uppercase;
    letter-spacing: 0.5px;
  }
  .subtitle {
    text-align: center;
    font-size: 13px;
    color: #64748b;
    margin-bottom: 28px;
  }
  svg {
    width: 100%;
    height: auto;
  }
  .node rect {
    rx: 8;
    ry: 8;
    stroke-width: 2;
  }
  .node text {
    font-family: 'Segoe UI', sans-serif;
    font-size: 12px;
  }
  .note-box {
    margin-top: 24px;
    background: #f8fafc;
    border-left: 4px solid #3b82f6;
    padding: 16px 20px;
    border-radius: 0 8px 8px 0;
    font-size: 13px;
    line-height: 1.6;
    color: #334155;
  }
</style>
</head>
<body>

<div class="card">
  <h1>Sơ Đồ Luồng Dữ Liệu Thực Tế (End-to-End Pipeline Data Flow)</h1>
  <div class="subtitle">Đề tài KLTN HIU | SVTH: Nguyễn Tấn Đức (2311110116) | GVHD: ThS. Hoàng Ngọc Long</div>

  <svg viewBox="0 0 1000 620" xmlns="http://www.w3.org/2000/svg">
    <!-- Definitions for markers and gradients -->
    <defs>
      <marker id="arrow" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569" />
      </marker>
      <linearGradient id="gradText" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0%" stop-color="#eff6ff" />
        <stop offset="100%" stop-color="#dbeafe" />
      </linearGradient>
      <linearGradient id="gradLLM" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0%" stop-color="#fdf4ff" />
        <stop offset="100%" stop-color="#fae8ff" />
      </linearGradient>
      <linearGradient id="gradSteer" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0%" stop-color="#fef3c7" />
        <stop offset="100%" stop-color="#fde68a" />
      </linearGradient>
      <linearGradient id="gradTTS" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0%" stop-color="#ecfdf5" />
        <stop offset="100%" stop-color="#d1fae5" />
      </linearGradient>
      <linearGradient id="gradAudio" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0%" stop-color="#f1f5f9" />
        <stop offset="100%" stop-color="#e2e8f0" />
      </linearGradient>
    </defs>

    <!-- STAGE 1: TEXT INPUT -->
    <g class="node">
      <rect x="30" y="40" width="220" height="90" fill="url(#gradText)" stroke="#3b82f6" />
      <text x="140" y="70" text-anchor="middle" font-weight="bold" fill="#1e40af">1. VĂN BẢN KỊCH BẢN</text>
      <text x="140" y="92" text-anchor="middle" fill="#3b82f6">Truyện ngắn / Tiểu thuyết</text>
      <text x="140" y="110" text-anchor="middle" font-style="italic" fill="#64748b">(Lão Hạc, Dế Mèn...)</text>
    </g>

    <!-- ARROW 1 -->
    <path d="M 250 85 L 310 85" stroke="#475569" stroke-width="2" marker-end="url(#arrow)" />

    <!-- STAGE 2: LLM ANALYSIS -->
    <g class="node">
      <rect x="320" y="30" width="310" height="110" fill="url(#gradLLM)" stroke="#a855f7" />
      <text x="475" y="60" text-anchor="middle" font-weight="bold" fill="#6b21a8">2. MÔ-ĐUN PHÂN TÍCH KỊCH BẢN (A1)</text>
      <text x="475" y="80" text-anchor="middle" fill="#7e22ce">Qwen2.5-0.5B-Emotion-LoRA</text>
      <text x="475" y="100" text-anchor="middle" fill="#4b5563">• Tách lời thoại &amp; lời dẫn chuyện</text>
      <text x="475" y="120" text-anchor="middle" fill="#4b5563">• Phân vai &amp; Gán nhãn 5 Cảm xúc + Cường độ α</text>
    </g>

    <!-- ARROW 2 -->
    <path d="M 630 85 L 700 85" stroke="#475569" stroke-width="2" marker-end="url(#arrow)" />

    <!-- STAGE 3: JSON PROTOCOL -->
    <g class="node">
      <rect x="710" y="35" width="250" height="100" fill="#ffffff" stroke="#64748b" stroke-dasharray="4" />
      <text x="835" y="60" text-anchor="middle" font-weight="bold" fill="#334155">3. GIAO KÈO DỮ LIỆU (B12)</text>
      <text x="835" y="80" text-anchor="middle" font-family="monospace" font-size="11" fill="#0f766e">{"character": "Lão Hạc",</text>
      <text x="835" y="98" text-anchor="middle" font-family="monospace" font-size="11" fill="#0f766e"> "emotion": "sad", "intensity": 0.8,</text>
      <text x="835" y="116" text-anchor="middle" font-family="monospace" font-size="11" fill="#0f766e"> "text": "Khốn nạn... ông giáo ơi!"}</text>
    </g>

    <!-- ARROW 3: DOWNWARD TO STEERING -->
    <path d="M 835 135 L 835 220 L 580 220" stroke="#475569" stroke-width="2" marker-end="url(#arrow)" />

    <!-- STAGE 4: ACTIVATION STEERING (A6) -->
    <g class="node">
      <rect x="220" y="180" width="350" height="110" fill="url(#gradSteer)" stroke="#d97706" />
      <text x="395" y="210" text-anchor="middle" font-weight="bold" fill="#92400e">4. ĐIỀU KHIỂN KÍCH HOẠT (THUẬT GIẢI A6)</text>
      <text x="395" y="230" text-anchor="middle" fill="#b45309">Activation Steering &amp; FiLM Layer (L = 6, 10)</text>
      <text x="395" y="252" text-anchor="middle" font-family="monospace" font-size="12" fill="#78350f">h_L' = h_L + α · g · (v_e[L] / ||v_e[L]||)</text>
      <text x="395" y="272" text-anchor="middle" font-size="11" fill="#451a03">v_e: Véc-tơ cảm xúc ngoại tuyến (TESS / ESD / RAVDESS)</text>
    </g>

    <!-- ARROW 4: DOWNWARD TO TTS BACKBONE -->
    <path d="M 395 290 L 395 350" stroke="#475569" stroke-width="2" marker-end="url(#arrow)" />

    <!-- STAGE 5: VIENEU-TTS ENGINE -->
    <g class="node">
      <rect x="150" y="360" width="490" height="130" fill="url(#gradTTS)" stroke="#059669" />
      <text x="395" y="390" text-anchor="middle" font-weight="bold" fill="#065f46">5. ĐỘNG CƠ TỔNG HỢP VIENEU-TTS v3 TURBO (KIẾN TRÚC LAI B1)</text>
      <text x="395" y="415" text-anchor="middle" fill="#047857">Tầng Toàn Cục (Global AR): Qwen2 LM sinh Semantic Tokens tuần tự</text>
      <text x="395" y="435" text-anchor="middle" fill="#047857">Tầng Cục Bộ (Local NAR): Neural Audio Codec Decoder (MOSS RVQ)</text>
      <text x="395" y="458" text-anchor="middle" fill="#1e3a8a">• Mỏ neo phát âm tiếng Việt: VieNeu-TTS-140h (bảo toàn 6 thanh điệu)</text>
      <text x="395" y="476" text-anchor="middle" fill="#1e3a8a">• Speaker Embeddings: 23 Giọng đọc Việt Nam (Minh Quân, Mai Anh...)</text>
    </g>

    <!-- ARROW 5 -->
    <path d="M 640 425 L 710 425" stroke="#475569" stroke-width="2" marker-end="url(#arrow)" />

    <!-- STAGE 6: HEADROOM LIMITER -->
    <g class="node">
      <rect x="720" y="380" width="230" height="90" fill="#ffffff" stroke="#e11d48" />
      <text x="835" y="410" text-anchor="middle" font-weight="bold" fill="#9f1239">6. LINEAR LIMITER 0.92</text>
      <text x="835" y="432" text-anchor="middle" fill="#475569">Khử clipping &amp; nổ biên độ</text>
      <text x="835" y="450" text-anchor="middle" font-size="11" fill="#64748b">Áp dụng đồng đều cả A và B</text>
    </g>

    <!-- ARROW 6 -->
    <path d="M 835 470 L 835 520 L 640 520" stroke="#475569" stroke-width="2" marker-end="url(#arrow)" />

    <!-- STAGE 7: AUDIOBOOK STUDIO WEB -->
    <g class="node">
      <rect x="250" y="500" width="380" height="90" fill="url(#gradAudio)" stroke="#475569" />
      <text x="440" y="530" text-anchor="middle" font-weight="bold" fill="#0f172a">7. ỨNG DỤNG WEB AUDIOBOOK STUDIO (B10)</text>
      <text x="440" y="552" text-anchor="middle" fill="#334155">FastAPI Backend (Port 8000) + React Vite (Port 3000/3001)</text>
      <text x="440" y="572" text-anchor="middle" fill="#047857">Phát luồng âm thanh PCM 24kHz thời gian thực (RTF = 0.76 - 0.85)</text>
    </g>
  </svg>

  <div class="note-box">
    <strong>Điểm cốt lõi khép kín theo góp ý của ThS. Hoàng Ngọc Long:</strong><br>
    1. <strong>Nối nhãn LLM vào tham số âm học (Khép kín MT2):</strong> Cường độ α từ LLM điều khiển trực tiếp độ lệch kích hoạt qua Thuật giải A6 (Activation Steering).<br>
    2. <strong>Tránh vòng lặp:</strong> Véc-tơ điều khiển v_e được tính ngoại tuyến từ tập cảm xúc chuẩn quốc tế; tập ngữ liệu tiếng Việt VieNeu-TTS-140h dùng làm mỏ neo phát âm tiếng Việt (Vietnamese Phonetic Anchor) để kiểm định thanh điệu F0.<br>
    3. <strong>Kiến trúc lai:</strong> Kết hợp Semantic Token LM (AR toàn cục) và Neural Codec Decoder MOSS (NAR cục bộ), giải quyết trọn vẹn cả độ tự nhiên và tốc độ sinh âm thanh trên GPU 4GB.
  </div>
</div>

</body>
</html>
"""

out_html = Path(r"E:\KLTN\docs\Word\So_Do_Luong_He_Thong_Pipeline_Thuc_Te.html")
out_html.write_text(html_content, encoding="utf-8")
print(f"[OK] Đã tạo thành công Sơ đồ luồng Pipeline thực tế tại: {out_html}")

