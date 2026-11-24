"""
Kiểm thử Toàn trình Mốc M2 (End-to-End M2 Integrated Pipeline Test).
Quy trình:
1. Văn bản kịch bản thô (Lão Hạc & Ông Giáo).
2. QwenLoRAEmotionAnalyzer phân tích ngữ cảnh, phân vai, gán nhãn 7 cảm xúc + cường độ + chèn native cue [thở dài].
3. VieNeuTTSEngine tổng hợp âm thanh từng câu với cấu hình âm sắc sạch M2 (Zero DSP distortion).
4. Ghép nối thành file audiobook master hoàn chỉnh kèm timeline.
"""
import os
import sys
import time
import json
from pathlib import Path

# Đăng ký DLL paths cho Windows Anaconda
conda_bin = r"C:\Users\TAN DUC\anaconda3\Library\bin"
if os.path.exists(conda_bin):
    try:
        os.add_dll_directory(conda_bin)
    except Exception:
        pass

# Thêm Web/backend vào sys.path
BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import numpy as np
import soundfile as sf
import torch

from engines.emotion_factory import get_emotion_analyzer
from engines.vieneu_engine import VieNeuTTSEngine

OUT_DIR = BACKEND_DIR / "outputs" / "m2_integrated_demo"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TEST_STORY = """
Người dẫn chuyện: Hôm sau, lão Hạc sang nhà tôi. Vừa thấy tôi, lão đã vội vã cất tiếng.
Lão Hạc: Cậu Vàng đi đời rồi, ông giáo ạ!
Ông Giáo: Cụ bán rồi?
Lão Hạc: Bán rồi! Họ vừa bắt xong!
Người dẫn chuyện: Lão cố làm ra vẻ vui vẻ, nhưng trông lão cười như mếu và đôi mắt lão thì đỏ hoe.
Lão Hạc: Khốn nạn... Ông giáo ơi! Tôi già bằng này tuổi đầu rồi mà còn nỡ đi lừa một con chó, nó không ngờ tôi nỡ tâm lừa nó!
Ông Giáo: Cụ cứ bình tĩnh ngồi uống chén nước đã. Chuyện cũng đã lỡ rồi, cụ đừng tự dằn vặt mình nữa cụ ạ.
Người dẫn chuyện: Đôi mắt lão ầng ậc nước, lão nghẹn ngào nhìn tôi như muốn van lơn một lời tha thứ.
"""

def main():
    print("=" * 80)
    print(" BẮT ĐẦU KIỂM THỬ TÍCH HỢP TOÀN TRÌNH MỐC M2 (QWEN-LORA + VIENEU-TTS CLEAN)")
    print("=" * 80)

    # 1. BƯỚC 1: PHÂN TÍCH KỊCH BẢN QUA QWEN-LORA
    print("\n[Bước 1] Khởi tạo Bộ phân tích cảm xúc Mốc M2 (QwenLoRAEmotionAnalyzer)...")
    t0 = time.time()
    analyzer = get_emotion_analyzer("hybrid")
    print(f"  -> Tên bộ phân tích: {analyzer.name}")

    print("\n[Bước 2] Phân tích ngữ cảnh đoạn kịch bản 'Lão Hạc'...")
    segments = analyzer.analyze_script(TEST_STORY.strip(), batch_size=4)
    print(f"  -> Phân tích thành công {len(segments)} phân đoạn câu thoại trong {time.time() - t0:.2f}s:")
    for s in segments:
        print(f"     [{s['segment_order']}] {s['character']:18s} | Giọng: {s['voice_name']:12s} | Emo: {s['emotion']:8s} (α={s['intensity']:.2f}) | Text: \"{s['applied_text']}\"")

    # 2. BƯỚC 2: TỔNG HỢP ÂM THANH QUA VIENEU-TTS
    print("\n[Bước 3] Khởi tạo Động cơ tổng hợp giọng nói VieNeu-TTS (Clean Audio Settings)...")
    tts_engine = VieNeuTTSEngine()
    sr = tts_engine.sample_rate

    print("\n[Bước 4] Tiến hành tổng hợp từng phân đoạn âm thanh...")
    clips = []
    pause = np.zeros(int(0.40 * sr), dtype=np.float32)
    t_synth = time.time()

    timeline_report = []

    for s in segments:
        idx = s["segment_order"]
        char = s["character"]
        voice = s["voice_name"]
        emo = s["emotion"]
        text_to_speak = s["applied_text"]
        intensity = s["intensity"]

        t_clip = time.time()
        audio, trace = tts_engine.synthesize_clip(
            text=text_to_speak,
            voice_name=voice,
            emotion=emo,
            intensity=intensity,
            use_contextual_punctuation=True
        )
        clip_time = time.time() - t_clip
        dur = len(audio) / sr
        rtf = clip_time / dur
        peak = float(np.max(np.abs(audio)))

        fname = f"m2_seg_{idx:02d}_{voice}_{emo}.wav"
        fpath = OUT_DIR / fname
        sf.write(str(fpath), audio, sr)

        clips.append(audio)
        clips.append(pause)

        timeline_report.append({
            "segment_order": idx,
            "character": char,
            "voice_name": voice,
            "emotion": emo,
            "intensity": intensity,
            "text": text_to_speak,
            "duration_s": round(dur, 2),
            "rtf": round(rtf, 2),
            "peak": round(peak, 4),
            "file": fname
        })

        print(f"  -> Seg {idx:02d} [{char} - {voice} - {emo}]: Dur={dur:.2f}s | RTF={rtf:.2f}x | Peak={peak:.3f} | Xong trong {clip_time:.2f}s")

    # 3. BƯỚC 3: GHÉP NỐI MASTER AUDIO
    master_audio = np.concatenate(clips)
    master_dur = len(master_audio) / sr
    master_peak = float(np.max(np.abs(master_audio)))
    total_synth_time = time.time() - t_synth
    overall_rtf = total_synth_time / master_dur

    master_path = OUT_DIR / "m2_master_lao_hac_audiobook.wav"
    sf.write(str(master_path), master_audio, sr)

    # Lưu timeline report
    report_path = OUT_DIR / "m2_integrated_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({
            "test_title": "Mốc M2 Integrated Pipeline Test (Qwen-LoRA + VieNeu-TTS Clean)",
            "total_segments": len(segments),
            "master_duration_s": round(master_dur, 2),
            "total_synth_time_s": round(total_synth_time, 2),
            "overall_rtf": round(overall_rtf, 2),
            "master_peak": round(master_peak, 4),
            "timeline": timeline_report
        }, f, ensure_ascii=False, indent=2)

    # Tạo giao diện HTML nghe thử
    create_html_player(timeline_report, master_dur, master_peak, overall_rtf, OUT_DIR / "index.html")

    print("\n" + "=" * 80)
    print(f"[HOÀN TẤT THỰC NGHIỆM MỐC M2]")
    print(f"  • Master Audio Duration: {master_dur:.2f}s ({master_dur/60:.2f} phút)")
    print(f"  • Overall RTF: {overall_rtf:.2f}x | Peak: {master_peak:.3f}")
    print(f"  • Master WAV: {master_path}")
    print(f"  • Giao diện Web Player: {OUT_DIR / 'index.html'}")
    print("=" * 80)

def create_html_player(timeline, master_dur, master_peak, rtf, out_html):
    html = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Nghiệm Thu Toàn Trình Mốc M2 - Sách Nói Đa Nhân Vật Cảm Xúc</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; background: #0b1120; color: #f8fafc; margin: 0; padding: 30px; }}
  .container {{ max-width: 980px; margin: 0 auto; }}
  h1 {{ color: #38bdf8; font-size: 22px; margin-bottom: 6px; }}
  .subtitle {{ color: #94a3b8; font-size: 14px; margin-bottom: 24px; }}
  .master-box {{ background: #1e293b; border: 1px solid #38bdf8; border-radius: 12px; padding: 24px; margin-bottom: 30px; }}
  .badge {{ display: inline-block; padding: 4px 10px; border-radius: 9999px; font-size: 11px; font-weight: 700; text-transform: uppercase; margin-right: 8px; }}
  .badge-sad {{ background: #1e3a8a; color: #93c5fd; }}
  .badge-neutral {{ background: #334155; color: #cbd5e1; }}
  audio {{ width: 100%; height: 42px; margin: 12px 0; }}
  .card {{ background: #131d31; border: 1px solid #1e293b; border-radius: 10px; padding: 18px; margin-bottom: 14px; }}
  .card-header {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 8px; }}
  .char-name {{ font-weight: 700; color: #38bdf8; font-size: 15px; }}
  .voice-tag {{ font-size: 12px; color: #94a3b8; }}
  .quote {{ font-style: italic; color: #e2e8f0; font-size: 14px; line-height: 1.5; }}
  .meta {{ font-size: 11px; color: #64748b; font-family: monospace; margin-top: 8px; }}
</style>
</head>
<body>
<div class="container">
  <h1>🎙️ NGHIỆM THU TOÀN TRÌNH MỐC M2: SÁCH NÓI ĐA NHÂN VẬT &amp; CẢM XÚC</h1>
  <div class="subtitle">Tích hợp mô hình ngôn ngữ <strong>Qwen2.5-0.5B-Emotion-LoRA</strong> phân vai &amp; cảm xúc với <strong>VieNeu-TTS Clean Engine</strong></div>

  <div class="master-box">
    <div style="font-size: 18px; font-weight: 700; color: #38bdf8; margin-bottom: 4px;">🎧 BẢN MASTER SÁCH NÓI HOÀN CHỈNH (TRÍCH ĐOẠN LÃO HẠC)</div>
    <div style="font-size: 13px; color: #94a3b8; margin-bottom: 12px;">Đã tự động ghép nối {len(timeline)} câu thoại của 3 nhân vật (Lão Hạc, Ông Giáo, Người dẫn chuyện) | RTF: {rtf:.2f}x | Peak: {master_peak:.3f}</div>
    <audio controls>
      <source src="m2_master_lao_hac_audiobook.wav" type="audio/wav">
    </audio>
  </div>

  <h3 style="color: #cbd5e1; font-size: 16px; margin-bottom: 16px;">Chi tiết từng phân đoạn câu thoại do Qwen-LoRA điều phối:</h3>
"""
    for t in timeline:
        badge_cls = "badge-sad" if t["emotion"] == "sad" else "badge-neutral"
        html += f"""
  <div class="card">
    <div class="card-header">
      <div>
        <span class="badge {badge_cls}">{t['emotion']} (α={t['intensity']})</span>
        <span class="char-name">{t['character']}</span>
      </div>
      <div class="voice-tag">Giọng: <strong>{t['voice_name']}</strong> ({t['duration_s']}s)</div>
    </div>
    <div class="quote">"{t['text']}"</div>
    <audio controls preload="none">
      <source src="{t['file']}" type="audio/wav">
    </audio>
    <div class="meta">RTF: {t['rtf']}x | Peak: {t['peak']}</div>
  </div>
"""
    html += """
</div>
</body>
</html>
"""
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)

if __name__ == "__main__":
    main()

