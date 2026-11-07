"""Full End-to-End Audiobook Generator for 'Dế Mèn Phiêu Lưu Ký' (Bài Học Đường Đời Đầu Tiên).
Uses:
- Single Consistent Voice: Minh Quân (Resonant Tenor) from start to finish
- Contextual Emotion Analysis with Qwen2.5-0.5B-Emotion-LoRA
- Full Expressive Prosody: Interjections, breath pauses (...), exclamation dynamic spikes (!, ?!)
- Sweet-Spot Calibrated Gain (1.35 - 1.45) & Adaptive Speech Rates (0.90x - 1.10x)
- Output master wav and timeline json.
"""
import sys
import os
import json
import time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import gc

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"E:\KLTN\AB")
CODE_DIR = ROOT / "Unified_Dataset_v1"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from v4_end_to_end_audiobook import parse_script_into_units, LLMEmotionAnalyzer
from v4_calibrated_inference import CalibratedSynthesizer
from v4_boundaries import prepare_edge

OUTPUT_DIR = Path(r"E:\KLTN\Output\Audiobook_De_Men_Expressive")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CONFIG_DIR = ROOT / "Output_adversarial_pilot_20261022"
CHECKPOINT_PATH = CONFIG_DIR / "conditioner/pilot_adversarial_temporal/best.pt"

# SCRIPT COVERING 7 EMOTIONS IN NATURAL DRAMATIC PROGRESSION
DE_MEN_SCRIPT = """
Người dẫn chuyện: Mặt trời lặn dần phía chân trời, gió chiều thổi hiu hiu trên những ngọn cỏ xanh mướt ven bờ đầm.
Dế Mèn: Ôi tuyệt vời làm sao! Tôi tự ngắm đôi càng mẫm bóng, cất tiếng gáy vang đầy kiêu hãnh và sung sướng!
Dế Mèn: Đồ hèn nhát! Mày sợ cái gì? Để tao cho mày xem tao trừng trị con Cốc kia ra sao!
Dế Mèn: Hát véo von: Vặt lông cái Cốc cho tao, tao nấu tao nướng tao xào tao ăn! Này, có giỏi thì bắt tao đi!
Người dẫn chuyện: Hả?! Con Cốc bỗng quay phắt lại, đôi mắt đỏ ngầu quắc lên, lao thẳng về phía bờ ruộng!
Dế Mèn: Á... sợ quá! Tôi chui tọt vào tận đáy hang tối mịt, co quắp rụt cổ nín thở, run bắn cả người...!
Dế Mèn: Kinh tởm thật đấy... Những tiếng mổ sầm sập đay nghiến dã man, sao tôi lại có thể hèn hạ đến mức này cơ chứ?!
Dế Mèn: Trời ơi... Choắt ơi... Tôi quỳ xuống ôm lấy bạn, nước mắt tuôn rơi ròng ròng trong nỗi ân hận tột cùng...
Người dẫn chuyện: Tôi đứng lặng trước nấm mồ bạn một hồi lâu, khắc sâu bài học đường đời đầu tiên cay đắng vào tâm can.
"""

def main():
    print("=" * 80)
    print("HỆ THỐNG SÁCH NÓI ĐƠN DIỄN BIỂU CẢM CAO — DẾ MÈN PHIÊU LƯU KÝ (7 CẢM XÚC)")
    print("=" * 80)

    # 1. PARSE SCRIPT
    print("\n[Bước 1] Phân rã kịch bản thành các đơn vị phân tích...")
    units = parse_script_into_units(DE_MEN_SCRIPT.strip(), default_speaker="Người dẫn chuyện")
    print(f"  -> Đã trích xuất {len(units)} phân đoạn kịch bản.")

    # 2. LLM EMOTION ANALYSIS
    print("\n[Bước 2] Nạp Qwen2.5-0.5B-Emotion-LoRA phân tích ngữ cảnh & gán nhãn cảm xúc...")
    analyzer = LLMEmotionAnalyzer(
        base_dir=ROOT / "MODELS/Qwen2.5-0.5B-Instruct",
        lora_dir=ROOT / "MODELS/Qwen2.5-0.5B-Emotion-LoRA"
    )
    labeled_segments = analyzer.analyze_units(units, batch_size=4)
    
    print("\n--- KẾT QUẢ PHÂN TÍCH CẢM XÚC BỞI LLM ---")
    for s in labeled_segments:
        em = s.get("emotion") or s.get("predicted_emotion", "neutral")
        inte = float(s.get("intensity") or s.get("predicted_intensity", 0.85))
        print(f"  [{s['id']:02d}] {s['character']:16s} | Emotion: {em:10s} (Int: {inte:.2f}) | Text: '{s['text'][:50]}...'")

    # 3. VRAM HAND-OFF (FREE LLM)
    print("\n[Bước 3] Chuyển tiếp bộ nhớ (VRAM Hand-off) — Giải phóng triệt để LLM...")
    del analyzer.model
    del analyzer.tokenizer
    del analyzer
    gc.collect()
    torch.cuda.empty_cache()
    if torch.cuda.is_available():
        print(f"  -> VRAM sau khi dọn sạch LLM: {torch.cuda.memory_allocated(0)/1e9:.2f} GB (Sẵn sàng nạp TTS)")

    # 4. LOAD CALIBRATED SYNTHESIZER
    print("\n[Bước 4] Nạp VieNeu-TTS & Bộ điều khiển cảm xúc đã hiệu chuẩn (Calibrated FiLM)...")
    cfg = json.loads((CONFIG_DIR / "config.json").read_text(encoding="utf-8"))
    synthesizer = CalibratedSynthesizer(cfg, CHECKPOINT_PATH)
    sr = synthesizer.sample_rate

    # UNIFIED SINGLE VOICE
    VOICE_NAME = "Minh Quân"
    print(f"  -> Giọng đọc thống nhất từ đầu đến cuối: {VOICE_NAME} (Resonant Tenor)")

    # 5. SYNTHESIZE EACH SEGMENT WITH ADVANCED PROSODY
    print("\n[Bước 5] Tổng hợp từng phân đoạn với kỹ thuật biểu cảm nâng cao...")
    clips_dir = OUTPUT_DIR / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    stitched_audio = []
    timeline = []
    current_time_s = 0.0

    for idx, seg in enumerate(labeled_segments):
        char = seg["character"]
        raw_text = seg["text"]
        emotion = seg.get("emotion") or seg.get("predicted_emotion", "neutral")
        intensity = float(seg.get("intensity") or seg.get("predicted_intensity", 0.85))

        # Dynamic Calibrated Gain & Decoding Temperature
        if emotion == "neutral":
            eff_gain = 1.0
            eff_temp = 0.40
            pause_s = 0.40
        else:
            base_gain = synthesizer.get_calibrated_gain(VOICE_NAME, emotion)
            eff_gain = min(1.45, base_gain * (1.0 + 0.45 * intensity))
            if emotion in ("happy", "angry", "surprise", "fear"):
                eff_temp = 0.50
                pause_s = 0.22 if emotion in ("angry", "fear") else 0.32
            else: # sad, disgust
                eff_temp = 0.46
                pause_s = 0.55 if emotion == "sad" else 0.45

        print(f"  [{idx+1:02d}/{len(labeled_segments)}] {char:16s} | {emotion:10s} (Int: {intensity:.2f}, Gain: {eff_gain:.2f}, Temp: {eff_temp:.2f})")
        
        t0 = time.time()
        audio, trace = synthesizer.clip_calibrated(
            text=raw_text,
            voice_name=VOICE_NAME,
            emotion=emotion,
            strength=intensity,
            seed=42 + idx,
            gain=eff_gain,
            temperature=eff_temp,
            use_contextual_punctuation=True
        )
        clip_gen_time = time.time() - t0
        clip_dur = len(audio) / sr

        # Save individual clip
        clip_fname = f"clip_{idx+1:02d}_{emotion}.wav"
        clip_path = clips_dir / clip_fname
        sf.write(str(clip_path), audio, sr)

        # Append audio & pause
        stitched_audio.append(audio)
        pause_samples = int(pause_s * sr)
        if pause_samples > 0 and idx < len(labeled_segments) - 1:
            stitched_audio.append(np.zeros(pause_samples, dtype=np.float32))

        seg_start = current_time_s
        seg_end = seg_start + clip_dur
        current_time_s = seg_end + pause_s

        timeline.append({
            "segment_id": idx + 1,
            "character": char,
            "voice": VOICE_NAME,
            "emotion": emotion,
            "intensity": intensity,
            "calibrated_gain": round(eff_gain, 3),
            "temperature": eff_temp,
            "applied_text": trace.get("applied_text", raw_text),
            "start_time_s": round(seg_start, 2),
            "end_time_s": round(seg_end, 2),
            "duration_s": round(clip_dur, 2),
            "clip_file": clip_fname
        })

    # 6. ASSEMBLE MASTER AUDIOBOOK FILE
    print("\n[Bước 6] Ghép nối toàn bộ tác phẩm sách nói...")
    full_audio = np.concatenate(stitched_audio, axis=0)
    master_wav_path = OUTPUT_DIR / "De_Men_Phieu_Luu_Ky_Minh_Quan_Master.wav"
    sf.write(str(master_wav_path), full_audio, sr)
    total_dur_s = len(full_audio) / sr

    # Save Timeline JSON
    timeline_path = OUTPUT_DIR / "timeline.json"
    with open(timeline_path, "w", encoding="utf-8") as f:
        json.dump({
            "title": "Dế Mèn Phiêu Lưu Ký — Bài Học Đường Đời Đầu Tiên",
            "voice_strategy": "Single Consistent Voice (Minh Quân - Resonant Tenor)",
            "total_duration_s": round(total_dur_s, 2),
            "sample_rate": sr,
            "master_file": str(master_wav_path.name),
            "timeline": timeline
        }, f, ensure_ascii=False, indent=2)

    # Generate Markdown Report
    report_path = OUTPUT_DIR / "AUDIOBOOK_REPORT.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# BÁO CÁO NGHIỆM THU TÁC PHẨM SÁCH NÓI ĐƠN DIỄN BIỂU CẢM CAO\n\n")
        f.write(f"- **Tác phẩm:** Dế Mèn Phiêu Lưu Ký — Bài Học Đường Đời Đầu Tiên\n")
        f.write(f"- **Chiến lược diễn đọc:** Thống nhất 1 giọng duy nhất ({VOICE_NAME} — Resonant Tenor)\n")
        f.write(f"- **Thời lượng tác phẩm:** {total_dur_s:.2f} giây ({total_dur_s/60:.2f} phút)\n")
        f.write(f"- **File âm thanh hoàn chỉnh:** `{master_wav_path.name}`\n\n")
        f.write("## Chi tiết dòng thời gian Timeline & Cảm xúc từng phân đoạn:\n\n")
        f.write("| STT | Nhân vật | Cảm xúc | Cường độ | Gain | Bắt đầu (s) | Kết thúc (s) | File clip | Câu thoại biểu cảm |\n")
        f.write("| :-: | :--- | :--- | :-: | :-: | :-: | :-: | :--- | :--- |\n")
        for item in timeline:
            f.write(f"| {item['segment_id']} | {item['character']} | **{item['emotion']}** | {item['intensity']} | {item['calibrated_gain']} | {item['start_time_s']}s | {item['end_time_s']}s | `{item['clip_file']}` | *\"{item['applied_text']}\"* |\n")

    print("=" * 80)
    print("HOÀN THÀNH XUẤT BẢN TÁC PHẨM SÁCH NÓI!")
    print(f"  - Thư mục xuất bản: {OUTPUT_DIR}")
    print(f"  - File Master WAV: {master_wav_path}")
    print(f"  - Thời lượng: {total_dur_s:.2f}s")
    print(f"  - File Timeline JSON: {timeline_path}")
    print(f"  - File Báo cáo Markdown: {report_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
