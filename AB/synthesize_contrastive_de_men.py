"""Sản xuất Tác phẩm Sách nói Dế Mèn Phiêu Lưu Ký — Phiên bản Master Đối Chiếu Biểu Cảm Cao.

Giải quyết triệt để 2 vấn đề người dùng phản hồi:
1. "Qua mỗi cảm xúc thì giọng đọc thay đổi":
   -> Triệt tiêu hoàn toàn hiệu ứng méo tiếng của librosa time-stretch (DSP vocoder phase smear).
   -> Khóa chặt 100% âm sắc nguyên bản của giọng Minh Quân (Resonant Tenor) xuyên suốt 9 phân đoạn.
2. "Chưa nghe rõ cảm xúc":
   -> Kích hoạt Bộ điều khiển FiLM hiệu chuẩn (Calibrated Sweet-Spot Gains: 1.35 - 1.45).
   -> Phân bố chuẩn 7 trạng thái cảm xúc theo tiến trình kịch tính (Neutral -> Happy -> Angry -> Surprise -> Fear -> Disgust -> Sad -> Neutral).
   -> Tối ưu hóa nhiệt độ giải mã (Temperature Steering: 0.40 - 0.50) và dấu ngắt nghỉ hơi thở.
"""
import sys
import os
import json
import time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"E:\KLTN\AB")
CODE_DIR = ROOT / "Unified_Dataset_v1"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from v4_calibrated_inference import CalibratedSynthesizer
from v4_boundaries import prepare_edge

# Target output directories
SCENARIO_4_DIR = ROOT / "Output_adversarial_pilot_20261022" / "audiobooks" / "Scenario_4_De_Men_Phieu_Luu_Ky"
SCENARIO_4_DIR.mkdir(parents=True, exist_ok=True)
CLIPS_DIR = SCENARIO_4_DIR / "clips"
CLIPS_DIR.mkdir(parents=True, exist_ok=True)

CONFIG_DIR = ROOT / "Output_adversarial_pilot_20261022"
CHECKPOINT_PATH = CONFIG_DIR / "conditioner/pilot_adversarial_temporal/best.pt"

# Chuỗi 9 phân đoạn kịch bản phủ trọn 7 cảm xúc chuẩn Ekman
SEGMENTS = [
    {
        "id": 1,
        "character": "Người dẫn chuyện",
        "emotion": "neutral",
        "intensity": 0.0,
        "gain": 1.0,
        "temp": 0.40,
        "pause_s": 0.40,
        "text": "Mặt trời lặn dần phía chân trời, gió chiều thổi hiu hiu trên những ngọn cỏ xanh mướt ven bờ đầm."
    },
    {
        "id": 2,
        "character": "Dế Mèn",
        "emotion": "happy",
        "intensity": 0.90,
        "gain": 1.40,
        "temp": 0.50,
        "pause_s": 0.32,
        "text": "Ôi tuyệt vời làm sao! Tôi tự ngắm đôi càng mẫm bóng, cất tiếng gáy vang đầy kiêu hãnh và sung sướng!"
    },
    {
        "id": 3,
        "character": "Dế Mèn",
        "emotion": "angry",
        "intensity": 0.92,
        "gain": 1.45,
        "temp": 0.50,
        "pause_s": 0.25,
        "text": "Đồ hèn nhát! Mày sợ cái gì? Để tao cho mày xem tao trừng trị con Cốc kia ra sao!"
    },
    {
        "id": 4,
        "character": "Dế Mèn",
        "emotion": "angry",
        "intensity": 0.88,
        "gain": 1.45,
        "temp": 0.50,
        "pause_s": 0.30,
        "text": "Hát véo von: Vặt lông cái Cốc cho tao, tao nấu tao nướng tao xào tao ăn! Này, có giỏi thì bắt tao đi!"
    },
    {
        "id": 5,
        "character": "Người dẫn chuyện",
        "emotion": "surprise",
        "intensity": 0.95,
        "gain": 1.42,
        "temp": 0.50,
        "pause_s": 0.28,
        "text": "Hả?! Con Cốc bỗng quay phắt lại, đôi mắt đỏ ngầu quắc lên, lao thẳng về phía bờ ruộng!"
    },
    {
        "id": 6,
        "character": "Dế Mèn",
        "emotion": "fear",
        "intensity": 0.95,
        "gain": 1.42,
        "temp": 0.48,
        "pause_s": 0.35,
        "text": "Á... sợ quá! Tôi chui tọt vào tận đáy hang tối mịt, co quắp rụt cổ nín thở, run bắn cả người...!"
    },
    {
        "id": 7,
        "character": "Dế Mèn",
        "emotion": "disgust",
        "intensity": 0.90,
        "gain": 1.35,
        "temp": 0.46,
        "pause_s": 0.45,
        "text": "Kinh tởm thật đấy... Những tiếng mổ sầm sập đay nghiến dã man, sao tôi lại có thể hèn hạ đến mức này cơ chứ?!"
    },
    {
        "id": 8,
        "character": "Dế Mèn",
        "emotion": "sad",
        "intensity": 0.92,
        "gain": 1.35,
        "temp": 0.46,
        "pause_s": 0.55,
        "text": "Trời ơi... Choắt ơi... Tôi quỳ xuống ôm lấy bạn, nước mắt tuôn rơi ròng ròng trong nỗi ân hận tột cùng..."
    },
    {
        "id": 9,
        "character": "Người dẫn chuyện",
        "emotion": "neutral",
        "intensity": 0.20,
        "gain": 1.05,
        "temp": 0.42,
        "pause_s": 0.40,
        "text": "Tôi đứng lặng trước nấm mồ bạn một hồi lâu, khắc sâu bài học đường đời đầu tiên cay đắng vào tâm can."
    }
]

VOICE_NAME = "Minh Quân"  # Đồng nhất duy nhất một giọng đọc từ đầu đến cuối

def main():
    print("=" * 80)
    print("TỔNG HỢP MASTER SÁCH NÓI ĐỐI CHIẾU BIỂU CẢM CAO — DẾ MÈN PHIÊU LƯU KÝ")
    print(f"Giọng đọc duy nhất: {VOICE_NAME} (Resonant Tenor) — KHÔNG DÙNG TIME-STRETCH DSP")
    print("=" * 80)

    # 1. Nạp Calibrated Synthesizer
    print("\n[VieNeu-TTS] Khởi tạo bộ tổng hợp giọng nói hiệu chuẩn CalibratedSynthesizer...")
    cfg = json.loads((CONFIG_DIR / "config.json").read_text(encoding="utf-8"))
    synthesizer = CalibratedSynthesizer(cfg, CHECKPOINT_PATH)
    sr = synthesizer.sample_rate

    # Backup file cũ nếu chưa backup
    old_target_file = SCENARIO_4_DIR / "Dế Mèn Phiêu Lưu Ký — Bài Học Đường Đời Đầu Tiên.wav"
    backup_file = SCENARIO_4_DIR / "Dế Mèn Phiêu Lưu Ký — Ban_Cu_Tho.wav"
    if old_target_file.exists() and not backup_file.exists():
        import shutil
        shutil.copy2(old_target_file, backup_file)
        print(f"  -> Đã lưu bản sao lưu âm thanh cũ tại: {backup_file.name}")

    stitched_audio = []
    timeline = []
    current_time_s = 0.0

    print("\n[Synthesis] Bắt đầu tổng hợp từng phân đoạn với FiLM hiệu chuẩn & Ngữ điệu tự nhiên...")
    t_start = time.time()

    for idx, seg in enumerate(SEGMENTS):
        seg_id = seg["id"]
        char = seg["character"]
        text = seg["text"]
        emotion = seg["emotion"]
        intensity = seg["intensity"]
        gain = seg["gain"]
        temp = seg["temp"]
        pause_s = seg["pause_s"]

        print(f"  [{seg_id:02d}/09] {char:16s} | Cảm xúc: {emotion:10s} (Int: {intensity:.2f}, Gain: {gain:.2f}, Temp: {temp:.2f})")
        
        t0 = time.time()
        audio, trace = synthesizer.clip_calibrated(
            text=text,
            voice_name=VOICE_NAME,
            emotion=emotion,
            strength=intensity,
            seed=42 + idx,
            gain=gain,
            temperature=temp,
            use_contextual_punctuation=True
        )
        gen_time = time.time() - t0
        
        # Cắt biên êm dịu, KHÔNG ÁP DỤNG LIBROSA TIME-STRETCH
        trimmed_audio, _ = prepare_edge(audio, sr)
        clip_dur = len(trimmed_audio) / sr

        # Lưu clip đơn lẻ
        clip_fname = f"clip_{idx:03d}_{VOICE_NAME}_{emotion}.wav"
        clip_path = CLIPS_DIR / clip_fname
        sf.write(str(clip_path), trimmed_audio, sr)

        # Nối vào luồng âm thanh chính
        stitched_audio.append(trimmed_audio)
        pause_samples = int(pause_s * sr)
        if pause_samples > 0 and idx < len(SEGMENTS) - 1:
            stitched_audio.append(np.zeros(pause_samples, dtype=np.float32))

        seg_start = current_time_s
        seg_end = seg_start + clip_dur
        current_time_s = seg_end + pause_s

        timeline.append({
            "id": idx,
            "character": char,
            "voice_name": VOICE_NAME,
            "archetype": "Resonant Tenor",
            "emotion": emotion,
            "intensity": intensity,
            "calibrated_gain": gain,
            "decoding_temperature": temp,
            "applied_speed_rate": 1.0,  # 1.0x chuẩn, giữ 100% âm sắc tự nhiên
            "text": trace.get("applied_text", text),
            "clip_path": str(clip_path),
            "duration_s": round(clip_dur, 3),
            "pause_after_s": round(pause_s, 2),
            "start_time_s": round(seg_start, 2),
            "end_time_s": round(seg_end, 2)
        })

    total_gen_time = time.time() - t_start
    full_audio = np.concatenate(stitched_audio, axis=0)
    total_dur_s = len(full_audio) / sr

    # 1. Lưu đè vào file đích mà người dùng chỉ định
    sf.write(str(old_target_file), full_audio, sr)
    print(f"\n[Xuất bản 1] Đã nâng cấp file chính thức: {old_target_file}")

    # 2. Lưu thêm file Master riêng biệt để đối chiếu
    contrastive_master_file = SCENARIO_4_DIR / "Dế Mèn Phiêu Lưu Ký — Bản_Đối_Chiếu_Biểu_Cảm_Cao.wav"
    sf.write(str(contrastive_master_file), full_audio, sr)
    print(f"[Xuất bản 2] Đã xuất bản file Master biểu cảm: {contrastive_master_file}")

    # 3. Lưu Timeline JSON
    timeline_path = SCENARIO_4_DIR / "timeline.json"
    with open(timeline_path, "w", encoding="utf-8") as f:
        json.dump({
            "title": "Dế Mèn Phiêu Lưu Ký — Bài Học Đường Đời Đầu Tiên",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "sample_rate": sr,
            "expressive_optimization_enabled": True,
            "contrastive_tone_disentangled": True,
            "zero_dsp_time_stretch": True,
            "total_segments": len(SEGMENTS),
            "total_duration_s": round(total_dur_s, 3),
            "total_generation_time_s": round(total_gen_time, 2),
            "real_time_factor_rtf": round(total_gen_time / total_dur_s, 2),
            "character_voice_map": {
                "Người dẫn chuyện": VOICE_NAME,
                "Dế Mèn": VOICE_NAME
            },
            "timeline": timeline
        }, f, ensure_ascii=False, indent=2)
    print(f"[Timeline] Đã cập nhật dòng thời gian: {timeline_path}")

    print("\n" + "=" * 80)
    print("HOÀN TẤT TỔNG HỢP SÁCH NÓI BIỂU CẢM TOÀN DIỆN!")
    print(f"  - Thời lượng âm thanh: {total_dur_s:.2f}s ({total_dur_s/60:.2f} phút)")
    print(f"  - Thời gian sinh:      {total_gen_time:.2f}s (RTF: {total_gen_time/total_dur_s:.2f}x)")
    print("=" * 80)

if __name__ == "__main__":
    main()

