"""Unified Master Expressive 7 Emotions Generator.
Combines:
1. Strong natural emotional interjections (Thán từ cảm xúc: Trời ơi!, Kinh tởm thật đấy!, Á... cứu tôi với!, v.v.)
2. Prosodic punctuation & breath hesitation pauses (Dấu câu ngắt nghỉ nhịp điệu: ..., !, ?!)
3. Acoustic F0 / Energy dynamics & calibrated gain optimization (Gain sweet-spot 1.35 - 1.45, Temp 0.46 - 0.50)
Outputs 14 samples: 7 emotions x 2 genders (Minh Quân & Mai Anh).
"""
import sys
import os
import json
import time
from pathlib import Path
import numpy as np
import soundfile as sf
import pandas as pd
import librosa

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"E:\KLTN\AB")
CODE_DIR = ROOT / "Unified_Dataset_v1"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from v4_calibrated_inference import CalibratedSynthesizer

CONFIG_DIR = ROOT / "Output_adversarial_pilot_20261022"
CHECKPOINT_PATH = CONFIG_DIR / "conditioner/pilot_adversarial_temporal/best.pt"
OUTPUT_DIR = ROOT / "Output_7emotions_master_expressive"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 7 EMOTION PROFILES WITH AUTHENTIC INTERJECTIONS & PROSODIC PUNCTUATION
EMOTION_SPECS = [
    {
        "emotion_id": 0,
        "emotion_en": "neutral",
        "emotion_vi": "Trung tính",
        "intensity": 0.0,
        "temp": 0.40,
        "text": "Thời tiết hôm nay tại thành phố Hồ Chí Minh có mưa rào rải rác vào chiều tối.",
        "desc": "Điềm tĩnh, khách quan, không thán từ, phát âm chuẩn mực."
    },
    {
        "emotion_id": 1,
        "emotion_en": "happy",
        "emotion_vi": "Vui vẻ",
        "intensity": 0.90,
        "temp": 0.50,
        "text": "Ôi tuyệt vời quá! Hôm nay là một ngày tràn ngập niềm vui và hạnh phúc!",
        "desc": "Thán từ mở đầu tươi sáng ('Ôi tuyệt vời quá!'), cao độ vút lên, năng lượng dồi dào."
    },
    {
        "emotion_id": 2,
        "emotion_en": "sad",
        "emotion_vi": "Buồn bã",
        "intensity": 0.90,
        "temp": 0.46,
        "text": "Trời ơi... Sao mọi chuyện lại cay đắng và đau lòng đến thế này cơ chứ...",
        "desc": "Thán từ nghẹn ngào ('Trời ơi...'), dấu chấm lửng kéo dài khoảng lặng, nhịp điệu chùng xuống."
    },
    {
        "emotion_id": 3,
        "emotion_en": "angry",
        "emotion_vi": "Giận dữ",
        "intensity": 0.92,
        "temp": 0.50,
        "text": "Đồ khốn khiếp! Câm miệng lại ngay, tại sao ngươi dám làm ra chuyện bỉ ổi như vậy hả?!",
        "desc": "Thán từ công kích gay gắt ('Đồ khốn khiếp!'), dồn dập, kết thúc gằn giọng (?!)"
    },
    {
        "emotion_id": 4,
        "emotion_en": "fear",
        "emotion_vi": "Sợ hãi",
        "intensity": 0.90,
        "temp": 0.50,
        "text": "Á... cứu tôi với! Có ai ở đây không... bóng tối đang tiến lại gần... sợ quá...!",
        "desc": "Thét hoảng loạn ('Á... cứu tôi với!'), hơi thở đứt quãng (...), cao độ biến thiên bất thường."
    },
    {
        "emotion_id": 5,
        "emotion_en": "disgust",
        "emotion_vi": "Ghê tởm",
        "intensity": 0.90,
        "temp": 0.46,
        "text": "Kinh tởm thật đấy! Eo ôi... cái thứ bẩn thỉu và tởm lợm này, mau cút đi!",
        "desc": "Thán từ xua đuổi ('Kinh tởm thật đấy! Eo ôi...'), khinh bỉ, ngắt quãng dứt khoát."
    },
    {
        "emotion_id": 6,
        "emotion_en": "surprise",
        "emotion_vi": "Ngạc nhiên",
        "intensity": 0.88,
        "temp": 0.50,
        "text": "Hả?! Thật không thể tin nổi... làm sao mà anh lại phát hiện ra bí mật này sớm thế?!",
        "desc": "Thán từ kinh ngạc bật lên ('Hả?!'), cao độ vút lên cực đỉnh, âm điệu ngỡ ngàng."
    }
]

VOICE_CONFIGS = [
    {
        "gender_id": 0,
        "gender_vi": "Nam",
        "voice_name": "Minh Quân",
        "archetype": "Resonant Tenor (Giọng nam trầm ấm, truyền cảm)"
    },
    {
        "gender_id": 1,
        "gender_vi": "Nữ",
        "voice_name": "Mai Anh",
        "archetype": "Melodic Mezzo / Soprano (Giọng nữ thanh thoát, biểu cảm)"
    }
]

def main():
    print("=" * 75)
    print("KHỞI TẠO BỘ TỔNG HỢP 7 CẢM XÚC MASTER (KỸ THUẬT BIỂU CẢM NÂNG CAO)")
    print("=" * 75)
    
    cfg = json.loads((CONFIG_DIR / "config.json").read_text(encoding="utf-8"))
    synthesizer = CalibratedSynthesizer(cfg, CHECKPOINT_PATH)
    sr = synthesizer.sample_rate

    manifest_rows = []
    sample_counter = 1

    for v_info in VOICE_CONFIGS:
        gender_id = v_info["gender_id"]
        gender_vi = v_info["gender_vi"]
        voice = v_info["voice_name"]
        arch = v_info["archetype"]

        print(f"\n>>> BẮT ĐẦU XỬ LÝ: {gender_vi.upper()} - {voice} ({arch})")

        for spec in EMOTION_SPECS:
            eid = spec["emotion_id"]
            emo_en = spec["emotion_en"]
            emo_vi = spec["emotion_vi"]
            text = spec["text"]
            intensity = spec["intensity"]
            temp = spec["temp"]
            desc = spec["desc"]

            # Filename convention: master_sample_XX_emo_gender.wav
            fname = f"sample_{sample_counter:02d}_{emo_en}_{gender_vi.lower()}.wav"
            out_file = OUTPUT_DIR / fname

            # Optimal Gain calculation
            if emo_en == "neutral":
                eff_gain = 1.0
            else:
                base_gain = synthesizer.get_calibrated_gain(voice, emo_en)
                eff_gain = min(1.45, base_gain * (1.0 + 0.45 * intensity))

            print(f"  [{sample_counter:02d}/14] Cảm xúc: {emo_vi:10s} | Gain: {eff_gain:.2f} | Temp: {temp:.2f} | File: {fname}")

            t0 = time.time()
            audio, trace = synthesizer.clip_calibrated(
                text=text,
                voice_name=voice,
                emotion=emo_en,
                strength=intensity,
                seed=42 + sample_counter,
                gain=eff_gain,
                temperature=temp
            )
            gen_time = time.time() - t0
            duration = len(audio) / sr

            # Calculate acoustic metrics
            rms_energy = float(np.sqrt(np.mean(audio**2)))
            
            # Fast pitch estimation
            try:
                # Downsample to 16kHz for fast f0 estimation
                audio_16k = librosa.resample(audio, orig_sr=sr, target_sr=16000)
                f0, voiced_flag, _ = librosa.pyin(
                    audio_16k,
                    fmin=librosa.note_to_hz('C2'),
                    fmax=librosa.note_to_hz('C7'),
                    sr=16000,
                    frame_length=1024
                )
                f0_clean = f0[~np.isnan(f0)]
                f0_mean = float(np.mean(f0_clean)) if len(f0_clean) > 0 else 0.0
                f0_std = float(np.std(f0_clean)) if len(f0_clean) > 0 else 0.0
            except Exception as e:
                f0_mean, f0_std = 0.0, 0.0

            # Save wav
            sf.write(str(out_file), audio, sr)

            manifest_rows.append({
                "id": sample_counter,
                "emotion_id": eid,
                "emotion_en": emo_en,
                "emotion_vi": emo_vi,
                "gender_id": gender_id,
                "gender": gender_vi,
                "voice_name": voice,
                "archetype": arch,
                "calibrated_gain": round(eff_gain, 3),
                "temperature": temp,
                "duration_s": round(duration, 2),
                "F0_Mean": round(f0_mean, 1),
                "F0_Std": round(f0_std, 1),
                "RMS_Energy": round(rms_energy, 4),
                "gen_time_s": round(gen_time, 2),
                "filename": fname,
                "audio_path": str(out_file),
                "text": text,
                "description": desc
            })

            sample_counter += 1

    # Save manifest CSV & JSON
    df_manifest = pd.DataFrame(manifest_rows)
    csv_path = OUTPUT_DIR / "master_expressive_manifest.csv"
    df_manifest.to_csv(csv_path, index=False, encoding="utf-8-sig")

    json_path = OUTPUT_DIR / "master_expressive_manifest.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(manifest_rows, f, ensure_ascii=False, indent=2)

    # Generate Markdown Report
    md_content = f"""# BỘ MẪU ÂM THANH 7 CẢM XÚC MASTER (KỸ THUẬT BIỂU CẢM CAO CẤP)

Tập mẫu âm thanh này kết hợp đồng thời 4 kỹ thuật nâng cao:
1. **Thán từ ngữ cảnh tự nhiên (Emotional Interjections):** Sử dụng các thán từ đặc trưng tiếng Việt (*"Trời ơi!"*, *"Kinh tởm thật đấy!"*, *"Á... cứu tôi với!"*, *"Ôi tuyệt vời quá!"*, v.v.) kích hoạt đúng ngữ vực cảm xúc.
2. **Dấu câu ngắt nghỉ & hơi thở (Prosodic Punctuation & Breath Pauses):** Dấu chấm lửng `...` tạo khoảng lặng nghẹn ngào, dấu `!` tạo lực nhấn mạnh dứt khoát, dấu `?!` đẩy cao độ câu hỏi tu từ lên đỉnh điểm.
3. **Hiệu chỉnh thời lượng & cao độ ($F_0$, RMS Energy):** Tối ưu hóa biến thiên cao độ theo giới tính Nam (Minh Quân) và Nữ (Mai Anh).
4. **Tối ưu hóa Calibrated FiLM Gain & Temperature:** Áp dụng mức Gain biểu cảm thực nghiệm ($1.35 - 1.45$) và Temperature ($0.46 - 0.50$) giúp cảm xúc bộc lộ rõ rệt, không bị làm phẳng như sách nói phổ thông.

## Bảng Tổng hợp 14 Mẫu Thử Nghiệm

| ID | Cảm xúc | Giới tính | Giọng mẫu | Thời lượng | F0 Mean (Hz) | F0 Std (Hz) | RMS Energy | File âm thanh | Nội dung câu thoại |
| :-: | :--- | :-: | :--- | :-: | :-: | :-: | :-: | :--- | :--- |
"""
    for r in manifest_rows:
        md_content += f"| {r['id']} | **{r['emotion_vi']}** | {r['gender']} | {r['voice_name']} | {r['duration_s']}s | {r['F0_Mean']} | {r['F0_Std']} | {r['RMS_Energy']} | `{r['filename']}` | *\"{r['text']}\"* |\n"

    md_path = OUTPUT_DIR / "MASTER_EXPRESSIVE_REPORT.md"
    md_path.write_text(md_content, encoding="utf-8")

    print("\n" + "=" * 75)
    print("TỔNG HỢP TOÀN BỘ 14 MẪU MASTER HOÀN TẤT THÀNH CÔNG!")
    print(f"  - Thư mục đầu ra: {OUTPUT_DIR}")
    print(f"  - File Manifest CSV: {csv_path}")
    print(f"  - File Báo cáo MD: {md_path}")
    print("=" * 75)

if __name__ == "__main__":
    main()
