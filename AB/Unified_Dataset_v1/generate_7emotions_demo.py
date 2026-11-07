"""Generate 7 Expressive Emotions x 2 Genders (Male Minh Quân & Female Mai Anh).
Uses the Calibrated High-Drama Audiobook Pipeline (Archetype Gain + Contextual Punctuation + Adaptive Temp + Time-Stretching).
"""
from __future__ import annotations

import sys
import os
import json
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"E:\KLTN\AB")
CODE_DIR = ROOT / "Unified_Dataset_v1"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import numpy as np
import soundfile as sf
import librosa
import torch

from v4_calibrated_inference import CalibratedSynthesizer
from v4_boundaries import prepare_edge

OUTPUT_DIR = ROOT / "Output_expressive_7emotions_demo"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CONFIG_DIR = ROOT / "Output_adversarial_pilot_20261022"
CHECKPOINT_PATH = CONFIG_DIR / "conditioner/pilot_adversarial_temporal/best.pt"

EMOTION_ITEMS = [
    {
        "emotion": "neutral",
        "label_vi": "Trung tính / Bình tĩnh",
        "text": "Chào bạn, hôm nay thời tiết khá dễ chịu và thuận lợi cho công việc của chúng ta.",
        "punc": ".",
        "intensity": 0.0,
        "temp": 0.40,
        "rate": 1.00,
    },
    {
        "emotion": "happy",
        "label_vi": "Vui vẻ / Hào hứng",
        "text": "Thật tuyệt vời, cuối cùng dự án của chúng ta cũng đã thành công ngoài mong đợi rồi!",
        "punc": "!",
        "intensity": 0.85,
        "temp": 0.50,
        "rate": 1.04,
    },
    {
        "emotion": "sad",
        "label_vi": "Buồn bã / Nghẹn ngào",
        "text": "Tôi thực sự rất buồn khi bao nhiêu cố gắng bỗng chốc tan biến vào hư không...",
        "punc": "...",
        "intensity": 0.85,
        "temp": 0.46,
        "rate": 0.90,
    },
    {
        "emotion": "angry",
        "label_vi": "Tức giận / Phẫn nộ",
        "text": "Anh im ngay đi, tại sao lại có thể hành động đê tiện và lừa dối mọi người như thế hả?!",
        "punc": "?!",
        "intensity": 0.90,
        "temp": 0.50,
        "rate": 1.08,
    },
    {
        "emotion": "fear",
        "label_vi": "Sợ hãi / Hoảng hốt",
        "text": "Ai đó làm ơn cứu tôi với, có tiếng động gì rất kỳ lạ và đáng sợ đang đến gần... sợ quá!",
        "punc": "!",
        "intensity": 0.85,
        "temp": 0.50,
        "rate": 1.08,
    },
    {
        "emotion": "disgust",
        "label_vi": "Ghê tởm / Khinh miệt",
        "text": "Kinh tởm quá, làm sao người ta có thể làm ra những trò bẩn thỉu và trơ trẽn đến mức này!",
        "punc": "!",
        "intensity": 0.85,
        "temp": 0.46,
        "rate": 1.00,
    },
    {
        "emotion": "surprise",
        "label_vi": "Ngạc nhiên / Kinh ngạc",
        "text": "Trời ơi, thật không thể tin nổi, làm sao mà bạn lại có thể hoàn thành xuất sắc đến như vậy?!",
        "punc": "?!",
        "intensity": 0.85,
        "temp": 0.50,
        "rate": 1.05,
    },
]

VOICES = [
    {"gender": "male", "voice_name": "Minh Quân", "archetype": "Resonant Tenor (Nam)"},
    {"gender": "female", "voice_name": "Mai Anh", "archetype": "Melodic Mezzo / Soprano (Nữ)"},
]

def main():
    print(f"[Init] Nạp CalibratedSynthesizer từ {CHECKPOINT_PATH}...")
    cfg = json.loads((CONFIG_DIR / "config.json").read_text(encoding="utf-8"))
    synthesizer = CalibratedSynthesizer(cfg, CHECKPOINT_PATH)
    sample_rate = synthesizer.sample_rate

    results = []
    print(f"\n[Start] Tổng hợp 14 mẫu (7 cảm xúc x 2 giọng) vào: {OUTPUT_DIR}")

    total_start = time.time()
    clip_count = 0

    for v_info in VOICES:
        gender = v_info["gender"]
        voice = v_info["voice_name"]
        arch = v_info["archetype"]
        print(f"\n--- ĐANG XỬ LÝ GIỌNG {gender.upper()}: {voice} ({arch}) ---")

        for idx, item in enumerate(EMOTION_ITEMS, start=1):
            emo = item["emotion"]
            raw_text = item["text"]
            intensity = item["intensity"]
            temp = item["temp"]
            rate = item["rate"]

            if emo == "neutral":
                eff_gain = 1.0
                use_punc = False
            else:
                base_gain = synthesizer.get_calibrated_gain(voice, emo)
                eff_gain = min(1.45, base_gain * (1.0 + 0.45 * intensity))
                use_punc = True

            t0 = time.time()
            audio, trace = synthesizer.clip_calibrated(
                text=raw_text,
                voice_name=voice,
                emotion=emo,
                strength=intensity,
                seed=42 + idx,
                gain=eff_gain,
                temperature=temp,
                use_contextual_punctuation=use_punc
            )

            # Edge preparation
            trimmed, _ = prepare_edge(audio, sample_rate)

            # Emotional Time-Stretch (Phase-Vocoder)
            if rate != 1.00:
                trimmed = librosa.effects.time_stretch(trimmed, rate=rate)

            # Peak Normalization to -0.5 dBFS
            peak = float(np.max(np.abs(trimmed)))
            if peak > 1e-6:
                target_peak = 10 ** (-0.5 / 20)  # ~0.944
                trimmed = trimmed * (target_peak / peak)

            duration_s = round(len(trimmed) / sample_rate, 2)
            gen_time = round(time.time() - t0, 2)
            rtf = round(gen_time / duration_s, 2) if duration_s > 0 else 0.0

            filename = f"{gender}_{idx:02d}_{emo}.wav"
            filepath = OUTPUT_DIR / filename
            sf.write(str(filepath), trimmed, sample_rate)

            clip_count += 1
            print(f"[{clip_count:02d}/14] {voice} ({emo:<8}): {duration_s}s (gen {gen_time}s, RTF={rtf}) -> {filename}")

            results.append({
                "index": clip_count,
                "gender": gender,
                "voice_name": voice,
                "archetype": arch,
                "emotion": emo,
                "label_vi": item["label_vi"],
                "text": raw_text,
                "duration_s": duration_s,
                "gen_time_s": gen_time,
                "rtf": rtf,
                "calibrated_gain": round(eff_gain, 3),
                "decoding_temp": temp,
                "time_stretch_rate": rate,
                "file_name": filename,
                "file_path": str(filepath).replace("\\", "/")
            })

    summary_file = OUTPUT_DIR / "summary.json"
    summary_file.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    total_time = round(time.time() - total_start, 2)
    print(f"\n[DONE] Hoàn tất 14 mẫu âm thanh cảm xúc cao trong {total_time}s! Summary lưu tại: {summary_file}")

if __name__ == "__main__":
    main()
