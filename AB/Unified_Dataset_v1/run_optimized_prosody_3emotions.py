"""Generate Optimized Prosody clips for Fear, Disgust, and Surprise across Male and Female voices.
Applies the validated rule:
- Surprise: High-arousal continuous acoustic momentum with strong F0 exclamation launch + question peak.
- Fear: Breath-hesitation pauses (...) with sudden distress spike (!) + trembling decay.
- Disgust: Sharp repulsed opener (!) + shudder pause (...) + contemptuous biting finish.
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

OUTPUT_DIR = ROOT / "Output_optimized_prosody_3emotions"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CONFIG_DIR = ROOT / "Output_adversarial_pilot_20261022"
CHECKPOINT_PATH = CONFIG_DIR / "conditioner/pilot_adversarial_temporal/best.pt"

OPTIMIZED_ITEMS = [
    {
        "emotion": "surprise",
        "label_vi": "Ngạc nhiên / Kinh ngạc",
        "optimized_text": "Trời ơi! Thật không thể tin nổi... làm sao bạn có thể làm được điều kỳ diệu như thế hả?!",
        "intensity": 0.85,
        "temp": 0.50,
        "rate": 1.05,
    },
    {
        "emotion": "fear",
        "label_vi": "Sợ hãi / Hoảng hốt",
        "optimized_text": "Ai đó... làm ơn cứu tôi với! Có thứ gì đó rất đáng sợ... đang tiến lại gần... sợ quá!",
        "intensity": 0.88,
        "temp": 0.50,
        "rate": 1.08,
    },
    {
        "emotion": "disgust",
        "label_vi": "Ghê tởm / Khinh miệt",
        "optimized_text": "Kinh tởm thật đấy! Sao người ta có thể làm ra... những trò bẩn thỉu và trơ trẽn như vậy?!",
        "intensity": 0.88,
        "temp": 0.46,
        "rate": 1.00,
    },
]

VOICES = [
    {"gender": "male", "voice_name": "Minh Quân", "archetype": "Resonant Tenor (Nam)"},
    {"gender": "female", "voice_name": "Mai Anh", "archetype": "Melodic Mezzo / Soprano (Nữ)"},
]

def main():
    print(f"[Init] Nạp CalibratedSynthesizer...")
    cfg = json.loads((CONFIG_DIR / "config.json").read_text(encoding="utf-8"))
    synthesizer = CalibratedSynthesizer(cfg, CHECKPOINT_PATH)
    sample_rate = synthesizer.sample_rate

    results = []
    print(f"[Start] Tổng hợp 6 mẫu tối ưu (3 cảm xúc x 2 giọng) vào: {OUTPUT_DIR}\n")

    for v_info in VOICES:
        gender = v_info["gender"]
        voice = v_info["voice_name"]
        arch = v_info["archetype"]

        print(f"=== GIỌNG {gender.upper()}: {voice} ({arch}) ===")

        for item in OPTIMIZED_ITEMS:
            emo = item["emotion"]
            text = item["optimized_text"]
            intensity = item["intensity"]
            temp = item["temp"]
            rate = item["rate"]

            base_gain = synthesizer.get_calibrated_gain(voice, emo)
            eff_gain = min(1.45, base_gain * (1.0 + 0.45 * intensity))

            t0 = time.time()
            audio, _ = synthesizer.clip_calibrated(
                text=text,
                voice_name=voice,
                emotion=emo,
                strength=intensity,
                seed=42,
                gain=eff_gain,
                temperature=temp,
                use_contextual_punctuation=False  # Preserve our refined internal punctuation
            )

            trimmed, _ = prepare_edge(audio, sample_rate)
            if rate != 1.00:
                trimmed = librosa.effects.time_stretch(trimmed, rate=rate)

            # Peak Normalization to -0.5 dBFS
            peak = float(np.max(np.abs(trimmed)))
            if peak > 1e-6:
                target_peak = 10 ** (-0.5 / 20)
                trimmed = trimmed * (target_peak / peak)

            dur_s = round(len(trimmed) / sample_rate, 2)
            gen_time = round(time.time() - t0, 2)

            filename = f"opt_{gender}_{emo}.wav"
            filepath = OUTPUT_DIR / filename
            sf.write(str(filepath), trimmed, sample_rate)

            print(f"  -> {emo:<8}: {dur_s}s (gen {gen_time}s) -> {filename}")
            results.append({
                "gender": gender,
                "voice": voice,
                "archetype": arch,
                "emotion": emo,
                "label_vi": item["label_vi"],
                "text": text,
                "duration_s": dur_s,
                "gen_time_s": gen_time,
                "file": filename,
                "path": str(filepath).replace("\\", "/")
            })

    summary_file = OUTPUT_DIR / "optimized_summary.json"
    summary_file.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] Hoàn tất! Đã lưu tại: {summary_file}")

if __name__ == "__main__":
    main()
