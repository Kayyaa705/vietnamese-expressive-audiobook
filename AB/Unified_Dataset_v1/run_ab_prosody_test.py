"""A/B Prosody & Pitch Contour Test:
Compares:
- Variant A (Baseline / Unbroken Text)
- Variant B (Refined Internal Prosodic Punctuation)
- Variant C (Multi-Span Breath & Intonation Assembly)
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

OUTPUT_DIR = ROOT / "Output_prosody_ab_test"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CONFIG_DIR = ROOT / "Output_adversarial_pilot_20261022"
CHECKPOINT_PATH = CONFIG_DIR / "conditioner/pilot_adversarial_temporal/best.pt"

TEST_CASES = [
    {
        "case_name": "Angry_Male_Minh_Quan",
        "voice": "Minh Quân",
        "emotion": "angry",
        "intensity": 0.90,
        "temp": 0.50,
        "rate": 1.08,
        "variants": {
            "A_Original": {
                "text": "Anh im ngay đi, tại sao lại có thể hành động đê tiện và lừa dối mọi người như thế hả?!",
                "mode": "single"
            },
            "B_Internal_Punctuation": {
                "text": "Anh im ngay đi! Tại sao lại có thể... đê tiện và lừa dối mọi người, như thế hả?!",
                "mode": "single"
            },
            "C_MultiSpan_Assembly": {
                "spans": [
                    {"text": "Anh im ngay đi!", "pause_after": 0.25, "rate": 1.10, "intensity": 0.95},
                    {"text": "Tại sao lại có thể đê tiện... lừa dối tôi như thế hả?!", "pause_after": 0.0, "rate": 1.06, "intensity": 0.88}
                ],
                "mode": "multi"
            }
        }
    },
    {
        "case_name": "Sad_Female_Mai_Anh",
        "voice": "Mai Anh",
        "emotion": "sad",
        "intensity": 0.85,
        "temp": 0.46,
        "rate": 0.90,
        "variants": {
            "A_Original": {
                "text": "Tôi thực sự rất buồn khi bao nhiêu cố gắng bỗng chốc tan biến vào hư không...",
                "mode": "single"
            },
            "B_Internal_Punctuation": {
                "text": "Tôi thực sự rất buồn... Bao nhiêu cố gắng, bỗng chốc tan biến cả rồi...",
                "mode": "single"
            },
            "C_MultiSpan_Assembly": {
                "spans": [
                    {"text": "Tôi thực sự rất buồn...", "pause_after": 0.45, "rate": 0.88, "intensity": 0.90},
                    {"text": "Bao nhiêu cố gắng, bỗng chốc tan biến cả rồi...", "pause_after": 0.0, "rate": 0.92, "intensity": 0.82}
                ],
                "mode": "multi"
            }
        }
    }
]

def main():
    print(f"[Init] Nạp CalibratedSynthesizer...")
    cfg = json.loads((CONFIG_DIR / "config.json").read_text(encoding="utf-8"))
    synthesizer = CalibratedSynthesizer(cfg, CHECKPOINT_PATH)
    sample_rate = synthesizer.sample_rate

    results = []

    for tc in TEST_CASES:
        cname = tc["case_name"]
        voice = tc["voice"]
        emo = tc["emotion"]
        intensity = tc["intensity"]
        temp = tc["temp"]
        rate = tc["rate"]

        base_gain = synthesizer.get_calibrated_gain(voice, emo)
        eff_gain = min(1.45, base_gain * (1.0 + 0.45 * intensity))

        print(f"\n==========================================")
        print(f"Thử nghiệm: {cname} ({voice} - {emo})")
        print(f"==========================================")

        for var_key, var_val in tc["variants"].items():
            t0 = time.time()
            if var_val["mode"] == "single":
                text = var_val["text"]
                audio, _ = synthesizer.clip_calibrated(
                    text=text,
                    voice_name=voice,
                    emotion=emo,
                    strength=intensity,
                    seed=42,
                    gain=eff_gain,
                    temperature=temp,
                    use_contextual_punctuation=False  # Keep our exact refined punctuation
                )
                trimmed, _ = prepare_edge(audio, sample_rate)
                if rate != 1.00:
                    trimmed = librosa.effects.time_stretch(trimmed, rate=rate)
                out_audio = trimmed
            else:
                # Multi-span assembly
                assembled = []
                for s_idx, span in enumerate(var_val["spans"]):
                    s_text = span["text"]
                    s_pause = span.get("pause_after", 0.30)
                    s_rate = span.get("rate", rate)
                    s_int = span.get("intensity", intensity)
                    s_gain = min(1.45, base_gain * (1.0 + 0.45 * s_int))

                    s_audio, _ = synthesizer.clip_calibrated(
                        text=s_text,
                        voice_name=voice,
                        emotion=emo,
                        strength=s_int,
                        seed=42 + s_idx,
                        gain=s_gain,
                        temperature=temp,
                        use_contextual_punctuation=False
                    )
                    s_trimmed, _ = prepare_edge(s_audio, sample_rate)
                    if s_rate != 1.00:
                        s_trimmed = librosa.effects.time_stretch(s_trimmed, rate=s_rate)
                    assembled.append(s_trimmed)

                    if s_pause > 0:
                        pause_samples = int(s_pause * sample_rate)
                        assembled.append(np.zeros(pause_samples, dtype=np.float32))

                out_audio = np.concatenate(assembled, axis=0)

            # Peak Normalization to -0.5 dBFS
            peak = float(np.max(np.abs(out_audio)))
            if peak > 1e-6:
                target_peak = 10 ** (-0.5 / 20)
                out_audio = out_audio * (target_peak / peak)

            dur_s = round(len(out_audio) / sample_rate, 2)
            gen_time = round(time.time() - t0, 2)

            filename = f"{cname}_{var_key}.wav"
            filepath = OUTPUT_DIR / filename
            sf.write(str(filepath), out_audio, sample_rate)

            print(f"  -> {var_key:<24}: {dur_s}s (gen {gen_time}s) -> {filename}")
            results.append({
                "case": cname,
                "variant": var_key,
                "file": filename,
                "path": str(filepath).replace("\\", "/"),
                "duration_s": dur_s,
                "gen_time_s": gen_time
            })

    summary_file = OUTPUT_DIR / "ab_prosody_summary.json"
    summary_file.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] Hoàn tất thử nghiệm Prosody A/B! Lưu tại: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
