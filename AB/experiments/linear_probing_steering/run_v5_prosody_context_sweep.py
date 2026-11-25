"""Second V5 listening iteration: contextual punctuation and safer DSP."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

ROOT = Path(r"E:\KLTN\AB")
CODE_DIR = ROOT / "Unified_Dataset_v1"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from v4_calibrated_inference import CalibratedSynthesizer


CONFIG_DIR = ROOT / "Output_adversarial_pilot_20261022"
CHECKPOINT = CONFIG_DIR / "conditioner" / "pilot_adversarial_temporal" / "best.pt"
OUTPUT_DIR = ROOT / "experiments" / "linear_probing_steering" / "artifacts" / "v5_emotion_expression_sweep_20261120" / "iteration_2"
TEXT = "Hôm nay tôi đi làm về khá muộn và thấy cửa nhà vẫn còn sáng đèn."
VOICE = "Minh Quân"


def measure(audio: np.ndarray, sr: int) -> dict:
    f0, voiced, _ = librosa.pyin(audio, fmin=60, fmax=400, sr=sr, frame_length=2048, hop_length=512)
    f0 = f0[np.isfinite(f0)]
    rms = float(np.sqrt(np.mean(audio**2))) if len(audio) else 0.0
    result = {
        "duration_seconds": round(len(audio) / sr, 3),
        "peak": round(float(np.max(np.abs(audio))), 4) if len(audio) else 0.0,
        "rms_db": round(20 * np.log10(max(rms, 1e-8)), 2),
        "f0_median_hz": round(float(np.median(f0)), 2) if len(f0) else 0.0,
        "f0_std_hz": round(float(np.std(f0)), 2) if len(f0) else 0.0,
        "f0_p10_p90_semitones": round(float(12 * np.log2(np.percentile(f0, 90) / np.percentile(f0, 10))), 2) if len(f0) else 0.0,
        "voiced_ratio": round(float(np.mean(voiced)), 3),
    }
    return result


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((CONFIG_DIR / "config.json").read_text(encoding="utf-8"))
    synth = CalibratedSynthesizer(cfg, CHECKPOINT)
    cases = [
        {"name": "angry_s1.0_context_no_pitch", "emotion": "angry", "strength": 1.0, "context": True, "energy": False, "dsp": {}},
        {"name": "angry_s1.0_pitch_no_drive", "emotion": "angry", "strength": 1.0, "context": False, "energy": False, "dsp": {"enable_pitch_shift": True}},
        {"name": "surprise_s1.0_context_no_pitch", "emotion": "surprise", "strength": 1.0, "context": True, "energy": False, "dsp": {}},
        {"name": "surprise_s0.9_context_no_pitch", "emotion": "surprise", "strength": 0.9, "context": True, "energy": False, "dsp": {}},
        {"name": "surprise_s1.0_pitch_no_energy", "emotion": "surprise", "strength": 1.0, "context": False, "energy": False, "dsp": {"enable_pitch_shift": True}},
    ]
    rows = []
    for i, case in enumerate(cases, start=1):
        audio, trace = synth.clip_calibrated(
            TEXT,
            VOICE,
            emotion=case["emotion"],
            strength=case["strength"],
            seed=42,
            use_contextual_punctuation=case["context"],
            use_energy_envelope=case["energy"],
            prosody_options=case["dsp"],
        )
        wav = OUTPUT_DIR / f"{case['name']}.wav"
        sf.write(wav, audio, synth.sample_rate)
        row = {
            **{k: v for k, v in case.items() if k != "dsp"},
            "prosody_options": case["dsp"],
            "applied_text": trace.get("applied_text"),
            "sample_rate": synth.sample_rate,
            "acoustics": measure(audio, synth.sample_rate),
            "trace": trace,
            "wav": str(wav),
        }
        rows.append(row)
        (OUTPUT_DIR / "iteration_2_report.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"[{i}/{len(cases)}] {case['name']}: F0std={row['acoustics']['f0_std_hz']} Hz, "
            f"range={row['acoustics']['f0_p10_p90_semitones']} st, RMS={row['acoustics']['rms_db']} dB, EOS={trace.get('eos_hit')}",
            flush=True,
        )
    print(f"Saved report: {OUTPUT_DIR / 'iteration_2_report.json'}", flush=True)


if __name__ == "__main__":
    main()
