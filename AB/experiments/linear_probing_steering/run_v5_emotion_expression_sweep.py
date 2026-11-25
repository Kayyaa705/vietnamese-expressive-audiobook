"""Controlled intensity and prosody-DSP sweep for the current V5 checkpoint."""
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
OUTPUT_DIR = ROOT / "experiments" / "linear_probing_steering" / "artifacts" / "v5_emotion_expression_sweep_20261120"
TEXT = "Hôm nay tôi đi làm về khá muộn và thấy cửa nhà vẫn còn sáng đèn."
VOICE = "Minh Quân"
SEED = 42


def acoustic_summary(audio: np.ndarray, sr: int) -> dict:
    f0, voiced, _ = librosa.pyin(
        audio.astype(np.float32),
        fmin=60,
        fmax=400,
        sr=sr,
        frame_length=2048,
        hop_length=512,
    )
    voiced_f0 = f0[np.isfinite(f0)]
    rms = float(np.sqrt(np.mean(np.square(audio)))) if len(audio) else 0.0
    if len(voiced_f0):
        p10, p90 = np.percentile(voiced_f0, [10, 90])
        return {
            "duration_seconds": round(len(audio) / sr, 3),
            "peak": round(float(np.max(np.abs(audio))), 4),
            "rms_db": round(20 * np.log10(max(rms, 1e-8)), 2),
            "f0_median_hz": round(float(np.median(voiced_f0)), 2),
            "f0_std_hz": round(float(np.std(voiced_f0)), 2),
            "f0_p10_p90_semitones": round(float(12 * np.log2(max(p90, 1) / max(p10, 1))), 2),
            "voiced_ratio": round(float(np.mean(voiced)), 3),
        }
    return {
        "duration_seconds": round(len(audio) / sr, 3),
        "peak": round(float(np.max(np.abs(audio))), 4) if len(audio) else 0.0,
        "rms_db": round(20 * np.log10(max(rms, 1e-8)), 2),
        "f0_median_hz": 0.0,
        "f0_std_hz": 0.0,
        "f0_p10_p90_semitones": 0.0,
        "voiced_ratio": round(float(np.mean(voiced)), 3) if len(voiced) else 0.0,
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((CONFIG_DIR / "config.json").read_text(encoding="utf-8"))
    synth = CalibratedSynthesizer(cfg, CHECKPOINT)
    conditions = [
        {"name": "baseline", "emotion": "neutral", "strength": 0.0, "pitch": False, "extra": {}},
        # Reproduce the user's latest listening reference.
        {"name": "angry_s055_current", "emotion": "angry", "strength": 0.55, "pitch": False, "extra": {}},
        {"name": "surprise_s055_current", "emotion": "surprise", "strength": 0.55, "pitch": False, "extra": {}},
    ]
    for emotion in ("angry", "surprise"):
        # The synthesizer intentionally caps FiLM strength at 1.0.
        for strength in (0.8, 0.9, 1.0):
            extra = {"enable_pitch_shift": True}
            if emotion == "angry":
                extra["enable_glottal_drive"] = True
            conditions.append({
                "name": f"{emotion}_s{strength:.1f}_pitch_dsp",
                "emotion": emotion,
                "strength": strength,
                "pitch": True,
                "extra": extra,
            })

    records = []
    for index, condition in enumerate(conditions, start=1):
        name = condition["name"]
        output_path = OUTPUT_DIR / f"{name}.wav"
        audio, trace = synth.clip_calibrated(
            TEXT,
            VOICE,
            emotion=condition["emotion"],
            strength=condition["strength"],
            seed=SEED,
            gain="auto",
            reference_mode="auto",
            use_contextual_punctuation=False,
            use_energy_envelope=True,
            prosody_options=condition["extra"],
        )
        sf.write(output_path, audio, synth.sample_rate)
        record = {
            "condition": name,
            "emotion": condition["emotion"],
            "strength": condition["strength"],
            "pitch_shift_enabled": condition["pitch"],
            "prosody_options": condition["extra"],
            "voice": VOICE,
            "text": TEXT,
            "sample_rate": synth.sample_rate,
            "acoustics": acoustic_summary(audio, synth.sample_rate),
            "trace": trace,
            "wav": str(output_path),
        }
        records.append(record)
        (OUTPUT_DIR / "sweep_report.json").write_text(
            json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            f"[{index}/{len(conditions)}] {name}: "
            f"F0std={record['acoustics']['f0_std_hz']} Hz, "
            f"range={record['acoustics']['f0_p10_p90_semitones']} st, "
            f"RMS={record['acoustics']['rms_db']} dB, "
            f"EOS={trace.get('eos_hit')}",
            flush=True,
        )

    report_path = OUTPUT_DIR / "sweep_report.json"
    report_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved sweep report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
