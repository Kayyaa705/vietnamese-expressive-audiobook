"""Closed-loop V5 CFG sweep with acoustic post-processing disabled."""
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
OUTPUT_DIR = ROOT / "experiments" / "linear_probing_steering" / "artifacts" / "v5_emotion_expression_sweep_20261120" / "iteration_3_cfg"
TEXT = "Hôm nay tôi đi làm về khá muộn và thấy cửa nhà vẫn còn sáng đèn."
VOICE = "Minh Quân"
NO_POST_DSP = {
    "enable_pitch_shift": False,
    "enable_spectral_shaping": False,
    "enable_temporal_dynamics": False,
    "enable_glottal_drive": False,
    "enable_breathiness": False,
    "enable_tremor": False,
}


def measure(audio: np.ndarray, sr: int) -> dict:
    f0, voiced, _ = librosa.pyin(audio, fmin=60, fmax=400, sr=sr, frame_length=2048, hop_length=512)
    voiced_f0 = f0[np.isfinite(f0)]
    rms = float(np.sqrt(np.mean(audio**2))) if len(audio) else 0.0
    p10, p90 = np.percentile(voiced_f0, [10, 90]) if len(voiced_f0) else (0.0, 0.0)
    return {
        "duration_seconds": round(len(audio) / sr, 3),
        "peak": round(float(np.max(np.abs(audio))), 4) if len(audio) else 0.0,
        "rms_db": round(20 * np.log10(max(rms, 1e-8)), 2),
        "f0_median_hz": round(float(np.median(voiced_f0)), 2) if len(voiced_f0) else 0.0,
        "f0_std_hz": round(float(np.std(voiced_f0)), 2) if len(voiced_f0) else 0.0,
        "f0_p10_p90_semitones": round(float(12 * np.log2(max(p90, 1) / max(p10, 1))), 2) if len(voiced_f0) else 0.0,
        "voiced_ratio": round(float(np.mean(voiced)), 3),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((CONFIG_DIR / "config.json").read_text(encoding="utf-8"))
    synth = CalibratedSynthesizer(cfg, CHECKPOINT)
    conditions = [
        {"emotion": "angry", "strength": 1.0, "cfg_scale": scale} for scale in (1.3, 1.5, 1.7, 2.1)
    ] + [
        {"emotion": "surprise", "strength": 1.0, "cfg_scale": scale} for scale in (1.25, 1.5, 1.7)
    ]
    report_path = OUTPUT_DIR / "iteration_3_report.json"
    records = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else []
    completed = {row["condition"] for row in records}
    # Record the known upper-bound failure from the first pass rather than hiding it.
    failed_name = "angry_cfg2.10_no_dsp"
    if failed_name not in completed:
        records.append({
            "condition": failed_name,
            "emotion": "angry",
            "strength": 1.0,
            "cfg_scale": 2.1,
            "status": "no_eos",
            "failure": "Reached frame cap after retry depth; no audio accepted.",
        })
        report_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    for index, case in enumerate(conditions, start=1):
        name = f"{case['emotion']}_cfg{case['cfg_scale']:.2f}_no_dsp"
        if name in completed:
            continue
        try:
            audio, trace = synth.clip_calibrated(
                TEXT,
                VOICE,
                emotion=case["emotion"],
                strength=case["strength"],
                seed=42,
                cfg_scale=case["cfg_scale"],
                use_contextual_punctuation=False,
                use_energy_envelope=False,
                prosody_options=NO_POST_DSP,
            )
        except RuntimeError as exc:
            record = {"condition": name, **case, "status": "synthesis_failed", "failure": str(exc)}
            records.append(record)
            completed.add(name)
            report_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[{index}/{len(conditions)}] {name}: FAILED ({exc})", flush=True)
            continue
        wav = OUTPUT_DIR / f"{name}.wav"
        sf.write(wav, audio, synth.sample_rate)
        record = {
            "condition": name,
            **case,
            "post_dsp": NO_POST_DSP,
            "text": TEXT,
            "voice": VOICE,
            "sample_rate": synth.sample_rate,
            "acoustics": measure(audio, synth.sample_rate),
            "trace": trace,
            "wav": str(wav),
        }
        records.append(record)
        completed.add(name)
        report_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"[{index}/{len(conditions)}] {name}: F0std={record['acoustics']['f0_std_hz']} Hz, "
            f"range={record['acoustics']['f0_p10_p90_semitones']} st, RMS={record['acoustics']['rms_db']} dB, EOS={trace.get('eos_hit')}",
            flush=True,
        )
    print(f"Saved report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
