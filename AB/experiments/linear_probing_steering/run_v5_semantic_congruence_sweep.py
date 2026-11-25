"""Compare V5 emotion conditioning on emotionally congruent Vietnamese lines.

Each emotional render is paired with a neutral render of the exact same text,
voice, seed, and acoustic post-processing settings. This isolates the emotion
condition while avoiding a semantically neutral sentence that gives the model
little reason to produce an expressive contour.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(r"E:\KLTN\AB")
CODE_DIR = ROOT / "Unified_Dataset_v1"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from v4_calibrated_inference import CalibratedSynthesizer


CONFIG_DIR = ROOT / "Output_adversarial_pilot_20261022"
CHECKPOINT = CONFIG_DIR / "conditioner" / "pilot_adversarial_temporal" / "best.pt"
OUTPUT_DIR = ROOT / "experiments" / "linear_probing_steering" / "artifacts" / "v5_emotion_expression_sweep_20261120" / "iteration_5_corrected_pairs"
VOICE = "Minh Quân"
CASES = [
    {
        "key": "angry",
        "emotion": "angry",
        "cfg_scale": 1.3,
        "text": "Tôi đã nói bao nhiêu lần rồi! Đừng tự ý mở cửa khi tôi chưa cho phép!",
    },
    {
        "key": "surprise",
        "emotion": "surprise",
        "cfg_scale": 1.25,
        "text": "Trời ơi, sao đèn trong nhà vẫn sáng thế này? Ai đang ở bên trong vậy?!",
    },
]
NO_POST_DSP = {
    "enable_pitch_shift": False,
    "enable_spectral_shaping": False,
    "enable_temporal_dynamics": False,
    "enable_glottal_drive": False,
    "enable_breathiness": False,
    "enable_tremor": False,
}


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((CONFIG_DIR / "config.json").read_text(encoding="utf-8"))
    synth = CalibratedSynthesizer(cfg, CHECKPOINT)
    report_path = OUTPUT_DIR / "iteration_4_report.json"
    records = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else []
    completed = {row["condition"] for row in records}
    conditions = []
    for case in CASES:
        conditions.extend([
            {"condition": f"{case['key']}_neutral", **case, "emotion": "neutral", "contextual_punctuation": False, "cfg_scale": 1.0},
            {"condition": f"{case['key']}_v5_emotional", **case, "contextual_punctuation": True},
        ])

    for index, case in enumerate(conditions, start=1):
        name = case["condition"]
        if name in completed:
            continue
        audio, trace = synth.clip_calibrated(
            case["text"], VOICE,
            emotion=case["emotion"],
            strength=1.0,
            seed=42,
            cfg_scale=case["cfg_scale"],
            use_contextual_punctuation=case["contextual_punctuation"],
            use_energy_envelope=False,
            prosody_options=NO_POST_DSP,
        )
        wav = OUTPUT_DIR / f"{name}.wav"
        sf.write(wav, audio, synth.sample_rate)
        record = {
            "condition": name,
            "emotion": case["emotion"],
            "strength": 1.0,
            "cfg_scale": case["cfg_scale"],
            "text": case["text"],
            "voice": VOICE,
            "seed": 42,
            "contextual_punctuation": case["contextual_punctuation"],
            "post_dsp": NO_POST_DSP,
            "sample_rate": synth.sample_rate,
            "duration_seconds": round(len(audio) / synth.sample_rate, 3),
            "peak": round(float(np.max(np.abs(audio))), 4) if len(audio) else 0.0,
            "rms_db": round(20 * np.log10(max(float(np.sqrt(np.mean(audio ** 2))), 1e-8)), 2),
            "trace": trace,
            "wav": str(wav),
        }
        records.append(record)
        report_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        completed.add(name)
        print(f"[{index}/{len(conditions)}] {name}: {record['duration_seconds']}s, EOS={trace.get('eos_hit')}", flush=True)
    print(f"Saved report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
