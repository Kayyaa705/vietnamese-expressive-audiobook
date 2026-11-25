"""Generate a small controlled listen set through the production v4 path."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import soundfile as sf

ROOT = Path(r"E:\KLTN\AB")
CODE_DIR = ROOT / "Unified_Dataset_v1"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from v4_calibrated_inference import CalibratedSynthesizer


CONFIG_DIR = ROOT / "Output_adversarial_pilot_20261022"
CHECKPOINT = CONFIG_DIR / "conditioner" / "pilot_adversarial_temporal" / "best.pt"
OUTPUT_DIR = ROOT / "experiments" / "linear_probing_steering" / "artifacts" / "current_v4_checkpoint_check"
TEXT = "Hôm nay tôi đi làm về khá muộn và thấy cửa nhà vẫn còn sáng đèn."
VOICE = "Minh Quân"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((CONFIG_DIR / "config.json").read_text(encoding="utf-8"))
    synth = CalibratedSynthesizer(cfg, CHECKPOINT)
    conditions = [
        ("baseline", "neutral", 0.0),
        ("angry_strength0.55", "angry", 0.55),
        ("surprise_strength0.55", "surprise", 0.55),
    ]
    records = []
    for name, emotion, strength in conditions:
        path = OUTPUT_DIR / f"{name}.wav"
        audio, trace = synth.clip_calibrated(
            TEXT,
            VOICE,
            emotion=emotion,
            strength=strength,
            seed=42,
            gain="auto",
            reference_mode="auto",
            use_contextual_punctuation=False,
            use_energy_envelope=True,
        )
        sf.write(path, audio, synth.sample_rate)
        records.append(
            {
                "condition": name,
                "emotion": emotion,
                "strength": strength,
                "text": TEXT,
                "voice": VOICE,
                "sample_rate": synth.sample_rate,
                "duration_seconds": len(audio) / synth.sample_rate,
                "trace": trace,
                "wav": str(path),
            }
        )
        print(
            f"{name}: duration={len(audio)/synth.sample_rate:.2f}s, "
            f"eos_hit={trace.get('eos_hit')}, "
            f"adapter_calls={trace.get('adapter_calls')}",
            flush=True,
        )
    report = OUTPUT_DIR / "generation_report.json"
    report.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved listen set: {OUTPUT_DIR}", flush=True)
    print(f"Saved generation report: {report}", flush=True)


if __name__ == "__main__":
    main()
