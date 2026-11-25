"""Generate matched V5 emotional controls with gentle temporal/EQ shaping."""
from __future__ import annotations

import json
import random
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
OUTPUT_DIR = ROOT / "experiments" / "linear_probing_steering" / "artifacts" / "v5_emotion_expression_sweep_20261120" / "iteration_6_temporal_eq"
REPORT = OUTPUT_DIR / "iteration_6_report.json"
VOICE = "Minh Quân"
SEED = 42

CASES = [
    {
        "key": "surprise",
        "emotion": "surprise",
        "strength": 0.65,
        "text": "Trời ơi, sao đèn trong nhà vẫn sáng thế này? Ai đang ở bên trong vậy?!",
    },
    {
        "key": "angry",
        "emotion": "angry",
        "strength": 0.65,
        "text": "Tôi đã nói bao nhiêu lần rồi! Đừng tự ý mở cửa khi tôi chưa cho phép!",
    },
]

NO_DSP = {
    "enable_pitch_shift": False,
    "enable_spectral_shaping": False,
    "enable_temporal_dynamics": False,
    "enable_glottal_drive": False,
    "enable_breathiness": False,
    "enable_tremor": False,
}

GENTLE_TEMPORAL_EQ = {
    "enable_pitch_shift": False,
    "enable_spectral_shaping": True,
    "enable_temporal_dynamics": True,
    "enable_glottal_drive": False,
    "enable_breathiness": False,
    "enable_tremor": False,
}


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((CONFIG_DIR / "config.json").read_text(encoding="utf-8"))
    synth = CalibratedSynthesizer(cfg, CHECKPOINT)
    records = json.loads(REPORT.read_text(encoding="utf-8")) if REPORT.exists() else []
    done = {row["condition"] for row in records}

    jobs = []
    for case in CASES:
        common = {"cfg_scale": 1.0, "gain": 1.0, "temperature": 0.4}
        jobs.append({
            "condition": f"{case['key']}_neutral",
            **case,
            "emotion": "neutral",
            "strength": 0.0,
            **common,
            "prosody_options": NO_DSP,
        })
        jobs.append({
            "condition": f"{case['key']}_v5_gentle_temporal_eq",
            **case,
            **common,
            "prosody_options": GENTLE_TEMPORAL_EQ,
        })

    for i, job in enumerate(jobs, start=1):
        name = job["condition"]
        if name in done:
            continue
        audio, trace = synth.clip_calibrated(
            job["text"], VOICE,
            emotion=job["emotion"],
            strength=job["strength"],
            seed=SEED,
            cfg_scale=job["cfg_scale"],
            gain=job["gain"],
            temperature=job["temperature"],
            use_contextual_punctuation=False,
            use_energy_envelope=False,
            prosody_options=job["prosody_options"],
        )
        wav = OUTPUT_DIR / f"{name}.wav"
        sf.write(wav, audio, synth.sample_rate)
        record = {
            "condition": name,
            "emotion": job["emotion"],
            "strength": job["strength"],
            "cfg_scale": job["cfg_scale"],
            "gain": job["gain"],
            "temperature": job["temperature"],
            "text": job["text"],
            "voice": VOICE,
            "seed": SEED,
            "contextual_punctuation": False,
            "post_dsp": job["prosody_options"],
            "sample_rate": synth.sample_rate,
            "duration_seconds": round(len(audio) / synth.sample_rate, 3),
            "peak": round(float(np.max(np.abs(audio))), 4) if len(audio) else 0.0,
            "rms_db": round(20 * np.log10(max(float(np.sqrt(np.mean(audio ** 2))), 1e-8)), 2),
            "trace": trace,
            "wav": str(wav),
        }
        records.append(record)
        REPORT.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        done.add(name)
        print(f"[{i}/{len(jobs)}] {name}: {record['duration_seconds']}s, EOS={trace.get('eos_hit')}", flush=True)

    # Blind aliases are independently shuffled and the key stays local.
    blind_dir = OUTPUT_DIR / "blind_listening"
    blind_dir.mkdir(parents=True, exist_ok=True)
    shuffled = [row["condition"] for row in records if row["condition"] in {j["condition"] for j in jobs}]
    random.Random(20261125).shuffle(shuffled)
    mapping = []
    import shutil
    for i, condition in enumerate(shuffled):
        alias = f"clip_{chr(ord('A') + i)}.wav"
        shutil.copy2(OUTPUT_DIR / f"{condition}.wav", blind_dir / alias)
        mapping.append({"clip": alias, "condition": condition})
    (OUTPUT_DIR / "blind_mapping.json").write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved report: {REPORT}", flush=True)
    print(f"Saved blind mapping: {OUTPUT_DIR / 'blind_mapping.json'}", flush=True)


if __name__ == "__main__":
    main()
