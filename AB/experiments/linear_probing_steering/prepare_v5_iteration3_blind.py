"""Create a blind listen trio for the best emotion-guidance candidates."""
from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

BASE = Path(r"E:\KLTN\AB\experiments\linear_probing_steering\artifacts\v5_emotion_expression_sweep_20261120")
CFG_DIR = BASE / "iteration_3_cfg"
OUT = CFG_DIR / "blind_listening"
SAMPLES = [
    ("baseline", BASE / "baseline.wav", "neutral", 0.0),
    ("angry_cfg1.70", CFG_DIR / "angry_cfg1.70_no_dsp.wav", "angry", 1.7),
    ("surprise_cfg1.25", CFG_DIR / "surprise_cfg1.25_no_dsp.wav", "surprise", 1.25),
]


def main() -> None:
    shuffled = list(SAMPLES)
    random.Random(20261122).shuffle(shuffled)
    OUT.mkdir(parents=True, exist_ok=True)
    mapping = []
    for i, (condition, source, emotion, scale) in enumerate(shuffled):
        alias = f"clip_{chr(ord('A') + i)}.wav"
        shutil.copy2(source, OUT / alias)
        mapping.append({"clip": alias, "condition": condition, "emotion": emotion, "cfg_scale": scale})
    (CFG_DIR / "blind_mapping.json").write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(mapping, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
