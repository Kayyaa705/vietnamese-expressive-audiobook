"""Package the iteration-2 finalists under anonymous filenames."""
from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

BASE = Path(r"E:\KLTN\AB\experiments\linear_probing_steering\artifacts\v5_emotion_expression_sweep_20261120")
ITERATION = BASE / "iteration_2"
OUT = ITERATION / "blind_listening"
SAMPLES = [
    ("baseline", BASE / "baseline.wav", "neutral", 0.0),
    ("angry_context", ITERATION / "angry_s1.0_context_no_pitch.wav", "angry", 1.0),
    ("surprise_context", ITERATION / "surprise_s0.9_context_no_pitch.wav", "surprise", 0.9),
]


def main() -> None:
    shuffled = list(SAMPLES)
    random.Random(20261121).shuffle(shuffled)
    OUT.mkdir(parents=True, exist_ok=True)
    mapping = []
    for i, (name, source, emotion, strength) in enumerate(shuffled):
        alias = f"clip_{chr(ord('A') + i)}.wav"
        shutil.copy2(source, OUT / alias)
        mapping.append({"clip": alias, "condition": name, "emotion": emotion, "strength": strength})
    (ITERATION / "blind_mapping.json").write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(mapping, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
