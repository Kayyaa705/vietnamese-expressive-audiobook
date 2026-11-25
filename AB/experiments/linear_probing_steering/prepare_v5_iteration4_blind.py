"""Anonymize iteration 4 with reproducible ordering for independent listening."""
from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

BASE = Path(r"E:\KLTN\AB\experiments\linear_probing_steering\artifacts\v5_emotion_expression_sweep_20261120\iteration_4_semantic_congruence")
OUT = BASE / "blind_listening"
SAMPLES = [
    "angry_neutral",
    "angry_v5_emotional",
    "surprise_neutral",
    "surprise_v5_emotional",
]


def main() -> None:
    shuffled = list(SAMPLES)
    random.Random(20261123).shuffle(shuffled)
    OUT.mkdir(parents=True, exist_ok=True)
    mapping = []
    for i, condition in enumerate(shuffled):
        alias = f"clip_{chr(ord('A') + i)}.wav"
        shutil.copy2(BASE / f"{condition}.wav", OUT / alias)
        mapping.append({"clip": alias, "condition": condition})
    (BASE / "blind_mapping.json").write_text(
        json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(mapping, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
