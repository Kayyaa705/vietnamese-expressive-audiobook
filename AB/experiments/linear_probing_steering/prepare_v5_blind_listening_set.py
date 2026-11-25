"""Create anonymous A-I copies for unbiased listening feedback."""
from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

SWEEP_DIR = Path(r"E:\KLTN\AB\experiments\linear_probing_steering\artifacts\v5_emotion_expression_sweep_20261120")
REPORT = SWEEP_DIR / "sweep_report.json"
BLIND_DIR = SWEEP_DIR / "blind_listening"


def main() -> None:
    records = json.loads(REPORT.read_text(encoding="utf-8"))
    random.Random(20261120).shuffle(records)
    BLIND_DIR.mkdir(parents=True, exist_ok=True)
    mapping = []
    for index, record in enumerate(records):
        alias = f"clip_{chr(ord('A') + index)}.wav"
        shutil.copy2(record["wav"], BLIND_DIR / alias)
        mapping.append({"clip": alias, "condition": record["condition"], "emotion": record["emotion"], "strength": record["strength"]})
    (SWEEP_DIR / "blind_mapping.json").write_text(
        json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Prepared {len(mapping)} anonymous WAVs in {BLIND_DIR}")
    for row in mapping:
        print(f"{row['clip']}: {row['condition']}")


if __name__ == "__main__":
    main()
