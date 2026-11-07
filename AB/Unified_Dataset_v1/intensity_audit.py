"""Describe native intensity and robust low/median/high prosody anchors on train only.

These are diagnostic energy/duration summaries, not perceived Vietnamese
intensity labels or automatic three-level calibration for generated speech.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "manifest_prepared.csv"
OUTPUT = ROOT / "intensity_train_audit.json"


def distribution(values: pd.Series) -> dict:
    values = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"n": 0}
    low, high = np.quantile(values, [0.05, 0.95])
    trimmed = values[(values >= low) & (values <= high)]
    if not len(trimmed):
        trimmed = values
    q10, median, q90 = np.quantile(trimmed, [0.10, 0.50, 0.90])
    return {"n": len(values), "trimmed_n": len(trimmed),
            "low_q10": round(float(q10), 7), "median_q50": round(float(median), 7),
            "high_q90": round(float(q90), 7)}


def main():
    frame = pd.read_csv(INPUT, dtype=str, keep_default_na=False,
                        usecols=["split", "preprocess_status", "language", "source_dataset",
                                 "emotion", "gender", "intensity_level", "intensity_source",
                                 "qc_rms", "qc_duration_s", "qc_warnings"])
    frame = frame[frame.split.eq("train") & frame.preprocess_status.eq("ready")
                  & frame.language.eq("en") & frame.emotion.ne("neutral")
                  & ~frame.qc_warnings.str.contains("clipping_over_1pct", regex=False)]
    native = frame[frame.intensity_source.isin(["CREMA-D_filename", "RAVDESS_filename"])]
    rows = []
    for (source, emotion, gender, level), group in native.groupby(
            ["source_dataset", "emotion", "gender", "intensity_level"], sort=True):
        rows.append({"source_dataset": source, "emotion": emotion, "gender": gender,
                     "native_level": level, "rms": distribution(group.qc_rms),
                     "duration_s": distribution(group.qc_duration_s)})
    report = {
        "scope": "English train, source-native labels and unclipped audio only; no validation/test fit",
        "native_labeled_rows": len(native),
        "three_control_values_for_future_pilot": {"mild": 0.25, "medium": 0.55, "strong": 1.0},
        "controls_calibrated_by_human": False,
        "low_median_high_definition": "q10/q50/q90 after 5–95% trimming, descriptive only",
        "warning": "RMS/duration do not measure perceived emotion. CREMA-D and RAVDESS scales remain separate; no Vietnamese emotion labels are inferred.",
        "groups": rows,
    }
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {OUTPUT}: {len(rows)} groups, {len(native)} native-labeled train rows")


if __name__ == "__main__":
    main()
