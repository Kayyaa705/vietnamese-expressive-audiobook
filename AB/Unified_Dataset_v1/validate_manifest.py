"""Validate unified manifest semantics and decode one audio example per corpus."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from audio_loader import load_audio_24k


ROOT = Path(__file__).resolve().parent
df = pd.read_csv(ROOT / "manifest.csv", dtype=str, keep_default_na=False)
report = json.loads((ROOT / "report.json").read_text(encoding="utf-8"))

assert len(df) == report["total_rows"]
assert df.sample_id.is_unique
assert set(df.language) == {"en", "vi"}
assert set(df.split) == {"train", "val", "test"}
assert df.groupby("speaker_id").split.nunique().max() == 1
assert not df[df.source_dataset == "CREMA-D"].gender.eq("unknown").any()
assert df[df.source_dataset == "CREMA-D"].age_years.ne("").all()
assert df[df.source_dataset == "CREMA-D"].gender_source.eq(
    "official_CREMA-D_VideoDemographics").all()
assert df[df.source_dataset == "RAVDESS"].text.ne("").all()
assert df[df.source_dataset == "TESS"].text.ne("").all()
assert set(df[df.source_dataset == "TESS"].age_years) == {"26", "64"}
assert df[df.language == "vi"].emotion.eq("unknown").all()
assert df[df.language == "vi"].use_emotion_training.eq("0").all()
assert df[df.language == "vi"].intensity_level.eq("unknown").all()
assert df[df.language == "en"].emotion.ne("unknown").all()
assert df[df.language == "en"].use_emotion_training.eq("1").all()
assert df[df.intensity_source == "CREMA-D_unspecified"].intensity_level.eq("unknown").all()
assert df["valence"].eq("").all() and df["arousal"].eq("").all()
assert df["dominance"].eq("").all()
assert (df[df.language == "en"].audio_path.map(lambda p: Path(p).is_file())).all()
assert (df[df.language == "vi"].arrow_shard.map(lambda p: Path(p).is_file())).all()

decoded = {}
for dataset, group in df.groupby("source_dataset", sort=True):
    row = group.iloc[0].to_dict()
    audio, rate = load_audio_24k(row)
    assert rate == 24000 and audio.ndim == 1 and audio.size > 0
    assert np.isfinite(audio).all()
    decoded[dataset] = {"seconds": round(len(audio) / rate, 3),
                        "peak": round(float(np.max(np.abs(audio))), 4)}

print(json.dumps({
    "rows": len(df),
    "datasets": df.source_dataset.value_counts().to_dict(),
    "language": df.language.value_counts().to_dict(),
    "gender": df.gender.value_counts().to_dict(),
    "speaker_disjoint": True,
    "english_text_rows": int((df.language.eq("en") & df.text.ne("")).sum()),
    "native_non_neutral_intensity_rows": int((df.intensity_rank_native.ne("")
                                               & df.emotion.ne("neutral")).sum()),
    "decoded_examples": decoded,
    "vi_info_count_difference": report["vietnamese_metadata_count_difference"],
}, indent=2, ensure_ascii=False))
