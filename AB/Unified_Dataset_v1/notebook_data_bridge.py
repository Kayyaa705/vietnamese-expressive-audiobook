"""Load the QC-prepared manifest into task-separated notebook dataframes.

This bridge keeps the older English dataframe field names for CLAP/VIB while
preserving source labels and never presenting Vietnamese audio as emotional GT.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PREPARED = HERE / "manifest_prepared.csv"
REPORT = HERE / "preprocess_report.json"
EMOTIONS = ("neutral", "happy", "sad", "angry", "fear", "disgust", "surprise")


def load_prepared_manifest(path: str | Path = PREPARED,
                           report_path: str | Path = REPORT):
    path = Path(path)
    report_path = Path(report_path)
    if not path.is_file() or not report_path.is_file():
        raise FileNotFoundError(
            "Chưa có manifest_prepared.csv/preprocess_report.json. "
            "Chạy preprocess_dataset.py trên toàn bộ dữ liệu trước Cell 05."
        )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    cols = [
        "sample_id", "source_sample_id", "source_dataset", "language", "split",
        "speaker_id", "gender", "gender_source", "age_years", "age_group",
        "emotion", "emotion_id", "emotion_source", "intensity_raw",
        "intensity_level", "intensity_rank_native", "intensity_scale_native",
        "intensity_source", "text", "text_normalized", "text_source",
        "phonemized_text", "content_key", "storage_kind", "audio_path",
        "arrow_shard", "arrow_row", "duration_s", "sample_rate_hz",
        "target_sample_rate_hz", "target_channels",
        "audio_hash", "qc_audio_hash", "qc_duration_s", "qc_sample_rate_hz",
        "qc_warnings", "preprocess_status", "preprocess_reason",
        "tts_exclusion_reason",
        "use_emotion_training", "use_tts_training",
    ]
    data = pd.read_csv(path, usecols=cols, dtype=str, keep_default_na=False)
    if len(data) != report["input_rows"]:
        raise ValueError("Prepared manifest row count differs from preprocess report")
    if not data.sample_id.is_unique or not set(data.split) <= {"train", "val", "test"}:
        raise ValueError("Duplicate sample ID or invalid split")
    if data.groupby("speaker_id").split.nunique().max() != 1:
        raise ValueError("Speaker leakage between splits")
    if not data.loc[data.language.eq("vi"), "emotion"].eq("unknown").all():
        raise ValueError("Vietnamese rows must not have unverified emotion labels")
    if not data.loc[data.language.eq("vi"), "use_emotion_training"].eq("0").all():
        raise ValueError("Vietnamese rows must not be used as emotion ground truth")
    if data.loc[data.preprocess_status.ne("ready"), ["use_emotion_training", "use_tts_training"]].ne("0").any().any():
        raise ValueError("Excluded audio still selected for training")

    english = data.loc[data.language.eq("en") & data.use_emotion_training.eq("1")].copy()
    english = english.rename(columns={"source_dataset": "dataset", "audio_path": "path"})
    english["sample_id"] = english["source_sample_id"]  # Preserve V2 CLAP cache identity.
    english["emotion_id"] = english["emotion_id"].astype(int)
    if set(english.emotion) != set(EMOTIONS):
        raise ValueError("English emotion corpus does not cover all seven emotions")
    if english.sample_id.duplicated().any():
        raise ValueError("English source_sample_id collision")
    # A numerical legacy intensity is present only for native labels. The native
    # rank/scale/source remain available for correct cross-corpus analysis.
    english["intensity"] = np.nan
    intensity_map = {("CREMA-D", "mild"): 0.25,
                     ("CREMA-D", "medium"): 0.55,
                     ("CREMA-D", "strong"): 1.0}
    for (dataset, label), value in intensity_map.items():
        english.loc[english.dataset.eq(dataset) & english.intensity_level.eq(label), "intensity"] = value
    english.loc[english.emotion.eq("neutral"), "intensity"] = 0.0
    english["text"] = english["text_normalized"]
    english["duration"] = english["qc_duration_s"].astype(float)
    english["sample_rate"] = english["qc_sample_rate_hz"].astype(int)
    # File signature is needed only to find pre-existing CLAP embeddings. Use stat
    # rather than rereading WAV bytes; the manifest already contains the PCM hash.
    signatures = [Path(p).stat() for p in english.path]
    english["bytes"] = [s.st_size for s in signatures]
    english["mtime_ns"] = [s.st_mtime_ns for s in signatures]
    english = english.sort_values("sample_id").reset_index(drop=True)

    vietnamese = data.loc[data.language.eq("vi") & data.use_tts_training.eq("1"), [
        "sample_id", "source_dataset", "speaker_id", "gender", "split",
        "text_normalized", "phonemized_text", "arrow_shard", "arrow_row",
        "sample_rate_hz", "target_sample_rate_hz", "target_channels",
        "qc_duration_s", "qc_sample_rate_hz", "preprocess_status", "emotion",
    ]].copy().reset_index(drop=True)
    vietnamese["storage_kind"] = "arrow"
    if not vietnamese.emotion.eq("unknown").all():
        raise ValueError("Vietnamese anchor emotion labels were altered")
    fingerprint = hashlib.sha256(
        (report["prepared_manifest_sha256"] + str(len(english)) + str(len(vietnamese))
         + report["version"]).encode("utf-8")
    ).hexdigest()[:20]
    return english, vietnamese, report, fingerprint
