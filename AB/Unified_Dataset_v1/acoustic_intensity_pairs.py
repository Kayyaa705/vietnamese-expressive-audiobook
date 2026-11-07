"""Prepare native-annotation ordinal pairs without training or new labels.

Pairs hold corpus, actor, emotion, utterance and (RAVDESS) repetition constant.
Native requested intensity order is NOT a human-perceived intensity annotation.
"""
from __future__ import annotations
import csv
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

VERSION = "native-intensity-train-pairs-v1-20261006"
FEATURES = (
    "acoustic_status", "acoustic_f0_hz_median", "acoustic_f0_iqr_semitones",
    "acoustic_voiced_fraction", "acoustic_voiced_active_fraction",
    "acoustic_energy_all_dbfs", "acoustic_active_energy_rms_dbfs",
    "acoustic_active_energy_dbfs_median", "acoustic_relative_pitch_semitones",
    "acoustic_relative_energy_db", "acoustic_baseline_kind",
    "acoustic_normalization_status", "acoustic_quality_warnings", "acoustic_track_path",
    "acoustic_source_signature",
)


def _records(frame):
    if frame is None:
        return []
    if isinstance(frame, (str, Path)):
        with Path(frame).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    if hasattr(frame, "to_dict"):
        return frame.to_dict("records")
    return [dict(row) for row in frame]


def _text(value):
    # Pandas can represent absent CSV labels as float NaN.
    return "" if value is None or str(value) == "nan" else str(value).strip()


def _rank(row):
    source = _text(row.get("source_dataset"))
    raw = _text(row.get("intensity_raw"))
    level = _text(row.get("intensity_level"))
    try:
        rank = int(float(_text(row.get("intensity_rank_native"))))
        scale = int(float(_text(row.get("intensity_scale_native"))))
    except (ValueError, OverflowError):
        return None
    if source == "CREMA-D":
        mapping = {"LO": (1, "mild"), "MD": (2, "medium"), "HI": (3, "strong")}
        if mapping.get(raw) == (rank, level) and scale == 3 and _text(row.get("intensity_source")) == "CREMA-D_filename":
            return rank
    if source == "RAVDESS":
        mapping = {"normal": (1, "normal"), "strong": (2, "strong")}
        if mapping.get(raw) == (rank, level) and scale == 2 and _text(row.get("intensity_source")) == "RAVDESS_filename":
            return rank
    return None


def _repetition(row):
    if _text(row.get("source_dataset")) != "RAVDESS":
        return "single_or_sorted_occurrence", "sorted_occurrence_within_each_native_level"
    # audio_path is the available original filename; source_sample_id may be a
    # content hash. Parse either only if it matches the official seven fields.
    for candidate in (row.get("audio_path"), row.get("source_sample_id")):
        name = re.split(r"[\\/]", _text(candidate))[-1]
        matched = re.fullmatch(r"(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})(?:\.wav)?", name, re.IGNORECASE)
        if matched:
            fields = matched.groups()
            return fields[5], "official_RAVDESS_filename_same_repetition"
    return "unidentified", "unidentified_repetition_sorted_occurrence_within_each_native_level"


def _atomic_csv(path, rows, fields):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fields, extrasaction="raise")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def build_native_pairs(manifest_frame, acoustic_frame, out_dir):
    """Write native_intensity_pairs.csv and summary JSON, return compact summary.

    Inputs may be DataFrames, CSV paths, or sequences of row dictionaries.
    Missing/failed acoustic features remain explicit; eligible native pairs are
    retained. No main-manifest/audio/checkpoint or training configuration edit.
    """
    manifest = _records(manifest_frame)
    acoustic = _records(acoustic_frame)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = [_text(r.get("sample_id")) for r in manifest]
    if not all(ids) or len(set(ids)) != len(ids):
        raise ValueError("Manifest sample_id must be unique and nonempty")
    feature_by_id = {}
    for row in acoustic:
        sid = _text(row.get("sample_id"))
        if sid in feature_by_id:
            raise ValueError("Acoustic sample_id must be unique")
        feature_by_id[sid] = row
    groups = defaultdict(lambda: defaultdict(list))
    excluded = Counter()
    eligible = 0
    for row in manifest:
        if _text(row.get("language")) != "en":
            excluded["not_english"] += 1
            continue
        if _text(row.get("split")) != "train":
            excluded["not_train"] += 1
            continue
        if _text(row.get("use_emotion_training")) not in ("1", "1.0", "True", "true"):
            excluded["not_emotion_training_eligible"] += 1
            continue
        if _text(row.get("source_dataset")) not in ("CREMA-D", "RAVDESS"):
            excluded["no_supported_native_intensity_scale"] += 1
            continue
        if _text(row.get("emotion")) in ("", "unknown", "neutral", "calm"):
            excluded["neutral_or_unknown_emotion"] += 1
            continue
        rank = _rank(row)
        if rank is None:
            excluded["unknown_or_inconsistent_native_intensity"] += 1
            continue
        if not _text(row.get("content_key")) or not _text(row.get("speaker_id")):
            excluded["missing_actor_or_content_key"] += 1
            continue
        repetition, policy = _repetition(row)
        key = (_text(row.get("source_dataset")), _text(row.get("speaker_id")),
               _text(row.get("emotion")), _text(row.get("content_key")),
               _text(row.get("gender")), _text(row.get("intensity_scale_native")),
               _text(row.get("intensity_source")), repetition, policy)
        groups[key][rank].append(row)
        eligible += 1
    pairs = []
    paired_ids = set()
    feature_status = Counter()
    for key, levels in sorted(groups.items()):
        source, speaker, emotion, content, gender, scale, intensity_source, repetition, policy = key
        ordered = sorted(levels)
        for lower_i, lower_rank in enumerate(ordered):
            for higher_rank in ordered[lower_i + 1:]:
                # Reproducible one-to-one occurrence matching, no Cartesian
                # cross-repetition pairs or arbitrary cross-content matching.
                low = sorted(levels[lower_rank], key=lambda r: (_text(r.get("audio_path")), _text(r.get("sample_id"))))
                high = sorted(levels[higher_rank], key=lambda r: (_text(r.get("audio_path")), _text(r.get("sample_id"))))
                for occurrence, (a, b) in enumerate(zip(low, high), 1):
                    aid, bid = _text(a["sample_id"]), _text(b["sample_id"])
                    pair_id = hashlib.sha256((aid + "\u241f" + bid).encode()).hexdigest()[:24]
                    record = {"pair_id": pair_id, "source_dataset": source, "speaker_id": speaker,
                              "emotion": emotion, "content_key": content, "gender": gender,
                              "split": "train", "language": "en", "lower_sample_id": aid,
                              "higher_sample_id": bid, "lower_intensity_level": _text(a.get("intensity_level")),
                              "higher_intensity_level": _text(b.get("intensity_level")),
                              "lower_intensity_raw": _text(a.get("intensity_raw")),
                              "higher_intensity_raw": _text(b.get("intensity_raw")),
                              "lower_native_rank": lower_rank, "higher_native_rank": higher_rank,
                              "native_scale": scale, "intensity_source": intensity_source,
                              "repetition": repetition, "occurrence_pair_index": occurrence,
                              "pairing_policy": policy, "ordinal_direction": "native_lower_requested_than_higher",
                              "label_provenance": "original_corpus_native_requested_intensity_NOT_human_perceived",
                              "perceived_intensity_order_verified": False}
                    for side, sid in (("lower", aid), ("higher", bid)):
                        feat = feature_by_id.get(sid)
                        status = "missing" if feat is None else ("available" if _text(feat.get("acoustic_status")) == "ok" else "failed_or_unprocessed")
                        record[side + "_feature_join_status"] = status
                        for field in FEATURES:
                            record[side + "_" + field] = _text(feat.get(field)) if feat is not None else ""
                    available = record["lower_feature_join_status"] == record["higher_feature_join_status"] == "available"
                    record["both_acoustic_features_available"] = available
                    feature_status["available_both" if available else "missing_or_failed_features"] += 1
                    paired_ids.update((aid, bid))
                    pairs.append(record)
    # Stable headers even if a user's selected subset contains no native pairs.
    base = ("pair_id", "source_dataset", "speaker_id", "emotion", "content_key", "gender", "split", "language",
            "lower_sample_id", "higher_sample_id", "lower_intensity_level", "higher_intensity_level", "lower_intensity_raw", "higher_intensity_raw",
            "lower_native_rank", "higher_native_rank", "native_scale", "intensity_source", "repetition", "occurrence_pair_index", "pairing_policy",
            "ordinal_direction", "label_provenance", "perceived_intensity_order_verified", "lower_feature_join_status", "higher_feature_join_status",
            "both_acoustic_features_available")
    fields = [*base, *[side + "_" + field for side in ("lower", "higher") for field in FEATURES]]
    _atomic_csv(out_dir / "native_intensity_pairs.csv", pairs, fields)
    summary = {"version": VERSION, "manifest_input_rows": len(manifest), "acoustic_input_rows": len(acoustic),
               "native_train_eligible_clips": eligible, "paired_unique_clips": len(paired_ids),
               "eligible_clips_without_native_pair": eligible - len(paired_ids), "native_pairs": len(pairs),
               "pairs_by_dataset": dict(Counter(p["source_dataset"] for p in pairs)),
               "pairs_by_emotion": dict(Counter(p["emotion"] for p in pairs)),
               "feature_join_status": dict(feature_status), "excluded_rows_by_reason": dict(excluded),
               "output": str(out_dir.resolve()), "training_started": False, "existing_labels_modified": False,
               "limitations": ["Native requested intensity order is not human-perceived intensity ground truth",
                               "No mild/medium/strong labels invented for ESD, TESS, SAVEE or unknown clips",
                               "No pairing across corpus, actor, emotion, content, split or native scale",
                               "Unknown repetitions use deterministic one-to-one occurrences, marked explicitly",
                               "Missing/failed acoustic features do not silently remove a native pair",
                               "No new head, rank loss, FiLM mapping or retraining enabled"]}
    temp = out_dir / "native_intensity_pairs_summary.json.tmp"
    temp.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temp, out_dir / "native_intensity_pairs_summary.json")
    return summary
