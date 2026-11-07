"""CPU-only, reproducible audits, seven-label plans and balanced sampling.

No audio, model, manifest or original checkpoint is modified by this module.
Codec plans retain the legacy schema so existing CUDA encoding can be reused.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import math
import os
import random
from pathlib import Path


EMOTIONS = ("neutral", "happy", "sad", "angry", "fear", "disgust", "surprise")
ACTIVE_EMOTIONS = EMOTIONS[1:]
SELECTION_VERSION = "v5-seven-label-source-gender-speaker-roundrobin-20261017-v1"
BALANCED_SAMPLER_VERSION = "v5-equal-maxclass-interleaved-with-coverage-20261017-v1"
# Identical to v4_data/v4_prosody; importing those modules would unnecessarily
# import torch during the pre-model data gate.
CODEC_PREPROCESSING = "v4-moss-fp32-whole-frame-pad-neutral-ref-v2"
CODEC_METHOD = "zero-pad-pcm-before-moss-encode-trim-expected-frames"
PROSODY_VERSION = "neutral-relative-yin-cuda-12p5-v1"


def _digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def _key(value):
    # Match v4_common.key exactly, including JSON's default ASCII escaping.
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:24]


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)
    if path.exists() and path.read_text(encoding="utf-8") == serialized:
        return
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(serialized, encoding="utf-8")
    os.replace(temporary, path)


def _load(cfg):
    path = Path(cfg["manifest"])
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"sample_id", "language", "emotion", "split", "speaker_id",
                    "source_dataset", "gender", "use_tts_training", "use_emotion_training",
                    "duration_s", "text_normalized", "text_source"}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing manifest columns: {sorted(missing)}")
        rows = list(reader)
    ids = [row["sample_id"] for row in rows]
    if any(not sample_id for sample_id in ids) or len(ids) != len(set(ids)):
        raise ValueError("Manifest sample IDs must be nonempty and unique")
    return rows


def _duration(row):
    try:
        value = float(row.get("qc_duration_s") or row["duration_s"])
    except (ValueError, TypeError, KeyError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def _tts_eligible(row):
    return (row["language"] == "en" and row["use_tts_training"] == "1"
            and bool(row.get("text_normalized", "").strip())
            and row.get("text_source") not in ("", "not_annotated")
            and row.get("preprocess_status", "ready") == "ready")


def _cross_split(rows, field, *, include_empty=False):
    groups = collections.defaultdict(set)
    for row in rows:
        value = row.get(field, "")
        if value or include_empty:
            groups[value].add(row["split"])
    return {value: sorted(splits) for value, splits in sorted(groups.items()) if len(splits) > 1}


def _quantile(ordered, probability):
    if not ordered:
        return None
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[min(lower + 1, len(ordered) - 1)] * fraction


def _duration_summary(rows):
    values = sorted(value for row in rows if (value := _duration(row)) is not None)
    return {"rows": len(rows), "valid_duration_rows": len(values),
            "invalid_duration_rows": len(rows) - len(values),
            "minimum_s": values[0] if values else None,
            "q10_s": _quantile(values, .1), "median_s": _quantile(values, .5),
            "q90_s": _quantile(values, .9), "maximum_s": values[-1] if values else None,
            "under_1_s": sum(value < 1 for value in values),
            "under_1p5_s": sum(value < 1.5 for value in values),
            "under_2_s": sum(value < 2 for value in values),
            "over_8_s": sum(value > 8 for value in values)}


def _group_counts(rows, fields):
    return [{**dict(zip(fields, group)), "rows": count}
            for group, count in sorted(collections.Counter(
                tuple(row.get(field, "") for field in fields) for row in rows).items())]


def audit(cfg):
    """Write a descriptive audit without changing splits, labels or the manifest.

    Content overlap is reported separately from audio/speaker leakage: source
    scripts are legitimately shared between different speakers. Empty content
    keys are counted separately rather than presented as matching transcripts.
    """
    rows = _load(cfg)
    english = [row for row in rows if row["language"] == "en"]
    vietnamese = [row for row in rows if row["language"] == "vi"]
    ready = [row for row in rows if _tts_eligible(row)]
    leakage = {field: _cross_split(english, field)
               for field in ("speaker_id", "audio_hash", "qc_audio_hash")}
    vi_speaker_leakage = _cross_split(vietnamese, "speaker_id")
    content = _cross_split(english, "content_key")
    with_blank = _cross_split(english, "content_key", include_empty=True)
    groups = collections.defaultdict(list)
    for row in english:
        groups[(row["split"], row["source_dataset"], row["emotion"])].append(row)
    report = {
        "version": SELECTION_VERSION, "manifest": str(Path(cfg["manifest"]).resolve()),
        "manifest_sha256": _digest(cfg["manifest"]), "total_rows": len(rows),
        "english_emotion_rows": len(english), "vietnamese_rows": len(vietnamese),
        "vietnamese_unknown_emotion_rows": sum(row["emotion"] == "unknown" for row in vietnamese),
        "vietnamese_labels_all_unknown": all(row["emotion"] == "unknown" for row in vietnamese),
        "english_tts_eligible": len(ready),
        "english_by_split_emotion": _group_counts(english, ("split", "emotion")),
        "tts_by_split_emotion": _group_counts(ready, ("split", "emotion")),
        "tts_by_split_source_emotion": _group_counts(ready, ("split", "source_dataset", "emotion")),
        "english_duration": _duration_summary(english),
        "tts_duration": _duration_summary(ready),
        "duration_by_split_source_class": [
            {"split": split, "source_dataset": source, "emotion": emotion, **_duration_summary(group)}
            for (split, source, emotion), group in sorted(groups.items())],
        "cross_split_leakage_counts": {field: len(found) for field, found in leakage.items()},
        "cross_split_leakage_groups": leakage,
        "vietnamese_cross_split_speaker_groups": vi_speaker_leakage,
        "content_overlap_nonempty_groups": len(content),
        "content_overlap_including_empty_groups": len(with_blank),
        "empty_content_rows": sum(not row.get("content_key") for row in english),
        "split_interpretation": "speaker-disjoint; shared source scripts are not a text-held-out test",
        "label_classes": list(EMOTIONS), "active_adapter_classes": list(ACTIVE_EMOTIONS),
        "neutral_policy": "seven-label representation; neutral is true adapter OFF, not a trained active class",
        "no_blanket_2_second_cutoff": True,
        "source_audio_modified": False, "source_manifest_modified": False,
    }
    report["data_gate_passed"] = (not any(leakage.values()) and not vi_speaker_leakage
                                  and report["vietnamese_labels_all_unknown"])
    _write_json(Path(cfg["output"]) / "data_audit.json", report)
    return report


def _stable_seed(seed, *parts):
    value = json.dumps([int(seed), *parts], sort_keys=True)
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "little")


def _hierarchical_order(rows, seed, split, emotion):
    """Rotate sources, then genders, then speakers without relying on CSV order."""
    emotion_position = EMOTIONS.index(emotion)
    buckets = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    for row in rows:
        buckets[row["source_dataset"]][row.get("gender", "unknown")][row["speaker_id"]].append(row)
    source_queues = {}
    for source, genders in sorted(buckets.items()):
        gender_queues = {}
        for gender, speakers in sorted(genders.items()):
            queues = []
            speaker_names = sorted(speakers)
            random.Random(_stable_seed(seed, split, source, gender, "speaker_order")).shuffle(speaker_names)
            # Small gates may have only one slot per source per emotion. Rotate
            # the first speaker/gender across labels as well as within a label.
            offset = emotion_position // max(1, len(genders)) % len(speaker_names)
            speaker_names = speaker_names[offset:] + speaker_names[:offset]
            for speaker in speaker_names:
                queue = sorted(speakers[speaker], key=lambda row: row["sample_id"])
                random.Random(_stable_seed(seed, split, source, gender, speaker, emotion)).shuffle(queue)
                queues.append(queue)
            gender_queues[gender] = _interleave(queues)
        names = sorted(gender_queues)
        random.Random(_stable_seed(seed, split, source, "gender_order")).shuffle(names)
        offset = emotion_position % len(names)
        names = names[offset:] + names[:offset]
        source_queues[source] = _interleave([gender_queues[name] for name in names])
    names = sorted(source_queues)
    random.Random(_stable_seed(seed, split, "source_order")).shuffle(names)
    offset = emotion_position % len(names)
    names = names[offset:] + names[:offset]
    return _interleave([source_queues[name] for name in names])


def _interleave(queues):
    return [queue[position] for position in range(max(map(len, queues), default=0))
            for queue in queues if position < len(queue)]


def _positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def prepare(cfg):
    """Create a seven-label pilot plan compatible with legacy CUDA encoding.

    Defaults: four TRAIN and two VAL targets per label (42 total). One fixed
    neutral enrollment is reserved per eligible speaker before target selection,
    and is always from that speaker's own split. Final TEST is never selected.
    """
    train_count = _positive_int(cfg.get("v5_train_per_class", 4), "v5_train_per_class")
    val_count = _positive_int(cfg.get("v5_val_per_class", 2), "v5_val_per_class")
    max_duration = float(cfg.get("v5_max_duration_s", 8.0))
    if not math.isfinite(max_duration) or max_duration <= 0:
        raise ValueError("v5_max_duration_s must be positive and finite")
    if cfg.get("v5_selection_version", SELECTION_VERSION) != SELECTION_VERSION:
        raise ValueError("Unsupported v5_selection_version")
    if cfg.get("balanced_sampler_version", BALANCED_SAMPLER_VERSION) != BALANCED_SAMPLER_VERSION:
        raise ValueError("Unsupported balanced_sampler_version")
    rows = _load(cfg)
    for language in ("en", "vi"):
        subset = [row for row in rows if row["language"] == language]
        if _cross_split(subset, "speaker_id"):
            raise ValueError(f"{language} speaker split leakage; do not resplit silently")
        if language == "en" and any(_cross_split(subset, field) for field in ("audio_hash", "qc_audio_hash")):
            raise ValueError("English audio split leakage")
    if any(row["emotion"] != "unknown" for row in rows if row["language"] == "vi"):
        raise ValueError("Vietnamese emotion must remain unknown without verified labels")
    eligible = [row for row in rows if _tts_eligible(row) and row["split"] in ("train", "val")
                and row["emotion"] in EMOTIONS and _duration(row) is not None
                and _duration(row) <= max_duration]
    for row in eligible:
        row["text_verified"] = True
        row["transcript_verification"] = "official_template_or_source_transcript"
    grouped = collections.defaultdict(list)
    for row in eligible:
        grouped[row["speaker_id"]].append(row)
    enrollments = {}
    missing_neutral = []
    for speaker, group in sorted(grouped.items()):
        neutral = [row for row in group if row["emotion"] == "neutral"]
        if not neutral:
            missing_neutral.append(speaker)
            continue
        # Prefer approximately four seconds, then deterministically break ties.
        enrollments[speaker] = min(neutral, key=lambda row: (abs(_duration(row) - 4), row["sample_id"]))
    anchor_ids = {row["sample_id"] for row in enrollments.values()}
    candidates = [row for row in eligible if row["speaker_id"] in enrollments and row["sample_id"] not in anchor_ids]
    selected = []
    for split, count in (("train", train_count), ("val", val_count)):
        for emotion in EMOTIONS:
            available = [row for row in candidates if row["split"] == split and row["emotion"] == emotion]
            if len(available) < count:
                raise ValueError(f"Need {count} eligible {split}/{emotion} targets after neutral reservation; found {len(available)}")
            selected.extend(_hierarchical_order(available, cfg.get("seed", 42), split, emotion)[:count])
    selected_ids = [row["sample_id"] for row in selected]
    if len(selected_ids) != len(set(selected_ids)) or set(selected_ids) & anchor_ids:
        raise AssertionError("Duplicate targets or target/enrollment leakage")
    used = {row["speaker_id"] for row in selected}
    enrollment = {speaker: enrollments[speaker] for speaker in sorted(used)}
    for row in selected:
        if enrollment[row["speaker_id"]]["split"] != row["split"]:
            raise AssertionError("Target/enrollment split mismatch")
    settings = {"version": SELECTION_VERSION, "balanced_sampler_version": BALANCED_SAMPLER_VERSION,
                "train_per_class": train_count, "val_per_class": val_count,
                "max_duration_s": max_duration, "min_duration_s": None,
                "seed": int(cfg.get("seed", 42)), "profile": "pilot",
                "label_classes": list(EMOTIONS), "active_adapter_classes": list(ACTIVE_EMOTIONS),
                "neutral_policy": "neutral target available for controls; adapter OFF, active training has six classes"}
    selection_report = {
        **settings, "total_targets": len(selected),
        "counts": _group_counts(selected, ("split", "emotion")),
        "by_split_source_gender": _group_counts(selected, ("split", "source_dataset", "gender")),
        "by_split_source_gender_speaker": _group_counts(selected, ("split", "source_dataset", "gender", "speaker_id")),
        "excluded_speakers_without_neutral": missing_neutral,
        "enrollment_count": len(enrollment), "target_enrollment_overlap": [],
        "final_test_selected": False, "original_splits_preserved": True,
        "source_gender_policy": "round robin source, gender, speaker; only available strata, no invented labels",
        "limitations": ["Source emotion coverage differs; balancing cannot add absent classes.",
                        "TESS has no original validation speaker.",
                        "Existing source scripts overlap splits; this is not text-held-out evidence."],
    }
    stamp = {"manifest": _digest(cfg["manifest"]), "codec": cfg["fingerprint"]["codec"],
             "speaker": cfg["fingerprint"].get("speaker_encoder.onnx"), "profile": "pilot",
             "ids": selected_ids, "anchors": {speaker: row["sample_id"] for speaker, row in enrollment.items()},
             "version": CODEC_PREPROCESSING, "encoder_method": CODEC_METHOD,
             "prosody_version": PROSODY_VERSION, "v5_selection": settings,
             "selection_config_signature": _key(settings)}
    plan = {"key": _key(stamp), "provenance": stamp, "rows": selected,
            "enrollments": enrollment, "selection_report": selection_report}
    # Canonicalize dictionaries so identical plans retain identical bytes.
    plan = json.loads(json.dumps(plan, sort_keys=True, ensure_ascii=False))
    root = Path(cfg["output"]) / "codec" / plan["key"]
    _write_json(root / "plan.json", plan)
    _write_json(root / "selection_report.json", selection_report)
    _write_json(Path(cfg["output"]) / "codec_plan_pilot.json", {"root": str(root), "key": plan["key"]})
    return root, plan


def balanced_order(rows, active_emotions, seed, epoch):
    """Return input-row indices with equal per-class exposure and full coverage.

    K equals the largest active class. Each class appears K times; shorter
    classes repeat only after every one of their original rows was included.
    Every contiguous block of len(active_emotions) indices contains one example
    of each active class. The neutral bypass is omitted when not active.
    """
    active = tuple(active_emotions)
    if not active or len(active) != len(set(active)) or any(emotion not in EMOTIONS for emotion in active):
        raise ValueError("active_emotions must be unique, known, nonempty labels")
    if type(epoch) is not int or epoch < 0:
        raise ValueError("epoch must be a nonnegative integer")
    groups = {emotion: [index for index, row in enumerate(rows) if row["emotion"] == emotion]
              for emotion in active}
    absent = [emotion for emotion, indices in groups.items() if not indices]
    if absent:
        raise ValueError(f"No rows for active emotions: {absent}")
    size = max(map(len, groups.values()))
    streams = {}
    for emotion, indices in groups.items():
        stream = []
        cycle = 0
        while len(stream) < size:
            shuffled = indices.copy()
            random.Random(_stable_seed(seed, BALANCED_SAMPLER_VERSION, epoch, emotion, cycle)).shuffle(shuffled)
            stream.extend(shuffled)
            cycle += 1
        streams[emotion] = stream[:size]
    order = []
    for position in range(size):
        names = list(active)
        random.Random(_stable_seed(seed, BALANCED_SAMPLER_VERSION, epoch, "class_order", position)).shuffle(names)
        order.extend(streams[emotion][position] for emotion in names)
    return order
