"""Strict matched speaker/content seven-label plans; CPU metadata and hashing only.

Targets come from an explicit proposal, not a new adaptive selection. TRAIN and
VAL remain speaker-disjoint, with both source scripts represented in every class.
"""
from __future__ import annotations
import collections
import csv
import hashlib
import json
import math
import os
from pathlib import Path

EMOTIONS = ("neutral", "happy", "sad", "angry", "fear", "disgust", "surprise")
ACTIVE_EMOTIONS = EMOTIONS[1:]
SELECTION_VERSION = "v6-ravdess-matched-two-speakers-two-scripts-seven-labels-20261017-v1"
CODEC_PREPROCESSING = "v4-moss-fp32-whole-frame-pad-neutral-ref-v2"
CODEC_METHOD = "zero-pad-pcm-before-moss-encode-trim-expected-frames"
PROSODY_VERSION = "neutral-relative-yin-cuda-12p5-v1"
DEFAULT_PROPOSAL = Path("E:/KLTN/tmp/emotion_v5_20261017/matched_ravdess_proposal.json")
SPEAKERS = {"RAVDESS:01": ("train", "male"), "RAVDESS:02": ("train", "female"),
            "RAVDESS:03": ("val", "male"), "RAVDESS:12": ("val", "female")}
TEXTS = {"1": "Kids are talking by the door.", "2": "Dogs are sitting by the door."}
NATIVE_EMOTION_CODES = {"neutral": "01", "happy": "03", "sad": "04", "angry": "05",
                        "fear": "06", "disgust": "07", "surprise": "08"}


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            value.update(block)
    return value.hexdigest()


def key(value):
    """Canonical form identical to legacy v4_common.key."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:24]


def save(path, value):
    path = Path(path)
    text = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
    if path.is_file() and path.read_text(encoding="utf-8") == text:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _validated(cfg):
    output = Path(cfg["output"]).resolve()
    legacy = (Path("E:/KLTN/AB/Output_research_v4p3_prosody"), Path("E:/KLTN/AB/Output_emotion7_20261017"))
    require(not any(output == root or root in output.parents for root in legacy), "Matched v6 needs a separate output directory")
    require(cfg.get("v6_selection_version", SELECTION_VERSION) == SELECTION_VERSION, "Unsupported matched selection version")
    manifest = Path(cfg["manifest"]).resolve()
    proposal_path = Path(cfg.get("v6_matched_proposal", DEFAULT_PROPOSAL)).resolve()
    proposal = read(proposal_path)
    require(proposal["status"] == "proposal_only_not_activated", "Expected the fixed inactive matched proposal")
    require(proposal["texts"] == TEXTS, "Matched canonical scripts differ")
    manifest_hash = digest(manifest)
    require(proposal["source_manifest_sha256"] == manifest_hash, "Proposal refers to another manifest")
    require(Path(proposal["source_manifest"]).resolve() == manifest, "Proposal manifest path differs")
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    ids = [row["sample_id"] for row in rows]
    require(len(ids) == len(set(ids)) and all(ids), "Manifest IDs must be unique and nonempty")
    by_id = {row["sample_id"]: row for row in rows}
    selected = proposal["training_rows"] + proposal["validation_options"]["val_4_per_class_both_shared_texts"]["rows"]
    require(len(selected) == 56, "Matched experiment needs exactly 56 targets")
    reference_choices = dict(proposal["train_neutral_enrollments"])
    reference_choices.update(proposal["validation_options"]["val_4_per_class_both_shared_texts"]["neutral_enrollments"])
    require(set(reference_choices) == set(SPEAKERS), "Exactly four fixed neutral speaker enrollments required")
    raw_references = {speaker: value["chosen"] for speaker, value in reference_choices.items()}
    target_ids = [row["sample_id"] for row in selected]
    reference_ids = [row["sample_id"] for row in raw_references.values()]
    require(len(set(target_ids)) == 56 and len(set(reference_ids)) == 4 and not set(target_ids) & set(reference_ids),
            "Duplicate targets or target/enrollment audio leakage")
    file_hashes = {}

    def validate_item(item, *, reference=False):
        sample_id = item["sample_id"]
        require(sample_id in by_id, "Proposed sample missing from manifest: " + sample_id)
        original = by_id[sample_id]
        # All source fields captured in the proposal must still match. Added
        # proposal-only annotations are checked separately below.
        for field in set(original) & set(item):
            require(original[field] == item[field], f"Source metadata differs: {sample_id}/{field}")
        speaker = original["speaker_id"]
        require(speaker in SPEAKERS, "Unexpected matched speaker")
        split, gender = SPEAKERS[speaker]
        require(original["split"] == split and original["gender"] == gender, "Original speaker split/gender differs")
        require(original["source_dataset"] == "RAVDESS" and original["language"] == "en", "Matched source must be native English RAVDESS")
        require(original["use_tts_training"] == "1" and original["use_emotion_training"] == "1"
                and original["preprocess_status"] == "ready", "Source no longer eligible")
        value = float(original.get("qc_duration_s") or original["duration_s"])
        require(math.isfinite(value) and 0 < value <= 8, "Invalid or over-eight-second source audio")
        require(bool(original["audio_hash"]) and bool(original.get("qc_audio_hash")), "Missing source decoded/QC audio hash")
        require(original["emotion"] in EMOTIONS and original["content_key"] in TEXTS
                and original["text_normalized"] == TEXTS[original["content_key"]], "Canonical content/label mismatch")
        require(bool(original["text_source"]) and original["text_source"] != "not_annotated", "Verified source transcript required")
        path = Path(original["audio_path"]).resolve()
        require(path.is_file() and path.name == item["filename"], "Missing or renamed source WAV")
        actual_hash = digest(path)
        require(actual_hash == item["audio_file_sha256"], "Source WAV bytes changed: " + str(path))
        file_hashes[str(path)] = actual_hash
        emotion = original["emotion"]
        native_intensity = "01" if emotion == "neutral" else "02"
        take = "02" if reference else "01"
        expected_name = "-".join(("03", "01", NATIVE_EMOTION_CODES[emotion], native_intensity,
                                  original["content_key"].zfill(2), take, speaker.rsplit(":", 1)[-1])) + ".wav"
        require(path.name == expected_name and item["take"] == int(take), "Source filename/take mismatch")
        if reference:
            require(emotion == "neutral", "Speaker reference must be native neutral take02")
        else:
            require(original["intensity_level"] == ("neutral" if emotion == "neutral" else "strong"), "Targets must retain native strong intensity")
        strength = 0. if emotion == "neutral" else 1.
        require(item["intensity_control"] == strength, "Matched native strength must be neutral0 / strong1")
        result = dict(original)
        result.update(text_verified=True, transcript_verification="official_template_or_source_transcript",
                      audio_file_sha256=actual_hash, matched_control_strength=strength,
                      matched_role="neutral_enrollment" if reference else "matched_target")
        return result

    targets = [validate_item(item) for item in selected]
    references = {speaker: validate_item(item, reference=True) for speaker, item in sorted(raw_references.items())}
    factors = collections.Counter((row["split"], row["speaker_id"], row["content_key"], row["emotion"]) for row in targets)
    expected_factors = {(split, speaker, content, emotion): 1 for speaker, (split, _) in SPEAKERS.items()
                        for content in TEXTS for emotion in EMOTIONS}
    require(factors == expected_factors, "Targets are not the complete split/speaker/content/label factorial")
    counts = collections.Counter((row["split"], row["emotion"]) for row in targets)
    require(counts == {(split, emotion): 4 for split in ("train", "val") for emotion in EMOTIONS}, "Need four targets per class per split")
    for row in targets:
        reference = references[row["speaker_id"]]
        require(reference["speaker_id"] == row["speaker_id"] and reference["split"] == row["split"], "Reference speaker/split leakage")
    # Re-check the manifest's membership for these identities instead of merely
    # trusting the proposal's per-row split declarations.
    for speaker, (split, _) in SPEAKERS.items():
        require({row["split"] for row in rows if row["speaker_id"] == speaker} == {split}, "Speaker crosses original splits")
    all_selected = targets + list(references.values())
    for field in ("audio_hash", "qc_audio_hash"):
        groups = collections.defaultdict(set)
        for row in all_selected:
            groups[row[field]].add(row["split"])
        require(all(len(splits) == 1 for splits in groups.values()), "Decoded audio crosses TRAIN/VAL")
        require(len({row[field] for row in all_selected}) == len(all_selected), "Duplicate selected target/reference audio")
    settings = {"version": SELECTION_VERSION, "profile": "pilot", "train_per_class": 4, "val_per_class": 4,
                "train_speakers": ["RAVDESS:01", "RAVDESS:02"], "val_speakers": ["RAVDESS:03", "RAVDESS:12"],
                "texts": TEXTS, "seed": int(cfg.get("seed", 42)), "source_dataset": "RAVDESS",
                "labels": list(EMOTIONS), "active_adapter_labels": list(ACTIVE_EMOTIONS),
                "active_strength": 1.0, "neutral_strength": 0.0, "target_take": 1, "reference_take": 2,
                "maximum_duration_s": 8.0, "minimum_duration_s": None}
    report = {**settings, "status": "passed", "data_gate_passed": True, "target_rows": 56, "active_train_rows": 24,
              "train_rows": 28, "val_rows": 28, "enrollment_rows": 4, "factorial_cells": 56,
              "factorial_exact": True, "manifest_sha256": manifest_hash,
              "proposal": str(proposal_path), "proposal_sha256": digest(proposal_path),
              "counts": [{"split": split, "emotion": emotion, "rows": count}
                         for (split, emotion), count in sorted(counts.items())],
              "target_ids": target_ids, "reference_ids": reference_ids, "original_audio_sha256": file_hashes,
              "minimum_target_duration_s": min(float(row.get("qc_duration_s") or row["duration_s"]) for row in targets),
              "maximum_target_duration_s": max(float(row.get("qc_duration_s") or row["duration_s"]) for row in targets),
              "test_selected": 0, "target_reference_audio_overlap": False,
              "speaker_disjoint_train_val": True, "source_labels_modified": False, "source_audio_modified": False,
              "neutral_policy": "Seven-label source plan, six active Adapter labels; neutral remains true OFF",
              "limitations": ["The two canonical scripts appear in both TRAIN and VAL; validation is speaker-held only.",
                              "Separate neutral reference recordings share one target script; no reference audio/sample is a target.",
                              "Only native strong active exemplars are used; this does not establish three-level intensity control.",
                              "Tiny acted-English mechanism check, not full-corpus training or Vietnamese emotion proof."]}
    provenance = {"manifest": manifest_hash, "codec": cfg["fingerprint"]["codec"],
                  "speaker": cfg["fingerprint"].get("speaker_encoder.onnx"), "profile": "pilot",
                  "ids": [row["sample_id"] for row in targets],
                  "anchors": {speaker: row["sample_id"] for speaker, row in references.items()},
                  "version": CODEC_PREPROCESSING, "encoder_method": CODEC_METHOD, "prosody_version": PROSODY_VERSION,
                  "v6_matched_selection": settings, "selection_config_signature": key(settings),
                  "proposal_sha256": report["proposal_sha256"], "selector_sha256": digest(__file__),
                  "original_audio_sha256": file_hashes}
    plan = {"key": key(provenance), "provenance": provenance, "rows": targets,
            "enrollments": references, "selection_report": report}
    plan = json.loads(json.dumps(plan, ensure_ascii=False, sort_keys=True))
    return output, plan, report


def audit(cfg):
    """Validate the fixed proposal against actual sources and write only a new audit."""
    output, _, report = _validated(cfg)
    save(output / "data_audit.json", report)
    return report


def prepare(cfg):
    """Return (codec_root, plan), compatible with v4_data.codec_plan(cfg, 'pilot')."""
    output, plan, report = _validated(cfg)
    root = output / "codec" / plan["key"]
    save(root / "plan.json", plan)
    save(root / "selection_report.json", report)
    save(output / "data_audit.json", report)
    save(output / "codec_plan_pilot.json", {"root": str(root), "key": plan["key"]})
    return root, plan
