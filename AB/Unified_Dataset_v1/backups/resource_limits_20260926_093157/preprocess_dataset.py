"""Decode/QC the unified corpus, preserving original audio and label provenance.

The job is resumable per English corpus or Vietnamese Arrow shard. It uses one
CPU worker and one Arrow record batch at a time; no waveform cache is produced.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import sys
import tempfile
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np
import soundfile as sf


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "manifest.csv"
PREPARED = ROOT / "manifest_prepared.csv"
REPORT = ROOT / "preprocess_report.json"
FAILURES = ROOT / "preprocess_exclusions.csv"
CACHE = ROOT / "qc_cache"
VERSION = "audio-qc-v1"
MIN_SECONDS = 0.3
MAX_SECONDS = 40.0
EXTRA_COLUMNS = (
    "text_normalized", "preprocess_status", "preprocess_reason",
    "qc_duration_s", "qc_sample_rate_hz", "qc_channels", "qc_peak",
    "qc_rms", "qc_dc_offset", "qc_clipping_fraction", "qc_near_zero_fraction",
    "qc_audio_hash", "qc_warnings", "preprocess_version",
    "tts_exclusion_reason",
)


def atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def normalize_text(value: str) -> str:
    """Keep original case, accents, and punctuation; normalize encoding/spacing only."""
    return " ".join(unicodedata.normalize("NFC", value).split())


def decode_and_check(row: dict[str, str], source: str | io.BytesIO) -> dict:
    result = {"sample_id": row["sample_id"], "preprocess_status": "ready",
              "preprocess_reason": "", "qc_warnings": ""}
    try:
        waveform, rate = sf.read(source, dtype="float32", always_2d=True)
        if waveform.size == 0 or rate <= 0:
            raise ValueError("empty_audio")
        if not np.isfinite(waveform).all():
            raise ValueError("nonfinite_audio")
        duration = len(waveform) / rate
        channels = waveform.shape[1]
        if not MIN_SECONDS <= duration <= MAX_SECONDS:
            raise ValueError("duration_out_of_range")
        if rate != int(row["sample_rate_hz"]):
            raise ValueError("sample_rate_mismatch")
        expected_duration = float(row["duration_s"])
        if abs(duration - expected_duration) > max(0.15, expected_duration * 0.03):
            raise ValueError("duration_metadata_mismatch")
        mono = waveform.mean(axis=1, dtype=np.float32)
        peak = float(np.max(np.abs(waveform)))
        rms = float(np.sqrt(np.mean(np.square(mono, dtype=np.float64))))
        dc = float(np.mean(mono, dtype=np.float64))
        clipping = float(np.mean(np.abs(waveform) >= 0.999))
        near_zero = float(np.mean(np.abs(mono) < 1e-4))
        if peak < 1e-6 or rms < 1e-6:
            raise ValueError("silent_audio")
        warnings = []
        if clipping > 0.01:
            warnings.append("clipping_over_1pct")
        if abs(dc) > 0.1:
            warnings.append("dc_offset_over_0.1")
        if near_zero > 0.9:
            warnings.append("near_zero_over_90pct")
        if channels > 2:
            warnings.append("more_than_two_channels")
        # Hash decoded PCM so container metadata does not hide an exact duplicate.
        h = hashlib.sha256()
        h.update(f"{rate}:{waveform.shape}".encode("ascii"))
        h.update(np.ascontiguousarray(waveform, dtype="<f4").tobytes())
        result.update({
            "qc_duration_s": round(duration, 6), "qc_sample_rate_hz": rate,
            "qc_channels": channels, "qc_peak": round(peak, 7),
            "qc_rms": round(rms, 7), "qc_dc_offset": round(dc, 7),
            "qc_clipping_fraction": round(clipping, 7),
            "qc_near_zero_fraction": round(near_zero, 7),
            "qc_audio_hash": h.hexdigest(), "qc_warnings": ";".join(warnings),
        })
    except Exception as error:
        result["preprocess_status"] = "excluded"
        result["preprocess_reason"] = (str(error) if isinstance(error, ValueError)
                                       else f"{type(error).__name__}:{str(error)[:150]}")
    return result


def read_manifest() -> tuple[list[str], dict[str, list[dict[str, str]]], str]:
    with MANIFEST.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    with MANIFEST.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = list(reader.fieldnames or [])
        required = {"sample_id", "source_dataset", "split", "speaker_id",
                    "storage_kind", "audio_path", "arrow_shard", "arrow_row",
                    "sample_rate_hz", "duration_s", "language"}
        if not required.issubset(columns):
            raise ValueError(f"Manifest missing columns: {sorted(required - set(columns))}")
        for row in reader:
            if row["storage_kind"] == "wav":
                key = "EN_" + row["source_dataset"]
            elif row["storage_kind"] == "arrow":
                key = "VI_" + Path(row["arrow_shard"]).stem
            else:
                raise ValueError(f"Unknown storage kind: {row['storage_kind']}")
            groups[key].append(row)
    return columns, groups, sha


def load_group_cache(path: Path, rows: list[dict[str, str]], manifest_sha: str) -> list[dict] | None:
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as stream:
            header = json.loads(next(stream))
            if header != {"version": VERSION, "manifest_sha256": manifest_sha}:
                return None
            results = [json.loads(line) for line in stream]
        if len(results) != len(rows) or {r["sample_id"] for r in results} != {r["sample_id"] for r in rows}:
            return None
        return results
    except (ValueError, StopIteration, KeyError):
        return None


def qc_group(key: str, rows: list[dict[str, str]]) -> list[dict]:
    results: list[dict] = []
    if key.startswith("EN_"):
        for row in rows:
            results.append(decode_and_check(row, row["audio_path"]))
    else:
        import pyarrow as pa
        import pyarrow.ipc as ipc

        pa.set_cpu_count(1)
        shard = rows[0]["arrow_shard"]
        expected = {int(row["arrow_row"]): row for row in rows}
        seen = set()
        offset = 0
        with pa.memory_map(shard, "r") as mapped:
            reader = ipc.open_stream(mapped)
            for batch in reader:
                audio_column = batch.column(batch.schema.get_field_index("audio"))
                for i in range(batch.num_rows):
                    index = offset + i
                    row = expected.get(index)
                    if row is None:
                        continue
                    seen.add(index)
                    audio = audio_column[i].as_py()
                    data = audio.get("bytes") if audio else None
                    if data:
                        results.append(decode_and_check(row, io.BytesIO(data)))
                    else:
                        results.append({"sample_id": row["sample_id"],
                                        "preprocess_status": "excluded",
                                        "preprocess_reason": "missing_arrow_audio_bytes"})
                offset += batch.num_rows
        for index in sorted(set(expected) - seen):
            results.append({"sample_id": expected[index]["sample_id"],
                            "preprocess_status": "excluded",
                            "preprocess_reason": "missing_arrow_row"})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-groups", type=int, default=None,
                        help="Run first N groups as a resumable dry stage; omit for full corpus")
    args = parser.parse_args()
    try:
        import psutil
        if sys.platform == "win32":
            psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except ImportError:
        pass
    start = time.monotonic()
    columns, groups, manifest_sha = read_manifest()
    if args.max_groups is not None:
        selected = sorted(groups)[:args.max_groups]
        print(f"Partial stage: {len(selected)}/{len(groups)} groups", flush=True)
    else:
        selected = sorted(groups)
    CACHE.mkdir(exist_ok=True)
    qc_by_id: dict[str, dict] = {}
    for number, key in enumerate(selected, 1):
        rows = groups[key]
        path = CACHE / f"{key}.jsonl"
        results = load_group_cache(path, rows, manifest_sha)
        status = "cached" if results is not None else "decoded"
        if results is None:
            results = qc_group(key, rows)
            payload = (json.dumps({"version": VERSION, "manifest_sha256": manifest_sha}) + "\n"
                       + "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in results))
            atomic_bytes(path, payload.encode("utf-8"))
        for item in results:
            if item["sample_id"] in qc_by_id:
                raise ValueError(f"Duplicate sample ID: {item['sample_id']}")
            qc_by_id[item["sample_id"]] = item
        bad = sum(r["preprocess_status"] != "ready" for r in results)
        print(f"[{number:02d}/{len(selected):02d}] {key}: {len(results):,} rows, {bad} excluded ({status})",
              flush=True)
    if args.max_groups is not None:
        print("Partial stage complete; omit --max-groups to build the prepared manifest.", flush=True)
        return

    expected_count = sum(len(rows) for rows in groups.values())
    if len(qc_by_id) != expected_count:
        raise RuntimeError(f"QC incomplete: {len(qc_by_id)}/{expected_count}")
    hash_groups: dict[str, list[str]] = defaultdict(list)
    row_by_id = {row["sample_id"]: row for rows in groups.values() for row in rows}
    for sid, qc in qc_by_id.items():
        if qc["preprocess_status"] == "ready":
            hash_groups[qc["qc_audio_hash"]].append(sid)
    duplicate_groups = 0
    cross_split_groups = 0
    for ids in hash_groups.values():
        if len(ids) < 2:
            continue
        duplicate_groups += 1
        splits = {row_by_id[sid]["split"] for sid in ids}
        labels = {(row_by_id[sid]["emotion"], row_by_id[sid]["speaker_id"]) for sid in ids}
        if len(splits) > 1:
            cross_split_groups += 1
            affected = ids
            reason = "cross_split_audio_duplicate"
        elif len(labels) > 1:
            affected = ids
            reason = "duplicate_audio_conflicting_labels_or_speaker"
        else:
            affected = sorted(ids)[1:]
            reason = "duplicate_audio_same_split"
        for sid in affected:
            qc_by_id[sid]["preprocess_status"] = "excluded"
            qc_by_id[sid]["preprocess_reason"] = reason

    failures = []
    counts: Counter = Counter()
    warnings: Counter = Counter()
    tts_exclusions: Counter = Counter()
    split_speakers: dict[str, set[str]] = defaultdict(set)
    handle, temporary = tempfile.mkstemp(prefix=".manifest_prepared.", suffix=".csv", dir=ROOT)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns + list(EXTRA_COLUMNS))
            writer.writeheader()
            with MANIFEST.open("r", encoding="utf-8", newline="") as source:
                for row in csv.DictReader(source):
                    qc = qc_by_id[row["sample_id"]]
                    row["text_normalized"] = normalize_text(row["text"])
                    row.update(qc)
                    row["preprocess_version"] = VERSION
                    if row["preprocess_status"] != "ready":
                        row["use_emotion_training"] = "0"
                        row["use_tts_training"] = "0"
                        failures.append({"sample_id": row["sample_id"],
                                         "source_dataset": row["source_dataset"],
                                         "reason": row["preprocess_reason"]})
                    tts_reasons = []
                    if not row["text_normalized"]:
                        tts_reasons.append("missing_verified_text")
                    if "clipping_over_1pct" in row.get("qc_warnings", "").split(";"):
                        tts_reasons.append("clipping_over_1pct")
                    if tts_reasons:
                        row["use_tts_training"] = "0"
                        tts_exclusions.update(tts_reasons)
                    row["tts_exclusion_reason"] = ";".join(tts_reasons)
                    if row["language"] == "vi":
                        row["use_emotion_training"] = "0"
                    writer.writerow(row)
                    counts[f"source:{row['source_dataset']}"] += 1
                    counts[f"status:{row['preprocess_status']}"] += 1
                    counts[f"emotion_training:{row['language']}:{row['use_emotion_training']}"] += 1
                    counts[f"tts_training:{row['language']}:{row['use_tts_training']}"] += 1
                    counts[f"gender:{row['gender']}"] += 1
                    counts[f"intensity:{row['intensity_source']}"] += 1
                    for flag in row.get("qc_warnings", "").split(";"):
                        if flag:
                            warnings[flag] += 1
                    if row["preprocess_status"] == "ready":
                        split_speakers[row["split"]].add(row["speaker_id"])
        if any(split_speakers[a] & split_speakers[b]
               for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
            raise RuntimeError("Speaker leakage in prepared manifest")
        os.replace(temporary, PREPARED)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)

    with FAILURES.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("sample_id", "source_dataset", "reason"))
        writer.writeheader()
        writer.writerows(failures)
    with PREPARED.open("rb") as prepared_stream:
        prepared_sha = hashlib.file_digest(prepared_stream, "sha256").hexdigest()
    report = {
        "version": VERSION, "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_manifest": str(MANIFEST), "input_manifest_sha256": manifest_sha,
        "prepared_manifest": str(PREPARED), "prepared_manifest_sha256": prepared_sha,
        "input_rows": expected_count,
        "counts": dict(sorted(counts.items())), "warnings": dict(sorted(warnings.items())),
        "tts_exclusion_by_reason": dict(sorted(tts_exclusions.items())),
        "excluded_by_reason": dict(sorted(Counter(x["reason"] for x in failures).items())),
        "duplicate_audio_groups": duplicate_groups,
        "cross_split_audio_groups": cross_split_groups,
        "speaker_disjoint": True, "audio_originals_modified": False,
        "waveform_policy": "decode and QC source; mono 24 kHz on load, no loudness equalization",
        "tts_audio_policy": "clipping over 1% excludes TTS supervision, but may remain for emotion representation",
        "text_policy": "NFC and whitespace only; preserve case, punctuation and accents",
        "elapsed_seconds": round(time.monotonic() - start, 1),
    }
    atomic_bytes(REPORT, json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8"))
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
