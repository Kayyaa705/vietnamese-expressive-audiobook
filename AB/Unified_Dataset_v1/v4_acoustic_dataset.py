"""Measured corpus prosody: raw amplitude, CUDA pitch, training-only baselines.

No emotion is inferred from these features. The quiet gate is NOT speech VAD;
text rate is a transcript proxy. Existing labels, splits and audio remain intact.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

VERSION = "raw-acoustic-cuda-10ms-v1-20261006"
DEFAULTS = {
    "sample_rate": 16000, "hop_ms": 10., "pitch_window_ms": 50.,
    "f0_min_hz": 60., "f0_max_hz": 600., "yin_threshold": .15,
    "voiced_cmnd_max": .30, "quiet_rms_dbfs": -55., "quiet_peak_dbfs": -45.,
    "min_pause_ms": 150., "frame_block": 512, "max_duration_s": 60.,
    "min_baseline_clips": 3,
}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def _file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                   allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def _stats(values, prefix):
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    keys = ("min", "q10", "q25", "median", "q75", "q90", "max", "iqr", "range")
    if not len(x):
        return {prefix + "_" + k: None for k in keys}
    qs = np.quantile(x, [0, .1, .25, .5, .75, .9, 1])
    vals = [*qs, qs[4] - qs[2], qs[6] - qs[0]]
    return {prefix + "_" + k: float(v) for k, v in zip(keys, vals)}


def _runs(mask):
    edges = np.diff(np.pad(np.asarray(mask, dtype=np.int8), (1, 1)))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def _text_units(text, language):
    text = str(text or "").strip()
    if not text:
        return None, "missing_transcript"
    if language == "en":
        return len(re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)*", text, re.UNICODE)), "english_word_proxy"
    if language == "vi":
        return len(text.split()), "vietnamese_whitespace_unit_proxy_not_syllable"
    return len(text.split()), "whitespace_unit_proxy"


def _validate_settings(settings):
    if int(settings["sample_rate"]) != 16000:
        raise ValueError("The validated pitch extractor uses a 16000 Hz analysis rate")
    if not (0 < settings["f0_min_hz"] < settings["f0_max_hz"] < 8000):
        raise ValueError("Invalid pitch range")
    if settings["pitch_window_ms"] < 3 * 1000 / settings["f0_min_hz"]:
        raise ValueError("Pitch window must contain at least three periods at the minimum F0")
    if not 1 <= int(settings["frame_block"]) <= 2048:
        raise ValueError("Frame block must be in 1..2048")
    if settings["hop_ms"] <= 0 or settings["max_duration_s"] <= 0:
        raise ValueError("Invalid time limits")
    if settings["min_pause_ms"] != 150.:
        raise ValueError("Current ge150ms output schema requires min_pause_ms=150")


def extract_acoustic(pcm, sr, text="", language="en", settings=None):
    """Return JSON-safe clip features and NPZ-ready arrays; F0 computation CUDA.

    Input PCM must be original-amplitude mono float PCM, not loudness-normalized.
    Frame energy is a non-overlapping 10 ms measurement. Pitch uses centered
    50 ms windows. Missing/unvoiced pitch stays NaN in tracks and None in JSON.
    """
    import soxr
    import torch

    cfg = dict(DEFAULTS, **(settings or {}))
    _validate_settings(cfg)
    x = np.asarray(pcm, dtype=np.float32)
    if sr <= 0 or x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected finite nonempty mono PCM and a positive sample rate")
    duration = len(x) / float(sr)
    if duration > cfg["max_duration_s"]:
        raise ValueError(f"Audio duration {duration:.3f}s exceeds {cfg['max_duration_s']}s; not truncated")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for pitch DSP; no CPU pitch fallback")
    # Energy on original PCM: retain silence, DC and amplitude; no normalization.
    original_rms = float(np.sqrt(np.mean(np.square(x.astype(np.float64)))))
    hop_raw = max(1, round(sr * cfg["hop_ms"] / 1000))
    starts_raw = np.arange(0, len(x), hop_raw)
    sizes_raw = np.minimum(hop_raw, len(x) - starts_raw)
    energy_rms = np.sqrt(np.add.reduceat(x.astype(np.float64) ** 2, starts_raw) / sizes_raw)
    energy_peak = np.maximum.reduceat(np.abs(x), starts_raw)
    energy_db = 20 * np.log10(np.maximum(energy_rms, 1e-12))
    quiet = ((energy_rms <= 10 ** (cfg["quiet_rms_dbfs"] / 20)) &
             (energy_peak <= 10 ** (cfg["quiet_peak_dbfs"] / 20)))
    active = ~quiet
    quiet_runs = _runs(quiet)
    internal = [(a, b) for a, b in quiet_runs if a > 0 and b < len(quiet)]
    pauses = [min(len(x), int(b * hop_raw)) / sr - int(a * hop_raw) / sr
              for a, b in internal]
    long_pauses = [p for p in pauses if p >= cfg["min_pause_ms"] / 1000]
    active_indices = np.flatnonzero(active)
    leading = (int(starts_raw[active_indices[0]]) / sr) if len(active_indices) else duration
    trailing = ((len(x) - min(len(x), int(starts_raw[active_indices[-1]]) + hop_raw)) / sr
                if len(active_indices) else duration)
    active_duration = float(sizes_raw[active].sum() / sr)
    active_rms = (float(np.sqrt(np.sum(energy_rms[active] ** 2 * sizes_raw[active]) / sizes_raw[active].sum()))
                  if active.any() else None)

    y = x if int(sr) == cfg["sample_rate"] else soxr.resample(x, sr, cfg["sample_rate"]).astype(np.float32)
    analysis_sr = int(cfg["sample_rate"])
    hop = round(analysis_sr * cfg["hop_ms"] / 1000)
    window = round(analysis_sr * cfg["pitch_window_ms"] / 1000)
    count = len(energy_db)
    # Independent source-frame times avoid drift for e.g. 44.1 kHz inputs.
    center_samples = np.rint((starts_raw / sr + sizes_raw / sr / 2) * analysis_sr).astype(np.int64)
    left = window // 2
    signal = torch.as_tensor(y, dtype=torch.float32, device="cuda")
    signal = torch.nn.functional.pad(signal, (left, window - left))
    tau_min = int(math.floor(analysis_sr / cfg["f0_max_hz"]))
    tau_max = int(math.ceil(analysis_sr / cfg["f0_min_hz"]))
    n_fft = 1 << (2 * window - 1).bit_length()
    lags = torch.arange(1, tau_max + 2, device="cuda")
    offsets = torch.arange(window, device="cuda")
    f0 = np.full(count, np.nan, dtype=np.float32)
    confidence = np.zeros(count, dtype=np.float32)
    voiced = np.zeros(count, dtype=bool)
    with torch.inference_mode():
        for lo in range(0, count, int(cfg["frame_block"])):
            hi = min(count, lo + int(cfg["frame_block"]))
            positions = torch.as_tensor(center_samples[lo:hi], device="cuda")[:, None] + offsets[None]
            frames = signal[positions]
            # A fixed FFT batch shape reuses cuFFT's plan. Padding here is
            # computation-only; dummy rows never enter tracks/statistics.
            real_frames = len(frames)
            frames = torch.nn.functional.pad(frames, (0, 0, 0, int(cfg["frame_block"]) - real_frames))
            frames = frames - frames.mean(-1, keepdim=True)
            spectrum = torch.fft.rfft(frames, n=n_fft)
            correlation = torch.fft.irfft(spectrum.abs().square(), n=n_fft)[:, :window]
            squares = torch.cat([torch.zeros(len(frames), 1, device="cuda"), frames.square().cumsum(-1)], -1)
            difference = (squares[:, window - lags] + squares[:, window, None] - squares[:, lags]
                          - 2 * correlation[:, lags]).clamp_min(0)
            cmnd = difference * lags[None] / difference.cumsum(-1).clamp_min(1e-12)
            candidate = cmnd[:, tau_min - 1:tau_max]
            prev = cmnd[:, tau_min - 2:tau_max - 1]
            following = cmnd[:, tau_min:tau_max + 1]
            troughs = ((candidate < cfg["yin_threshold"]) & (candidate <= prev) & (candidate <= following))
            first = troughs.long().argmax(-1)
            idx = torch.where(troughs.any(-1), first, candidate.argmin(-1)) + tau_min - 1
            rows = torch.arange(len(frames), device="cuda")
            y0, y1, y2 = cmnd[rows, idx - 1], cmnd[rows, idx], cmnd[rows, idx + 1]
            divisor = y0 - 2 * y1 + y2
            correction = torch.where(divisor.abs() > 1e-8, .5 * (y0 - y2) / divisor,
                                     torch.zeros_like(divisor)).clamp(-.5, .5)
            frequency = analysis_sr / (idx.float() + 1 + correction)
            freq_np = frequency[:real_frames].cpu().numpy()
            conf_np = (1 - y1[:real_frames]).clamp(0, 1).cpu().numpy()
            enough = ((center_samples[lo:hi] >= left) & (center_samples[lo:hi] + window - left <= len(y)))
            valid = ((conf_np > 1 - cfg["voiced_cmnd_max"]) & active[lo:hi] & enough &
                     (freq_np >= cfg["f0_min_hz"]) & (freq_np <= cfg["f0_max_hz"]))
            confidence[lo:hi] = conf_np
            voiced[lo:hi] = valid
            f0[lo:hi] = np.where(valid, freq_np, np.nan)
    units, unit_name = _text_units(text, language)
    feature = {
        "acoustic_version": VERSION, "acoustic_status": "ok", "acoustic_duration_s": duration,
        "acoustic_source_rate_hz": int(sr), "acoustic_analysis_rate_hz": analysis_sr,
        "acoustic_frame_count": count, "acoustic_hop_ms": cfg["hop_ms"],
        "acoustic_pitch_window_ms": cfg["pitch_window_ms"], "acoustic_device": "cuda",
        "acoustic_voiced_frames": int(voiced.sum()), "acoustic_voiced_fraction": float(voiced.mean()),
        "acoustic_voiced_active_fraction": float(voiced.sum() / active.sum()) if active.any() else None,
        "acoustic_voicing_confidence_median": float(np.median(confidence[voiced])) if voiced.any() else None,
        "acoustic_energy_rms": original_rms, "acoustic_energy_all_dbfs": float(20 * math.log10(max(original_rms, 1e-12))),
        "acoustic_active_energy_rms": active_rms,
        "acoustic_active_energy_rms_dbfs": float(20 * math.log10(max(active_rms, 1e-12))) if active_rms is not None else None,
        "acoustic_peak": float(np.abs(x).max()), "acoustic_dc_offset": float(x.mean(dtype=np.float64)),
        "acoustic_clipping_fraction": float((np.abs(x) >= .999).mean()),
        "acoustic_active_proxy_duration_s": active_duration,
        "acoustic_quiet_fraction": float(quiet.mean()), "acoustic_all_quiet": bool(not active.any()),
        "acoustic_leading_quiet_s": leading, "acoustic_trailing_quiet_s": trailing,
        "acoustic_internal_quiet_duration_s": float(sum(pauses)),
        "acoustic_pause_count_ge150ms": len(long_pauses),
        "acoustic_pause_total_ge150ms_s": float(sum(long_pauses)),
        "acoustic_pause_median_ge150ms_s": float(np.median(long_pauses)) if long_pauses else None,
        "acoustic_text_unit_count": units, "acoustic_text_rate_unit": unit_name,
        "acoustic_text_units_per_second": units / duration if units is not None else None,
        "acoustic_text_units_per_active_proxy_second": units / active_duration if units is not None and active_duration > 0 else None,
        "acoustic_speech_detection": "energy_gate_proxy_NOT_VAD",
        "acoustic_emotion_inference": "none_existing_labels_preserved",
    }
    feature.update(_stats(f0[voiced], "acoustic_f0_hz"))
    feature.update(_stats(energy_db, "acoustic_frame_energy_dbfs"))
    feature.update(_stats(energy_db[active], "acoustic_active_energy_dbfs"))
    if voiced.any():
        log_f0 = 12 * np.log2(f0[voiced])
        feature["acoustic_f0_iqr_semitones"] = float(np.quantile(log_f0, .75) - np.quantile(log_f0, .25))
        feature["acoustic_f0_q10_q90_semitones"] = float(np.quantile(log_f0, .9) - np.quantile(log_f0, .1))
    else:
        feature["acoustic_f0_iqr_semitones"] = None
        feature["acoustic_f0_q10_q90_semitones"] = None
    warnings = []
    if not voiced.any(): warnings.append("no_reliable_f0")
    elif feature["acoustic_voiced_active_fraction"] < .10: warnings.append("low_voiced_active_fraction_lt0.10")
    if voiced.any() and ((f0[voiced] <= cfg["f0_min_hz"] * 1.02).mean() > .10 or
                         (f0[voiced] >= cfg["f0_max_hz"] * .98).mean() > .10):
        warnings.append("f0_near_measurement_boundary_inspect_pitch_range")
    if feature["acoustic_clipping_fraction"] > .01: warnings.append("clipping_fraction_gt0.01")
    if feature["acoustic_all_quiet"]: warnings.append("all_quiet_energy_gate")
    feature["acoustic_quality_warnings"] = "|".join(warnings)
    feature["acoustic_baseline_quality_eligible"] = bool(
        feature["acoustic_clipping_fraction"] <= .01 and voiced.any() and
        feature["acoustic_voiced_active_fraction"] >= .10 and
        "f0_near_measurement_boundary_inspect_pitch_range" not in warnings)
    tracks = {"f0_hz": f0, "voiced_mask": voiced, "voicing_confidence": confidence,
              "energy_dbfs": energy_db.astype(np.float32), "active_mask": active,
              "time_offset_s": (starts_raw / float(sr)).astype(np.float64),
              "frame_duration_s": (sizes_raw / float(sr)).astype(np.float64)}
    return feature, tracks


def _row_metadata(row):
    names = ("source_dataset", "speaker_id", "split", "emotion", "gender", "language",
             "intensity_raw", "intensity_level", "intensity_rank_native", "intensity_scale_native",
             "intensity_source", "text_source", "use_emotion_training", "use_tts_training")
    return {k: row.get(k, "") for k in names}


def source_fingerprint(row, stat_cache=None):
    cache = stat_cache if stat_cache is not None else {}
    kind = row.get("storage_kind", "wav")
    path = row.get("arrow_shard") if kind == "arrow" else row.get("audio_path")
    if not path:
        raise ValueError("Missing source path")
    if path not in cache:
        p = Path(path)
        st = p.stat()
        cache[path] = {"path": str(p.resolve()), "size": st.st_size, "mtime_ns": st.st_mtime_ns}
    return dict(cache[path], storage_kind=kind, arrow_row=row.get("arrow_row", ""),
                qc_audio_hash=row.get("qc_audio_hash", ""), audio_hash=row.get("audio_hash", ""))


def _decode_raw(source, settings):
    with sf.SoundFile(source) as f:
        if f.frames / f.samplerate > settings["max_duration_s"]:
            raise ValueError("Source exceeds maximum duration; not truncated")
        x = f.read(dtype="float32", always_2d=True)
        sr = f.samplerate
    if x.size == 0 or not np.isfinite(x).all():
        raise ValueError("Invalid original PCM")
    return x.mean(axis=1, dtype=np.float32), sr


def _iter_raw(selected, settings):
    """One source clip at a time; Arrow shards scanned once, not once per row."""
    for row in selected:
        if row.get("storage_kind") != "arrow":
            try:
                yield row, _decode_raw(row["audio_path"], settings), None
            except Exception as e:
                yield row, None, f"{type(e).__name__}: {e}"
    arrow_groups = defaultdict(dict)
    for row in selected:
        if row.get("storage_kind") == "arrow":
            index = int(row["arrow_row"])
            if index in arrow_groups[row["arrow_shard"]]:
                raise ValueError(f"Duplicate Arrow index {index}")
            arrow_groups[row["arrow_shard"]][index] = row
    if not arrow_groups:
        return
    import pyarrow as pa
    import pyarrow.ipc as ipc
    # This is the raw embedded-byte storage contract used by audio_loader.
    for shard, requested in sorted(arrow_groups.items()):
        seen = set()
        try:
            with pa.memory_map(shard, "r") as mapped:
                offset = 0
                for batch in ipc.open_stream(mapped):
                    col = batch.column(batch.schema.get_field_index("audio"))
                    for local in range(batch.num_rows):
                        index = offset + local
                        row = requested.get(index)
                        if row is None:
                            continue
                        seen.add(index)
                        try:
                            audio = col[local].as_py()
                            payload = audio.get("bytes") if audio else None
                            if not payload:
                                raise ValueError("Missing embedded audio bytes")
                            yield row, _decode_raw(io.BytesIO(payload), settings), None
                        except Exception as e:
                            yield row, None, f"{type(e).__name__}: {e}"
                    offset += batch.num_rows
        except Exception as e:
            for index, row in requested.items():
                if index not in seen:
                    seen.add(index)
                    yield row, None, f"{type(e).__name__}: {e}"
        for index, row in requested.items():
            if index not in seen:
                yield row, None, "IndexError: Arrow row beyond end of shard"


def fit_baselines(features, min_clips=3):
    """Same dataset+speaker training clips only; validation/test never fitted."""
    grouped = defaultdict(list)
    for f in features:
        if (f.get("split") == "train" and f.get("acoustic_status") == "ok" and
                f.get("acoustic_baseline_quality_eligible", True)):
            if f.get("acoustic_f0_hz_median") and _baseline_energy(f) is not None:
                grouped[(f.get("source_dataset", ""), f.get("speaker_id", ""))].append(f)
    baselines = {}
    for (dataset, speaker), rows in grouped.items():
        neutral = [r for r in rows if r.get("emotion") == "neutral"]
        reference = neutral if len(neutral) >= min_clips else rows
        if len(reference) < min_clips:
            continue
        pitch = np.array([12 * math.log2(r["acoustic_f0_hz_median"]) for r in reference])
        energy = np.array([_baseline_energy(r) for r in reference])
        center_pitch, center_energy = float(np.median(pitch)), float(np.median(energy))
        baselines[dataset + "\u241f" + speaker] = {
            "source_dataset": dataset, "speaker_id": speaker, "fit_split": "train",
            "reference_kind": "same_speaker_neutral_train" if reference is neutral else "same_speaker_all_emotions_train_less_specific",
            "count": len(reference), "sample_ids": [r["sample_id"] for r in reference],
            "f0_center_hz": float(2 ** (center_pitch / 12)), "energy_center_dbfs": center_energy,
            "energy_metric": "weighted_active_frame_RMS_dBFS_not_frame_median",
            "pitch_mad_semitones": float(np.median(np.abs(pitch - center_pitch))),
            "energy_mad_db": float(np.median(np.abs(energy - center_energy))),
            "normalization_warning": "Recording gain affects energy; baseline is not emotion ground truth",
        }
    return baselines


def _baseline_energy(features):
    # Weighted original-amplitude active-frame RMS; compatibility fallback only
    # for explicit synthetic fixtures/older feature dictionaries.
    return features.get("acoustic_active_energy_rms_dbfs", features.get("acoustic_active_energy_dbfs_median"))


def apply_baselines(features, baselines):
    for f in features:
        b = baselines.get(f.get("source_dataset", "") + "\u241f" + f.get("speaker_id", ""))
        f.update({"acoustic_normalization_status": "unavailable_no_same_speaker_train_baseline",
                  "acoustic_baseline_kind": None, "acoustic_baseline_clip_count": None,
                  "acoustic_relative_pitch_semitones": None, "acoustic_relative_energy_db": None,
                  "acoustic_relative_prosody_deviation": None,
                  "acoustic_intensity_provenance": "native_annotation_only_no_acoustic_auto_label"})
        if not b or f.get("acoustic_status") != "ok":
            continue
        f["acoustic_baseline_kind"] = b["reference_kind"]
        f["acoustic_baseline_clip_count"] = b["count"]
        pitch = f.get("acoustic_f0_hz_median")
        energy = _baseline_energy(f)
        if pitch is None or energy is None:
            f["acoustic_normalization_status"] = "unavailable_missing_pitch_or_energy"
            continue
        dp = 12 * math.log2(pitch / b["f0_center_hz"])
        de = energy - b["energy_center_dbfs"]
        f["acoustic_relative_pitch_semitones"] = dp
        f["acoustic_relative_energy_db"] = de
        f["acoustic_normalization_status"] = "available_train_only"
        # Robust distance is descriptive only. MAD floors prevent division by
        # almost zero; this is NOT a mild/medium/strong emotional intensity.
        sp = max(1., 1.4826 * b["pitch_mad_semitones"])
        se = max(3., 1.4826 * b["energy_mad_db"])
        f["acoustic_relative_prosody_deviation"] = float(math.sqrt((dp / sp) ** 2 + (de / se) ** 2))


def distribution_quantiles(features):
    """TRAIN distributions by corpus/emotion/native intensity; no labeling."""
    grouped = defaultdict(list)
    keys = ("source_dataset", "gender", "emotion", "intensity_level", "intensity_rank_native", "intensity_source")
    measured = ("acoustic_f0_hz_median", "acoustic_active_energy_dbfs_median", "acoustic_active_energy_rms_dbfs", "acoustic_f0_iqr_semitones",
                "acoustic_relative_pitch_semitones", "acoustic_relative_energy_db",
                "acoustic_relative_prosody_deviation", "acoustic_text_units_per_second")
    for f in features:
        if f.get("split") == "train" and f.get("acoustic_status") == "ok":
            grouped[tuple(f.get(k, "") for k in keys)].append(f)
    units = {"acoustic_f0_hz_median": "Hz", "acoustic_active_energy_dbfs_median": "dBFS", "acoustic_active_energy_rms_dbfs": "dBFS_weighted_active_frame_RMS",
             "acoustic_f0_iqr_semitones": "semitones", "acoustic_relative_pitch_semitones": "semitones_from_train_baseline",
             "acoustic_relative_energy_db": "dB_from_train_baseline", "acoustic_relative_prosody_deviation": "robust_distance_proxy",
             "acoustic_text_units_per_second": "English_word_per_second_proxy_or_Vietnamese_whitespace_unit_per_second_proxy"}
    result = []
    for key, rows in sorted(grouped.items()):
        for metric in measured:
            values = [r[metric] for r in rows if r.get(metric) is not None]
            entry = dict(zip(keys, key), metric=metric, fit_split="train", rows=len(rows), valid_values=len(values),
                         anchor_provenance="observed_training_distribution_NOT_emotion_strength", unit=units[metric])
            entry.update(_stats(values, "value"))
            result.append(entry)
    return result


def _write_csv(path, rows, fields=None):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    if fields is None:
        fields = sorted({k for r in rows for k in r})
    with temp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def _track_valid(path, signature):
    try:
        with np.load(path, allow_pickle=False) as track:
            provenance = json.loads(str(track["provenance_json"]))
            if provenance.get("signature") != signature:
                return False
            fields = ("f0_hz", "voiced_mask", "voicing_confidence", "energy_dbfs", "active_mask", "time_offset_s", "frame_duration_s")
            arrays = {k: track[k] for k in fields}
            if any(v.ndim != 1 for v in arrays.values()) or len({len(v) for v in arrays.values()}) != 1 or not len(arrays["f0_hz"]):
                return False
            voiced = arrays["voiced_mask"]
            if voiced.dtype != np.bool_ or arrays["active_mask"].dtype != np.bool_:
                return False
            f0 = arrays["f0_hz"]
            if not np.isfinite(f0[voiced]).all() or not (f0[voiced] > 0).all() or not np.isnan(f0[~voiced]).all():
                return False
            finite = ("voicing_confidence", "energy_dbfs", "time_offset_s", "frame_duration_s")
            return (all(np.isfinite(arrays[k]).all() for k in finite) and
                    bool((np.diff(arrays["time_offset_s"]) > 0).all()) and
                    bool((arrays["frame_duration_s"] > 0).all()))
    except Exception:
        return False


def run_preprocessing(manifest, output, language="en", limit=None, tracks=False, settings=None):
    """Resumable extraction, separate manifests, no training or source mutation."""
    manifest, output = Path(manifest).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if manifest in (output / "manifest_acoustic.csv", output / "acoustic_features.csv"):
        raise ValueError("Input manifest must not be an output artifact")
    if language not in ("en", "vi", "all"):
        raise ValueError("language must be en, vi or all")
    if limit is not None and limit < 1:
        raise ValueError("Smoke limit must be positive")
    cfg = dict(DEFAULTS, **(settings or {}))
    _validate_settings(cfg)
    started = time.monotonic()
    with manifest.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        original_fields = list(reader.fieldnames)
        rows = list(reader)
    ids = [r["sample_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Input manifest has duplicate sample_id values")
    selected_all = [r for r in rows if
                    (language == "all" or r.get("language") == language) and
                    ((r.get("language") == "en" and str(r.get("use_emotion_training")) in ("1", "True", "true")) or
                     (r.get("language") != "en" and str(r.get("preprocess_status")) == "ready"))]
    selected = selected_all[:limit] if limit is not None else selected_all
    if not selected:
        raise ValueError("No rows eligible for the requested language; no empty feature report written")
    selected_all_ids = {r['sample_id'] for r in selected_all}
    manifest_hash = _file_hash(manifest)
    extractor_hash = _file_hash(__file__)
    run_signature = _digest({"manifest_sha256": manifest_hash, "extractor_sha256": extractor_hash,
                             "settings": cfg, "language": language})
    cache_path = output / "acoustic_cache.jsonl"
    cache = {}
    if cache_path.exists():
        with cache_path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    cache[obj["sample_id"]] = obj
                except (ValueError, KeyError):
                    # Only an interrupted last append may be incomplete.
                    continue
    stat_cache, signatures, errors, pending, results = {}, {}, {}, [], {}
    for row in selected:
        sample_id = row["sample_id"]
        try:
            source = source_fingerprint(row, stat_cache)
            signature = _digest({"run": run_signature, "source": source, "row": row})
            signatures[sample_id] = signature
            obj = cache.get(sample_id)
            track_path = output / "tracks" / (_digest(sample_id)[:32] + ".npz")
            if obj and obj.get("signature") == signature and obj["features"].get("acoustic_status") == "ok" and (not tracks or _track_valid(track_path, signature)):
                results[sample_id] = obj["features"]
            else:
                pending.append(row)
        except Exception as e:
            errors[sample_id] = f"{type(e).__name__}: {e}"
    reused = len(results)
    if pending:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable: uncached pitch extraction cannot proceed on CPU")
    if tracks:
        (output / "tracks").mkdir(exist_ok=True)
    progress_every = max(1, min(500, len(pending) // 20 or 1))
    with cache_path.open("a", encoding="utf-8", newline="") as cache_file:
        for i, (row, decoded, error) in enumerate(_iter_raw(pending, cfg), 1):
            sample_id = row["sample_id"]
            try:
                if error:
                    raise ValueError(error)
                pcm, sr = decoded
                feat, arrays = extract_acoustic(pcm, sr, row.get("text_normalized") or row.get("text", ""), row.get("language", ""), cfg)
                feat.update(sample_id=sample_id, **_row_metadata(row))
                feat["acoustic_source_signature"] = signatures[sample_id]
                if tracks:
                    track = output / "tracks" / (_digest(sample_id)[:32] + ".npz")
                    provenance = {"sample_id": sample_id, "signature": signatures[sample_id], "settings": cfg,
                                  "source": source_fingerprint(row, stat_cache), "extractor_sha256": extractor_hash,
                                  "manifest_sha256": manifest_hash, "speech_mask_is_energy_gate_not_vad": True}
                    with track.with_suffix(".npz.tmp").open("wb") as f:
                        np.savez_compressed(f, **arrays, provenance_json=np.array(json.dumps(provenance, ensure_ascii=False)))
                    os.replace(track.with_suffix(".npz.tmp"), track)
                    feat["acoustic_track_path"] = str(track)
                results[sample_id] = feat
            except Exception as e:
                errors[sample_id] = f"{type(e).__name__}: {e}"
                feat = dict(sample_id=sample_id, **_row_metadata(row), acoustic_status="failed",
                            acoustic_error=errors[sample_id], acoustic_version=VERSION)
                results[sample_id] = feat
            cache_file.write(json.dumps({"sample_id": sample_id, "signature": signatures[sample_id], "features": feat}, ensure_ascii=False, allow_nan=False) + "\n")
            cache_file.flush()
            if i % progress_every == 0 or i == len(pending):
                print(f"Acoustic CUDA: {i}/{len(pending)} newly processed; cached={reused}; failures={len(errors)}; elapsed={time.monotonic()-started:.1f}s", flush=True)
    for row in selected:
        if row["sample_id"] not in results:
            results[row["sample_id"]] = dict(sample_id=row["sample_id"], **_row_metadata(row), acoustic_status="failed",
                                             acoustic_error=errors[row["sample_id"]], acoustic_version=VERSION)
    features = [results[r["sample_id"]] for r in selected]
    baselines = fit_baselines(features, int(cfg["min_baseline_clips"]))
    apply_baselines(features, baselines)
    quantiles = distribution_quantiles(features)
    _write_csv(output / "acoustic_features.csv", features)
    feature_fields = sorted({k for r in features for k in r if k not in original_fields})
    temp_manifest = output / "manifest_acoustic.csv.tmp"
    with temp_manifest.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, original_fields + feature_fields, extrasaction="raise")
        writer.writeheader()
        for row in rows:
            extra = results.get(row["sample_id"], {})
            merged = dict(row)
            merged.update({k: v for k, v in extra.items() if k not in original_fields})
            if not extra:
                merged["acoustic_status"] = "not_selected_smoke_limit" if row['sample_id'] in selected_all_ids and limit is not None else "not_selected_by_language_or_eligibility"
            writer.writerow(merged)
    os.replace(temp_manifest, output / "manifest_acoustic.csv")
    _write_csv(output / "acoustic_distribution_quantiles.csv", quantiles)
    _write_json(output / "normalization_baselines.json", {"fit_split": "train_only", "baselines": baselines})
    summary = {"version": VERSION, "manifest": str(manifest), "manifest_sha256": manifest_hash,
               "extractor_sha256": extractor_hash, "run_signature": run_signature, "settings": cfg,
               "language": language, "manifest_rows_preserved": len(rows), "eligible_rows": len(selected_all),
               "selected_rows": len(selected), "smoke_limit": limit,
               "successful": sum(r.get("acoustic_status") == "ok" for r in features),
               "failed": sum(r.get("acoustic_status") == "failed" for r in features),
               "cached_rows_reused": reused, "new_rows_attempted": len(pending),
               "tracks_requested": bool(tracks), "baseline_speakers": len(baselines),
               "normalization_available_rows": sum(r.get("acoustic_normalization_status") == "available_train_only" for r in features),
               "seconds": time.monotonic() - started, "output": str(output),
               "source_audio_modified": False, "existing_labels_modified": False,
               "emotion_inferred_from_acoustics": False, "native_intensity_preserved": True,
               "training_started": False,
               "limitations": ["Energy gate is not speech VAD; noise/breath can be active",
                               "YIN-like F0 is an estimate; inspect octave errors and low voicing confidence",
                               "Recording gain confounds dBFS; values are not calibrated physical dB SPL",
                               "Pitch and energy cannot define categorical emotion or verified intensity",
                               "No same-speaker TRAIN baseline means normalization remains unavailable",
                               "Baseline fit excludes >1% clipped, <10% voiced-active, no reliable F0 or pitch-boundary warning clips; source rows retained",
                               "Text rates are transcript proxies, not ASR-aligned syllable/articulation rates",
                               "No loudness normalization, clipping, silence removal, resplit or label replacement"]}
    _write_json(output / "summary.json", summary)
    _write_json(output / "failures.json", errors)
    return summary


def load_report(output):
    """Cheap cached report read; no CUDA/model loading or synthesis."""
    return json.loads((Path(output) / "summary.json").read_text(encoding="utf-8"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--language", choices=("en", "vi", "all"), default="en")
    p.add_argument("--limit", type=int)
    p.add_argument("--tracks", action="store_true")
    args = p.parse_args()
    print(json.dumps(run_preprocessing(args.manifest, args.output, args.language, args.limit, args.tracks), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
