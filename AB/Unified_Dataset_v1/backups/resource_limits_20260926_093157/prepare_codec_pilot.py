"""Prepare a small, resumable VieNeu v3 Turbo codec pilot from QC-ready rows.

This is deliberately a pilot, not a 103k-row codec job. English emotion labels
remain source labels; Vietnamese rows have emotion=unknown and are used only as
pronunciation/content anchors. The official SDK's ONNX path provides the same
phonemizer, MOSS codec, and speaker encoder as inference.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np

from audio_loader import iter_arrow_audio_24k, load_audio_24k


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "manifest_prepared.csv"
OUT = ROOT / "codec_pilot"
MODEL = "pnnbao-ump/VieNeu-TTS-v3-Turbo"
# The cached MOSS ONNX encoder currently emits one deterministic right-padding
# frame after the real audio frames.  It is removed only after an exact signature
# check; a changed codec export therefore fails loudly instead of silently cutting
# a real frame.
CODEC_PAD_FRAME = np.asarray([455, 82, 1015, 336, 969, 743, 352, 263,
                              61, 8, 105, 557, 376, 239, 611, 420],
                             dtype=np.int64)


def _local_hf_snapshot(repo_dir_name: str, required: tuple[str, ...]) -> Path:
    """Resolve a complete Hugging Face snapshot without making network calls."""
    hub = Path.home() / ".cache" / "huggingface" / "hub" / repo_dir_name / "snapshots"
    if not hub.is_dir():
        raise FileNotFoundError(f"Hugging Face cache not found: {hub}")
    candidates = []
    for snap in hub.iterdir():
        if not snap.is_dir():
            continue
        if all((snap / item).is_file() for item in required):
            candidates.append(snap)
    if not candidates:
        raise FileNotFoundError(
            f"No complete local snapshot in {hub}; missing one of {required}"
        )
    # Prefer the newest snapshot because the cache may contain older exports.
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _local_model_engine():
    """Create the CPU ONNX engine from the already cached model artifacts.

    The VieNeu wrapper intentionally downloads optional Hub files when it receives
    a repo id.  Cell 16 is a reproducible preprocessing step, so it must be
    entirely offline and must use explicit local graph/codec directories.
    """
    graph_snapshot = _local_hf_snapshot(
        "models--pnnbao-ump--VieNeu-TTS-v3-Turbo",
        (
            "onnx_update/config.json",
            "onnx_update/tokenizer.json",
            "onnx_update/vieneu_prefill.onnx",
            "onnx_update/vieneu_decode_step.onnx",
            "onnx_update/vieneu_acoustic_cached.onnx",
            "onnx_update/vieneu_backbone_shared.data",
            "onnx_update/vieneu_v3_heads.npz",
        ),
    )
    # Root cloning artifacts are in a separate snapshot in the local cache.
    root_snapshot = _local_hf_snapshot(
        "models--pnnbao-ump--VieNeu-TTS-v3-Turbo",
        ("speaker_encoder.onnx",),
    )
    codec_snapshot = _local_hf_snapshot(
        "models--OpenMOSS-Team--MOSS-Audio-Tokenizer-Nano-ONNX",
        (
            "moss_audio_tokenizer_encode.onnx",
            "moss_audio_tokenizer_encode.data",
            "moss_audio_tokenizer_decode_full.onnx",
            "moss_audio_tokenizer_decode_shared.data",
        ),
    )
    from vieneu._v3_turbo_engine.onnx_runtime_lite import OnnxV3LiteEngine

    print(f"Using local VieNeu graph snapshot: {graph_snapshot}", flush=True)
    print(f"Using local VieNeu root snapshot:  {root_snapshot}", flush=True)
    print(f"Using local MOSS codec snapshot:   {codec_snapshot}", flush=True)
    engine = OnnxV3LiteEngine(
        checkpoint_path=str(root_snapshot),
        onnx_dir=str(graph_snapshot / "onnx_update"),
        codec_dir=str(codec_snapshot),
        threads=2,
    )
    return engine

def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def selected_rows(per_english_group: int, per_vi_group: int) -> list[dict[str, str]]:
    with MANIFEST.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    english = [r for r in rows if r["language"] == "en" and r["use_tts_training"] == "1"
               and r["preprocess_status"] == "ready" and r["text_normalized"]]
    vietnamese = [r for r in rows if r["language"] == "vi" and r["use_tts_training"] == "1"
                  and r["preprocess_status"] == "ready" and r["text_normalized"]]
    counts = Counter()
    chosen = []
    for row in sorted(english, key=lambda r: r["sample_id"]):
        # Native intensity is not used as a cross-corpus numeric target here.
        key = (row["split"], row["source_dataset"], row["emotion"], row["gender"])
        if row["split"] not in {"train", "val"} or counts[key] >= per_english_group:
            continue
        chosen.append(row)
        counts[key] += 1
    for row in sorted(vietnamese, key=lambda r: r["sample_id"]):
        key = (row["split"], "vi_anchor", row["gender"])
        if row["split"] not in {"train", "val"} or counts[key] >= per_vi_group:
            continue
        chosen.append(row)
        counts[key] += 1
    return chosen


def phonemize(text: str) -> str:
    from vieneu_utils.phonemize_text import normalize_to_chunks_v3_with_gaps, phonemize_text_with_emotions

    chunks, _ = normalize_to_chunks_v3_with_gaps(text, max_chars=1_000_000)
    return " ".join(phonemize_text_with_emotions(chunk) for chunk in chunks).strip()


def prepare_one(row, waveform, rate, engine, speaker_encoder):
    phones = phonemize(row["text_normalized"])
    if not phones:
        raise ValueError("empty_phonemes")
    codes = np.asarray(engine._encode_ref_wav(waveform, rate), dtype=np.int64)
    embedding = np.asarray(speaker_encoder.embed(waveform, rate), dtype=np.float32).reshape(-1)
    if codes.ndim != 2 or codes.shape[1] != 16 or len(codes) == 0:
        raise ValueError(f"bad_codec_shape:{codes.shape}")
    pad_frames_removed = 0
    if len(codes) > 1 and np.array_equal(codes[-1], CODEC_PAD_FRAME):
        codes = codes[:-1]
        pad_frames_removed = 1
    if len(codes) == 0:
        raise ValueError("codec_only_pad_frame")
    if embedding.shape != (192,) or not np.isfinite(embedding).all():
        raise ValueError(f"bad_speaker_embedding:{embedding.shape}")
    return {
        "sample_id": row["sample_id"],
        "feature_sample_id": row["source_sample_id"] if row["language"] == "en" else "",
        "source_dataset": row["source_dataset"],
        "split": row["split"], "speaker_id": row["speaker_id"],
        "gender": row["gender"], "language": row["language"],
        "emotion": row["emotion"], "emotion_source": row["emotion_source"],
        "intensity_level_native": row["intensity_level"],
        "intensity_scale_native": row["intensity_scale_native"],
        "text": row["text_normalized"], "phones": phones,
        "codes": codes.tolist(), "speaker_embedding": embedding.tolist(),
        "codec_pad_frames_removed": pad_frames_removed,
        "duration_s": len(waveform) / rate,
        "phoneme_source": "VieNeu_v3_normalizer_and_phonemizer",
        "emotion_training": row["use_emotion_training"] == "1",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-english-group", type=int, default=1)
    parser.add_argument("--per-vi-group", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()
    if not MANIFEST.is_file():
        raise FileNotFoundError(f"Run preprocess_dataset.py first: {MANIFEST}")
    rows = selected_rows(args.per_english_group, args.per_vi_group)
    print(f"Selected {len(rows)} train/val clips: {dict(Counter((r['language'], r['split']) for r in rows))}", flush=True)
    if args.dry_run:
        return
    import psutil
    available = psutil.virtual_memory().available / 2**30
    if available < 8:
        raise RuntimeError(f"Only {available:.1f} GB RAM available; codec pilot requires >=8 GB free")
    if os.name == "nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    # The preparation path is CPU/ONNX, not a GPU training run.  Construct the
    # engine directly with local cache paths so no hidden Hub request can block
    # the notebook when the network is unavailable.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    engine = _local_model_engine()
    speaker_encoder = engine._ensure_speaker_encoder()
    OUT.mkdir(exist_ok=True)
    success = []
    failures = []
    english = [r for r in rows if r["language"] == "en"]
    vietnamese = [r for r in rows if r["language"] == "vi"]
    for row in english:
        dest = OUT / (row["sample_id"].replace(":", "_") + ".json")
        if dest.is_file():
            success.append(row["sample_id"])
            continue
        try:
            waveform, rate = load_audio_24k(row)
            rec = prepare_one(row, waveform, rate, engine, speaker_encoder)
            atomic_json(dest, rec)
            success.append(row["sample_id"])
        except Exception as error:
            failures.append({"sample_id": row["sample_id"], "error": str(error)[:300]})
    for row, waveform, rate in iter_arrow_audio_24k(vietnamese):
        dest = OUT / (row["sample_id"].replace(":", "_") + ".json")
        if dest.is_file():
            success.append(row["sample_id"])
            continue
        try:
            rec = prepare_one(row, waveform, rate, engine, speaker_encoder)
            atomic_json(dest, rec)
            success.append(row["sample_id"])
        except Exception as error:
            failures.append({"sample_id": row["sample_id"], "error": str(error)[:300]})
    # Verify that the known deterministic pad frame was removed and that no
    # unexpected fixed tail remains in the prepared target codes.
    endings = Counter()
    removed = Counter()
    for sid in success:
        rec = json.loads((OUT / (sid.replace(":", "_") + ".json")).read_text(encoding="utf-8"))
        endings[rec["codes"][-1][0]] += 1
        removed[int(rec.get("codec_pad_frames_removed", 0))] += 1
    pad_warning = None
    if len(success) >= 20 and endings.most_common(1)[0][1] / len(success) > 0.5:
        pad_warning = "over_50pct_same_last_codebook0_frame_after_sanitization"
    report = {"selected": len(rows), "encoded": len(success), "failed": failures,
              "last_codebook0_distribution": dict(endings),
              "codec_pad_frames_removed": dict(removed),
              "pad_frame_signature": CODEC_PAD_FRAME.tolist(),
              "pad_frame_warning": pad_warning,
              "all_vietnamese_emotion_unknown": all(r["emotion"] == "unknown" for r in vietnamese)}
    (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if failures or pad_warning:
        raise RuntimeError("Codec pilot has failures or pad-frame warning; training blocked")


if __name__ == "__main__":
    main()
