"""Capture deterministic codec-token sequences for inference ablation checks."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"E:\KLTN\AB")
sys.path.insert(0, str(ROOT / "Unified_Dataset_v1"))
from v4_end_to_end_audiobook import CalibratedAudiobookSynthesizer

CONFIG_DIR = ROOT / "Output_adversarial_pilot_20261022"
CHECKPOINT = CONFIG_DIR / "conditioner/pilot_adversarial_temporal/best.pt"
SEGMENTS = [
    {"id": 0, "character": "Người dẫn chuyện", "text": "Buổi sáng, con đường nhỏ vẫn yên tĩnh sau cơn mưa.", "emotion": "neutral", "intensity": 0.0, "pause_after": 0.40},
    {"id": 1, "character": "Nhân vật nam", "text": "Tại sao anh lại nói dối tôi? Tôi đã tin anh đến vậy mà!", "emotion": "angry", "intensity": 0.85, "pause_after": 0.35},
    {"id": 2, "character": "Nhân vật nữ", "text": "Tôi... thực sự rất buồn khi phải nói lời chia tay cậu lúc này...", "emotion": "sad", "intensity": 0.85, "pause_after": 0.40},
]
VOICE_MAP = {"Người dẫn chuyện": "Minh Quân", "Nhân vật nam": "Thái Sơn", "Nhân vật nữ": "Ngọc Linh"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True, help="Name for this captured variant")
    parser.add_argument("--compare", help="Optional previous NPZ file to compare exactly")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Token capture requires CUDA.")

    out_dir = ROOT / "Output_step2_ablation_20261025" / args.label
    out_dir.mkdir(parents=True, exist_ok=True)
    book = CalibratedAudiobookSynthesizer(CONFIG_DIR, CHECKPOINT)
    synth = book.synth.synth
    original = synth.generate_codes
    captured: list[np.ndarray] = []

    def capture(*call_args, **call_kwargs):
        codes, state = original(*call_args, **call_kwargs)
        captured.append(codes.detach().to("cpu").contiguous().numpy().copy())
        return codes, state

    synth.generate_codes = capture
    try:
        result = book.synthesize_audiobook(
            segments=SEGMENTS,
            character_voice_map=VOICE_MAP,
            output_dir=out_dir,
            book_title="fixed_3_utterance_tokens",
            expressive_mode=True,
        )
    finally:
        synth.generate_codes = original

    arrays = {f"codes_{i}": value for i, value in enumerate(captured)}
    token_path = out_dir / "codec_tokens.npz"
    np.savez_compressed(token_path, **arrays)
    hashes = [hashlib.sha256(value.tobytes()).hexdigest() for value in captured]
    report = {
        "label": args.label,
        "checkpoint": str(CHECKPOINT),
        "number_of_segments": len(captured),
        "code_shapes": [list(value.shape) for value in captured],
        "code_sha256": hashes,
        "audio_duration_seconds": result["duration_s"],
        "token_file": str(token_path),
        "wav_file": str(result["wav_path"]),
        "exact_match_to": None,
        "exact_match_per_segment": None,
    }
    if args.compare:
        with np.load(args.compare, allow_pickle=False) as reference:
            ref_arrays = [reference[f"codes_{i}"] for i in range(len(reference.files))]
        same_count = min(len(ref_arrays), len(captured))
        exact = [
            ref_arrays[i].shape == captured[i].shape and np.array_equal(ref_arrays[i], captured[i])
            for i in range(same_count)
        ]
        report["exact_match_to"] = str(Path(args.compare))
        report["exact_match_per_segment"] = exact
        report["exact_match_all"] = len(ref_arrays) == len(captured) and all(exact)
    report_path = out_dir / "TOKEN_COMPARISON.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
