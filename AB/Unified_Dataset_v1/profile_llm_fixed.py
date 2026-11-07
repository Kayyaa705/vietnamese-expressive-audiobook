"""Measure Qwen emotion analysis latency on the same fixed 3-utterance set."""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(r"E:\KLTN\AB")
sys.path.insert(0, str(ROOT / "Unified_Dataset_v1"))
from v4_end_to_end_audiobook import LLMEmotionAnalyzer

BASE = ROOT / "MODELS/Qwen2.5-0.5B-Instruct"
LORA = ROOT / "MODELS/Qwen2.5-0.5B-Emotion-LoRA"
OUT = ROOT / "Output_profile_baseline_20261025"
UNITS = [
    {"id": 0, "character": "Người dẫn chuyện", "text": "Buổi sáng, con đường nhỏ vẫn yên tĩnh sau cơn mưa.", "original_line": ""},
    {"id": 1, "character": "Nhân vật nam", "text": "Tại sao anh lại nói dối tôi? Tôi đã tin anh đến vậy mà!", "original_line": ""},
    {"id": 2, "character": "Nhân vật nữ", "text": "Tôi... thực sự rất buồn khi phải nói lời chia tay cậu lúc này...", "original_line": ""},
]


def sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("LLM baseline requires CUDA.")
    analyzer = LLMEmotionAnalyzer(base_dir=BASE, lora_dir=LORA, device="cuda")
    sync_cuda()
    t0 = time.perf_counter()
    analyzer.load_model()
    sync_cuda()
    load_seconds = time.perf_counter() - t0

    sync_cuda()
    t0 = time.perf_counter()
    predicted = analyzer.analyze_units(UNITS, batch_size=4)
    sync_cuda()
    analysis_seconds = time.perf_counter() - t0

    report = {
        "created_at_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": torch.cuda.get_device_name(0),
        "base_model": str(BASE),
        "lora_model": str(LORA),
        "fixed_units": UNITS,
        "batch_size": 4,
        "model_load_seconds": load_seconds,
        "analysis_seconds": analysis_seconds,
        "analysis_seconds_per_unit": analysis_seconds / len(UNITS),
        "predictions": [
            {k: row.get(k) for k in ("id", "character", "emotion", "intensity", "confidence", "text")}
            for row in predicted
        ],
        "scope": "LLM-only; synthesis is measured separately in PROFILE_BASELINE.json",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "PROFILE_LLM_FIXED.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))

    del analyzer, predicted
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
