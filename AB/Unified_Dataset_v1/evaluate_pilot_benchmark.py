"""Evaluate the current Qwen LoRA emotion analyzer on the pilot benchmark.

This records model predictions only. Suggested labels are not treated as gold labels,
and no accuracy/F1 is computed until human annotation is complete.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from v4_end_to_end_audiobook import (  # noqa: E402
    BASE_LLM_DIR,
    LORA_LLM_DIR,
    SYSTEM_PROMPT,
    LLMEmotionAnalyzer,
    contextual_emotion_sanity_check,
)

DEFAULT_BENCHMARK = HERE / "eval_emotion_benchmark.json"
DEFAULT_OUTPUT_ROOT = HERE / "output_pilot_benchmark"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--base-model", type=Path, default=BASE_LLM_DIR)
    parser.add_argument("--lora", type=Path, default=LORA_LLM_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--device", choices=("cuda", "cpu"), default="cuda",
        help="Defaults to CUDA; CPU must be selected explicitly.",
    )
    return parser.parse_args()


def _parse_raw_success(raw_text: str, expected_id: int) -> bool:
    """Only used to flag whether the model returned a recognizable JSON item."""
    candidates: list[Any] = []
    try:
        value = json.loads(raw_text)
        if isinstance(value, dict):
            candidates = value.get("segments", [])
        elif isinstance(value, list):
            candidates = value
    except Exception:
        match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if match:
            try:
                value = json.loads(match.group(0))
                if isinstance(value, dict):
                    candidates = value.get("segments", [])
            except Exception:
                pass
    return any(
        isinstance(item, dict) and item.get("id") == expected_id
        and isinstance(item.get("emotion"), str)
        for item in candidates
    )


def main() -> int:
    args = _parse_args()
    benchmark_path = args.benchmark.resolve()
    if not benchmark_path.is_file():
        raise FileNotFoundError(f"Benchmark not found: {benchmark_path}")
    if not args.base_model.is_dir():
        raise FileNotFoundError(f"Base model not found: {args.base_model}")
    if not args.lora.is_dir():
        raise FileNotFoundError(f"LoRA adapter not found: {args.lora}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable in this Python environment. No CPU fallback was used. "
            "Run with a CUDA-enabled PyTorch environment, or explicitly pass --device cpu."
        )

    data = json.loads(benchmark_path.read_text(encoding="utf-8-sig"))
    records = data.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("Benchmark must contain a non-empty 'records' list.")
    ids = [record.get("id") for record in records]
    if any(not isinstance(item, str) or not item for item in ids):
        raise ValueError("Every benchmark record must have a non-empty string id.")
    if len(ids) != len(set(ids)):
        raise ValueError("Benchmark contains duplicate record IDs.")
    for record in records:
        if not isinstance(record.get("text"), str) or not record["text"].strip():
            raise ValueError(f"Missing text for record {record.get('id')}.")

    output_dir = args.output_dir or (
        DEFAULT_OUTPUT_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)

    analyzer = LLMEmotionAnalyzer(
        base_dir=args.base_model,
        lora_dir=args.lora,
        device=args.device,
    )
    analyzer.load_model()
    predictions: list[dict[str, Any]] = []
    try:
        for index, record in enumerate(records, start=1):
            unit_id = index
            unit = {
                "id": unit_id,
                "character": "speaker",
                "text": record["text"],
            }
            payload = {
                "previous_context": [],
                "units_to_label": [unit],
            }
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ]
            prompt = analyzer.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = analyzer.tokenizer(prompt, return_tensors="pt").to(analyzer.device)
            with torch.inference_mode():
                generated = analyzer.model.generate(
                    **inputs,
                    max_new_tokens=220,
                    do_sample=False,
                )
            answer_tokens = generated[0, inputs.input_ids.shape[1]:]
            raw_text = analyzer.tokenizer.decode(
                answer_tokens, skip_special_tokens=True
            ).strip()
            parsed = analyzer._parse_json_response(raw_text, [unit])[0]
            raw_emotion = parsed["emotion"]
            after_rules = contextual_emotion_sanity_check([dict(parsed)])[0]
            predictions.append({
                "id": record["id"],
                "text": record["text"],
                "context_reference_only": record.get("context"),
                "context_sent_to_model": False,
                "suggested_label_unverified": record.get("suggested_label"),
                "gold_label": record.get("gold_label"),
                "split": record.get("split"),
                "source": record.get("source"),
                "raw_model_emotion": raw_emotion,
                "pipeline_emotion_after_rules": after_rules["emotion"],
                "rule_changed_emotion": raw_emotion != after_rules["emotion"],
                "model_intensity": parsed["intensity"],
                "model_reported_confidence_not_calibrated": parsed["confidence"],
                "parse_success": _parse_raw_success(raw_text, unit_id),
                "raw_model_response": raw_text,
            })
            print(
                f"[{index:02d}/{len(records)}] {record['id']}: "
                f"model={raw_emotion}, after_rules={after_rules['emotion']}, "
                f"confidence={parsed['confidence']:.2f}"
            )
    finally:
        analyzer.unload()

    report = {
        "benchmark": str(benchmark_path),
        "record_count": len(predictions),
        "model": str(args.base_model),
        "lora": str(args.lora),
        "device": args.device,
        "evaluation_mode": "one item per generation; no cross-item previous context",
        "context_note": (
            "The benchmark context is retained for annotators/reporting but is not sent "
            "to the current production analyzer, which only passes character and text."
        ),
        "label_note": (
            "suggested_label is unverified and is not treated as gold; no accuracy or F1 "
            "is computed. Model-reported confidence is not calibrated confidence."
        ),
        "predictions": predictions,
    }
    json_path = output_dir / "predictions.json"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    csv_path = output_dir / "predictions.csv"
    columns = [
        "id", "split", "suggested_label_unverified", "gold_label",
        "raw_model_emotion", "pipeline_emotion_after_rules", "rule_changed_emotion",
        "model_intensity", "model_reported_confidence_not_calibrated", "parse_success",
        "context_sent_to_model", "text", "context_reference_only", "raw_model_response",
    ]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(predictions)

    print(f"\nSaved: {json_path}")
    print(f"Saved: {csv_path}")
    print("No accuracy/F1 was calculated because human gold labels are pending.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
