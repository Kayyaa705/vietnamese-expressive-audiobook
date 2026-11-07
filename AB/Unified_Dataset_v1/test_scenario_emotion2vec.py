"""Audit Emotional Audiobook Clips using emotion2vec (Acoustic SER).

Checks:
- Scenario 2: 'Khởi Nghiệp Công Nghệ' clips (and all 3 scenarios if available).
- Measures emotion2vec predicted emotion, confidence, and target emotion probability.
- Outputs detailed confusion and agreement report.
"""
from __future__ import annotations

import os
import sys
import json
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import soundfile as sf
import torch
import torchaudio
from funasr import AutoModel

SNAPSHOT_DIR = Path(
    r"C:\Users\TAN DUC\.cache\huggingface\hub\models--emotion2vec--emotion2vec_plus_base\snapshots\b318240bfe67db81a8c572ecb37ce9c3759b81c9"
)

TIMELINE_PATH = Path(
    r"E:\KLTN\AB\Output_adversarial_pilot_20261022\audiobooks\Scenario_2_Khoi_Nghiep_Cong_Nghe\timeline.json"
)

ALIASES = {
    "angry": "angry", "disgusted": "disgust", "disgust": "disgust",
    "fearful": "fear", "fear": "fear", "happy": "happy",
    "neutral": "neutral", "sad": "sad", "surprised": "surprise",
    "surprise": "surprise", "other": "other", "unknown": "unknown"
}


def load_audio_16k(wav_path: Path) -> np.ndarray:
    data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr != 16000:
        tensor = torch.from_numpy(mono).unsqueeze(0)
        resampled = torchaudio.functional.resample(tensor, orig_freq=sr, new_freq=16000)
        mono = resampled.squeeze(0).numpy()
    return np.ascontiguousarray(mono, dtype=np.float32)


def decode_output(result, target_emotion=None):
    if not isinstance(result, list) or len(result) != 1:
        raise ValueError("emotion2vec output must be a single-item list")
    rec = result[0]
    raw_labels = rec.get("labels", [])
    raw_scores = np.asarray(rec.get("scores", []), dtype=float)

    canonical = [ALIASES.get(str(lbl).rsplit("/", 1)[-1].strip().lower(), str(lbl)) for lbl in raw_labels]
    prob_map = dict(zip(canonical, raw_scores.tolist()))
    top_idx = int(raw_scores.argmax())
    top_pred = canonical[top_idx]
    top_conf = float(raw_scores[top_idx])

    return {
        "pred": top_pred,
        "confidence": top_conf,
        "target_prob": prob_map.get(target_emotion, 0.0),
        "probabilities": prob_map
    }


def run_audit():
    print("=" * 80)
    print("KIỂM TRA CẢM XÚC ÂM THANH BẰNG EMOTION2VEC (ACOUSTIC SPEECH EMOTION RECOGNITION)")
    print(f"Mô hình: emotion2vec_plus_base (Local Snapshot: {SNAPSHOT_DIR.name[:12]}...)")
    print(f"File Timeline: {TIMELINE_PATH}")
    print("=" * 80)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Nạp mô hình lên thiết bị: {device}...")
    model = AutoModel(
        model=str(SNAPSHOT_DIR),
        hub="hf",
        device=device,
        disable_update=True,
        disable_progress_bar=True
    )
    print("Nạp mô hình thành công!\n")

    timeline_data = json.loads(TIMELINE_PATH.read_text(encoding="utf-8"))
    entries = timeline_data.get("timeline", [])

    results = []
    matches = 0

    print(f"Đang thẩm định {len(entries)} đoạn audio trong '{timeline_data.get('title', 'Kịch bản')}':\n")

    for entry in entries:
        clip_path = Path(entry["clip_path"])
        target_emo = entry["emotion"]
        char = entry["character"]
        voice = entry["voice_name"]
        text = entry["text"]

        if not clip_path.is_file():
            print(f"  [!] Không tìm thấy file: {clip_path}")
            continue

        audio_16k = load_audio_16k(clip_path)

        with torch.no_grad():
            raw_res = model.generate(input=audio_16k, fs=16000, granularity="utterance", extract_embedding=False)

        res = decode_output(raw_res, target_emotion=target_emo)
        pred = res["pred"]
        conf = res["confidence"]
        is_match = (pred == target_emo)
        if is_match:
            matches += 1

        print(f"--- [Đoạn #{entry['id'] + 1}] {char} ({voice}) ---")
        print(f"  Lời thoại: \"{text}\"")
        print(f"  Cảm xúc mục tiêu: {target_emo.upper()} (Cường độ: {entry.get('intensity', 0):.2f})")
        print(f"  emotion2vec đoán: {pred.upper()} (Độ tin cậy: {conf * 100:.1f}%)")
        print(f"  Xác suất cảm xúc mục tiêu ({target_emo}): {res['target_prob'] * 100:.1f}%")

        # Top 3 emotions
        sorted_probs = sorted(res["probabilities"].items(), key=lambda x: x[1], reverse=True)[:3]
        top3_str = ", ".join([f"{k}: {v*100:.1f}%" for k, v in sorted_probs])
        print(f"  Top 3 phân bố: {top3_str}")
        print(f"  Đánh giá: {'ĐÚNG (Khớp hoàn toàn)' if is_match else 'LỆCH (Xem phân bố)'}")
        print()

        results.append({
            "id": entry["id"],
            "character": char,
            "voice": voice,
            "text": text,
            "target": target_emo,
            "pred": pred,
            "conf": conf,
            "target_prob": res["target_prob"],
            "probabilities": res["probabilities"],
            "is_match": is_match
        })

    acc = (matches / len(entries)) * 100 if entries else 0.0
    print("=" * 80)
    print(f"TỔNG KẾT THẨM ĐỊNH EMOTION2VEC TRÊN KỊCH BẢN '{timeline_data.get('title')}':")
    print(f"- Tỷ lệ khớp nhãn hoàn toàn: {acc:.1f}% ({matches}/{len(entries)})")
    print("=" * 80)

    # Save detailed evaluation JSON
    out_eval_path = TIMELINE_PATH.parent / "emotion2vec_audit_report.json"
    out_eval_path.write_text(json.dumps({
        "scenario": timeline_data.get("title"),
        "accuracy_percent": acc,
        "matches": matches,
        "total": len(entries),
        "results": results
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Báo cáo chi tiết đã lưu tại: {out_eval_path}")


if __name__ == "__main__":
    run_audit()
