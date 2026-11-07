"""Comprehensive Speech Emotion Recognition (SER) Audit across all Scenarios using emotion2vec.

Evaluates:
- Scenario 1: Chí Phèo - Thị Nở (Angry, Disgust, Happy, Surprise)
- Scenario 2: Khởi Nghiệp Công Nghệ (Fear, Happy, Neutral, Sad)
- Scenario 3: Bí Ẩn Vũ Trụ (Neutral, Surprise, Disgust, Happy)
"""
from __future__ import annotations

import os
import sys
import json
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

AUDIOBOOKS_ROOT = Path(r"E:\KLTN\AB\Output_adversarial_pilot_20261022\audiobooks")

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
    rec = result[0]
    raw_labels = rec.get("labels", [])
    raw_scores = np.asarray(rec.get("scores", []), dtype=float)
    canonical = [ALIASES.get(str(lbl).rsplit("/", 1)[-1].strip().lower(), str(lbl)) for lbl in raw_labels]
    prob_map = dict(zip(canonical, raw_scores.tolist()))
    top_idx = int(raw_scores.argmax())
    return {
        "pred": canonical[top_idx],
        "confidence": float(raw_scores[top_idx]),
        "target_prob": prob_map.get(target_emotion, 0.0),
        "probabilities": prob_map
    }

def audit_all():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 80)
    print("THẨM ĐỊNH TẤT CẢ CÁC ĐOẠN ÂM THANH BẰNG EMOTION2VEC (ACOUSTIC SER)")
    print(f"Thiết bị: {device}")
    print("=" * 80)

    model = AutoModel(
        model=str(SNAPSHOT_DIR),
        hub="hf",
        device=device,
        disable_update=True,
        disable_progress_bar=True
    )
    print("Nạp mô hình emotion2vec thành công!\n")

    scenario_dirs = [
        ("Scenario 2: Khởi Nghiệp Công Nghệ", AUDIOBOOKS_ROOT / "Scenario_2_Khoi_Nghiep_Cong_Nghe"),
        ("Scenario 1: Chí Phèo - Thị Nở", AUDIOBOOKS_ROOT / "Scenario_1_Chi_Pheo_Thi_No"),
        ("Scenario 3: Bí Ẩn Vũ Trụ", AUDIOBOOKS_ROOT / "Scenario_3_Tri_Thuc_Vu_Tru")
    ]

    all_reports = {}

    for title, s_dir in scenario_dirs:
        tl_path = s_dir / "timeline.json"
        if not tl_path.is_file():
            continue

        tl = json.loads(tl_path.read_text(encoding="utf-8"))
        entries = tl.get("timeline", [])
        print(f"\n>>> ĐÁNH GIÁ: {title} ({len(entries)} clips) <<<")

        matches = 0
        rows = []
        for entry in entries:
            clip_path = Path(entry["clip_path"])
            if not clip_path.is_file():
                continue
            audio = load_audio_16k(clip_path)
            with torch.no_grad():
                res = model.generate(input=audio, fs=16000, granularity="utterance", extract_embedding=False)
            dec = decode_output(res, entry["emotion"])
            is_match = (dec["pred"] == entry["emotion"])
            if is_match:
                matches += 1

            top3 = sorted(dec["probabilities"].items(), key=lambda x: x[1], reverse=True)[:3]
            top3_s = ", ".join([f"{k}:{v*100:.1f}%" for k, v in top3])

            print(f"[{entry['character']:16s}] Target: {entry['emotion']:8s} -> Pred: {dec['pred']:8s} ({dec['confidence']*100:5.1f}%) | Match: {'V' if is_match else 'X'} | Top: {top3_s}")

            rows.append({
                "id": entry["id"],
                "character": entry["character"],
                "voice": entry["voice_name"],
                "target_emotion": entry["emotion"],
                "predicted_emotion": dec["pred"],
                "confidence": dec["confidence"],
                "target_prob": dec["target_prob"],
                "is_match": is_match,
                "text": entry["text"]
            })

        acc = (matches / len(entries)) * 100 if entries else 0
        all_reports[title] = {
            "accuracy_percent": round(acc, 2),
            "matches": matches,
            "total": len(entries),
            "rows": rows
        }
        print(f"--> Tỷ lệ khớp: {acc:.1f}% ({matches}/{len(entries)})\n")

    # Persist aggregated audit report
    out_file = AUDIOBOOKS_ROOT / "EMOTION2VEC_ALL_SCENARIOS_REPORT.json"
    out_file.write_text(json.dumps(all_reports, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Báo cáo tổng hợp tất cả kịch bản đã lưu tại: {out_file}")

if __name__ == "__main__":
    audit_all()
