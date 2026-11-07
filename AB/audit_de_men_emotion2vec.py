"""Audit 'Dế Mèn Phiêu Lưu Ký' Audiobook clips with emotion2vec_plus_large and acoustic pitch analysis.
Checks:
1. Emotion prediction by emotion2vec_plus_large (Acoustic SER).
2. Acoustic dynamics: Pitch F0 Std, F0 Range (Min to Max), and RMS Energy to detect flatness / monotone speech.
3. Detailed breakdown per clip.
"""
import sys
import os
import json
import time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import torchaudio
import librosa
from funasr import AutoModel

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

E2V_LARGE_DIR = Path(r"e:\KLTN\AB\external\modelscope_cache\models\iic--emotion2vec_plus_large\snapshots\master")
TIMELINE_PATH = Path(r"E:\KLTN\Output\Audiobook_De_Men_Expressive\timeline.json")
CLIPS_DIR = Path(r"E:\KLTN\Output\Audiobook_De_Men_Expressive\clips")
OUTPUT_DIR = Path(r"E:\KLTN\Output\Audiobook_De_Men_Expressive")

ALIASES = {
    "angry": "angry", "disgusted": "disgust", "disgust": "disgust",
    "fearful": "fear", "fear": "fear", "happy": "happy",
    "neutral": "neutral", "sad": "sad", "surprised": "surprise",
    "surprise": "surprise", "other": "other", "unknown": "unknown",
    "生气/angry": "angry", "厌恶/disgusted": "disgust", "恐惧/fearful": "fear",
    "开心/happy": "happy", "中立/neutral": "neutral", "难过/sad": "sad",
    "吃惊/surprised": "surprise"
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
    canonical = [ALIASES.get(str(lbl).rsplit("/", 1)[-1].strip().lower(), ALIASES.get(str(lbl), str(lbl))) for lbl in raw_labels]
    prob_map = dict(zip(canonical, [round(float(s), 4) for s in raw_scores]))
    top_idx = int(raw_scores.argmax())
    return {
        "pred": canonical[top_idx],
        "confidence": round(float(raw_scores[top_idx]), 4),
        "target_prob": round(float(prob_map.get(target_emotion, 0.0)), 4),
        "probabilities": prob_map
    }

def analyze_acoustic_pitch(audio_48k: np.ndarray, sr: int):
    # Downsample to 16k for fast pyin pitch extraction
    audio_16k = librosa.resample(audio_48k, orig_sr=sr, target_sr=16000)
    rms = float(np.sqrt(np.mean(audio_48k**2)))
    peak = float(np.max(np.abs(audio_48k)))
    peak_to_rms = round(peak / (rms + 1e-8), 2)
    
    try:
        f0, voiced_flag, _ = librosa.pyin(
            audio_16k,
            fmin=librosa.note_to_hz('C2'),
            fmax=librosa.note_to_hz('C7'),
            sr=16000,
            frame_length=1024
        )
        f0_clean = f0[~np.isnan(f0)]
        if len(f0_clean) > 0:
            f0_mean = round(float(np.mean(f0_clean)), 1)
            f0_std = round(float(np.std(f0_clean)), 1)
            f0_min = round(float(np.min(f0_clean)), 1)
            f0_max = round(float(np.max(f0_clean)), 1)
            f0_range = round(f0_max - f0_min, 1)
        else:
            f0_mean, f0_std, f0_min, f0_max, f0_range = 0.0, 0.0, 0.0, 0.0, 0.0
    except Exception:
        f0_mean, f0_std, f0_min, f0_max, f0_range = 0.0, 0.0, 0.0, 0.0, 0.0

    # Flatness heuristic: if f0_std < 20Hz and f0_range < 50Hz, speech is considered monotone/flat
    is_flat = bool(f0_std < 22.0 and f0_range < 60.0)
    flatness_level = "Phẳng / Ngang" if is_flat else ("Biến thiên mạnh (Giàu biểu cảm)" if f0_std > 35.0 else "Biến thiên vừa phải")

    return {
        "F0_Mean": f0_mean,
        "F0_Std": f0_std,
        "F0_Min": f0_min,
        "F0_Max": f0_max,
        "F0_Range": f0_range,
        "RMS_Energy": round(rms, 4),
        "Peak_to_RMS": peak_to_rms,
        "is_flat": is_flat,
        "flatness_evaluation": flatness_level
    }

def main():
    print("=" * 85)
    print("THẨM ĐỊNH CẢM XÚC SÁCH NÓI 'DẾ MÈN PHIÊU LƯU KÝ' BẰNG EMOTION2VEC_PLUS_LARGE")
    print(f"Mô hình: emotion2vec_plus_large ({E2V_LARGE_DIR})")
    print("=" * 85)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n[1] Nạp mô hình emotion2vec_plus_large lên {device}...")
    model = AutoModel(
        model=str(E2V_LARGE_DIR),
        hub="ms",
        device=device,
        disable_update=True,
        disable_progress_bar=True
    )
    print("Nạp mô hình thành công!\n")

    with open(TIMELINE_PATH, "r", encoding="utf-8") as f:
        timeline_data = json.load(f)

    entries = timeline_data.get("timeline", [])
    print(f"[2] Đang kiểm tra {len(entries)} phân đoạn âm thanh:\n")

    audit_results = []
    matches = 0

    for item in entries:
        seg_id = item["segment_id"]
        char = item["character"]
        target_emo = item["emotion"]
        clip_name = item["clip_file"]
        applied_text = item["applied_text"]
        clip_file = CLIPS_DIR / clip_name

        if not clip_file.exists():
            print(f"  [!] Thiếu file: {clip_file}")
            continue

        # 1. Acoustic pitch & energy dynamics
        audio_raw, sr = sf.read(str(clip_file))
        acoustic_stats = analyze_acoustic_pitch(audio_raw, sr)

        # 2. Emotion2Vec Inference
        audio_16k = load_audio_16k(clip_file)
        with torch.no_grad():
            raw_res = model.generate(input=audio_16k, fs=16000, granularity="utterance", extract_embedding=False)

        e2v_res = decode_output(raw_res, target_emotion=target_emo)
        pred_emo = e2v_res["pred"]
        conf = e2v_res["confidence"]
        is_match = (pred_emo == target_emo)
        if is_match:
            matches += 1

        match_str = "CHÍNH XÁC" if is_match else f"KHÁC ({pred_emo})"
        print(f"Segment {seg_id:02d} | Mục tiêu: {target_emo:8s} -> E2V Large: {pred_emo:8s} ({conf*100:5.1f}%) | Match: {match_str:12s} | F0 Std: {acoustic_stats['F0_Std']} Hz (Range: {acoustic_stats['F0_Range']} Hz) -> {acoustic_stats['flatness_evaluation']}")

        audit_results.append({
            "segment_id": seg_id,
            "character": char,
            "target_emotion": target_emo,
            "predicted_emotion": pred_emo,
            "confidence": conf,
            "is_match": is_match,
            "target_prob": e2v_res["target_prob"],
            "all_probabilities": e2v_res["probabilities"],
            "acoustic_metrics": acoustic_stats,
            "text": applied_text,
            "clip_file": clip_name
        })

    accuracy = round(matches / len(entries) * 100, 2)
    print("\n" + "=" * 85)
    print(f"TỔNG KẾT ĐÁNH GIÁ EMOTION2VEC LARGE:")
    print(f"  - Độ khớp cảm xúc trực tiếp: {matches}/{len(entries)} ({accuracy}%)")
    print(f"  - Đánh giá độ phẳng âm thanh (Acoustic Monotone):")
    for r in audit_results:
        ac = r["acoustic_metrics"]
        print(f"    + Seg {r['segment_id']:02d} ({r['target_emotion']:8s}): F0 Mean={ac['F0_Mean']}Hz, F0 Std={ac['F0_Std']}Hz, Range={ac['F0_Range']}Hz -> {ac['flatness_evaluation']}")
    print("=" * 85)

    # Save results JSON
    report_json_path = OUTPUT_DIR / "E2V_LARGE_AUDIT_REPORT.json"
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump({
            "model": "emotion2vec_plus_large",
            "total_segments": len(entries),
            "matches": matches,
            "accuracy_percent": accuracy,
            "results": audit_results
        }, f, ensure_ascii=False, indent=2)

    print(f"Đã lưu kết quả chi tiết tại: {report_json_path}")

if __name__ == "__main__":
    main()

