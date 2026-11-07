"""Audit all 14 files in e:\KLTN\Output\14_Emotions_Expressive with emotion2vec_plus_large and acoustic dynamics."""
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
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

E2V_LARGE_DIR = Path(r"e:\KLTN\AB\external\modelscope_cache\models\iic--emotion2vec_plus_large\snapshots\master")
DIR_14 = Path(r"e:\KLTN\Output\14_Emotions_Expressive")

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

def analyze_acoustic(audio_48k: np.ndarray, sr: int):
    audio_16k = librosa.resample(audio_48k, orig_sr=sr, target_sr=16000)
    rms = float(np.sqrt(np.mean(audio_48k**2)))
    peak = float(np.max(np.abs(audio_48k)))
    peak_to_rms = round(peak / (rms + 1e-8), 2)
    
    try:
        f0, _, _ = librosa.pyin(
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

    return {
        "F0_Mean": f0_mean,
        "F0_Std": f0_std,
        "F0_Min": f0_min,
        "F0_Max": f0_max,
        "F0_Range": f0_range,
        "RMS_Energy": round(rms, 4),
        "Peak_to_RMS": peak_to_rms
    }

def main():
    print("=" * 85)
    print("KIỂM ĐỊNH 14 FILE ÂM THANH MASTER BẰNG EMOTION2VEC_PLUS_LARGE")
    print(f"Thư mục: {DIR_14}")
    print("=" * 85)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n[1] Nạp mô hình emotion2vec_plus_large trên {device}...")
    model = AutoModel(
        model=str(E2V_LARGE_DIR),
        hub="ms",
        device=device,
        disable_update=True,
        disable_progress_bar=True
    )
    print("Mô hình đã sẵn sàng!\n")

    csv_path = DIR_14 / "thong_tin_14_am_thanh_cam_xuc.csv"
    df_meta = pd.read_csv(csv_path)

    emo_map_vi_en = {
        "Trung tính": "neutral", "Vui vẻ": "happy", "Buồn bã": "sad",
        "Giận dữ": "angry", "Sợ hãi": "fear", "Ghê tởm": "disgust",
        "Ngạc nhiên": "surprise"
    }

    results = []
    matches = 0

    for idx, row in df_meta.iterrows():
        fname = row["File_Audio"]
        fpath = DIR_14 / fname
        target_vi = row["Cam_Xuc"]
        target_en = emo_map_vi_en.get(target_vi, "neutral")
        gender = row["Gioi_Tinh"]

        if not fpath.exists():
            print(f"[!] Thiếu file: {fpath}")
            continue

        audio_raw, sr = sf.read(str(fpath))
        ac_stats = analyze_acoustic(audio_raw, sr)

        audio_16k = load_audio_16k(fpath)
        with torch.no_grad():
            raw_res = model.generate(input=audio_16k, fs=16000, granularity="utterance", extract_embedding=False)

        res = decode_output(raw_res, target_emotion=target_en)
        pred = res["pred"]
        conf = res["confidence"]
        is_match = (pred == target_en)
        if is_match:
            matches += 1

        top3 = sorted(res["probabilities"].items(), key=lambda x: -x[1])[:3]
        match_str = "CHÍNH XÁC" if is_match else f"KHÁC ({pred})"

        print(f"[{idx+1:02d}/14] {gender:3s} | Mục tiêu: {target_vi:10s} ({target_en:8s}) -> E2V: {pred:8s} ({conf*100:5.1f}%) | {match_str:14s} | F0 Std: {ac_stats['F0_Std']:4.1f} Hz | Range: {ac_stats['F0_Range']:5.1f} Hz")

        results.append({
            "STT": idx + 1,
            "File_Audio": fname,
            "Gioi_Tinh": gender,
            "Cam_Xuc_Muc_Tieu": target_vi,
            "Target_Emotion_En": target_en,
            "E2V_Predicted": pred,
            "Confidence": conf,
            "Is_Match": is_match,
            "Target_Prob": res["target_prob"],
            "Top_3_Probs": str(top3),
            "F0_Mean_Hz": ac_stats["F0_Mean"],
            "F0_Std_Hz": ac_stats["F0_Std"],
            "F0_Range_Hz": ac_stats["F0_Range"],
            "RMS_Energy": ac_stats["RMS_Energy"],
            "Peak_to_RMS": ac_stats["Peak_to_RMS"],
            "Noi_Dung": row["Noi_Dung"]
        })

    acc = round(matches / len(df_meta) * 100, 2)
    print("\n" + "=" * 85)
    print(f"TỔNG KẾT ĐỘ KHỚP SER: {matches}/{len(df_meta)} ({acc}%)")
    print("=" * 85)

    df_res = pd.DataFrame(results)
    out_csv = DIR_14 / "audit_emotion2vec_large_14.csv"
    df_res.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"Đã lưu kết quả thẩm định tại: {out_csv}")

if __name__ == "__main__":
    main()

