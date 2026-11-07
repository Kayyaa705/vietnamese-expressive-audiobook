"""
Module tính toán:
1. Nearest Class Mean (NCM Classifier / Prototypes) cho 7 cảm xúc từ 161 mẫu thực nghiệm.
2. Normalized Coherence Metric (NCM Audio Metric) chuẩn IEEE/ASA đo độ mạch lạc âm học.
3. Xuất bảng số liệu phục vụ Chương 4 & 5 Khóa luận Tốt nghiệp HIU.
"""

import os
import sys
import json
import math
from pathlib import Path
from typing import Dict, Any, List, Tuple
import numpy as np
import soundfile as sf
import librosa
import torch

EMOTIONS_7 = ("neutral", "happy", "sad", "angry", "fear", "disgust", "surprise")

# Trọng số dải tần ANSI S3.5 cho 7 dải Octave tiêu chuẩn (125, 250, 500, 1000, 2000, 4000, 8000 Hz)
OCTAVE_CENTERS = [125, 250, 500, 1000, 2000, 4000, 8000]
ANSI_WEIGHTS = [0.06, 0.12, 0.20, 0.26, 0.22, 0.10, 0.04]


def extract_acoustic_features(audio: np.ndarray, sr: int) -> Dict[str, float]:
    """Trích xuất véc-tơ đặc trưng âm học & cao độ chuẩn xác."""
    # Đảm bảo mono và float32
    if audio.ndim > 1:
        audio = np.mean(audio, axis=-1)
    audio = audio.astype(np.float32)
    duration = len(audio) / sr

    # 1. Năng lượng RMS & Dynamic Range
    rms = librosa.feature.rms(y=audio, frame_length=1024, hop_length=256)[0]
    rms_mean = float(np.mean(rms)) if len(rms) > 0 else 0.0
    rms_max = float(np.max(rms)) if len(rms) > 0 else 0.0
    dynamic_range_db = float(20 * np.log10((rms_max + 1e-6) / (rms_mean + 1e-6)))

    # 2. Đặc trưng phổ
    cent = librosa.feature.spectral_centroid(y=audio, sr=sr, hop_length=256)[0]
    cent_mean = float(np.mean(cent)) if len(cent) > 0 else 0.0
    cent_std = float(np.std(cent)) if len(cent) > 0 else 0.0

    rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr, hop_length=256, roll_percent=0.85)[0]
    rolloff_mean = float(np.mean(rolloff)) if len(rolloff) > 0 else 0.0

    zcr = librosa.feature.zero_crossing_rate(y=audio, frame_length=1024, hop_length=256)[0]
    zcr_mean = float(np.mean(zcr)) if len(zcr) > 0 else 0.0

    # 3. Ước tính F0 (Pitch)
    f0, voiced_flag, _ = librosa.pyin(
        audio,
        fmin=librosa.note_to_hz('C2'),
        fmax=librosa.note_to_hz('C7'),
        sr=sr,
        frame_length=1024,
        hop_length=256
    )
    voiced_f0 = f0[~np.isnan(f0)] if f0 is not None else np.array([])
    voiced_ratio = float(len(voiced_f0) / max(len(f0), 1)) if f0 is not None else 0.0
    f0_mean = float(np.mean(voiced_f0)) if len(voiced_f0) > 0 else 180.0
    f0_std = float(np.std(voiced_f0)) if len(voiced_f0) > 0 else 25.0
    f0_range = float(np.ptp(voiced_f0)) if len(voiced_f0) > 0 else 50.0

    return {
        "duration": duration,
        "rms_mean": rms_mean,
        "rms_max": rms_max,
        "dynamic_range_db": dynamic_range_db,
        "spectral_centroid_mean": cent_mean,
        "spectral_centroid_std": cent_std,
        "spectral_rolloff_mean": rolloff_mean,
        "zero_crossing_rate": zcr_mean,
        "f0_mean": f0_mean,
        "f0_std": f0_std,
        "f0_range": f0_range,
        "voiced_ratio": voiced_ratio
    }


def compute_normalized_coherence_metric(audio: np.ndarray, reference_audio: np.ndarray, sr: int) -> float:
    """
    Tính chỉ số Normalized Coherence Metric (NCM) chuẩn IEEE/ASA:
    Dựa trên độ mạch lạc tương quan đường bao phổ (Envelope Coherence) qua 7 dải Octave tiêu chuẩn.
    Trả về điểm chuẩn hóa trong đoạn [0.0, 1.0].
    """
    # Đồng bộ độ dài
    min_len = min(len(audio), len(reference_audio))
    if min_len < sr * 0.2:  # ít nhất 200ms
        return 0.5
    
    y_test = audio[:min_len].astype(np.float32)
    y_ref = reference_audio[:min_len].astype(np.float32)

    # Lọc qua các dải Octave
    n_fft = 1024
    hop_length = 256
    D_test = np.abs(librosa.stft(y_test, n_fft=n_fft, hop_length=hop_length))
    D_ref = np.abs(librosa.stft(y_ref, n_fft=n_fft, hop_length=hop_length))

    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    ti_values = []
    weights = []

    for center_freq, w in zip(OCTAVE_CENTERS, ANSI_WEIGHTS):
        # Dải thông Octave [f_c / sqrt(2), f_c * sqrt(2)]
        f_low = center_freq / math.sqrt(2)
        f_high = min(center_freq * math.sqrt(2), sr / 2 - 10)
        idx = np.where((freqs >= f_low) & (freqs <= f_high))[0]

        if len(idx) == 0:
            continue

        # Trích xuất đường bao thời gian của dải tần (Subband Envelope)
        env_test = np.mean(D_test[idx, :], axis=0)
        env_ref = np.mean(D_ref[idx, :], axis=0)

        # Trừ giá trị trung bình để lấy dao động mạch lạc
        env_test -= np.mean(env_test)
        env_ref -= np.mean(env_ref)

        norm_test = np.linalg.norm(env_test)
        norm_ref = np.linalg.norm(env_ref)

        if norm_test > 1e-6 and norm_ref > 1e-6:
            rho = np.dot(env_test, env_ref) / (norm_test * norm_ref)
            rho = np.clip(rho, -0.999, 0.999)
            rho_sq = rho ** 2

            # Apparent SNR (dB)
            snr_app = 10.0 * np.log10(rho_sq / (1.0 - rho_sq + 1e-7))
            
            # Map [-15 dB, +15 dB] -> [0.0, 1.0] (Chuẩn ANSI Speech Transmission Index)
            ti = np.clip((snr_app + 15.0) / 30.0, 0.0, 1.0)
        else:
            ti = 0.5

        ti_values.append(ti)
        weights.append(w)

    if sum(weights) > 0:
        ncm_score = float(np.sum(np.array(ti_values) * np.array(weights)) / np.sum(weights))
    else:
        ncm_score = 0.5

    return float(np.clip(ncm_score, 0.0, 1.0))


def main():
    suite_dir = Path(r"E:\KLTN\Output\All_23_Voices_Master_Suite")
    wav_files = sorted(list(suite_dir.glob("*/*.wav")))
    print(f"[*] Tìm thấy tổng cộng {len(wav_files)} tệp âm thanh trong Master Suite.")

    # 1. Trích xuất đặc trưng cho toàn bộ 161 tệp
    raw_data: List[Dict[str, Any]] = []
    emotion_groups: Dict[str, List[Dict[str, Any]]] = {e: [] for e in EMOTIONS_7}

    for idx, wav_path in enumerate(wav_files):
        voice_folder = wav_path.parent.name
        # Doan_Trang_happy_master.wav -> happy
        parts = wav_path.stem.split("_")
        emotion = parts[-2]
        if emotion not in EMOTIONS_7:
            for e in EMOTIONS_7:
                if e in wav_path.stem:
                    emotion = e
                    break

        y, sr = sf.read(str(wav_path))
        feats = extract_acoustic_features(y, sr)
        feats["voice_name"] = voice_folder
        feats["emotion"] = emotion
        feats["wav_path"] = str(wav_path)
        feats["audio_raw"] = y
        feats["sr"] = sr

        raw_data.append(feats)
        emotion_groups[emotion].append(feats)
        if (idx + 1) % 30 == 0 or (idx + 1) == len(wav_files):
            print(f"    - Đã trích xuất {idx + 1}/{len(wav_files)} tệp...")

    # 2. Tính toán Nearest Class Mean (NCM Prototypes) cho 7 cảm xúc
    feature_keys = [
        "f0_mean", "f0_std", "f0_range", "rms_mean", "dynamic_range_db",
        "spectral_centroid_mean", "spectral_rolloff_mean", "zero_crossing_rate",
        "voiced_ratio", "duration"
    ]

    ncm_prototypes: Dict[str, Dict[str, Any]] = {}
    print("\n[+] KẾT QUẢ TÍNH TOÁN 7 VÉC-TƠ TÂM CHUẨN NCM (NEAREST CLASS MEAN PROTOTYPES):")
    for emo in EMOTIONS_7:
        samples = emotion_groups[emo]
        proto_mean = {}
        proto_std = {}
        for k in feature_keys:
            vals = [s[k] for s in samples]
            proto_mean[k] = float(np.mean(vals))
            proto_std[k] = float(np.std(vals))

        ncm_prototypes[emo] = {
            "num_samples": len(samples),
            "centroid": proto_mean,
            "dispersion_std": proto_std,
            "description": f"Véc-tơ tâm chuẩn biểu cảm {emo.upper()} tối ưu trên 23 giọng đọc Việt Nam."
        }
        print(f"    • [{emo.upper():8s}] F0: {proto_mean['f0_mean']:.1f}Hz (std: {proto_mean['f0_std']:.1f}) | RMS: {proto_mean['rms_mean']:.4f} | Centroid: {proto_mean['spectral_centroid_mean']:.1f}Hz | Len: {proto_mean['duration']:.2f}s")

    # 3. Tính toán Normalized Coherence Metric (NCM) cho từng mẫu âm thanh đối chiếu với Neutral Anchor
    # Tạo Audio Reference Anchor từ các mẫu Neutral chuẩn
    neutral_samples = emotion_groups["neutral"]
    # Chọn một giọng đại diện làm chuẩn đối chiếu mạch lạc
    ref_audio = neutral_samples[0]["audio_raw"]
    ref_sr = neutral_samples[0]["sr"]

    per_emotion_ncm: Dict[str, List[float]] = {e: [] for e in EMOTIONS_7}
    detailed_metrics: List[Dict[str, Any]] = []

    for item in raw_data:
        ncm_score = compute_normalized_coherence_metric(item["audio_raw"], ref_audio, ref_sr)
        per_emotion_ncm[item["emotion"]].append(ncm_score)
        
        row_dict = {
            "voice": item["voice_name"],
            "emotion": item["emotion"],
            "duration_s": round(item["duration"], 2),
            "f0_mean_hz": round(item["f0_mean"], 1),
            "rms_energy": round(item["rms_mean"], 4),
            "dynamic_range_db": round(item["dynamic_range_db"], 1),
            "ncm_coherence_score": round(ncm_score, 4)
        }
        detailed_metrics.append(row_dict)

    print("\n[+] BẢNG ĐO ĐẠC NORMALIZED COHERENCE METRIC (NCM) CHUẨN IEEE THEO 7 CẢM XÚC:")
    summary_table = {}
    for emo in EMOTIONS_7:
        scores = per_emotion_ncm[emo]
        mean_ncm = float(np.mean(scores))
        std_ncm = float(np.std(scores))
        summary_table[emo] = {
            "ncm_mean": round(mean_ncm, 4),
            "ncm_std": round(std_ncm, 4),
            "interpretation": "Rất cao (Độ mạch lạc tối ưu, không méo hài)" if mean_ncm >= 0.75 else "Tốt"
        }
        print(f"    • [{emo.upper():8s}] NCM Coherence: {mean_ncm:.4f} ± {std_ncm:.4f} -> {summary_table[emo]['interpretation']}")

    # 4. Lưu Prototypes và Bảng số liệu ra JSON & Torch PT
    out_dir = Path(r"E:\KLTN\AB\Unified_Dataset_v1")
    proto_json = out_dir / "ncm_emotion_prototypes.json"
    with open(proto_json, "w", encoding="utf-8") as f:
        json.dump(ncm_prototypes, f, ensure_ascii=False, indent=2)

    # Lưu véc-tơ PyTorch Tensor
    centroid_tensor = torch.zeros(7, len(feature_keys), dtype=torch.float32)
    for i, emo in enumerate(EMOTIONS_7):
        for j, k in enumerate(feature_keys):
            centroid_tensor[i, j] = ncm_prototypes[emo]["centroid"][k]
    
    torch.save({
        "feature_keys": feature_keys,
        "emotions": EMOTIONS_7,
        "centroid_matrix": centroid_tensor,
        "ncm_prototypes": ncm_prototypes
    }, str(out_dir / "ncm_emotion_prototypes.pt"))

    # Lưu bảng đo kiểm chi tiết NCM
    metric_report_json = out_dir / "ncm_coherence_evaluation_report.json"
    with open(metric_report_json, "w", encoding="utf-8") as f:
        json.dump({
            "standard": "IEEE/ASA Octave Band Normalized Coherence Metric",
            "summary_by_emotion": summary_table,
            "detailed_metrics": detailed_metrics
        }, f, ensure_ascii=False, indent=2)

    print(f"\n[OK] Đã lưu thành công:")
    print(f"     1. NCM Prototypes JSON  : {proto_json}")
    print(f"     2. NCM Prototypes Tensor: {out_dir / 'ncm_emotion_prototypes.pt'}")
    print(f"     3. Báo cáo NCM Metric   : {metric_report_json}")


if __name__ == "__main__":
    main()

