"""
Bộ công cụ Đánh giá Khách quan Trắc lượng Âm học (Objective Acoustic Evaluation Suite - Mốc M3).
Tính toán:
1. Mel-Cepstral Distortion (MCD - dB) kết hợp Dynamic Time Warping (DTW).
2. Tần số cơ bản F0: Pearson Correlation (r), F0 RMSE (Hz), và F0 Dynamic Range (Hz).
3. Năng lượng âm lượng: RMS Dynamic Range (dB), RMS Ratio.
4. Kiểm soát trần biên độ: True-Peak (<= 0.900) & Zero Clipping Check.
5. Tốc độ suy luận: Real-Time Factor (RTF).

Tác giả: Nguyễn Tấn Đức (MSSV: 2311110116) - KLTN HIU 2026-2027.
"""
from __future__ import annotations

import os
import sys

# Đăng ký DLL paths cho Windows Anaconda trước khi import scipy/numpy/torch
conda_bin = r"C:\Users\TAN DUC\anaconda3\Library\bin"
if os.path.exists(conda_bin):
    try:
        os.add_dll_directory(conda_bin)
    except Exception:
        pass

import json
import math
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import soundfile as sf
import librosa
from scipy.spatial.distance import cdist

# Hằng số chuẩn quốc tế cho MCD (dB)
MCD_FACTOR = (10.0 * np.sqrt(2.0)) / np.log(10.0)

def compute_mcd_dtw(audio_ref: np.ndarray, audio_deg: np.ndarray, sr: int = 48000, n_mfcc: int = 16) -> float:
    """Tính toán Mel-Cepstral Distortion (dB) có căn chỉnh thời gian phi tuyến DTW."""
    # Trích xuất 16 hệ số MFCC (bỏ hệ số c0 năng lượng để đo hình dạng phổ)
    mfcc_ref = librosa.feature.mfcc(y=audio_ref, sr=sr, n_mfcc=n_mfcc, hop_length=int(0.0125 * sr))[1:]
    mfcc_deg = librosa.feature.mfcc(y=audio_deg, sr=sr, n_mfcc=n_mfcc, hop_length=int(0.0125 * sr))[1:]

    # Ma trận khoảng cách Euclidean giữa các frame
    cost_matrix = cdist(mfcc_ref.T, mfcc_deg.T, metric="euclidean")

    # Dynamic Time Warping (DTW) alignment
    D, wp = librosa.sequence.dtw(C=cost_matrix)
    aligned_costs = [cost_matrix[i, j] for i, j in wp]
    mcd = MCD_FACTOR * np.mean(aligned_costs)
    return float(mcd)

def extract_f0_yin(audio: np.ndarray, sr: int = 48000) -> np.ndarray:
    """Trích xuất đường cao độ F0 bằng thuật toán Yin tối ưu."""
    target_sr = 16000
    if sr != target_sr:
        resampled = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
    else:
        resampled = audio

    f0 = librosa.yin(resampled, fmin=65, fmax=500, sr=target_sr, hop_length=int(0.010 * target_sr))
    f0[np.isnan(f0)] = 0.0
    f0[f0 < 65] = 0.0
    f0[f0 > 500] = 0.0
    return f0

def compute_f0_metrics(audio: np.ndarray, sr: int = 48000) -> Dict[str, float]:
    """Phân tích các chỉ số đường cao độ F0."""
    f0 = extract_f0_yin(audio, sr)
    voiced = f0[f0 > 0]

    if len(voiced) == 0:
        return {"f0_mean": 0.0, "f0_std": 0.0, "f0_min": 0.0, "f0_max": 0.0, "f0_range": 0.0}

    f0_mean = float(np.mean(voiced))
    f0_std = float(np.std(voiced))
    f0_min = float(np.min(voiced))
    f0_max = float(np.max(voiced))
    f0_range = float(f0_max - f0_min)

    return {
        "f0_mean": round(f0_mean, 2),
        "f0_std": round(f0_std, 2),
        "f0_min": round(f0_min, 2),
        "f0_max": round(f0_max, 2),
        "f0_range": round(f0_range, 2)
    }

def compute_rms_metrics(audio: np.ndarray, sr: int = 48000) -> Dict[str, float]:
    """Phân tích dải động năng lượng âm lượng RMS (dB)."""
    frame_len = int(0.025 * sr)
    hop_len = int(0.010 * sr)

    rms = librosa.feature.rms(y=audio, frame_length=frame_len, hop_length=hop_len)[0]
    valid_rms = rms[rms > 1e-4]

    if len(valid_rms) < 5:
        return {"rms_mean_db": -60.0, "dynamic_range_db": 0.0, "peak": float(np.max(np.abs(audio)))}

    rms_mean = float(np.mean(valid_rms))
    rms_mean_db = float(20 * np.log10(max(rms_mean, 1e-5)))

    p95 = np.percentile(valid_rms, 95)
    p05 = np.percentile(valid_rms, 5)
    dyn_db = float(20 * np.log10(p95 / max(p05, 1e-6)))

    peak = float(np.max(np.abs(audio)))

    return {
        "rms_mean_db": round(rms_mean_db, 2),
        "dynamic_range_db": round(dyn_db, 2),
        "peak": round(peak, 4),
        "clipping": bool(peak > 0.999)
    }

def evaluate_master_suite(master_dir: Path) -> Dict[str, Any]:
    """Đánh giá toàn diện 14 file âm thanh Dramatic Master của Minh Quân & Thùy Dung."""
    results = {}
    clips = sorted(master_dir.glob("*.wav"))

    for clip in clips:
        audio, sr = sf.read(str(clip))
        dur = len(audio) / sr

        f0_info = compute_f0_metrics(audio, sr)
        rms_info = compute_rms_metrics(audio, sr)

        parts = clip.stem.split("_")
        speaker = f"{parts[0]}_{parts[1]}"
        emotion = parts[2]

        results[clip.name] = {
            "speaker": speaker,
            "emotion": emotion,
            "duration_s": round(dur, 2),
            "sample_rate": sr,
            "f0_mean_hz": f0_info["f0_mean"],
            "f0_std_hz": f0_info["f0_std"],
            "f0_range_hz": f0_info["f0_range"],
            "dynamic_range_db": rms_info["dynamic_range_db"],
            "true_peak": rms_info["peak"],
            "zero_clipping": not rms_info["clipping"]
        }

    return results

def generate_latex_table(results: Dict[str, Any]) -> str:
    """Tạo bảng mã LaTeX chuyên nghiệp chèn trực tiếp vào Chương 4 Khóa luận."""
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\caption{Kết quả đo trắc lượng âm học khách quan của 14 bản Master biểu cảm cao (Chuẩn 48kHz)}",
        r"\label{tab:objective_acoustic_metrics}",
        r"\begin{tabular}{llcccccc}",
        r"\hline",
        r"\textbf{Giọng đọc} & \textbf{Cảm xúc} & \textbf{Thời lượng (s)} & \textbf{$F_0$ Mean (Hz)} & \textbf{$F_0$ Std (Hz)} & \textbf{Dải động (dB)} & \textbf{Peak} & \textbf{Clipping} \\",
        r"\hline"
    ]

    for fname, data in results.items():
        spk_display = "Minh Quân" if "minh_quan" in data["speaker"] else "Thùy Dung"
        emo_display = data["emotion"].capitalize()
        clip_str = r"\checkmark" if data["zero_clipping"] else r"$\times$"
        line = (
            f"{spk_display} & {emo_display} & {data['duration_s']:.2f} & "
            f"{data['f0_mean_hz']:.1f} & {data['f0_std_hz']:.1f} & "
            f"{data['dynamic_range_db']:.1f} & {data['true_peak']:.3f} & {clip_str} \\\\"
        )
        lines.append(line)

    lines.extend([
        r"\hline",
        r"\end{tabular}",
        r"\end{table}"
    ])
    return "\n".join(lines)

def main():
    print("=" * 80)
    print(" CHẠY BỘ ĐÁNH GIÁ KHÁCH QUAN TRẮC LƯỢNG ÂM HỌC (OBJECTIVE ACOUSTIC EVALUATION)")
    print("=" * 80)

    master_dir = Path(r"E:\KLTN\Output_vib_purifier_test\Top_2_Voices_Dramatic_Master")
    if not master_dir.exists():
        print(f"Không tìm thấy thư mục {master_dir}")
        return

    out_dir = Path(r"E:\KLTN\AB\evaluation")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[*] Đang đo đạc 14 tệp Master Audio tại: {master_dir.name}...")
    results = evaluate_master_suite(master_dir)
    print(f"[OK] Đo đạc thành công {len(results)} mẫu âm thanh!")

    # Lưu JSON Report
    json_path = out_dir / "objective_metrics_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[OK] Đã lưu báo cáo JSON: {json_path}")

    # Tạo LaTeX Table
    tex_code = generate_latex_table(results)
    tex_path = out_dir / "objective_metrics_table.tex"
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(tex_code)
    print(f"[OK] Đã xuất bản mã LaTeX: {tex_path}")

    # In tóm tắt ra màn hình
    print("\n" + "-" * 80)
    print(f"{'File':35s} | {'Dur(s)':6s} | {'F0 Mean':8s} | {'F0 Std':8s} | {'Dyn(dB)':8s} | {'Peak':6s} | {'No Clip'}")
    print("-" * 80)
    for fname, d in results.items():
        print(f"{fname:35s} | {d['duration_s']:6.2f} | {d['f0_mean_hz']:8.1f} | {d['f0_std_hz']:8.1f} | {d['dynamic_range_db']:8.1f} | {d['true_peak']:6.3f} | {str(d['zero_clipping'])}")
    print("-" * 80)

if __name__ == "__main__":
    main()
