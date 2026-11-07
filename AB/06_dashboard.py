"""
06_dashboard.py
Generates the benchmark evaluation dashboard and visualization plots.
Plots:
  1. Emotion Confusion Matrix 7x7 (Target vs Predicted).
  2. Emotion Recognition Accuracy (%) across 7 Emotions.
  3. Fundamental Frequency F0 (Pitch) by Emotion & Gender.
  4. RMS Energy Scaling across Intensity Levels (Mild, Medium, Strong).
  5. ASR Pronunciation Error Rate (WER) across Text Lengths.
  6. Mel-Spectrogram of Sample Emotional Audio.
Saves Output/hinh_4_1_dashboard_danh_gia_toan_dien.png and Output/benchmark_summary_dashboard.png.
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import soundfile as sf
import librosa
import librosa.display

from config import OUTPUT_DIR, EMOTIONS, INTENSITIES


def generate_dashboard():
    """Generates comprehensive visualization dashboard from benchmark_168_full_metrics.csv."""
    metrics_csv = OUTPUT_DIR / "benchmark_168_full_metrics.csv"
    if not metrics_csv.exists():
        metrics_csv = OUTPUT_DIR / "benchmark_168_metadata.csv"
        if not metrics_csv.exists():
            raise FileNotFoundError(
                f"Full metrics file not found at {metrics_csv}. Run previous pipeline steps first."
            )

    df = pd.read_csv(metrics_csv)
    print(f"Loaded {len(df)} samples for dashboard generation.")

    # Column compatibility
    emo_col = "emotion" if "emotion" in df.columns else "emotion_name"
    gen_col = "gender" if "gender" in df.columns else "gender_name"
    int_col = "intensity" if "intensity" in df.columns else "intensity_name"
    f0_col = "F0_Mean" if "F0_Mean" in df.columns else "pitch_mean"
    rms_col = "RMS_Energy" if "RMS_Energy" in df.columns else "energy_mean"
    wer_col = "WER" if "WER" in df.columns else "wer"

    emo_order = ["Neutral", "Happy", "Sad", "Angry", "Fear", "Disgust", "Surprise"]

    fig = plt.figure(figsize=(20, 16))

    # --- Plot 1: Emotion Confusion Matrix 7x7 (Heatmap) ---
    ax1 = plt.subplot(3, 2, 1)
    if "Pred_Emotion" in df.columns:
        cm = confusion_matrix(df[emo_col], df["Pred_Emotion"], labels=emo_order)
        cm_norm = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-8) * 100
        sns.heatmap(cm_norm, annot=True, fmt=".1f", cmap="Blues", xticklabels=emo_order, yticklabels=emo_order, ax=ax1, cbar_kws={'label': 'Tỷ lệ nhận diện (%)'})
        ax1.set_title("1. Ma trận Nhầm lẫn Cảm xúc 7x7 (Emotion Confusion Matrix %)", fontsize=12, fontweight="bold")
        ax1.set_xlabel("Cảm xúc Dự đoán (Predicted)")
        ax1.set_ylabel("Cảm xúc Mục tiêu (Target)")
    else:
        ax1.text(0.5, 0.5, "Emotion prediction data not available", ha='center', va='center')

    # --- Plot 2: Emotion Accuracy by Category ---
    ax2 = plt.subplot(3, 2, 2)
    if "Emotion_Correct" in df.columns:
        acc_by_emo = df.groupby(emo_col)["Emotion_Correct"].mean() * 100
        acc_by_emo = acc_by_emo.reindex(emo_order)
        bars_acc = ax2.bar(acc_by_emo.index, acc_by_emo.values, color=["#1f77b4", "#2ca02c", "#9467bd", "#d62728", "#ff7f0e", "#8c564b", "#e377c2"], edgecolor="black")
        for bar in bars_acc:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2.0, h + 1.0, f"{h:.1f}%", ha='center', va='bottom', fontweight='bold', fontsize=10)
        ax2.set_title("2. Độ chính xác Nhận diện theo 7 Loại Cảm xúc (%)", fontsize=12, fontweight="bold")
        ax2.set_ylabel("Độ chính xác (%)")
        ax2.set_ylim(0, 115)
        ax2.grid(axis="y", linestyle=":", alpha=0.7)
    else:
        ax2.text(0.5, 0.5, "Emotion accuracy not available", ha='center', va='center')

    # --- Plot 3: Mean Pitch F0 (Nam vs Nu) ---
    ax3 = plt.subplot(3, 2, 3)
    if f0_col in df.columns:
        x = np.arange(len(emo_order))
        w = 0.35
        f0_nam = [df[(df[emo_col]==e) & (df[gen_col].isin(["Nam", "male", 0]))][f0_col].mean() for e in emo_order]
        f0_nu  = [df[(df[emo_col]==e) & (df[gen_col].isin(["Nữ", "female", 1]))][f0_col].mean() for e in emo_order]
        ax3.bar(x - w/2, f0_nam, width=w, label="Nam (Male)", color="#1f77b4", edgecolor="black")
        ax3.bar(x + w/2, f0_nu,  width=w, label="Nữ (Female)", color="#e377c2", edgecolor="black")
        ax3.axhline(150, color="blue", linestyle="--", alpha=0.6, label="Ngưỡng chuẩn Nam (<150Hz)")
        ax3.axhline(190, color="deeppink", linestyle="--", alpha=0.6, label="Ngưỡng chuẩn Nữ (>190Hz)")
        ax3.set_title("3. So sánh Cao độ F0 Mean (Hz) giữa Nam và Nữ", fontsize=12, fontweight="bold")
        ax3.set_xticks(x)
        ax3.set_xticklabels(emo_order, rotation=15)
        ax3.set_ylabel("F0 Mean (Hz)")
        ax3.legend(loc="upper left", fontsize=9)
        ax3.grid(axis="y", linestyle=":", alpha=0.7)

    # --- Plot 4: RMS Energy Scaling ---
    ax4 = plt.subplot(3, 2, 4)
    if rms_col in df.columns:
        int_labels = ["Nhẹ (Mild)", "Trung bình (Medium)", "Nặng (Strong)"]
        for emo in emo_order:
            sub = df[df[emo_col]==emo]
            rms_vals = []
            for i in range(3):
                val = sub[sub["intensity_id"]==i][rms_col].mean() if "intensity_id" in sub.columns else sub[rms_col].mean()
                rms_vals.append(val)
            ax4.plot(int_labels, rms_vals, marker="o", linewidth=2, label=emo)
        ax4.set_title("4. Động lực Năng lượng RMS theo 3 mức Cường độ", fontsize=12, fontweight="bold")
        ax4.set_ylabel("RMS Energy")
        ax4.legend(ncol=2, fontsize=8)
        ax4.grid(True, linestyle=":", alpha=0.7)

    # --- Plot 5: ASR WER by Text Type ---
    ax5 = plt.subplot(3, 2, 5)
    if wer_col in df.columns:
        type_col = "type" if "type" in df.columns else "text_type"
        if type_col in df.columns:
            type_wer = df.groupby(type_col)[wer_col].mean()
            bars_w = ax5.bar(type_wer.index, type_wer.values, color=["#2ca02c", "#bcbd22", "#17becf", "#d62728"], edgecolor="black")
            for bar in bars_w:
                yval = bar.get_height()
                ax5.text(bar.get_x() + bar.get_width()/2.0, yval + 0.15, f"{yval:.2f}%", ha='center', va='bottom', fontweight='bold')
        ax5.set_title("5. Độ chính xác phát âm WER (%) theo Độ dài văn bản", fontsize=12, fontweight="bold")
        ax5.set_ylabel("WER (%) - Càng thấp càng tốt")
        ax5.grid(axis="y", linestyle=":", alpha=0.7)

    # --- Plot 6: Mel-Spectrogram ---
    ax6 = plt.subplot(3, 2, 6)
    audio_path = None
    if "path" in df.columns:
        audio_path = df.iloc[0]["path"]
    elif "audio_path" in df.columns:
        audio_path = df.iloc[0]["audio_path"]
        
    if audio_path and os.path.exists(audio_path):
        y_spec, sr_spec = librosa.load(audio_path, sr=24000)
        S = librosa.feature.melspectrogram(y=y_spec, sr=sr_spec, n_mels=80)
        librosa.display.specshow(librosa.power_to_db(S, ref=np.max), ax=ax6, y_axis="mel", x_axis="time", cmap="viridis")
        ax6.set_title("6. Phổ Mel-Spectrogram Mẫu Tiếng Việt Biểu Cảm (80 Mels)", fontsize=12, fontweight="bold")

    plt.tight_layout()

    out_plot1 = OUTPUT_DIR / "hinh_4_1_dashboard_danh_gia_toan_dien.png"
    out_plot2 = OUTPUT_DIR / "benchmark_summary_dashboard.png"
    plt.savefig(out_plot1, dpi=300, bbox_inches='tight')
    plt.savefig(out_plot2, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n[SUCCESS] Dashboard plots saved to:\n  - {out_plot1}\n  - {out_plot2}")


if __name__ == "__main__":
    generate_dashboard()
