"""
Sinh toàn bộ 7 hình vẽ & sơ đồ chuẩn học thuật (300 DPI PNG) từ dữ liệu thực nghiệm thực tế 100%.
Lưu tại: E:\\KLTN\\docs\\Figures\\fig_*.png
"""
from __future__ import annotations

import os
import sys
import json
from pathlib import Path

conda_bin = r"C:\Users\TAN DUC\anaconda3\Library\bin"
if os.path.exists(conda_bin):
    try:
        os.add_dll_directory(conda_bin)
    except Exception:
        pass

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# Cấu hình font hỗ trợ tiếng Việt đầy đủ
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Times New Roman"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300

EVAL_DIR = Path(r"E:\KLTN\AB\evaluation")
STEER_ART = Path(r"E:\KLTN\AB\experiments\linear_probing_steering\artifacts")
OUT_DIR = Path(r"E:\KLTN\docs\Figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def draw_box(ax, x, y, w, h, title, body, fc="#EFF6FF", ec="#1D4ED8", tc="#1E3A8A", lw=1.6, title_fs=9.5, body_fs=8.0):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(box)
    if body:
        ax.text(x + w / 2, y + h * 0.69, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=tc, zorder=4)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=body_fs, color="#1F2937", zorder=4, linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=tc, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, label="", color="#374151", rad=0.0, ls="-", lw=1.6, lx_off=0.0, ly_off=0.018):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=6,head_width=3.5",
        color=color, linestyle=ls, linewidth=lw, zorder=2
    )
    ax.add_patch(arr)
    if label:
        mx, my = (x1 + x2) / 2 + lx_off, (y1 + y2) / 2 + ly_off
        ax.text(mx, my, label, ha="center", va="center", fontsize=7.5, color=color,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=5)


def fig_2_1_pipeline_architecture():
    fig, ax = plt.subplots(figsize=(14, 7.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.965, "Hình 2.1. Sơ đồ kiến trúc tổng thể hệ thống TTS tiếng Việt đa nhân vật biểu cảm (S3B + Web Studio)",
            ha="center", va="center", fontsize=12, fontweight="bold", color="#111827")
    ax.text(0.5, 0.935, "Phân biệt rõ thành phần Đóng băng (Xanh dương), Huấn luyện mới (Xanh lá) và Hậu xử lý tín hiệu (Cam)",
            ha="center", va="center", fontsize=9, color="#4B5563")

    # Tầng 1: Ngữ cảnh & Kịch bản
    ax.add_patch(FancyBboxPatch((0.02, 0.69), 0.96, 0.21, boxstyle="round,pad=0.01", fc="#F8FAFC", ec="#CBD5E1", lw=1.0, ls="--", zorder=1))
    ax.text(0.035, 0.882, "TẦNG 1: PHÂN TÍCH NGỮ CẢNH & KỊCH BẢN (THUẬT GIẢI A1, ĐỘNG BỘ RAM)", fontsize=9, fontweight="bold", color="#334155")

    draw_box(ax, 0.04, 0.71, 0.16, 0.14, "Văn bản đầu vào", "Kịch bản / Chương sách\n(Chuẩn hóa B9 + Tách đoạn)", fc="#F3F4F6", ec="#4B5563", tc="#111827")
    draw_box(ax, 0.25, 0.755, 0.23, 0.10, "Qwen2.5-0.5B-Emotion-LoRA", "Cửa sổ trượt + Tự sửa lược đồ (k=2)\nNhãn cảm xúc + Cường độ α ∈ [0,1]", fc="#ECFDF5", ec="#059669", tc="#065F46", title_fs=9.0, body_fs=7.6)
    draw_box(ax, 0.25, 0.702, 0.23, 0.042, "Dự phòng: Rule-Lexicon Analyzer", "Từ điển cảm xúc & Gán vai thoại (A1 fallback)", fc="#FEF3C7", ec="#D97706", tc="#92400E", title_fs=7.8, body_fs=6.8)
    draw_box(ax, 0.54, 0.71, 0.20, 0.14, "Lược đồ JSON chuẩn (B12)", "{character, emotion, intensity,\ntext, context} + Sửa lỗi lược đồ", fc="#EFF6FF", ec="#2563EB", tc="#1E3A8A")
    draw_box(ax, 0.79, 0.71, 0.17, 0.14, "Dynamic Schedule (B2)", "Giải phóng VRAM LLM trước\nkhi nạp TTS (Peak < 2.5 GB)", fc="#F3F4F6", ec="#4B5563", tc="#111827")

    draw_arrow(ax, 0.20, 0.79, 0.25, 0.80)
    draw_arrow(ax, 0.48, 0.80, 0.54, 0.78, "JSON")
    draw_arrow(ax, 0.74, 0.78, 0.79, 0.78)

    # Tầng 2: Lõi Tổng hợp VieNeu-TTS-v3-Turbo + Adapter Hướng B
    ax.add_patch(FancyBboxPatch((0.02, 0.30), 0.96, 0.34, boxstyle="round,pad=0.01", fc="#F8FAFC", ec="#CBD5E1", lw=1.0, ls="--", zorder=1))
    ax.text(0.035, 0.625, "TẦNG 2: MÔ HÌNH TỔNG HỢP PHÂN CẤP TOÀN CỤC – CỤC BỘ AR (VIENEU-TTS-V3-TURBO ĐÓNG BĂNG + ADAPTER HƯỚNG B)", fontsize=8.8, fontweight="bold", color="#334155")

    draw_box(ax, 0.04, 0.325, 0.17, 0.20, "Hồ sơ Giọng & Phoneme", "Speaker Encoder ONNX (0.86+)\n+ MOSS Ref Codes (48kHz)\n+ Phonemizer 6 thanh tiếng Việt", fc="#EFF6FF", ec="#2563EB", tc="#1E3A8A")
    draw_box(ax, 0.26, 0.32, 0.25, 0.15, "Global AR: Qwen3Model\n(24 Layers, ĐÓNG BĂNG)", "Sinh tuần tự Semantic Tokens\ntheo trục thời gian t = 1..T (d=1024)", fc="#EFF6FF", ec="#1D4ED8", tc="#1E3A8A", title_fs=9.2, body_fs=7.8)
    draw_box(ax, 0.265, 0.495, 0.24, 0.10, "ZeroInitOrthogonalAdapter (S3B)", "Hook Layers [4,5,6] | r=64 (295K)\nh'_l = h_l + α·clamp(Δh_l, τ=0.12)", fc="#ECFDF5", ec="#059669", tc="#065F46", title_fs=8.8, body_fs=7.5)
    draw_box(ax, 0.56, 0.325, 0.19, 0.20, "Local Causal AR:\nAcousticDecoder", "is_causal=True (ĐÓNG BĂNG)\nDự đoán tuần tự 16 tầng\nRVQ codebooks tại mỗi frame t", fc="#EFF6FF", ec="#1D4ED8", tc="#1E3A8A")
    draw_box(ax, 0.79, 0.325, 0.17, 0.20, "MOSS-Audio-Tokenizer\n-Nano Codec Decode", "ĐÓNG BĂNG\nGiải mã sóng âm thô\nSample Rate = 48,000 Hz", fc="#EFF6FF", ec="#2563EB", tc="#1E3A8A")

    draw_arrow(ax, 0.875, 0.71, 0.875, 0.650, "")
    draw_arrow(ax, 0.64, 0.71, 0.51, 0.56, "(emotion e, α)", color="#059669", rad=-0.12, lx_off=0.05, ly_off=0.04)
    draw_arrow(ax, 0.385, 0.495, 0.385, 0.473, "", color="#059669")
    draw_arrow(ax, 0.21, 0.395, 0.26, 0.395)
    draw_arrow(ax, 0.51, 0.395, 0.56, 0.395, "Hidden")
    draw_arrow(ax, 0.75, 0.425, 0.79, 0.425, "16 RVQ")

    # Tầng 3: Hậu xử lý DSP tùy chọn & Kiểm chứng & Web Studio
    ax.add_patch(FancyBboxPatch((0.02, 0.045), 0.96, 0.19, boxstyle="round,pad=0.01", fc="#F8FAFC", ec="#CBD5E1", lw=1.0, ls="--", zorder=1))
    ax.text(0.035, 0.217, "TẦNG 3: HẬU XỬ LÝ DSP (TÙY CHỌN STUDIO), KIỂM ĐỊNH CHẤT LƯỢNG & XUẤT SÁCH NÓI (THUẬT GIẢI A3)", fontsize=9, fontweight="bold", color="#334155")

    draw_box(ax, 0.04, 0.065, 0.26, 0.125, "DSP Prosody Enhancer v5.2\n(Chỉ bật ở CFG-S3B-STUDIO)", "Pitch shift + Biquad EQ + Temporal\nDynamics + Limiter trần 0.92 (-0.72 dBFS)", fc="#FFF7ED", ec="#EA580C", tc="#9A3412")
    draw_box(ax, 0.35, 0.065, 0.28, 0.125, "Vòng lặp Tự kiểm CER & Crossfade (A3)", "ASR Whisper kiểm CER đoạn; vượt ngưỡng ->\nsinh lại (max r=2); nối + khoảng lặng kịch bản", fc="#ECFDF5", ec="#059669", tc="#065F46")
    draw_box(ax, 0.68, 0.065, 0.28, 0.125, "Web Audiobook Studio (FastAPI + React)", "Timeline đa nhân vật, Sửa cảm xúc cục bộ\ntừng đoạn, Phát streaming WAV 48kHz", fc="#F5F3FF", ec="#7C3AED", tc="#5B21B6")

    ax.plot([0.875, 0.875, 0.17], [0.325, 0.268, 0.268], color="#374151", lw=1.6, zorder=2)
    ax.text(0.54, 0.278, "WAV 48kHz thô", ha="center", va="center", fontsize=7.8, color="#374151",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9), zorder=5)
    draw_arrow(ax, 0.17, 0.268, 0.17, 0.193, "", color="#374151")
    draw_arrow(ax, 0.30, 0.128, 0.35, 0.128)
    draw_arrow(ax, 0.63, 0.128, 0.68, 0.128)

    # Legend
    patches = [
        mpatches.Patch(fc="#EFF6FF", ec="#1D4ED8", label="Mô hình nền ĐÓNG BĂNG"),
        mpatches.Patch(fc="#ECFDF5", ec="#059669", label="Thành phần Huấn luyện / Thuật toán đề xuất"),
        mpatches.Patch(fc="#FFF7ED", ec="#EA580C", label="Hậu xử lý tín hiệu DSP (Tách biệt đối chứng)"),
        mpatches.Patch(fc="#F5F3FF", ec="#7C3AED", label="Ứng dụng Web Studio & API"),
    ]
    ax.legend(handles=patches, loc="lower center", bbox_to_anchor=(0.5, -0.01), ncol=4, frameon=False, fontsize=8.5)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig_2_1_pipeline_architecture.png", bbox_inches="tight")
    plt.close(fig)


def fig_3_1_zero_init_adapter_mechanism():
    fig, ax = plt.subplots(figsize=(13, 6.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.96, "Hình 3.1. Cơ chế Zero-Init Orthogonal Residual Adapter chèn tại tầng ẩn L ∈ {4, 5, 6} (Hướng B)",
            ha="center", va="center", fontsize=12, fontweight="bold", color="#111827")
    ax.text(0.5, 0.925, "Bảo toàn nguyên vẹn mô hình gốc tại α = 0.0 (Zero-Init) & Ràng buộc trực giao tránh trôi âm sắc người nói",
            ha="center", va="center", fontsize=9, color="#4B5563")

    # Left: Transformer Layer Block
    ax.add_patch(FancyBboxPatch((0.03, 0.10), 0.34, 0.78, boxstyle="round,pad=0.012", fc="#EFF6FF", ec="#1D4ED8", lw=1.5, ls="--", zorder=1))
    ax.text(0.20, 0.85, "Qwen3Model Layer l ∈ {4, 5, 6}\n(Trọng số ĐÓNG BĂNG)", ha="center", va="center", fontsize=10, fontweight="bold", color="#1E3A8A")

    draw_box(ax, 0.08, 0.15, 0.24, 0.11, "Hidden state vào h_l^(in)", "Tensor ∈ R^(B × T × d)\n(d = 1024)", fc="white", ec="#3B82F6", tc="#1E3A8A")
    draw_box(ax, 0.08, 0.34, 0.24, 0.13, "Self-Attention + MLP Block", "Tính ngữ cảnh ngôn ngữ &\nthanh điệu tiếng Việt (Frozen)", fc="#DBEAFE", ec="#2563EB", tc="#1E3A8A")
    draw_box(ax, 0.08, 0.56, 0.24, 0.11, "Hidden state thô h_l", "Chưa mang điều biến cảm xúc", fc="white", ec="#3B82F6", tc="#1E3A8A")
    draw_box(ax, 0.15, 0.73, 0.10, 0.07, "Cộng (+)\nh'_l", "", fc="#ECFDF5", ec="#059669", tc="#065F46", title_fs=10)

    draw_arrow(ax, 0.20, 0.26, 0.20, 0.34)
    draw_arrow(ax, 0.20, 0.47, 0.20, 0.56)
    draw_arrow(ax, 0.20, 0.67, 0.20, 0.73)

    # Right: ZeroInitOrthogonalAdapter detail
    ax.add_patch(FancyBboxPatch((0.43, 0.10), 0.54, 0.78, boxstyle="round,pad=0.012", fc="#ECFDF5", ec="#059669", lw=1.5, zorder=1))
    ax.text(0.70, 0.85, "Nhánh rẽ ZeroInitOrthogonalAdapter (r = 64, Tổng = 295,232 tham số)", ha="center", va="center", fontsize=10, fontweight="bold", color="#065F46")

    draw_box(ax, 0.46, 0.56, 0.21, 0.12, "Nén hạng thấp W_down", "Linear(d=1024 → r=64)\n+ Ràng buộc trực giao SVD:\nL_ortho = ||U^T U - I||_F^2", fc="white", ec="#059669", tc="#065F46")
    draw_box(ax, 0.72, 0.56, 0.22, 0.12, "Nhúng cảm xúc E_emo", "Embedding(7 lớp → r=64)\nCộng hợp ngữ cảnh cảm xúc\n+ Hàm kích hoạt SiLU", fc="white", ec="#059669", tc="#065F46")
    draw_box(ax, 0.55, 0.35, 0.30, 0.12, "Khôi phục Zero-Init W_up", "Linear(r=64 → d=1024)\nKHỞI TẠO W_up = 0, bias = 0\n=> Khi khởi đầu/α=0: Δh_l ≡ 0", fc="#D1FAE5", ec="#047857", tc="#064E3B")
    draw_box(ax, 0.46, 0.14, 0.23, 0.13, "Trust-Region Clamping", "Khống chế độ lệch:\n||Δh_l|| ≤ τ · ||h_l|| (τ = 0.12)\n& L_trust = max(0, ratio - τ)^2", fc="#FEF3C7", ec="#D97706", tc="#92400E")
    draw_box(ax, 0.73, 0.14, 0.21, 0.13, "Nhân cường độ α", "α ∈ [0, 1] từ LLM / Web UI\nh'_l = h_l + α · Δh_l^(clamped)\n(Khuyên dùng α = 0.40)", fc="#FFF7ED", ec="#EA580C", tc="#9A3412")

    draw_arrow(ax, 0.32, 0.615, 0.46, 0.615, "h_l", color="#059669")
    draw_arrow(ax, 0.67, 0.62, 0.72, 0.62, "+")
    draw_arrow(ax, 0.70, 0.56, 0.70, 0.47)
    draw_arrow(ax, 0.65, 0.35, 0.575, 0.27)
    draw_arrow(ax, 0.69, 0.205, 0.73, 0.205)
    # Đường hồi tiếp α · Δh_l đi vòng gọn gàng ở biên ngoài bên phải & phía trên các hộp
    ax.plot([0.94, 0.958, 0.958, 0.39], [0.205, 0.205, 0.775, 0.775], color="#EA580C", lw=1.8, zorder=2)
    draw_arrow(ax, 0.39, 0.775, 0.255, 0.765, "", color="#EA580C")
    ax.text(0.62, 0.793, "Cộng phần dư: α · Δh_l^(clamped)", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#EA580C",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#FDBA74", alpha=0.95), zorder=5)

    # Bottom Loss formula callout
    ax.text(0.50, 0.04,
            "Hàm mục tiêu huấn luyện đa thành phần:  L_total = L_CE + λ_trust · L_trust (10.0) + λ_ortho · L_ortho (5.0) [+ β · L_DPO trên 232 cặp đối chứng Việt]",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color="#1F2937",
            bbox=dict(boxstyle="round,pad=0.35", fc="#F3F4F6", ec="#9CA3AF"))

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig_3_1_zero_init_adapter_mechanism.png", bbox_inches="tight")
    plt.close(fig)


def fig_3_2_steering_vs_adapter_collapse():
    df_a = pd.read_csv(STEER_ART / "norm_steering_test" / "norm_steering_metrics.csv")
    df_b = pd.read_csv(STEER_ART / "direction_b" / "aggregated_5sentences_adapter_metrics.csv", header=[0, 1])

    # Parse Hướng A (decode_only hoặc full cho happy/angry/surprise)
    df_a_sub = df_a[df_a["emotion"].isin(["baseline", "angry", "happy", "surprise"])].copy()
    # Lấy trung bình theo lambda cho Hướng A (chủ yếu ở decode_only/all)
    a_grp = df_a_sub.groupby("lambda").agg(cer=("cer_pct", "mean"), ssim=("s_sim", "mean")).reset_index().sort_values("lambda")

    # Parse Hướng B MultiIndex
    b_emo = df_b[("emotion", "Unnamed: 0_level_1")]
    b_alp = df_b[("alpha", "Unnamed: 1_level_1")]
    b_cer = df_b[("cer_pct", "mean")]
    b_ssim = df_b[("s_sim", "mean")]
    df_b_clean = pd.DataFrame({"emotion": b_emo, "alpha": b_alp, "cer": b_cer, "ssim": b_ssim})
    b_grp = df_b_clean.groupby("alpha").agg(cer=("cer", "mean"), ssim=("ssim", "mean")).reset_index().sort_values("alpha")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.5))

    # Subplot 1: CER (%)
    ax1.plot(a_grp["lambda"], a_grp["cer"], "o--", color="#DC2626", lw=2.2, ms=7, label="Hướng A: Activation Steering (λ)")
    ax1.plot(b_grp["alpha"], b_grp["cer"], "s-", color="#059669", lw=2.4, ms=7, label="Hướng B: Zero-Init Orthogonal Adapter (α)")

    # Điểm gãy Hướng A λ=0.35 (crash no_eos)
    ax1.scatter([0.35], [100.0], color="#991B1B", marker="X", s=110, zorder=5)
    ax1.annotate("Hướng A sụp đổ (crash_no_eos)\ntại λ = 0.35", xy=(0.35, 100.0), xytext=(0.43, 94.0),
                 arrowprops=dict(arrowstyle="->", color="#991B1B"), fontsize=8.5, color="#991B1B", fontweight="bold")

    ax1.annotate("Hướng A bùng nổ lỗi\nCER=50–87.5% tại λ=0.25", xy=(0.25, float(a_grp[a_grp["lambda"] == 0.25]["cer"].values[0])),
                 xytext=(0.35, 42.0), arrowprops=dict(arrowstyle="->", color="#DC2626"), fontsize=8.2, color="#DC2626")

    b_04 = float(b_grp[b_grp["alpha"] == 0.4]["cer"].values[0])
    b_08 = float(b_grp[b_grp["alpha"] == 0.8]["cer"].values[0])
    ax1.annotate(f"α=0.4 (Vận hành chuẩn)\nCER = {b_04:.2f}%", xy=(0.4, b_04), xytext=(0.36, 17.0),
                 arrowprops=dict(arrowstyle="->", color="#059669"), fontsize=8.2, color="#065F46", fontweight="bold")
    ax1.annotate(f"α=0.8: CER = {b_08:.2f}%", xy=(0.8, b_08), xytext=(0.56, 28.0),
                 arrowprops=dict(arrowstyle="->", color="#059669"), fontsize=8.2, color="#065F46")

    ax1.set_title("(a) Tỉ lệ lỗi ký tự ASR (CER %) theo cường độ điều khiển", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Hệ số cường độ điều khiển (λ cho Hướng A / α cho Hướng B)", fontsize=9.5)
    ax1.set_ylabel("CER (%) - Càng thấp càng tốt", fontsize=9.5)
    ax1.set_ylim(-3, 122)
    ax1.set_xlim(-0.04, 1.08)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper left", fontsize=8.2)

    # Subplot 2: S-SIM
    ax2.plot(a_grp["lambda"], a_grp["ssim"], "o--", color="#DC2626", lw=2.2, ms=7, label="Hướng A: Activation Steering (λ)")
    ax2.plot(b_grp["alpha"], b_grp["ssim"], "s-", color="#2563EB", lw=2.4, ms=7, label="Hướng B: Zero-Init Orthogonal Adapter (α)")
    ax2.axhline(0.82, color="#6B7280", linestyle="-.", lw=1.2, label="Ngưỡng bảo tồn âm sắc kỳ vọng (0.82)")

    b_ssim_04 = float(b_grp[b_grp["alpha"] == 0.4]["ssim"].values[0])
    ax2.annotate(f"α=0.4: S-SIM = {b_ssim_04:.3f}", xy=(0.4, b_ssim_04), xytext=(0.45, 0.92),
                 arrowprops=dict(arrowstyle="->", color="#2563EB"), fontsize=8.5, color="#1E3A8A", fontweight="bold")
    a_ssim_25 = float(a_grp[a_grp["lambda"] == 0.25]["ssim"].values[0])
    ax2.annotate(f"λ=0.25: Trôi giọng\nS-SIM = {a_ssim_25:.3f}", xy=(0.25, a_ssim_25), xytext=(0.33, 0.66),
                 arrowprops=dict(arrowstyle="->", color="#DC2626"), fontsize=8.5, color="#991B1B")

    ax2.set_title("(b) Độ tương đồng âm sắc ECAPA-TDNN (S-SIM) theo cường độ", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Hệ số cường độ điều khiển (λ cho Hướng A / α cho Hướng B)", fontsize=9.5)
    ax2.set_ylabel("S-SIM (Cosine Similarity) - Càng cao càng tốt", fontsize=9.5)
    ax2.set_ylim(0.45, 1.05)
    ax2.set_xlim(-0.04, 1.08)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="lower left", fontsize=8.3)

    fig.suptitle("Hình 3.2. Thực nghiệm đối chứng chứng minh Hướng B khắc phục điểm gãy sụp đổ của Hướng A (Activation Steering)",
                 fontsize=11.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig_3_2_steering_vs_adapter_collapse.png", bbox_inches="tight")
    plt.close(fig)


def fig_3_3_dpo_vs_sft_convergence():
    df_sft = pd.read_csv(STEER_ART / "direction_b" / "training_metrics.csv")
    df_dpo = pd.read_csv(STEER_ART / "direction_b" / "dpo_training_metrics.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # Giai đoạn 1: SFT trên ESD (bỏ qua step 1 khởi tạo ấm máy hoặc plot đủ từ step 25 để scale rõ ràng, kèm note)
    sft_post = df_sft[df_sft["global_step"] >= 25]
    ax1.plot(sft_post["global_step"], sft_post["loss_ce"], "o-", color="#2563EB", lw=2.0, ms=5, label="SFT L_CE (ESD 1,000 mẫu)")
    ax1.plot(sft_post["global_step"], sft_post["loss_total"], "s--", color="#1E40AF", lw=1.6, ms=4, alpha=0.75, label="SFT L_total")
    ax1.set_title("(a) Huấn luyện SFT (CE + Trust-Region + SVD Ortho) trên ESD", fontsize=10.2, fontweight="bold")
    ax1.set_xlabel("Global Step (Epoch 1–10)", fontsize=9.5)
    ax1.set_ylabel("Giá trị hàm mất mát", fontsize=9.5)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=8.5)
    ax1.text(0.03, 0.06, f"VRAM Peak: {df_sft['vram_gb'].max():.3f} GB\nStep 25 -> {df_sft['global_step'].max()}: L_CE {sft_post['loss_ce'].iloc[0]:.2f} -> {sft_post['loss_ce'].iloc[-1]:.2f}",
             transform=ax1.transAxes, fontsize=8.2, bbox=dict(boxstyle="round,pad=0.3", fc="#EFF6FF", ec="#93C5FD"))

    # Giai đoạn 2: DPO Contrastive trên 232 cặp Việt
    dpo_post = df_dpo[df_dpo["global_step"] >= 25]
    ax2.plot(dpo_post["global_step"], dpo_post["loss_dpo"], "o-", color="#059669", lw=2.2, ms=5, label="DPO Contrastive Loss (L_DPO)")
    ax2_r = ax2.twinx()
    ax2_r.plot(dpo_post["global_step"], dpo_post["loss_trust"], "^--", color="#D97706", lw=1.6, ms=4.5, label="L_trust (Vùng tin cậy τ=0.12)")
    ax2_r.plot(dpo_post["global_step"], dpo_post["loss_ortho"], "d:", color="#7C3AED", lw=1.6, ms=4.5, label="L_ortho (Trực giao SVD)")

    ax2.set_title("(b) Tinh chỉnh DPO Contrastive (232 mẫu tiếng Việt)", fontsize=10.2, fontweight="bold")
    ax2.set_xlabel("Global Step", fontsize=9.5)
    ax2.set_ylabel("L_DPO", fontsize=9.5, color="#059669")
    ax2_r.set_ylabel("L_trust & L_ortho", fontsize=9.5, color="#B45309")
    ax2.grid(True, linestyle=":", alpha=0.6)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.0)
    ax2.text(0.45, 0.46, f"VRAM Peak: {df_dpo['vram_gb'].max():.3f} GB (< 0.42 GB)\nL_DPO giảm từ {dpo_post['loss_dpo'].iloc[0]:.2f} xuống {dpo_post['loss_dpo'].iloc[-1]:.2f}",
             transform=ax2.transAxes, fontsize=8.2, bbox=dict(boxstyle="round,pad=0.35", fc="#ECFDF5", ec="#6EE7B7"))

    fig.suptitle("Hình 3.3. Đường cong hội tụ huấn luyện thực tế ZeroInitOrthogonalAdapter trên RTX 2050 (4GB VRAM)",
                 fontsize=11.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig_3_3_dpo_vs_sft_convergence.png", bbox_inches="tight")
    plt.close(fig)


def fig_4_1_ablation_s0_s1_s3b():
    rep = json.loads((EVAL_DIR / "ablation_s0_s1_s3b_report.json").read_text(encoding="utf-8"))
    summary = rep["summary_by_config"]
    rtf_len = rep["rtf_by_length"]

    cfgs = ["CFG-S0-BASE", "CFG-S1-REF", "CFG-S3B-ADAPT", "CFG-S3B-STUDIO"]
    short_lbls = ["S0-BASE\n(Trung tính)", "S1-REF\n(Ref Audio)", "S3B-ADAPT\n(In-Model)", "S3B-STUDIO\n(+DSP v5.2)"]
    colors = ["#6B7280", "#F59E0B", "#059669", "#2563EB"]

    cer_m = [summary[c]["cer_mean_pct"] for c in cfgs]
    cer_s = [summary[c]["cer_std_pct"] for c in cfgs]
    ssim_m = [summary[c]["s_sim_mean"] for c in cfgs]
    f0_std = [summary[c]["f0_std_mean_hz"] for c in cfgs]
    crashes = [summary[c]["crash_count"] for c in cfgs]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5.4))

    # Panel A: CER (kẹp phần âm của yerr về 0 vì CER >= 0%)
    yerr_low = [min(m, sd) for m, sd in zip(cer_m, cer_s)]
    bars1 = ax1.bar(short_lbls, cer_m, yerr=[yerr_low, cer_s], capsize=4, color=colors, edgecolor="#1F2937", alpha=0.9)
    for b, m, sd, cr in zip(bars1, cer_m, cer_s, crashes):
        note = f"{m:.2f}%" + (f"\n({cr} crash)" if cr > 0 else "")
        ax1.text(b.get_x() + b.get_width() / 2, m + sd + 0.18, note, ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax1.set_ylim(0, max(m + sd for m, sd in zip(cer_m, cer_s)) * 1.22 + 0.5)
    ax1.set_title("(a) Tỉ lệ lỗi ký tự CER (%) ↓", fontsize=10, fontweight="bold")
    ax1.set_ylabel("CER (%)")
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    ax1.tick_params(axis="x", labelsize=8.2)

    # Panel B: S-SIM & F0 Std
    x = np.arange(len(cfgs))
    w = 0.36
    b_ssim = ax2.bar(x - w / 2, ssim_m, w, color="#2563EB", alpha=0.88, label="S-SIM (ECAPA ↑)")
    ax2_r = ax2.twinx()
    b_f0s = ax2_r.bar(x + w / 2, f0_std, w, color="#EA580C", alpha=0.85, label="F0 Std (Hz - Độ rộng ngữ điệu)")
    for b, v in zip(b_ssim, ssim_m):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8, color="#1E3A8A", fontweight="bold")
    for b, v in zip(b_f0s, f0_std):
        ax2_r.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, color="#9A3412", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_lbls, fontsize=8.2)
    ax2.set_ylim(0, 1.15)
    ax2_r.set_ylim(0, max(f0_std) * 1.28)
    ax2.set_title("(b) Bảo toàn giọng (S-SIM) & Độ rộng F0", fontsize=10, fontweight="bold")
    ax2.set_ylabel("S-SIM Cosine", color="#1E3A8A")
    ax2_r.set_ylabel("F0 Std (Hz)", color="#9A3412")
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=7.5)

    # Panel C: RTF theo 3 độ dài câu
    lens = ["short", "medium", "long"]
    len_lbls = ["Ngắn (5 từ)", "Vừa (14 từ)", "Dài (30 từ)"]
    xl = np.arange(len(lens))
    r_s0 = [rtf_len["CFG-S0-BASE"][k]["rtf_mean"] for k in lens]
    r_s0_sd = [rtf_len["CFG-S0-BASE"][k]["rtf_std"] for k in lens]
    r_s3 = [rtf_len["CFG-S3B-ADAPT"][k]["rtf_mean"] for k in lens]
    r_s3_sd = [rtf_len["CFG-S3B-ADAPT"][k]["rtf_std"] for k in lens]

    b1 = ax3.bar(xl - 0.18, r_s0, 0.35, yerr=r_s0_sd, capsize=3, color="#6B7280", label="CFG-S0-BASE")
    b2 = ax3.bar(xl + 0.18, r_s3, 0.35, yerr=r_s3_sd, capsize=3, color="#059669", label="CFG-S3B-ADAPT")
    ax3.axhline(1.0, color="#DC2626", linestyle="--", lw=1.3, label="Ngưỡng Real-Time (RTF=1.0)")
    for b, v in list(zip(b1, r_s0)) + list(zip(b2, r_s3)):
        ax3.text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax3.set_xticks(xl)
    ax3.set_xticklabels(len_lbls, fontsize=8.5)
    ax3.set_ylim(0, max(max(r_s0), max(r_s3), 1.1) * 1.25)
    ax3.set_title("(c) Tốc độ sinh RTF (lặp 3 lần trên RTX 2050)", fontsize=10, fontweight="bold")
    ax3.set_ylabel("RTF (Thời gian chạy / Độ dài audio)")
    ax3.grid(axis="y", linestyle=":", alpha=0.6)
    ax3.legend(loc="upper right", fontsize=7.8)

    fig.suptitle("Hình 4.1. Thực nghiệm Ablation đối chứng S0 vs S1 vs S3B-ADAPT vs S3B-STUDIO trên cùng 5 câu × 4 cảm xúc",
                 fontsize=11.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig_4_1_ablation_s0_s1_s3b.png", bbox_inches="tight")
    plt.close(fig)


def fig_4_2_six_tones_f0_preservation():
    data = json.loads((EVAL_DIR / "six_tones_f0_data.json").read_text(encoding="utf-8"))
    cases = data["cases"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.5, 7.2), gridspec_kw={"height_ratios": [2.2, 1.0]})

    styles = {
        "S0_Baseline": ("#111827", "-", 2.4, "S0 Baseline (Trung tính)"),
        "S3B_Happy_a0.4": ("#059669", "-", 1.8, "S3B Happy (α=0.4)"),
        "S3B_Sad_a0.4": ("#2563EB", "--", 1.8, "S3B Sad (α=0.4)"),
        "S3B_Angry_a0.4": ("#EA580C", "-.", 1.8, "S3B Angry (α=0.4)"),
        "S3B_Studio_Angry": ("#DC2626", ":", 2.1, "S3B Studio Angry (+DSP v5.2)"),
    }

    for k, (col, ls, lw, lbl) in styles.items():
        if k not in cases:
            continue
        c = cases[k]
        t = np.array(c["time_s"], dtype=float)
        f0 = np.array([np.nan if v is None else float(v) for v in c["f0_hz"]], dtype=float)
        ax1.plot(t, f0, color=col, linestyle=ls, linewidth=lw, label=f"{lbl}  |  r_DTW={c['dtw_f0_pearson_r']:.3f}, F0={c['f0_mean_hz']:.1f}±{c['f0_std_hz']:.1f} Hz")

    ax1.set_title(f"Đường biến thiên cao độ F0 trên câu đủ 6 thanh tiếng Việt: \"{data['sentence']}\"", fontsize=10.8, fontweight="bold")
    ax1.set_xlabel("Thời gian (giây)", fontsize=9.5)
    ax1.set_ylabel("Tần số cơ bản F0 (Hz)", fontsize=9.5)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=8.2, ncol=1, framealpha=0.92)

    # Bottom panel: Bảng tóm tắt chỉ số bảo toàn thanh điệu & chất lượng
    names = [k for k in styles.keys() if k in cases]
    x = np.arange(len(names))
    r_vals = [cases[k]["dtw_f0_pearson_r"] for k in names]
    ssim_vals = [cases[k]["s_sim"] for k in names]
    cer_vals = [cases[k]["cer_pct"] for k in names]

    b1 = ax2.bar(x - 0.18, r_vals, 0.34, color="#059669", label="DTW-F0 Pearson r (Khớp hình dáng thanh điệu ↑)")
    b2 = ax2.bar(x + 0.18, ssim_vals, 0.34, color="#2563EB", label="ECAPA S-SIM (Bảo toàn giọng ↑)")
    for idx_i, (br, bs, rv, sv, cv) in enumerate(zip(b1, b2, r_vals, ssim_vals, cer_vals)):
        ax2.text(br.get_x() + br.get_width() / 2, rv + 0.02, f"{rv:.3f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#065F46")
        ax2.text(bs.get_x() + bs.get_width() / 2, sv + 0.02, f"{sv:.3f}\n(CER {cv:.1f}%)", ha="center", va="bottom", fontsize=7.6, color="#1E3A8A")

    ax2.set_xticks(x)
    ax2.set_xticklabels([styles[k][3] for k in names], fontsize=8.5)
    ax2.set_ylim(0, 1.38)
    ax2.set_ylabel("Hệ số tương quan / Cosine")
    ax2.set_title("Chỉ số tương quan đường nét 6 thanh (DTW-F0 Pearson r), S-SIM & CER (%) so với S0 Baseline", fontsize=10, fontweight="bold")
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right", ncol=2, fontsize=8.2, framealpha=0.95)

    fig.suptitle("Hình 4.2. Kiểm định bảo toàn hình dạng đường nét 6 thanh điệu tiếng Việt (Câu hỏi 12 GVHD)",
                 fontsize=11.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig_4_2_six_tones_f0_preservation.png", bbox_inches="tight")
    plt.close(fig)


def fig_4_3_llm_confusion_and_40lit():
    rep = json.loads((EVAL_DIR / "llm_eval_report.json").read_text(encoding="utf-8"))
    vsmec = rep["uit_vsmec_test"]
    lit = rep["literary_40_benchmark"]

    cm = np.array(vsmec["confusion_matrix"], dtype=float)
    labels = vsmec["confusion_matrix_labels"]
    # Lọc các lớp có support > 0 hoặc giữ cả 7 lớp chuẩn hóa theo hàng
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, np.where(row_sums == 0, 1, row_sums)) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.8), gridspec_kw={"width_ratios": [1.15, 1.0]})

    im = ax1.imshow(cm_norm, cmap="Blues", vmin=0, vmax=100)
    ax1.set_xticks(np.arange(len(labels)))
    ax1.set_yticks(np.arange(len(labels)))
    ax1.set_xticklabels(labels, rotation=30, ha="right", fontsize=8.5)
    ax1.set_yticklabels(labels, fontsize=8.5)
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = int(cm[i, j])
            pct = cm_norm[i, j]
            txt_col = "white" if pct > 55 else "#111827"
            if row_sums[i, 0] == 0:
                ax1.text(j, i, "0", ha="center", va="center", color="#9CA3AF", fontsize=7.5)
            else:
                ax1.text(j, i, f"{val}\n({pct:.0f}%)", ha="center", va="center", color=txt_col, fontsize=7.5)
    ax1.set_xlabel("Nhãn dự đoán (Qwen2.5-0.5B-LoRA)", fontsize=9.2)
    ax1.set_ylabel("Nhãn thực tế (UIT-VSMEC test)", fontsize=9.2)
    ax1.set_title(
        f"(a) Ma trận nhầm lẫn UIT-VSMEC test (n={vsmec['n_samples']}/693 stratified)\n"
        f"Acc={vsmec['accuracy_pct']:.2f}% | Weighted-F1={vsmec['weighted_f1_pct']:.2f}% (CNN gốc: 59.74%*)",
        fontsize=9.8, fontweight="bold"
    )

    # Right: Literary 40 benchmark
    q = lit["qwen_lora"]
    r = lit["rule_lexicon"]
    metrics_names = ["Acc (7 lớp)", "Macro-F1 (7 lớp)", "Acc (5 lớp)", "Macro-F1 (5 lớp)"]
    q_vals = [q["acc_7class_pct"], q["macro_f1_7class_pct"], q["acc_5class_pct"], q["macro_f1_5class_pct"]]
    r_vals = [r["acc_7class_pct"], r["macro_f1_7class_pct"], r["acc_5class_pct"], r["macro_f1_5class_pct"]]

    xm = np.arange(len(metrics_names))
    bw = 0.35
    bars_q = ax2.bar(xm - bw / 2, q_vals, bw, color="#059669", label=f"Qwen2.5-0.5B-LoRA (JSON {q['json_valid_pct']:.0f}%, {q['mean_latency_ms']:.0f}ms/câu)")
    bars_r = ax2.bar(xm + bw / 2, r_vals, bw, color="#9CA3AF", label=f"Rule-Lexicon Baseline ({r['total_latency_ms_40lines']:.1f}ms/40 câu)")

    for b, v in list(zip(bars_q, q_vals)) + list(zip(bars_r, r_vals)):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    ax2.set_xticks(xm)
    ax2.set_xticklabels(metrics_names, fontsize=8.8)
    ax2.set_ylim(0, 122)
    ax2.set_ylabel("Phần trăm (%)")
    ax2.set_title(
        f"(b) Đánh giá độc lập 40 câu văn học Lão Hạc (Ngoài phân bố)\n"
        f"VRAM Peak: {q['vram_peak_mb']:.0f} MB | Input tiền tố sẵn vai nhân vật",
        fontsize=9.8, fontweight="bold"
    )
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    ax2.legend(loc="upper left", fontsize=7.8)

    fig.suptitle("Hình 4.3. Đánh giá mô-đun LLM Qwen2.5-0.5B-LoRA trên UIT-VSMEC và tập 40 câu văn học Lão Hạc độc lập (Câu hỏi 10)",
                 fontsize=11.2, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig_4_3_llm_confusion_and_40lit.png", bbox_inches="tight")
    plt.close(fig)


def fig_4_4_unified_3arch_comparison():
    u = json.loads((EVAL_DIR / "unified_3arch_report.json").read_text(encoding="utf-8"))
    sa = u["scenario_a_same_speaker"]
    sb = u["scenario_b_cross_speaker"]
    vp = u["vram_peak_mb"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.0, 5.6))

    # Panel (a): Kịch bản A — Cùng người nói umbriel (F0 neutral vs angry + CER / S-SIM)
    models_a = ["VieNeu-RefZeroShot", "F5-TTS-RefZeroShot", "IndexTTS2-RefZeroShot"]
    lbls_a = ["VieNeu v3\n(RefZS)", "F5-TTS\n(NAR)", "IndexTTS2\n(Disentangled)"]
    f0_neu, f0_ang, cer_a, ssim_a = [], [], [], []
    for k in models_a:
        recs = {r["emotion"]: r for r in sa[k]["records"]}
        f0_neu.append(recs["neutral"]["f0_mean_hz"])
        f0_ang.append(recs["angry"]["f0_mean_hz"])
        cer_a.append(sa[k]["summary"]["cer_mean_pct"])
        ssim_a.append(sa[k]["summary"]["ssim_target_mean"])

    xa = np.arange(len(models_a))
    w = 0.35
    b_n = ax1.bar(xa - w / 2, f0_neu, w, color="#64748B", label="Neutral F0 (Hz)")
    b_g = ax1.bar(xa + w / 2, f0_ang, w, color="#DC2626", label="Angry F0 (Hz)")
    for bn, bg, c, s in zip(b_n, b_g, cer_a, ssim_a):
        ax1.text(bn.get_x() + bn.get_width() / 2, bn.get_height() + 4, f"{bn.get_height():.0f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
        ax1.text(bg.get_x() + bg.get_width() / 2, bg.get_height() + 4, f"{bg.get_height():.0f} Hz\n(CER {c:.1f}%)\nS-SIM {s:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#991B1B")
    ax1.set_xticks(xa)
    ax1.set_xticklabels(lbls_a, fontsize=8.4)
    ax1.set_ylim(0, max(f0_ang) * 1.32)
    ax1.set_ylabel("Tần số cơ bản F0 Mean (Hz)")
    ax1.set_title("(a) Kịch bản A: Cùng người nói (umbriel)", fontsize=9.8, fontweight="bold")
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    ax1.legend(loc="upper left", fontsize=7.6)

    # Panel (b): Kịch bản B — Khác người nói (Minh Quân): S-SIM(MQ) vs DTW-F0 r + nhãn CER%
    keys_b = ["VieNeu-RefZeroShot", "F5-TTS-RefZeroShot", "IndexTTS2-RefZeroShot", "VieNeu-DualRef", "VieNeu-M2-Adapter"]
    lbls_b = ["VieNeu\nRefZS", "F5-TTS\nNAR", "IndexTTS2\nDisent.", "VieNeu\nDualRef", "VieNeu M2\nAdapter"]
    ssim_b = [sb[k]["summary"]["ssim_target_mean"] for k in keys_b]
    r_b = [sb[k]["six_tones_summary"]["r_dtw_mean"] for k in keys_b]
    cer_b = [sb[k]["summary"]["cer_mean_pct"] for k in keys_b]

    xb = np.arange(len(keys_b))
    b_s = ax2.bar(xb - w / 2, ssim_b, w, color="#2563EB", label="S-SIM vs Minh Quân ↑")
    b_r = ax2.bar(xb + w / 2, r_b, w, color="#059669", label="6-Thanh DTW-F0 r ↑")
    for bs, br, c in zip(b_s, b_r, cer_b):
        ax2.text(bs.get_x() + bs.get_width() / 2, bs.get_height() + 0.02, f"{bs.get_height():.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1E3A8A")
        ax2.text(br.get_x() + br.get_width() / 2, br.get_height() + 0.02, f"{br.get_height():.2f}\nCER {c:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#065F46")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(lbls_b, fontsize=7.9)
    ax2.set_ylim(0, 1.28)
    ax2.set_ylabel("Cosine / Hệ số tương quan")
    ax2.set_title("(b) Kịch bản B: Cross-Speaker (Minh Quân) & 6 thanh", fontsize=9.8, fontweight="bold")
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    ax2.legend(loc="upper left", ncol=2, fontsize=7.4)

    # Panel (c): Chi phí tài nguyên RTX 2050 4GB (VRAM Peak GB & RTF TB)
    keys_c = ["VieNeu-M2-Adapter", "VieNeu-DualRef", "F5-TTS-RefZeroShot", "IndexTTS2-RefZeroShot"]
    lbls_c = ["VieNeu M2\nAdapter", "VieNeu\nDualRef", "F5-TTS\nNAR", "IndexTTS2\nStageOffload"]
    vram_gb = [vp[k] / 1024.0 for k in keys_c]
    rtf_c = [sb[k]["summary"]["rtf_mean"] for k in keys_c]

    xc = np.arange(len(keys_c))
    b_v = ax3.bar(xc - w / 2, vram_gb, w, color="#7C3AED", label="VRAM Peak (GB) ↓")
    ax3_r = ax3.twinx()
    b_t = ax3_r.bar(xc + w / 2, rtf_c, w, color="#EA580C", label="RTF TB ↓")
    ax3.axhline(4.0, color="#DC2626", linestyle="--", lw=1.2, label="Trần VRAM 4.0 GB")
    for bv, v in zip(b_v, vram_gb):
        ax3.text(bv.get_x() + bv.get_width() / 2, v + 0.08, f"{v:.2f}G", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#4C1D95")
    for bt, r in zip(b_t, rtf_c):
        ax3_r.text(bt.get_x() + bt.get_width() / 2, r + 0.12, f"{r:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#9A3412")
    ax3.set_xticks(xc)
    ax3.set_xticklabels(lbls_c, fontsize=8.0)
    ax3.set_ylim(0, 5.4)
    ax3_r.set_ylim(0, max(rtf_c) * 1.18)
    ax3.set_ylabel("VRAM Peak (GB)", color="#4C1D95")
    ax3_r.set_ylabel("RTF (Thời gian / Độ dài audio)", color="#9A3412")
    ax3.set_title("(c) Tài nguyên GPU RTX 2050 4GB & Tốc độ RTF", fontsize=9.8, fontweight="bold")
    l1, lb1 = ax3.get_legend_handles_labels()
    l2, lb2 = ax3_r.get_legend_handles_labels()
    ax3.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=7.2)

    fig.suptitle("Hình 4.4. Đối chứng công bằng 3 họ kiến trúc TTS trên cùng kỹ thuật tham chiếu cảm xúc (Kịch bản A & B)",
                 fontsize=11.4, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig_4_4_unified_3arch_comparison.png", bbox_inches="tight")
    plt.close(fig)


def main():
    print("Sinh Hình 2.1...")
    fig_2_1_pipeline_architecture()
    print("Sinh Hình 3.1...")
    fig_3_1_zero_init_adapter_mechanism()
    print("Sinh Hình 3.2...")
    fig_3_2_steering_vs_adapter_collapse()
    print("Sinh Hình 3.3...")
    fig_3_3_dpo_vs_sft_convergence()
    print("Sinh Hình 4.1...")
    fig_4_1_ablation_s0_s1_s3b()
    print("Sinh Hình 4.2...")
    fig_4_2_six_tones_f0_preservation()
    print("Sinh Hình 4.3...")
    fig_4_3_llm_confusion_and_40lit()
    print("Sinh Hình 4.4...")
    fig_4_4_unified_3arch_comparison()
    print("[OK] Đã sinh đủ 8 hình 300 DPI tại:", OUT_DIR)


if __name__ == "__main__":
    main()
