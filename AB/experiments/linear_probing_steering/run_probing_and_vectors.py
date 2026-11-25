"""Module 2: Chạy Linear Probing 12 tầng + Xuất CSV, Biểu đồ & Steering Vectors (run_probing_and_vectors.py)

Chạy song song:
1. Emotion Linear Probe (GroupKFold theo Speaker - speaker-disjoint)
2. Speaker Linear Probe (StratifiedKFold)
Tính toán Contrastive Steering Vectors (Delta v = mu_e - mu_neutral).
"""
import os, sys
from pathlib import Path

anac_bin = r"C:\Users\TAN DUC\anaconda3\Library\bin"
if os.path.exists(anac_bin):
    try:
        os.add_dll_directory(anac_bin)
    except Exception:
        pass

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def run_probing_and_build_vectors(
    states_path: str = "artifacts/layer_states_12.pt",
    out_dir: str = "artifacts/probing_v5",
    neutral_label: str = "neutral",
):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"Loading hidden states from: {states_path}")
    data = torch.load(states_path, map_location="cpu")
    X_all = data["states"].numpy()          # (N, 12, D)
    emotions = np.array(data["emotions"])   # (N,)
    speakers = np.array(data["speakers"])   # (N,)

    num_samples, num_layers, hidden_dim = X_all.shape
    unique_emotions = sorted(list(set(emotions)))
    unique_speakers = sorted(list(set(speakers)))
    print(f"Loaded {num_samples} samples | {num_layers} layers | D={hidden_dim}")
    print(f"Emotions ({len(unique_emotions)}): {unique_emotions}")
    print(f"Speakers ({len(unique_speakers)}): {len(unique_speakers)} unique actors")

    # 1. LINEAR PROBING TRÊN CẢ 12 TẦNG
    rows = []
    use_group_cv = len(unique_speakers) >= 5
    emo_cv = GroupKFold(n_splits=5) if use_group_cv else StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    spk_cv = StratifiedKFold(n_splits=min(5, len(unique_speakers)), shuffle=True, random_state=42) if len(unique_speakers) >= 2 else None

    print("\n--- 1. BẮT ĐẦU CHẠY DUAL LINEAR PROBING TRÊN 12 TẦNG ---")
    for l in range(num_layers):
        X_l = X_all[:, l, :]
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs"),
        )

        if use_group_cv:
            emo_scores = cross_val_score(clf, X_l, emotions, cv=emo_cv, groups=speakers, scoring="accuracy")
        else:
            emo_scores = cross_val_score(clf, X_l, emotions, cv=emo_cv, scoring="accuracy")

        # Kiểm tra độ nhạy với Speaker để đo mức tách biệt (Disentanglement)
        if spk_cv is not None and min(pd.Series(speakers).value_counts()) >= 2:
            spk_scores = cross_val_score(clf, X_l, speakers, cv=spk_cv, scoring="accuracy")
            spk_mean, spk_std = float(spk_scores.mean()), float(spk_scores.std())
        else:
            spk_mean, spk_std = np.nan, np.nan

        rows.append({
            "layer": l,
            "emotion_acc_mean": round(float(emo_scores.mean()), 4),
            "emotion_acc_std": round(float(emo_scores.std()), 4),
            "speaker_acc_mean": round(spk_mean, 4) if not np.isnan(spk_mean) else np.nan,
            "speaker_acc_std": round(spk_std, 4) if not np.isnan(spk_std) else np.nan,
            "cv_type": "GroupKFold(speaker-disjoint)" if use_group_cv else "StratifiedKFold",
        })
        print(f"Layer {l:02d} | Emotion Acc: {emo_scores.mean() * 100:6.2f}% ± {emo_scores.std() * 100:4.2f}% | "
              f"Speaker Acc: {spk_mean * 100:6.2f}% ± {spk_std * 100:4.2f}%")

    df = pd.DataFrame(rows)
    csv_file = out_path / "linear_probing_12layers.csv"
    df.to_csv(csv_file, index=False, encoding="utf-8")
    print(f"\n[OK] Đã xuất bảng thật ra: {csv_file}")

    # Gợi ý tự động Top-4 tầng tốt nhất
    top_layers = df.sort_values("emotion_acc_mean", ascending=False)["layer"].head(4).tolist()
    print(f"Top-4 tầng phân tách cảm xúc tốt nhất (Speaker-Disjoint): {sorted(top_layers)}")

    # 2. VẼ BIỂU ĐỒ CHUẨN KHOA HỌC CHO BÁO CÁO KLTN
    plt.figure(figsize=(9, 5), dpi=300)
    plt.errorbar(df["layer"], df["emotion_acc_mean"] * 100, yerr=df["emotion_acc_std"] * 100,
                 marker="o", linewidth=2.5, capsize=4, color="#1f77b4", label="Emotion Probe Acc (Speaker-disjoint GroupKFold)")
    if not df["speaker_acc_mean"].isna().all():
        plt.plot(df["layer"], df["speaker_acc_mean"] * 100,
                 marker="s", linestyle="--", linewidth=1.8, color="#d62728", alpha=0.85, label="Speaker Identity Acc (Disentanglement check)")
    plt.axhline(100.0 / len(unique_emotions), color="gray", linestyle=":", label=f"Emotion Random Baseline ({100/len(unique_emotions):.1f}%)")
    plt.xticks(range(num_layers))
    plt.xlabel("Qwen3 Decoder Layer Index (0 - 11)", fontsize=11)
    plt.ylabel("5-Fold CV Accuracy (%)", fontsize=11)
    plt.title("Layer-wise Emotion & Speaker Representation in VieNeu-TTS (Decode Phase)", fontsize=12, fontweight="bold")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plot_file = out_path / "linear_probing_curve.png"
    plt.savefig(plot_file)
    plt.close()
    print(f"[OK] Đã xuất biểu đồ vào: {plot_file}")

    # 3. TÍNH VECTOR HIỆU CONTRASTIVE STEERING (Delta v = mu_e - mu_neutral)
    print("\n--- 2. TÍNH TOÁN CONTRASTIVE STEERING VECTORS (Delta v = mu_e - mu_neutral) ---")
    states_t = data["states"].float()  # (N, 12, D)
    neutral_mask = (emotions == neutral_label)
    assert neutral_mask.sum() > 0, f"Không tìm thấy nhãn '{neutral_label}'!"
    mu_neutral = states_t[neutral_mask].mean(dim=0)  # (12, D)

    steering_bank = {
        "meta": {
            "num_layers": num_layers,
            "hidden_dim": hidden_dim,
            "top_recommended_layers": sorted(top_layers),
            "emotions": unique_emotions,
        },
        "delta_vectors": {},  # giữ nguyên biên độ tự nhiên của từng tầng
        "unit_vectors": {},   # chuẩn hóa đơn vị ||v|| = 1
        "delta_norms": {},    # lưu biên độ gốc để đối chiếu
    }

    for emo in unique_emotions:
        if emo == neutral_label:
            delta = torch.zeros_like(mu_neutral)
        else:
            emo_mask = (emotions == emo)
            mu_emo = states_t[emo_mask].mean(dim=0)  # (12, D)
            delta = mu_emo - mu_neutral              # (12, D)

        norms = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)  # (12, 1)
        unit = delta / (norms + 1e-8)

        steering_bank["delta_vectors"][emo] = delta
        steering_bank["unit_vectors"][emo] = unit
        steering_bank["delta_norms"][emo] = norms.squeeze(-1)
        if emo != neutral_label:
            print(f"  Emotion '{emo:9s}': Mean delta norm across 12 layers = {norms.mean().item():.3f} (Max at Layer {norms.argmax().item()}: {norms.max().item():.3f})")

    vec_file = out_path / "steering_vectors_12layers.pt"
    torch.save(steering_bank, vec_file)
    print(f"\n[OK] Đã xuất Steering Vectors vào: {vec_file}")

if __name__ == "__main__":
    exp_dir = Path(__file__).resolve().parent
    states_file = exp_dir / "artifacts" / "layer_states_12.pt"
    probing_dir = exp_dir / "artifacts" / "probing_v5"
    run_probing_and_build_vectors(str(states_file), str(probing_dir))
