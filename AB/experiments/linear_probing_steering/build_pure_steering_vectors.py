"""Tính toán Steering Vectors thuần khiết bằng Within-Speaker Paired Contrast và SVD Null-Space Projection.
"""
import os, sys
from pathlib import Path

anac_bin = r"C:\Users\TAN DUC\anaconda3\Library\bin"
if os.path.exists(anac_bin):
    try:
        os.add_dll_directory(anac_bin)
    except Exception:
        pass

import torch
import numpy as np

def build_speaker_disentangled_vectors(
    states: torch.Tensor,   # (N, 12, D) từ Teacher-Forcing ESD (mean pooling)
    emotions: list,         # (N,)
    speakers: list,         # (N,)
    neutral_label: str = "neutral",
    var_threshold: float = 0.95,  # Giữ các trục giải thích 95% phương sai danh tính diễn viên
):
    N, L, D = states.shape
    emotions = np.array([e.lower() for e in emotions])
    speakers = np.array(speakers)
    uniq_emos = sorted(list(set(emotions)))
    uniq_spks = sorted(list(set(speakers)))

    delta_paired = {e: torch.zeros(L, D) for e in uniq_emos}
    delta_pure = {e: torch.zeros(L, D) for e in uniq_emos}
    speaker_bases = {}

    print(f"Building disentangled vectors across {L} layers:")
    print(f"Emotions: {uniq_emos}")
    print(f"Speakers ({len(uniq_spks)}): {uniq_spks}")

    for l in range(L):
        H = states[:, l, :].float()  # (N, D)
        global_mean = H.mean(dim=0, keepdim=True)

        # 1. Xây dựng cơ sở trực chuẩn của Speaker Subspace qua SVD
        spk_centroids = []
        for s in uniq_spks:
            mask_s = (speakers == s)
            spk_centroids.append(H[mask_s].mean(dim=0) - global_mean.squeeze(0))
        M_spk = torch.stack(spk_centroids, dim=0)  # (S, D)

        # SVD: M_spk = U @ diag(S) @ Vh -> hàng của Vh là các trục chính trong không gian D chiều
        _, S_vals, Vh = torch.linalg.svd(M_spk, full_matrices=False)
        energy = torch.cumsum(S_vals ** 2, dim=0) / (torch.sum(S_vals ** 2) + 1e-12)
        k = int(torch.searchsorted(energy, var_threshold).item()) + 1
        k = min(k, Vh.shape[0] - 1)  # Loại bỏ chiều dư do đã center
        U_spk = Vh[:k, :].T          # (D, k), trực chuẩn: U_spk.T @ U_spk == I
        speaker_bases[l] = U_spk

        # 2. Tính Within-Speaker Paired Contrast cho từng cảm xúc
        for e in uniq_emos:
            if e == neutral_label:
                continue
            diffs = []
            for s in uniq_spks:
                m_e = (speakers == s) & (emotions == e)
                m_n = (speakers == s) & (emotions == neutral_label)
                if m_e.sum() > 0 and m_n.sum() > 0:
                    diffs.append(H[m_e].mean(dim=0) - H[m_n].mean(dim=0))
            dv = torch.stack(diffs, dim=0).mean(dim=0)  # (D,)
            delta_paired[e][l] = dv

            # 3. Null-Space Projection: chiếu vuông góc khỏi không gian Speaker
            proj_spk = U_spk @ (U_spk.T @ dv)
            dv_pure = dv - proj_spk
            delta_pure[e][l] = dv_pure

        if l in [4, 5, 6]:
            norm_raw = torch.norm(delta_paired["angry"][l]).item()
            norm_pur = torch.norm(delta_pure["angry"][l]).item()
            spk_reduction = (1.0 - norm_pur / norm_raw) * 100.0
            print(f"  Layer {l:02d}: Speaker subspace dim k={k} | Angry raw norm={norm_raw:.3f} -> pure norm={norm_pur:.3f} (-{spk_reduction:.1f}% speaker component)")

    payload = {
        "delta_paired": delta_paired,
        "delta_pure": delta_pure,
        "speaker_bases": speaker_bases,
        "emotions": uniq_emos,
        "target_layers": [4, 5, 6]
    }
    return payload

def main():
    exp_dir = Path(r"E:\KLTN\AB\experiments\linear_probing_steering\artifacts\teacher_forcing")
    states_path = exp_dir / "teacher_forcing_esd_states.pt"
    out_path = exp_dir / "pure_steering_vectors_esd.pt"

    data = torch.load(states_path, map_location="cpu", weights_only=False)
    # data["means"] is shape (12, N, 768) -> permute to (N, 12, 768)
    states = torch.from_numpy(data["means"]).permute(1, 0, 2)
    emotions = data["emotions"]
    speakers = data["speakers"]

    payload = build_speaker_disentangled_vectors(states, emotions, speakers, neutral_label="neutral")
    torch.save(payload, str(out_path))
    print(f"\n[OK] Đã xuất vector Steering thuần khiết vào: {out_path}")

if __name__ == "__main__":
    main()
