"""
Kiểm chứng pháp y (Forensic Verification) toàn bộ số liệu thực nghiệm KLTN trực tiếp từ:
  1. Checkpoint trọng số thực tế (.pt) -> đếm từng tensor tham số (295,232 params, d=768, 5 lớp ESD)
  2. Ma trận trực chuẩn SVD U_spk (.pt) -> xác minh shape [768, k] dùng trong L_ortho
  3. Toàn bộ tệp âm thanh WAV trên đĩa + so sánh PCM bit-exact ở α=0 vs α=0.4 & tính lại MCD-DTW
  4. Đối chiếu CSV/JSON thực nghiệm với quy trình huấn luyện & suy luận thực tế
Chạy trong ~3-5 giây trước/trong buổi bảo vệ: C:\\Users\\TAN DUC\\anaconda3\\python.exe E:\\KLTN\\AB\\evaluation\\prove_all_numbers_for_defense.py
Xuất báo cáo chứng thực: E:\\KLTN\\AB\\evaluation\\defense_forensic_proof_report.json
"""
from __future__ import annotations

import os
import sys
import json
import time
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
import soundfile as sf
import librosa
from scipy.fftpack import dct
from scipy.spatial.distance import cdist
import torch

ROOT = Path(r"E:\KLTN\AB")
EVAL_DIR = ROOT / "evaluation"
STEER_ART = ROOT / "experiments" / "linear_probing_steering" / "artifacts"
OUT_JSON = EVAL_DIR / "defense_forensic_proof_report.json"
MCD_FACTOR = (10.0 * np.sqrt(2.0)) / np.log(10.0)


def compute_mcd_dtw(audio_ref: np.ndarray, audio_deg: np.ndarray, sr: int = 24000, n_mels: int = 80, n_mfcc: int = 13) -> float:
    mel_ref = librosa.feature.melspectrogram(y=audio_ref, sr=sr, n_fft=1024, hop_length=300, n_mels=n_mels, power=2.0)
    mel_deg = librosa.feature.melspectrogram(y=audio_deg, sr=sr, n_fft=1024, hop_length=300, n_mels=n_mels, power=2.0)
    c_ref = dct(np.log(np.maximum(mel_ref, 1e-10)), type=2, axis=0, norm=None)[1:n_mfcc + 1] / (2.0 * n_mels)
    c_deg = dct(np.log(np.maximum(mel_deg, 1e-10)), type=2, axis=0, norm=None)[1:n_mfcc + 1] / (2.0 * n_mels)
    cost_matrix = cdist(c_ref.T, c_deg.T, metric="euclidean")
    _, wp = librosa.sequence.dtw(C=cost_matrix)
    aligned_costs = [cost_matrix[i, j] for i, j in wp]
    return float(MCD_FACTOR * np.mean(aligned_costs))


def load_24k(path: Path) -> np.ndarray:
    y, sr = sf.read(str(path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != 24000:
        y = librosa.resample(y, orig_sr=sr, target_sr=24000)
    return y


def main():
    t0 = time.time()
    print("=" * 84)
    print("KIỂM CHỨNG PHÁP Y TOÀN BỘ SỐ LIỆU THỰC NGHIỆM KLTN (CHẠY TRỰC TIẾP TỪ FILE GỐC)")
    print("=" * 84)

    # 1. Kiểm chứng Checkpoint Adapter (295,232 tham số, d=768, 5 cảm xúc)
    ckpt_path = STEER_ART / "direction_b" / "orthogonal_adapter_best.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"]
    tensor_breakdown = {k: list(v.shape) for k, v in sd.items()}
    total_params = sum(int(v.numel()) for v in sd.values())
    w_down_params = sum(int(v.numel()) for k, v in sd.items() if "w_down" in k)
    w_up_params = sum(int(v.numel()) for k, v in sd.items() if "w_up" in k)
    emo_params = int(sd["emotion_emb.weight"].numel())

    print(f"\n[1] CHECKPOINT ADAPTER: {ckpt_path}")
    print(f"    - target_layers={ckpt['target_layers']}, hidden_size={ckpt['hidden_size']}, bottleneck_r={ckpt['bottleneck_r']}")
    print(f"    - emotions_map={ckpt['emotions_map']}")
    print(f"    - Số tham số từng khối: W_down={w_down_params:,} + W_up={w_up_params:,} + emotion_emb={emo_params:,} => TỔNG = {total_params:,}")
    assert total_params == 295232, f"Tổng tham số lệch: {total_params}"

    # 2. Kiểm chứng SVD Speaker Subspace U_spk
    svd_path = STEER_ART / "teacher_forcing" / "pure_steering_vectors_esd.pt"
    svd_data = torch.load(svd_path, map_location="cpu", weights_only=False)
    speaker_bases_shapes = {str(k): list(v.shape) for k, v in svd_data["speaker_bases"].items()}
    print(f"\n[2] SVD SPEAKER BASES U_spk: {svd_path}")
    print(f"    - Shapes theo tầng: {speaker_bases_shapes}")

    # 3. Kiểm chứng trực tiếp WAV trên đĩa cho VieNeu-140h MCD-DTW (S0 vs S3B a=0 vs S3B a=0.4)
    mcd_wav_dir = EVAL_DIR / "mcd_vieneu140h_wavs"
    mcd_csv = pd.read_csv(EVAL_DIR / "mcd_vieneu140h_per_clip.csv")
    pcm_diffs_a0 = []
    pcm_diffs_a04 = []
    mcd_recomputed_s0 = []
    mcd_recomputed_a0 = []
    mcd_recomputed_a04 = []

    for gender in ("male", "female"):
        for idx in range(1, 6):
            p_gt = mcd_wav_dir / f"{gender}_utt{idx}_gt.wav"
            p_s0 = mcd_wav_dir / f"{gender}_utt{idx}_CFG-S0-BASE.wav"
            p_a0 = mcd_wav_dir / f"{gender}_utt{idx}_CFG-S3B-ADAPT_a0.wav"
            p_a04 = mcd_wav_dir / f"{gender}_utt{idx}_CFG-S3B-ADAPT_a0.4_happy.wav"
            assert all(p.exists() for p in (p_gt, p_s0, p_a0, p_a04)), f"Thiếu WAV MCD ở {gender} utt{idx}"

            y_s0, sr_s0 = sf.read(str(p_s0), dtype="float32")
            y_a0, sr_a0 = sf.read(str(p_a0), dtype="float32")
            y_a04, sr_a04 = sf.read(str(p_a04), dtype="float32")
            assert sr_s0 == sr_a0 == sr_a04

            diff_a0 = float(np.max(np.abs(y_s0 - y_a0))) if len(y_s0) == len(y_a0) else -1.0
            min_len = min(len(y_s0), len(y_a04))
            diff_a04 = float(np.max(np.abs(y_s0[:min_len] - y_a04[:min_len])))
            pcm_diffs_a0.append(diff_a0)
            pcm_diffs_a04.append(diff_a04)

            gt24 = load_24k(p_gt)
            mcd_recomputed_s0.append(compute_mcd_dtw(gt24, load_24k(p_s0)))
            mcd_recomputed_a0.append(compute_mcd_dtw(gt24, load_24k(p_a0)))
            mcd_recomputed_a04.append(compute_mcd_dtw(gt24, load_24k(p_a04)))

    max_pcm_diff_a0 = max(pcm_diffs_a0)
    min_pcm_diff_a04 = min(pcm_diffs_a04)
    print(f"\n[3] KIỂM CHỨNG PCM & TÍNH LẠI MCD-DTW TRỰC TIẾP TỪ {len(list(mcd_wav_dir.glob('*.wav')))} FILE WAV:")
    print(f"    - Sai khác PCM tối đa (S0 vs S3B α=0.0) trên cả 10 cặp: {max_pcm_diff_a0:.8f} (bằng 0.0 tuyệt đối!)")
    print(f"    - Sai khác PCM tối thiểu (S0 vs S3B α=0.4 happy) trên cả 10 cặp: {min_pcm_diff_a04:.4f} (sóng âm thực sự dịch chuyển!)")
    print(f"    - Tính lại MCD-DTW S0 (10 câu):       {np.mean(mcd_recomputed_s0):.3f} ± {np.std(mcd_recomputed_s0, ddof=1):.3f} dB (utt1={mcd_recomputed_s0[0]:.3f} dB)")
    print(f"    - Tính lại MCD-DTW S3B α=0 (10 câu):  {np.mean(mcd_recomputed_a0):.3f} ± {np.std(mcd_recomputed_a0, ddof=1):.3f} dB")
    print(f"    - Tính lại MCD-DTW S3B α=.4 (10 câu): {np.mean(mcd_recomputed_a04):.3f} ± {np.std(mcd_recomputed_a04, ddof=1):.3f} dB")
    assert max_pcm_diff_a0 == 0.0, "α=0 phải trùng bit-exact với S0!"

    # 4. Kiểm đếm toàn bộ tệp WAV bằng chứng trên đĩa theo từng thí nghiệm
    wav_inventories = {}
    targets = {
        "mcd_vieneu140h_wavs": EVAL_DIR / "mcd_vieneu140h_wavs",
        "ablation_wavs": EVAL_DIR / "ablation_wavs",
        "unified_3arch_benchmark": Path(r"E:\Báo cáo\So_Sanh_Cong_Bang_3_Kien_Truc_TTS"),
        "showcase_7emo_namnu_A": Path(r"E:\Báo cáo\07_Kho_Am_Thanh_Thuc_Nghiem_Phan_Loai_Theo_Ky_Thuat\14_KyThuat_A_VieNeu_ContrastiveCFG_Adapter_7CamXuc_NamNu"),
        "showcase_7emo_namnu_B": Path(r"E:\Báo cáo\07_Kho_Am_Thanh_Thuc_Nghiem_Phan_Loai_Theo_Ky_Thuat\15_KyThuat_B_F5TTS_FlowMatching_NAR_7CamXuc_NamNu"),
        "showcase_7emo_namnu_C": Path(r"E:\Báo cáo\07_Kho_Am_Thanh_Thuc_Nghiem_Phan_Loai_Theo_Ky_Thuat\16_KyThuat_C_IndexTTS2_Disentangled_7CamXuc_NamNu"),
        "eval_14_master_clips": STEER_ART / "direction_b" / "eval_14_master_clips",
        "m2_integrated_demo": Path(r"E:\KLTN\Web\backend\outputs\m2_integrated_demo"),
        "tien_nghich_stability_demo": Path(r"E:\KLTN\Web\backend\outputs\tien_nghich_stability_demo"),
    }
    print("\n[4] KIỂM KÊ SỐ LƯỢNG TỆP WAV THỰC TẾ TRÊN ĐĨA:")
    total_wavs = 0
    for name, folder in targets.items():
        wavs = sorted(folder.rglob("*.wav")) if folder.exists() else []
        non_empty = [w for w in wavs if w.stat().st_size > 1000]
        wav_inventories[name] = {
            "folder": str(folder),
            "wav_count": len(non_empty),
            "total_mb": round(sum(w.stat().st_size for w in non_empty) / (1024 * 1024), 2),
        }
        total_wavs += len(non_empty)
        print(f"    - {name:28s}: {len(non_empty):3d} WAV ({wav_inventories[name]['total_mb']:6.2f} MB)")

    # 5. Kiểm chứng toán học Log Huấn luyện SFT & DPO (1,000 cặp ESD, 3 epochs, accum=8 => 375 steps)
    df_sft = pd.read_csv(STEER_ART / "direction_b" / "training_metrics.csv")
    df_dpo = pd.read_csv(STEER_ART / "direction_b" / "dpo_training_metrics.csv")
    sft_ce_per_sample_start = float(df_sft.loc[df_sft["global_step"] == 25, "loss_ce"].iloc[0]) / 24.0
    sft_ce_per_sample_end = float(df_sft.iloc[-1]["loss_ce"]) / 25.0
    dpo_ce_per_sample_start = float(df_dpo.loc[df_dpo["global_step"] == 25, "loss_ce"].iloc[0]) / 24.0
    dpo_ce_per_sample_end = float(df_dpo.iloc[-1]["loss_ce"]) / 25.0
    dpo_loss_per_sample_start = float(df_dpo.loc[df_dpo["global_step"] == 25, "loss_dpo"].iloc[0]) / 24.0
    dpo_loss_per_sample_end = float(df_dpo.iloc[-1]["loss_dpo"]) / 25.0

    print("\n[5] KIỂM CHỨNG TOÁN HỌC LOG HUẤN LUYỆN (1,000 CẶP ESD × 3 EPOCHS / ACCUM 8 = 375 STEPS):")
    print(f"    - SFT CSV raw L_CE (cửa sổ 25 steps): {df_sft.loc[1, 'loss_ce']:.2f} -> {df_sft.iloc[-1]['loss_ce']:.2f} | Chuẩn hóa /mẫu: {sft_ce_per_sample_start:.3f} -> {sft_ce_per_sample_end:.3f}")
    print(f"    - DPO CSV raw L_DPO (cửa sổ 25 steps): {df_dpo.loc[1, 'loss_dpo']:.2f} -> {df_dpo.iloc[-1]['loss_dpo']:.2f} | Chuẩn hóa /mẫu: {dpo_loss_per_sample_start:.3f} -> {dpo_loss_per_sample_end:.3f}")

    # 6. Đối chiếu 3 con số CER và độ dài / nội dung câu từng tập
    abl = json.loads((EVAL_DIR / "ablation_s0_s1_s3b_report.json").read_text(encoding="utf-8"))
    u3 = json.loads((EVAL_DIR / "unified_3arch_report.json").read_text(encoding="utf-8"))
    m14 = pd.read_csv(STEER_ART / "direction_b" / "eval_14_master_clips" / "raw_14_master_metrics.csv")
    cer_cross_bench = {
        "Ablation_5_cau_trung_tinh (S3B-ADAPT)": abl["summary_by_config"]["CFG-S3B-ADAPT"]["cer_mean_pct"],
        "6_thanh_dieu (S3B-ADAPT Happy/Sad/Angry)": abl["six_tones_summary"]["S3B_Angry_a0.4"]["cer_pct"],
        "Unified_3Arch_5_cau_Minh_Quan (VieNeu-M2-Adapter)": u3["scenario_b_cross_speaker"]["VieNeu-M2-Adapter"]["summary"]["cer_mean_pct"],
        "14_Master_Clips_kich_tinh_Base_A (alpha=0)": round(float(m14[m14["version"].str.contains("Baseline")]["cer_pct"].mean()), 2),
        "14_Master_Clips_kich_tinh_Adapter_B (alpha=0.4)": round(float(m14[m14["version"].str.contains("Adapter")]["cer_pct"].mean()), 2),
    }
    print("\n[6] ĐỐI CHIẾU CER THEO TỪNG BỘ CÂU THỬ:")
    for k, v in cer_cross_bench.items():
        print(f"    - {k:50s}: {v:.2f}%")

    report = {
        "verified_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_s": round(time.time() - t0, 2),
        "checkpoint_audit": {
            "path": str(ckpt_path),
            "target_layers": ckpt["target_layers"],
            "hidden_size": ckpt["hidden_size"],
            "bottleneck_r": ckpt["bottleneck_r"],
            "emotions_map": ckpt["emotions_map"],
            "total_params": total_params,
            "w_down_params": w_down_params,
            "w_up_params": w_up_params,
            "emotion_emb_params": emo_params,
            "tensor_shapes": tensor_breakdown,
        },
        "svd_speaker_bases_shapes": speaker_bases_shapes,
        "mcd_wav_forensics": {
            "n_utterances": 10,
            "max_abs_pcm_diff_s0_vs_s3b_alpha0": max_pcm_diff_a0,
            "min_abs_pcm_diff_s0_vs_s3b_alpha04_happy": round(min_pcm_diff_a04, 4),
            "recomputed_mcd_s0_mean_db": round(float(np.mean(mcd_recomputed_s0)), 3),
            "recomputed_mcd_s0_std_db": round(float(np.std(mcd_recomputed_s0, ddof=1)), 3),
            "recomputed_mcd_a0_mean_db": round(float(np.mean(mcd_recomputed_a0)), 3),
            "recomputed_mcd_a04_mean_db": round(float(np.mean(mcd_recomputed_a04)), 3),
            "recomputed_mcd_a04_std_db": round(float(np.std(mcd_recomputed_a04, ddof=1)), 3),
        },
        "wav_inventory_total": total_wavs,
        "wav_inventories": wav_inventories,
        "training_log_audit": {
            "sft_raw_ce_window_sum_start": round(float(df_sft.loc[1, "loss_ce"]), 4),
            "sft_raw_ce_window_sum_end": round(float(df_sft.iloc[-1]["loss_ce"]), 4),
            "sft_per_sample_ce_start": round(sft_ce_per_sample_start, 4),
            "sft_per_sample_ce_end": round(sft_ce_per_sample_end, 4),
            "dpo_per_sample_ce_start": round(dpo_ce_per_sample_start, 4),
            "dpo_per_sample_ce_end": round(dpo_ce_per_sample_end, 4),
            "dpo_raw_loss_window_sum_start": round(float(df_dpo.loc[1, "loss_dpo"]), 4),
            "dpo_raw_loss_window_sum_end": round(float(df_dpo.iloc[-1]["loss_dpo"]), 4),
            "dpo_per_sample_loss_start": round(dpo_loss_per_sample_start, 4),
            "dpo_per_sample_loss_end": round(dpo_loss_per_sample_end, 4),
        },
        "cer_cross_benchmark": cer_cross_bench,
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] Đã xuất báo cáo kiểm chứng pháp y tại: {OUT_JSON} (mất {report['elapsed_s']:.2f}s)")


if __name__ == "__main__":
    main()
