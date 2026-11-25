import os
import sys
import json
import re
import random
from pathlib import Path

anac_bin = r"C:\Users\TAN DUC\anaconda3\Library\bin"
if os.path.exists(anac_bin):
    try:
        os.add_dll_directory(anac_bin)
    except Exception:
        pass

import torch
import torch.nn.functional as F
import soundfile as sf
import numpy as np
import pandas as pd
import librosa
from faster_whisper import WhisperModel
from speechbrain.inference.speaker import EncoderClassifier

ROOT = Path(r"E:\KLTN\AB")
CODE_DIR = ROOT / "Unified_Dataset_v1"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from v4_calibrated_inference import CalibratedSynthesizer
from run_norm_proportional_sweep import NormProportionalSteerer, lock_seed, compute_cer

def main():
    print("=== BƯỚC 1: QUÉT NORM-PROPORTIONAL STEERING TRÊN 5 CÂU TRUNG TÍNH ===")
    out_dir = Path(r"E:\KLTN\AB\experiments\linear_probing_steering\artifacts\5sentences_sweep")
    out_dir.mkdir(parents=True, exist_ok=True)
    vectors_file = Path(r"E:\KLTN\AB\experiments\linear_probing_steering\artifacts\teacher_forcing\pure_steering_vectors_esd.pt")

    CONFIG_DIR = ROOT / "Output_adversarial_pilot_20261022"
    CHECKPOINT_PATH = CONFIG_DIR / "conditioner/pilot_adversarial_temporal/best.pt"
    cfg = json.loads((CONFIG_DIR / "config.json").read_text(encoding="utf-8"))
    synth = CalibratedSynthesizer(cfg, CHECKPOINT_PATH)
    steerer = NormProportionalSteerer(synth.synth.model, str(vectors_file))
    sr = synth.synth.sample_rate

    print("Loading Faster-Whisper and ECAPA-TDNN...")
    whisper_path = r"E:\KLTN\AB\MODELS\faster-whisper-large-v3-other-ahoy-ctranslate2-v1"
    whisper = WhisperModel(whisper_path, device="cpu", compute_type="int8")
    ecapa_dir = r"E:\KLTN\AB\MODELS\ecapa"
    ecapa = EncoderClassifier.from_hparams(source=ecapa_dir, savedir=ecapa_dir, run_opts={"device": "cpu"})

    def get_ecapa_emb(wav_arr):
        wav_16k = librosa.resample(wav_arr, orig_sr=sr, target_sr=16000)
        t = torch.tensor(wav_16k, dtype=torch.float32)[None]
        with torch.no_grad():
            emb = ecapa.encode_batch(t).squeeze()
        return F.normalize(emb, dim=-1)

    sentences = [
        "Hôm nay tôi đi làm về khá muộn và thấy cửa nhà vẫn còn sáng đèn.",
        "Thời tiết buổi sáng ở thành phố này thường có một lớp sương mờ.",
        "Buổi chiều mọi người tan sở và đường phố bắt đầu đông đúc hơn.",
        "Mặt trời lặn sau dãy núi tạo nên một khung cảnh khá yên bình.",
        "Sau một ngày làm việc tôi thường dành thời gian đọc vài trang sách."
    ]

    voice = "Minh Quân"
    target_layers = [3, 4, 5, 6]
    lambdas = [0.0, 0.08, 0.15, 0.25, 0.35]
    emotions = ["angry", "surprise"]

    # 1. Sinh Baseline cho cả 5 câu
    print("\n--- Generating Baselines for 5 sentences ---")
    base_embs = []
    base_metrics = []
    for s_idx, text in enumerate(sentences):
        fpath = out_dir / f"sent_{s_idx}_base.wav"
        if fpath.exists():
            wav_b, saved_sr = sf.read(str(fpath), dtype="float32")
            if saved_sr != sr:
                raise ValueError(f"Sample-rate mismatch in {fpath}: {saved_sr} != {sr}")
            print(f"Base Sent {s_idx+1}: reusing existing WAV")
        else:
            lock_seed(42)
            with steerer.steer("angry", target_layers=target_layers, lambda_ratio=0.0):
                wav_b, _ = synth.synth.clip(text, voice_name=voice, baseline=True, seed=42)
            sf.write(str(fpath), wav_b, sr)
        emb = get_ecapa_emb(wav_b)
        base_embs.append(emb)

        segs, _ = whisper.transcribe(str(fpath), language="vi")
        asr_text = "".join(s.text for s in segs).strip()
        cer = compute_cer(text, asr_text)
        f0, _, _ = librosa.pyin(wav_b, fmin=60, fmax=350, sr=sr)
        f0_v = f0[~np.isnan(f0)]
        f0_mean = float(np.mean(f0_v)) if len(f0_v) else 0.0
        f0_std = float(np.std(f0_v)) if len(f0_v) else 0.0
        rms = float(librosa.feature.rms(y=wav_b).mean())
        base_metrics.append({
            "sent_idx": s_idx, "f0_mean": f0_mean, "f0_std": f0_std, "rms": rms, "cer": cer, "s_sim": 1.0, "asr_text": asr_text
        })
        print(f"Base Sent {s_idx+1}: CER={cer}%, F0={f0_mean:.1f}Hz, Text='{asr_text}'")

    raw_records = []
    for b in base_metrics:
        raw_records.append({
            "sent_idx": b["sent_idx"], "condition": "baseline", "emotion": "none", "lambda": 0.0,
            "theta_deg": 0.0, "f0_mean_hz": b["f0_mean"], "f0_std_hz": b["f0_std"],
            "rms_energy": b["rms"], "cer_pct": b["cer"], "s_sim": 1.000, "asr_text": b["asr_text"]
        })

    # 2. Sweep over lambdas for emotions
    for emo in emotions:
        print(f"\n--- Testing Emotion: {emo.upper()} ---")
        for lam in lambdas[1:]:
            theta_deg = round(float(np.rad2deg(np.arctan(lam))), 1)
            for s_idx, text in enumerate(sentences):
                fpath = out_dir / f"sent_{s_idx}_{emo}_lam{lam}.wav"
                crashed = False
                if fpath.exists():
                    wav, saved_sr = sf.read(str(fpath), dtype="float32")
                    if saved_sr != sr:
                        raise ValueError(f"Sample-rate mismatch in {fpath}: {saved_sr} != {sr}")
                    print(f"[{emo} lam={lam} Sent {s_idx+1}] reusing existing WAV")
                else:
                    lock_seed(42)
                    try:
                        with steerer.steer(emo, target_layers=target_layers, lambda_ratio=lam, steer_mode="decode_only"):
                            wav, _ = synth.synth.clip(text, voice_name=voice, baseline=True, seed=42)
                    except Exception as e:
                        print(f"[{emo} lam={lam} Sent {s_idx+1}] CRASH: {e}")
                        crashed = True

                if crashed:
                    raw_records.append({
                        "sent_idx": s_idx, "condition": f"{emo}_lam{lam}", "emotion": emo, "lambda": lam,
                        "theta_deg": theta_deg, "f0_mean_hz": np.nan, "f0_std_hz": np.nan,
                        "rms_energy": np.nan, "cer_pct": 100.0, "s_sim": 0.0, "asr_text": "[CRASH_NO_EOS]"
                    })
                    continue

                if not fpath.exists():
                    sf.write(str(fpath), wav, sr)

                f0, _, _ = librosa.pyin(wav, fmin=60, fmax=350, sr=sr)
                f0_v = f0[~np.isnan(f0)]
                f0_mean = float(np.mean(f0_v)) if len(f0_v) else 0.0
                f0_std = float(np.std(f0_v)) if len(f0_v) else 0.0
                rms = float(librosa.feature.rms(y=wav).mean())

                cur_emb = get_ecapa_emb(wav)
                ssim = float(F.cosine_similarity(base_embs[s_idx], cur_emb, dim=0).item())

                segs, _ = whisper.transcribe(str(fpath), language="vi")
                asr_text = "".join(s.text for s in segs).strip()
                cer = compute_cer(text, asr_text)

                raw_records.append({
                    "sent_idx": s_idx, "condition": f"{emo}_lam{lam}", "emotion": emo, "lambda": lam,
                    "theta_deg": theta_deg, "f0_mean_hz": round(f0_mean, 1), "f0_std_hz": round(f0_std, 1),
                    "rms_energy": round(rms, 4), "cer_pct": cer, "s_sim": round(ssim, 3), "asr_text": asr_text
                })
                print(f"Sent {s_idx+1} {emo} lam={lam} (theta={theta_deg}°): CER={cer}%, S-SIM={ssim:.3f}, F0={f0_mean:.1f}Hz")

    df_raw = pd.DataFrame(raw_records)
    df_raw.to_csv(out_dir / "raw_5sentences_metrics.csv", index=False, encoding="utf-8")

    # 3. Tính trung bình theo từng cấu hình (Aggregate)
    print("\n========================= BẢNG TRUNG BÌNH 5 CÂU ĐỐI CHỨNG =========================")
    agg_records = []
    for cond, grp in df_raw.groupby("condition", sort=False):
        lam = grp["lambda"].iloc[0]
        theta = grp["theta_deg"].iloc[0]
        emo = grp["emotion"].iloc[0]
        mean_cer = grp["cer_pct"].mean()
        mean_ssim = grp["s_sim"].mean()
        mean_f0 = grp["f0_mean_hz"].mean()
        mean_f0_std = grp["f0_std_hz"].mean()
        mean_rms = grp["rms_energy"].mean()
        crashes = (grp["asr_text"] == "[CRASH_NO_EOS]").sum()

        agg_records.append({
            "condition": cond, "emotion": emo, "lambda": lam, "theta_deg": theta,
            "f0_mean_hz": round(mean_f0, 1), "f0_std_hz": round(mean_f0_std, 1),
            "rms_energy": round(mean_rms, 4), "cer_pct": round(mean_cer, 2),
            "s_sim": round(mean_ssim, 3), "crashes": crashes
        })
    df_agg = pd.DataFrame(agg_records)
    agg_csv = out_dir / "aggregated_5sentences_metrics.csv"
    df_agg.to_csv(agg_csv, index=False, encoding="utf-8")
    print(df_agg.to_string(index=False))
    print(f"\n[OK] Đã lưu bảng tổng hợp 5 câu vào: {agg_csv}")

if __name__ == "__main__":
    main()
