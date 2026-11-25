"""Kiểm chứng Norm-Proportional Angular Steering (Xoay góc theo chuẩn thật ||h||_2).

Công thức:
  h_raw = h + (lambda_ratio * ||h||_2) * unit_v
  h_steered = h_raw * ( ||h||_2 / (||h_raw||_2 + eps) )

Hệ số lambda_ratio điều khiển trực tiếp góc quay theta:
  tan(theta) = lambda_ratio
  lambda = 0.08 -> theta ~ 4.6 deg
  lambda = 0.15 -> theta ~ 8.5 deg
  lambda = 0.25 -> theta ~ 14.0 deg
  lambda = 0.35 -> theta ~ 19.3 deg

Đo đạc 100% bằng số liệu định lượng:
1. Giá trị thật ||h||_2 ở các tầng can thiệp
2. F0 Mean (Hz), F0 Std (Hz), RMS Energy
3. CER (%) từ Faster-Whisper
4. S-SIM từ ECAPA-TDNN (cosine similarity với baseline)
"""
from __future__ import annotations

import os
import sys
import json
import re
import random
from pathlib import Path
from contextlib import contextmanager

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

def lock_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def compute_cer(reference: str, hypothesis: str) -> float:
    def clean(s):
        s = s.lower().strip()
        s = re.sub(r"[^\w\s]", "", s)
        return "".join(s.split())
    r = clean(reference)
    h = clean(hypothesis)
    if not r: return 0.0 if not h else 100.0
    dp = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1): dp[i][0] = i
    for j in range(len(h) + 1): dp[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            if r[i - 1] == h[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    return round((dp[len(r)][len(h)] / len(r)) * 100.0, 2)

class NormProportionalSteerer:
    def __init__(self, model, pure_vectors_path: str):
        self.model = model
        data = torch.load(pure_vectors_path, map_location="cpu", weights_only=False)
        self.vectors = data["delta_pure"]  # emo -> (12, D)
        self.target_layers = [3, 4, 5, 6]
        self.captured_norms = {l: [] for l in range(12)}

    def reset_stats(self):
        self.captured_norms = {l: [] for l in range(12)}

    def _make_hook(self, delta_vec_1d: torch.Tensor, lambda_ratio: float, steer_mode: str = "decode_only", eps: float = 1e-6, layer_idx: int = 4):
        cached = {"device": None, "unit_v": None}
        def hook(module, inputs, output):
            is_tuple = isinstance(output, tuple)
            h = output[0] if is_tuple else output
            seq_len = h.shape[1]

            orig_dtype = h.dtype
            h_f32 = h.float()
            orig_norm = torch.linalg.vector_norm(h_f32, dim=-1, keepdim=True)
            self.captured_norms[layer_idx].append(orig_norm.mean().item())

            if lambda_ratio == 0.0:
                return output

            if steer_mode == "decode_only" and seq_len > 1:
                return output
            if steer_mode == "prefill_only" and seq_len == 1:
                return output

            if cached["device"] != h.device:
                cached["device"] = h.device
                v = delta_vec_1d.to(device=h.device, dtype=torch.float32).view(1, 1, -1)
                v_norm = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
                cached["unit_v"] = v / (v_norm + eps)

            # Norm-proportional angular shift:
            h_raw = h_f32 + (lambda_ratio * orig_norm) * cached["unit_v"]
            # Activation Renormalization
            new_norm = torch.linalg.vector_norm(h_raw, dim=-1, keepdim=True)
            h_steered = h_raw * (orig_norm / (new_norm + eps))
            h_out = h_steered.to(orig_dtype)
            return (h_out, *output[1:]) if is_tuple else h_out
        return hook

    @contextmanager
    def steer(self, emotion: str, target_layers: list, lambda_ratio: float, steer_mode: str = "decode_only"):
        if emotion not in self.vectors:
            raise KeyError(f"Emotion '{emotion}' not found.")
        vec_12 = self.vectors[emotion]
        layers = self.model.semantic_backbone.layers
        handles = []
        try:
            for l in target_layers:
                hook_fn = self._make_hook(vec_12[l], lambda_ratio=lambda_ratio, steer_mode=steer_mode, layer_idx=l)
                handles.append(layers[l].register_forward_hook(hook_fn))
            yield
        finally:
            for h in handles:
                h.remove()

def main():
    print("=== BÀI TEST CHỐT DỨT ĐIỂM: NORM-PROPORTIONAL ANGULAR STEERING ===")
    out_dir = Path(r"E:\KLTN\AB\experiments\linear_probing_steering\artifacts\norm_steering_test")
    out_dir.mkdir(parents=True, exist_ok=True)
    vectors_file = Path(r"E:\KLTN\AB\experiments\linear_probing_steering\artifacts\teacher_forcing\pure_steering_vectors_esd.pt")

    # 1. Load TTS
    CONFIG_DIR = ROOT / "Output_adversarial_pilot_20261022"
    CHECKPOINT_PATH = CONFIG_DIR / "conditioner/pilot_adversarial_temporal/best.pt"
    cfg = json.loads((CONFIG_DIR / "config.json").read_text(encoding="utf-8"))
    synth = CalibratedSynthesizer(cfg, CHECKPOINT_PATH)
    steerer = NormProportionalSteerer(synth.synth.model, str(vectors_file))
    sr = synth.synth.sample_rate

    # 2. Load Whisper (CER) & ECAPA (S-SIM) on CPU
    print("Loading Faster-Whisper and ECAPA-TDNN on CPU...")
    whisper_path = r"E:\KLTN\AB\MODELS\faster-whisper-large-v3-other-ahoy-ctranslate2-v1"
    whisper = WhisperModel(whisper_path, device="cpu", compute_type="int8")
    ecapa_dir = r"E:\KLTN\AB\MODELS\ecapa"
    ecapa = EncoderClassifier.from_hparams(source=ecapa_dir, savedir=ecapa_dir, run_opts={"device": "cpu"})

    test_text = "Hôm nay tôi đi làm về khá muộn và thấy cửa nhà vẫn còn sáng đèn."
    voice = "Minh Quân"
    target_layers = [3, 4, 5, 6]
    lambdas = [0.0, 0.08, 0.15, 0.25, 0.35]
    emotions = ["angry", "surprise"]

    records = []

    # Hàm trích xuất ECAPA embedding
    def get_ecapa_emb(wav_arr):
        # resample to 16kHz for ECAPA
        wav_16k = librosa.resample(wav_arr, orig_sr=sr, target_sr=16000)
        t = torch.tensor(wav_16k, dtype=torch.float32)[None]
        with torch.no_grad():
            emb = ecapa.encode_batch(t).squeeze()
        return F.normalize(emb, dim=-1)

    print(f"\nCâu test: '{test_text}'")
    print(f"Giọng: {voice} | Target Layers: {target_layers}")
    print("Khóa cứng Random Seed = 42 cho toàn bộ các lượt sinh!")
    print("------------------------------------------------------------------------------------------------------------------------------")
    print(f"{'Condition':16s} | {'Theta':6s} | {'F0 Mean (Hz)':12s} | {'F0 Std (Hz)':11s} | {'RMS Energy':10s} | {'CER (%)':7s} | {'S-SIM':6s} | {'ASR Text'}")
    print("------------------------------------------------------------------------------------------------------------------------------")

    # 1. Sinh Baseline với Seed 42
    lock_seed(42)
    steerer.reset_stats()
    with steerer.steer("angry", target_layers=target_layers, lambda_ratio=0.0):
        wav_base, _ = synth.synth.clip(test_text, voice_name=voice, baseline=True, seed=42)
    path_base = out_dir / f"{voice}_baseline.wav"
    sf.write(str(path_base), wav_base, sr)

    base_emb = get_ecapa_emb(wav_base)
    segs, _ = whisper.transcribe(str(path_base), language="vi")
    text_base = "".join(s.text for s in segs).strip()
    cer_base = compute_cer(test_text, text_base)
    f0_base, _, _ = librosa.pyin(wav_base, fmin=60, fmax=350, sr=sr)
    f0_bv = f0_base[~np.isnan(f0_base)]
    f0_mean_b = float(np.mean(f0_bv)) if len(f0_bv) else 0.0
    f0_std_b = float(np.std(f0_bv)) if len(f0_bv) else 0.0
    rms_b = float(librosa.feature.rms(y=wav_base).mean())

    # In ra giá trị chuẩn thật ||h||_2 tại các tầng can thiệp
    h_norms_str = ", ".join([f"L{l}={np.mean(steerer.captured_norms[l]):.1f}" for l in target_layers if steerer.captured_norms[l]])
    print(f"[THỰC TẾ ĐO ĐẠC] Chuẩn ẩn trung bình ||h||_2: {h_norms_str}")

    records.append({
        "condition": "baseline", "emotion": "none", "lambda": 0.0, "mode": "none",
        "theta_deg": 0.0, "f0_mean_hz": round(f0_mean_b, 1), "f0_std_hz": round(f0_std_b, 1),
        "rms_energy": round(rms_b, 4), "cer_pct": cer_base, "s_sim": 1.000,
        "transcription": text_base, "file": path_base.name
    })
    print(f"{'baseline':16s} | {'0.0°':6s} | {f0_mean_b:10.1f} Hz | {f0_std_b:9.1f} Hz | {rms_b:10.4f} | {cer_base:6.1f}% | {1.000:6.3f} | {text_base}")

    # 2. Quét các mức lambda
    for emo in emotions:
        for lam in lambdas[1:]:
            theta_deg = round(float(np.rad2deg(np.arctan(lam))), 1)
            lock_seed(42)
            with steerer.steer(emo, target_layers=target_layers, lambda_ratio=lam, steer_mode="decode_only"):
                wav, _ = synth.synth.clip(test_text, voice_name=voice, baseline=True, seed=42)
            fname = f"{voice}_{emo}_lam{lam}_dec.wav"
            fpath = out_dir / fname
            sf.write(str(fpath), wav, sr)

            f0, _, _ = librosa.pyin(wav, fmin=60, fmax=350, sr=sr)
            f0_v = f0[~np.isnan(f0)]
            f0_mean = float(np.mean(f0_v)) if len(f0_v) else 0.0
            f0_std = float(np.std(f0_v)) if len(f0_v) else 0.0
            rms = float(librosa.feature.rms(y=wav).mean())

            cur_emb = get_ecapa_emb(wav)
            ssim = float(F.cosine_similarity(base_emb, cur_emb, dim=0).item())

            segs, _ = whisper.transcribe(str(fpath), language="vi")
            asr_text = "".join(s.text for s in segs).strip()
            cer = compute_cer(test_text, asr_text)

            cond_str = f"{emo}_lam{lam}"
            records.append({
                "condition": cond_str, "emotion": emo, "lambda": lam, "mode": "decode_only",
                "theta_deg": theta_deg, "f0_mean_hz": round(f0_mean, 1), "f0_std_hz": round(f0_std, 1),
                "rms_energy": round(rms, 4), "cer_pct": cer, "s_sim": round(ssim, 3),
                "transcription": asr_text, "file": fname
            })
            print(f"{cond_str:16s} | {theta_deg:4.1f}° | {f0_mean:10.1f} Hz | {f0_std:9.1f} Hz | {rms:10.4f} | {cer:6.1f}% | {ssim:6.3f} | {asr_text}")

        # Thử 1 cấu hình steer_mode="all" tại lambda=0.25
        theta_deg = round(float(np.rad2deg(np.arctan(0.25))), 1)
        lock_seed(42)
        with steerer.steer(emo, target_layers=target_layers, lambda_ratio=0.25, steer_mode="all"):
            wav_all, _ = synth.synth.clip(test_text, voice_name=voice, baseline=True, seed=42)
        fname_all = f"{voice}_{emo}_lam0.25_all.wav"
        fpath_all = out_dir / fname_all
        sf.write(str(fpath_all), wav_all, sr)

        f0, _, _ = librosa.pyin(wav_all, fmin=60, fmax=350, sr=sr)
        f0_v = f0[~np.isnan(f0)]
        f0_mean = float(np.mean(f0_v)) if len(f0_v) else 0.0
        f0_std = float(np.std(f0_v)) if len(f0_v) else 0.0
        rms = float(librosa.feature.rms(y=wav_all).mean())

        cur_emb = get_ecapa_emb(wav_all)
        ssim = float(F.cosine_similarity(base_emb, cur_emb, dim=0).item())

        segs, _ = whisper.transcribe(str(fpath_all), language="vi")
        asr_text = "".join(s.text for s in segs).strip()
        cer = compute_cer(test_text, asr_text)

        cond_str = f"{emo}_lam0.25_ALL"
        records.append({
            "condition": cond_str, "emotion": emo, "lambda": 0.25, "mode": "all",
            "theta_deg": theta_deg, "f0_mean_hz": round(f0_mean, 1), "f0_std_hz": round(f0_std, 1),
            "rms_energy": round(rms, 4), "cer_pct": cer, "s_sim": round(ssim, 3),
            "transcription": asr_text, "file": fname_all
        })
        print(f"{cond_str:16s} | {theta_deg:4.1f}° | {f0_mean:10.1f} Hz | {f0_std:9.1f} Hz | {rms:10.4f} | {cer:6.1f}% | {ssim:6.3f} | {asr_text}")

    print("------------------------------------------------------------------------------------------------------------------------------")
    df = pd.DataFrame(records)
    csv_file = out_dir / "norm_steering_metrics.csv"
    df.to_csv(csv_file, index=False, encoding="utf-8")
    print(f"\n[OK] Đã lưu báo cáo định lượng vào: {csv_file}")
    print(f"[OK] Đã lưu {len(records)} file audio vào: {out_dir}")

if __name__ == "__main__":
    main()
