"""Bài test quyết định 15 phút (Go / No-Go cho Hướng A)

Kiểm chứng Activation Steering với Pure Vectors (Null-Space Projection)
trên câu hoàn toàn trung tính:
"Hôm nay tôi đi làm về khá muộn và thấy cửa nhà vẫn còn sáng đèn."

Đo đạc 100% bằng số liệu định lượng:
1. F0 Mean & F0 Std (Hz) - Độ biến thiên cao độ ngữ điệu
2. RMS Energy - Năng lượng âm học
3. ASR Transcription & CER (%) - Bảo toàn thanh điệu / độ rõ âm tiếng Việt
"""
from __future__ import annotations

import os
import sys
import json
import re
from pathlib import Path
from contextlib import contextmanager

anac_bin = r"C:\Users\TAN DUC\anaconda3\Library\bin"
if os.path.exists(anac_bin):
    try:
        os.add_dll_directory(anac_bin)
    except Exception:
        pass

import torch
import soundfile as sf
import numpy as np
import pandas as pd
import librosa
from faster_whisper import WhisperModel

ROOT = Path(r"E:\KLTN\AB")
CODE_DIR = ROOT / "Unified_Dataset_v1"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from v4_calibrated_inference import CalibratedSynthesizer

def compute_cer(reference: str, hypothesis: str) -> float:
    # Clean texts
    def clean(s):
        s = s.lower().strip()
        s = re.sub(r"[^\w\s]", "", s)
        return "".join(s.split())
    r = clean(reference)
    h = clean(hypothesis)
    if not r: return 0.0 if not h else 100.0
    
    # Levenshtein distance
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

class PureEmotionSteerer:
    def __init__(self, model, pure_vectors_path: str):
        self.model = model
        data = torch.load(pure_vectors_path, map_location="cpu", weights_only=False)
        self.vectors = data["delta_pure"]  # emo -> (12, D)
        self.target_layers = data.get("target_layers", [4, 5, 6])

    def _make_hook(self, delta_vec_1d: torch.Tensor, alpha: float, eps: float = 1e-6):
        cached = {"device": None, "vec": None}
        def hook(module, inputs, output):
            if alpha == 0.0:
                return output
            is_tuple = isinstance(output, tuple)
            h = output[0] if is_tuple else output
            # Chỉ can thiệp pha Decode (seq_len == 1) để bảo toàn thanh điệu
            if h.shape[1] > 1:
                return output

            if cached["device"] != h.device:
                cached["device"] = h.device
                cached["vec"] = delta_vec_1d.to(device=h.device, dtype=torch.float32).view(1, 1, -1)

            orig_dtype = h.dtype
            h_f32 = h.float()
            h_raw = h_f32 + alpha * cached["vec"]
            # Activation Renormalization
            orig_norm = torch.linalg.vector_norm(h_f32, dim=-1, keepdim=True)
            new_norm = torch.linalg.vector_norm(h_raw, dim=-1, keepdim=True)
            h_steered = h_raw * (orig_norm / (new_norm + eps))
            h_out = h_steered.to(orig_dtype)
            return (h_out, *output[1:]) if is_tuple else h_out
        return hook

    @contextmanager
    def steer(self, emotion: str, target_layers: list, alpha: float):
        if emotion not in self.vectors:
            raise KeyError(f"Emotion '{emotion}' not found.")
        vec_12 = self.vectors[emotion]
        layers = self.model.semantic_backbone.layers
        handles = []
        try:
            for l in target_layers:
                hook_fn = self._make_hook(vec_12[l], alpha=alpha)
                handles.append(layers[l].register_forward_hook(hook_fn))
            yield
        finally:
            for h in handles:
                h.remove()

def main():
    print("=== BÀI TEST QUYẾT ĐỊNH 15 PHÚT (GO / NO-GO HƯỚNG A) ===")
    out_dir = Path(r"E:\KLTN\AB\experiments\linear_probing_steering\artifacts\decision_test")
    out_dir.mkdir(parents=True, exist_ok=True)
    vectors_file = Path(r"E:\KLTN\AB\experiments\linear_probing_steering\artifacts\teacher_forcing\pure_steering_vectors_esd.pt")

    # 1. Load TTS Engine
    CONFIG_DIR = ROOT / "Output_adversarial_pilot_20261022"
    CHECKPOINT_PATH = CONFIG_DIR / "conditioner/pilot_adversarial_temporal/best.pt"
    cfg = json.loads((CONFIG_DIR / "config.json").read_text(encoding="utf-8"))
    synth = CalibratedSynthesizer(cfg, CHECKPOINT_PATH)
    steerer = PureEmotionSteerer(synth.synth.model, str(vectors_file))
    sr = synth.synth.sample_rate

    # 2. Load Whisper on CPU for ASR / CER
    print("Loading Faster-Whisper on CPU for CER verification...")
    whisper_path = r"E:\KLTN\AB\MODELS\faster-whisper-large-v3-other-ahoy-ctranslate2-v1"
    whisper = WhisperModel(whisper_path, device="cpu", compute_type="int8")

    test_text = "Hôm nay tôi đi làm về khá muộn và thấy cửa nhà vẫn còn sáng đèn."
    voice = "Minh Quân"
    target_layers = [4, 5, 6]  # Vùng vàng thực nghiệm
    emotions = ["angry", "surprise", "happy"]
    alphas = [0.0, 0.8, 1.5, 2.2, 3.0]

    records = []

    print(f"\nCâu test: '{test_text}'")
    print(f"Giọng: {voice} | Target Layers: {target_layers}")
    print("----------------------------------------------------------------------------------------------------------------")
    print(f"{'Emotion':10s} | {'Alpha':5s} | {'F0 Mean (Hz)':12s} | {'F0 Std (Hz)':11s} | {'RMS Energy':10s} | {'CER (%)':7s} | {'ASR Transcribed Text'}")
    print("----------------------------------------------------------------------------------------------------------------")

    # 1. Sinh Baseline một lần duy nhất
    wav_base, _ = synth.synth.clip(test_text, voice_name=voice, baseline=True, seed=42)
    path_base = out_dir / f"{voice}_baseline_neutral.wav"
    sf.write(str(path_base), wav_base, sr)

    # Đo ASR baseline
    segs, _ = whisper.transcribe(str(path_base), language="vi")
    text_base = "".join(s.text for s in segs).strip()
    cer_base = compute_cer(test_text, text_base)
    f0_base, _, _ = librosa.pyin(wav_base, fmin=60, fmax=350, sr=sr)
    f0_base_valid = f0_base[~np.isnan(f0_base)]
    f0_mean_b = float(np.mean(f0_base_valid)) if len(f0_base_valid) else 0.0
    f0_std_b = float(np.std(f0_base_valid)) if len(f0_base_valid) else 0.0
    rms_b = float(librosa.feature.rms(y=wav_base).mean())

    records.append({
        "emotion": "baseline", "alpha": 0.0,
        "f0_mean_hz": round(f0_mean_b, 1), "f0_std_hz": round(f0_std_b, 1),
        "rms_energy": round(rms_b, 4), "cer_pct": cer_base,
        "transcription": text_base, "file": path_base.name
    })
    print(f"{'baseline':10s} | {0.0:<5.1f} | {f0_mean_b:10.1f} Hz | {f0_std_b:9.1f} Hz | {rms_b:10.4f} | {cer_base:6.1f}% | {text_base}")

    # 2. Sweep từng cảm xúc và từng alpha
    for emo in emotions:
        for a in alphas[1:]:  # alpha > 0
            with steerer.steer(emo, target_layers=target_layers, alpha=a):
                wav, _ = synth.synth.clip(test_text, voice_name=voice, baseline=True, seed=42)
            fname = f"{voice}_{emo}_alpha{a}.wav"
            fpath = out_dir / fname
            sf.write(str(fpath), wav, sr)

            # Phân tích âm học
            f0, _, _ = librosa.pyin(wav, fmin=60, fmax=350, sr=sr)
            f0_v = f0[~np.isnan(f0)]
            f0_mean = float(np.mean(f0_v)) if len(f0_v) else 0.0
            f0_std = float(np.std(f0_v)) if len(f0_v) else 0.0
            rms = float(librosa.feature.rms(y=wav).mean())

            # Đo ASR / CER
            segs, _ = whisper.transcribe(str(fpath), language="vi")
            asr_text = "".join(s.text for s in segs).strip()
            cer = compute_cer(test_text, asr_text)

            records.append({
                "emotion": emo, "alpha": a,
                "f0_mean_hz": round(f0_mean, 1), "f0_std_hz": round(f0_std, 1),
                "rms_energy": round(rms, 4), "cer_pct": cer,
                "transcription": asr_text, "file": fname
            })
            print(f"{emo:10s} | {a:<5.1f} | {f0_mean:10.1f} Hz | {f0_std:9.1f} Hz | {rms:10.4f} | {cer:6.1f}% | {asr_text}")

    print("----------------------------------------------------------------------------------------------------------------")
    df = pd.DataFrame(records)
    csv_file = out_dir / "decision_test_metrics.csv"
    df.to_csv(csv_file, index=False, encoding="utf-8")
    print(f"\n[OK] Đã lưu báo cáo định lượng vào: {csv_file}")
    print(f"[OK] Đã lưu {len(records)} file audio vào: {out_dir}")

if __name__ == "__main__":
    main()
