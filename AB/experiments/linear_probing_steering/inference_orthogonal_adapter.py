"""
inference_orthogonal_adapter.py
Thực nghiệm đa câu đối chiếu chuẩn hóa Hướng B: Context-Aware Zero-Init Orthogonal Adapter
- Giọng đọc: Minh Quân (VieNeu-TTS Studio)
- Dữ liệu: 5 câu trung tính chuẩn hóa Tiếng Việt (đồng bộ 100% với Hướng A)
- Đánh giá: Faster-Whisper Large-v3 CER, ECAPA-TDNN S-SIM, PyIN F0 Mean/Std, RMS
- Đối chiếu trực diện với ranh giới sụp đổ của Hướng A (Direction A vs Direction B)
"""
import os
import sys
import json
import time
from pathlib import Path

anac_bin = r"C:\Users\TAN DUC\anaconda3\Library\bin"
if os.path.exists(anac_bin):
    try:
        os.add_dll_directory(anac_bin)
    except Exception:
        pass

import torch
import torch.nn as nn
import torch.nn.functional as F
import soundfile as sf
import librosa
import numpy as np
import pandas as pd
from faster_whisper import WhisperModel
from speechbrain.inference.speaker import EncoderClassifier

ROOT = Path(r"E:\KLTN\AB")
CODE_DIR = ROOT / "Unified_Dataset_v1"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from v4_calibrated_inference import CalibratedSynthesizer
from train_orthogonal_adapter import ZeroInitOrthogonalAdapter, EMOTIONS_MAP

def compute_cer(ref: str, hyp: str) -> float:
    r = "".join(ref.lower().split())
    h = "".join(hyp.lower().split())
    if len(r) == 0:
        return 0.0 if len(h) == 0 else 100.0
    dp = np.zeros((len(r) + 1, len(h) + 1), dtype=int)
    for i in range(len(r) + 1):
        dp[i][0] = i
    for j in range(len(h) + 1):
        dp[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            if r[i - 1] == h[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    return (dp[len(r)][len(h)] / len(r)) * 100.0

def lock_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

def main():
    print("================================================================================")
    print("   THỰC NGHIỆM ĐỐI CHIẾU HƯỚNG B TRÊN GIỌNG MINH QUÂN (5 CÂU TIẾNG VIỆT)       ")
    print("================================================================================")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    art_dir = ROOT / "experiments/linear_probing_steering/artifacts/direction_b"
    ckpt_path = art_dir / "orthogonal_adapter_best.pt"

    if not ckpt_path.exists():
        print(f"Lỗi: Không tìm thấy checkpoint {ckpt_path}.")
        return

    # 1. Khởi tạo VieNeu Synthesizer
    print("1. Khởi tạo VieNeu Synthesizer...")
    CONFIG_DIR = ROOT / "Output_adversarial_pilot_20261022"
    CHECKPOINT_PATH = CONFIG_DIR / "conditioner/pilot_adversarial_temporal/best.pt"
    cfg = json.loads((CONFIG_DIR / "config.json").read_text(encoding="utf-8"))
    synth = CalibratedSynthesizer(cfg, CHECKPOINT_PATH)
    model = synth.synth.model.to(device)
    sr = synth.synth.sample_rate

    # 2. Khởi tạo & nạp trọng số Adapter
    print(f"2. Nạp trọng số Adapter từ {ckpt_path}...")
    ckpt = torch.load(ckpt_path, map_location=device)
    adapter = ZeroInitOrthogonalAdapter(
        target_layers=ckpt["target_layers"],
        hidden_size=ckpt["hidden_size"],
        bottleneck_r=ckpt["bottleneck_r"]
    ).to(device)
    adapter.load_state_dict(ckpt["state_dict"])
    adapter.eval()
    adapter.attach_hooks(model.semantic_backbone)
    print("   -> Đã gắn Zero-Init Orthogonal Adapter vào Layers [4, 5, 6].")

    # 3. Nạp ASR & ECAPA-TDNN (Đồng bộ tuyệt đối với thực nghiệm Hướng A)
    print("3. Khởi tạo Faster-Whisper và ECAPA-TDNN...")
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

    # 5 câu chuẩn hóa Tiếng Việt (đồng bộ với run_5sentences_sweep.py)
    sentences = [
        "Hôm nay tôi đi làm về khá muộn và thấy cửa nhà vẫn còn sáng đèn.",
        "Thời tiết buổi sáng ở thành phố này thường có một lớp sương mờ.",
        "Buổi chiều mọi người tan sở và đường phố bắt đầu đông đúc hơn.",
        "Mặt trời lặn sau dãy núi tạo nên một khung cảnh khá yên bình.",
        "Sau một ngày làm việc tôi thường dành thời gian đọc vài trang sách."
    ]

    voice = "Minh Quân"
    out_audio_dir = art_dir / "eval_audio_minhquan"
    out_audio_dir.mkdir(parents=True, exist_ok=True)

    # 4. Sinh Baseline (alpha = 0.0) cho cả 5 câu
    print("\n4. Sinh Baseline (alpha = 0.0) cho 5 câu tiếng Việt (giọng Minh Quân)...")
    base_embs = []
    base_metrics = []
    adapter.current_alpha = 0.0
    adapter.current_emotion_idx = EMOTIONS_MAP["neutral"]

    for s_idx, text in enumerate(sentences):
        fpath = out_audio_dir / f"sent_{s_idx}_base.wav"
        lock_seed(42)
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
        print(f"Base Sent {s_idx+1}: CER={cer:.2f}%, F0={f0_mean:.1f}Hz, Text='{asr_text}'")

    raw_records = []
    for b in base_metrics:
        raw_records.append({
            "sent_idx": b["sent_idx"], "condition": "baseline", "emotion": "none", "alpha": 0.0,
            "f0_mean_hz": round(b["f0_mean"], 1), "f0_std_hz": round(b["f0_std"], 1),
            "rms_energy": round(b["rms"], 4), "cer_pct": b["cer"], "s_sim": 1.000, "asr_text": b["asr_text"]
        })

    # 5. Quét qua các cảm xúc: Angry, Surprise, Happy, Sad với alpha in [0.4, 0.8, 1.0]
    emotions = ["angry", "surprise", "happy", "sad"]
    alphas = [0.4, 0.8, 1.0]

    print("\n5. Bắt đầu quét các cảm xúc với các mức alpha...")
    for emo in emotions:
        print(f"\n--- Testing Emotion: {emo.upper()} ---")
        adapter.current_emotion_idx = EMOTIONS_MAP[emo]

        for alpha in alphas:
            adapter.current_alpha = alpha
            print(f">> Condition: {emo} (alpha={alpha:.1f})")

            for s_idx, text in enumerate(sentences):
                fpath = out_audio_dir / f"sent_{s_idx}_{emo}_alpha{alpha:.1f}.wav"
                lock_seed(42)
                crashed = False

                try:
                    wav, _ = synth.synth.clip(text, voice_name=voice, baseline=True, seed=42)
                except Exception as e:
                    print(f"[{emo} alpha={alpha} Sent {s_idx+1}] CRASH: {e}")
                    crashed = True

                if crashed:
                    raw_records.append({
                        "sent_idx": s_idx, "condition": f"{emo}_a{alpha:.1f}", "emotion": emo, "alpha": alpha,
                        "f0_mean_hz": np.nan, "f0_std_hz": np.nan, "rms_energy": np.nan,
                        "cer_pct": 100.0, "s_sim": 0.0, "asr_text": "[CRASH_NO_EOS]"
                    })
                    continue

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
                    "sent_idx": s_idx, "condition": f"{emo}_a{alpha:.1f}", "emotion": emo, "alpha": alpha,
                    "f0_mean_hz": round(f0_mean, 1), "f0_std_hz": round(f0_std, 1),
                    "rms_energy": round(rms, 4), "cer_pct": cer, "s_sim": round(ssim, 3), "asr_text": asr_text
                })

                print(f"[{emo} a={alpha:.1f} S{s_idx+1}] CER={cer:5.2f}% | S-SIM={ssim:.3f} | F0={f0_mean:5.1f}Hz | RMS={rms:.4f} | '{asr_text[:30]}...'")

    adapter.remove_hooks()

    # 6. Tổng hợp bảng đối chiếu
    df_raw = pd.DataFrame(raw_records)
    raw_csv = art_dir / "raw_5sentences_adapter_metrics.csv"
    df_raw.to_csv(raw_csv, index=False)

    # Aggregated table
    agg = df_raw.groupby(["emotion", "alpha"]).agg({
        "cer_pct": ["mean", "std"],
        "s_sim": ["mean", "std"],
        "f0_mean_hz": ["mean", "std"],
        "f0_std_hz": ["mean"],
        "rms_energy": ["mean", "std"]
    }).reset_index()

    agg_csv = art_dir / "aggregated_5sentences_adapter_metrics.csv"
    agg.to_csv(agg_csv, index=False)

    print("\n================================================================================")
    print("   BẢNG TỔNG HỢP KẾT QUẢ ĐỐI CHIẾU HƯỚNG B (ZERO-INIT ORTHOGONAL ADAPTER)       ")
    print("================================================================================")
    print(agg.to_string())
    print(f"\nLưu kết quả chi tiết vào:\n- {raw_csv}\n- {agg_csv}")

if __name__ == "__main__":
    main()
