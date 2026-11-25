"""
run_14_master_clips_evaluation.py
Thực nghiệm toàn diện trên Bộ 14 Câu Kịch Bản Master Sách Nói (Minh Quân & Thùy Dung)
- Đối chiếu trực tiếp: Bản A (Baseline alpha=0.0) vs. Bản B (Adapter Hướng B alpha=0.4)
- Đo lường khách quan: Faster-Whisper Large-v3 CER, ECAPA-TDNN S-SIM, PyIN F0 Mean/Std/Max, RMS
- Xuất bảng số liệu phục vụ Chương 4 Luận văn và Kịch bản kiểm thử thẩm âm mù MOS.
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

def compute_pitch_and_energy(wav_data, sr=24000):
    if len(wav_data) < 2048:
        return 0.0, 0.0, 0.0, 0.0, -99.0
    f0, voiced_flag, voiced_probs = librosa.pyin(
        wav_data, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'), sr=sr
    )
    v_f0 = f0[voiced_flag & ~np.isnan(f0)]
    f0_mean = float(np.mean(v_f0)) if len(v_f0) > 0 else 0.0
    f0_std = float(np.std(v_f0)) if len(v_f0) > 0 else 0.0
    f0_max = float(np.max(v_f0)) if len(v_f0) > 0 else 0.0
    rms_lin = float(np.sqrt(np.mean(wav_data ** 2)))
    rms_db = float(20 * np.log10(rms_lin + 1e-9))
    return f0_mean, f0_std, f0_max, rms_lin, rms_db

# 14 câu kịch bản Master trích xuất từ Table 2 (Kich_Ban_Chi_Tiet_Kiem_Thu_Nghe_Mu_MOS.docx)
MASTER_STIMULI = [
    {
        "stim_id": "STIM_01", "gender": "Nam", "voice": "Minh Quân", "target_emotion": "Trung tính",
        "adapter_emo": "neutral", "text": "Hôm ấy, trời chớm lạnh, những hạt mưa phùn giăng kín lối đi trên con đường làng quanh co vắng lặng."
    },
    {
        "stim_id": "STIM_02", "gender": "Nam", "voice": "Minh Quân", "target_emotion": "Vui vẻ",
        "adapter_emo": "happy", "text": "Trời ơi, tuyệt vời quá! Thằng Cò đỗ tú tài rồi ông giáo ơi, làng trên xóm dưới phen này phải nể mặt rồi!"
    },
    {
        "stim_id": "STIM_03", "gender": "Nam", "voice": "Minh Quân", "target_emotion": "Buồn bã",
        "adapter_emo": "sad", "text": "Khốn nạn... Tôi già bằng này tuổi đầu rồi mà còn nỡ đi lừa một con chó... Khốn nạn thân già này quá!"
    },
    {
        "stim_id": "STIM_04", "gender": "Nam", "voice": "Minh Quân", "target_emotion": "Giận dữ",
        "adapter_emo": "angry", "text": "Mày im mồm ngay! Đừng có giở cái giọng đạo đức giả ấy ra với tao!"
    },
    {
        "stim_id": "STIM_05", "gender": "Nam", "voice": "Minh Quân", "target_emotion": "Sợ hãi",
        "adapter_emo": "surprise", "text": "Cứu tôi với... Có ai ở đấy không?! Bóng đen kia... nó đang tiến lại gần tôi... sợ quá!"
    },
    {
        "stim_id": "STIM_06", "gender": "Nam", "voice": "Minh Quân", "target_emotion": "Ghê tởm",
        "adapter_emo": "angry", "text": "Hừ, bẩn thỉu và đê tiện đến thế là cùng! Đừng có chạm cái bàn tay nhớp nhúa ấy vào người tao!"
    },
    {
        "stim_id": "STIM_07", "gender": "Nam", "voice": "Minh Quân", "target_emotion": "Ngạc nhiên",
        "adapter_emo": "surprise", "text": "Hả?! Thật thế ư?! Cậu Vàng mà lại dám cắn đứt cả sợi xích sắt dày thế này ư?!"
    },
    {
        "stim_id": "STIM_08", "gender": "Nữ", "voice": "Thùy Dung", "target_emotion": "Trung tính",
        "adapter_emo": "neutral", "text": "Hôm ấy, trời chớm lạnh, những hạt mưa phùn giăng kín lối đi trên con đường làng quanh co vắng lặng."
    },
    {
        "stim_id": "STIM_09", "gender": "Nữ", "voice": "Thùy Dung", "target_emotion": "Vui vẻ",
        "adapter_emo": "happy", "text": "Trời ơi, vui quá xá là vui luôn nè má ơi! Cuối cùng tụi mình cũng được đi chơi rồi, thích quá chừng luôn!"
    },
    {
        "stim_id": "STIM_10", "gender": "Nữ", "voice": "Thùy Dung", "target_emotion": "Buồn bã",
        "adapter_emo": "sad", "text": "Trời ơi... em không ngờ anh lại đối xử tàn nhẫn với em như vậy... em đau lòng lắm anh biết không..."
    },
    {
        "stim_id": "STIM_11", "gender": "Nữ", "voice": "Thùy Dung", "target_emotion": "Giận dữ",
        "adapter_emo": "angry", "text": "Mày im mồm ngay! Đừng có giở cái giọng đạo đức giả ấy ra với tao!"
    },
    {
        "stim_id": "STIM_12", "gender": "Nữ", "voice": "Thùy Dung", "target_emotion": "Sợ hãi",
        "adapter_emo": "surprise", "text": "Cứu tôi với... Có ai ở đấy không?! Có người đang đuổi theo tôi kìa... cứu tôi với trời ơi!"
    },
    {
        "stim_id": "STIM_13", "gender": "Nữ", "voice": "Thùy Dung", "target_emotion": "Ghê tởm",
        "adapter_emo": "angry", "text": "Hừ, bẩn thỉu và đê tiện đến thế là cùng! Đừng có chạm cái bàn tay nhớp nhúa ấy vào người tao!"
    },
    {
        "stim_id": "STIM_14", "gender": "Nữ", "voice": "Thùy Dung", "target_emotion": "Ngạc nhiên",
        "adapter_emo": "surprise", "text": "Trời đất ơi! Thật vậy sao trời?! Chuyện không thể nào tin nổi mà cũng xảy ra được hay vậy ta?!"
    }
]

def main():
    print("================================================================================")
    print("   THỰC NGHIỆM ĐÁNH GIÁ 14 CÂU KỊCH BẢN MASTER (MINH QUÂN & THÙY DUNG)          ")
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

    # 2. Khởi tạo Adapter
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
    print("   -> Gắn Adapter thành công vào Layer 4, 5, 6.")

    # 3. Khởi tạo Whisper và ECAPA-TDNN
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

    out_dir = art_dir / "eval_14_master_clips"
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    print("\n4. Bắt đầu tổng hợp và đo đạc 14 cặp mẫu A/B...")
    print("----------------------------------------------------------------------------------------------------------------------------------------")
    print(f"{'Mã Mẫu':7s} | {'Giọng':9s} | {'Cảm xúc':10s} | {'Bản':9s} | {'CER (%)':8s} | {'S-SIM':6s} | {'F0 Mean':8s} | {'F0 Std':7s} | {'RMS dB':7s} | {'Whisper ASR'}")
    print("----------------------------------------------------------------------------------------------------------------------------------------")

    for stim in MASTER_STIMULI:
        stim_id = stim["stim_id"]
        voice = stim["voice"]
        emo_name = stim["target_emotion"]
        adapter_emo = stim["adapter_emo"]
        text = stim["text"]

        # ----------------------------------------------------
        # 1. BẢN A: BASELINE (alpha = 0.0)
        # ----------------------------------------------------
        adapter.current_emotion_idx = EMOTIONS_MAP["neutral"]
        adapter.current_alpha = 0.0
        lock_seed(42)

        try:
            wav_a, _ = synth.synth.clip(text, voice_name=voice, baseline=True, seed=42)
        except Exception as e:
            print(f"[{stim_id} Base] Lỗi: {e}")
            continue

        fpath_a = out_dir / f"{stim_id}_{voice.replace(' ', '_').lower()}_{adapter_emo}_base.wav"
        sf.write(str(fpath_a), wav_a, sr)

        f0_mean_a, f0_std_a, f0_max_a, rms_lin_a, rms_db_a = compute_pitch_and_energy(wav_a, sr)
        emb_a = get_ecapa_emb(wav_a)

        segs_a, _ = whisper.transcribe(str(fpath_a), language="vi")
        asr_a = "".join(s.text for s in segs_a).strip()
        cer_a = compute_cer(text, asr_a)

        records.append({
            "stim_id": stim_id, "gender": stim["gender"], "voice": voice,
            "target_emotion": emo_name, "version": "A (Baseline)", "alpha": 0.0,
            "cer_pct": cer_a, "s_sim": 1.000, "f0_mean_hz": round(f0_mean_a, 1),
            "f0_std_hz": round(f0_std_a, 1), "f0_max_hz": round(f0_max_a, 1),
            "rms_lin": round(rms_lin_a, 4), "rms_db": round(rms_db_a, 2),
            "asr_text": asr_a, "wav_path": str(fpath_a)
        })

        print(f"{stim_id:7s} | {voice:9s} | {emo_name:10s} | {'A (Base)':9s} | {cer_a:7.2f}% | 1.000  | {f0_mean_a:6.1f}Hz | {f0_std_a:5.1f}Hz | {rms_db_a:6.2f} | '{asr_a[:28]}...'")

        # ----------------------------------------------------
        # 2. BẢN B: ADAPTER HƯỚNG B (alpha = 0.4)
        # ----------------------------------------------------
        adapter.current_emotion_idx = EMOTIONS_MAP[adapter_emo]
        adapter.current_alpha = 0.4 if adapter_emo != "neutral" else 0.0
        lock_seed(42)

        try:
            wav_b, _ = synth.synth.clip(text, voice_name=voice, baseline=True, seed=42)
        except Exception as e:
            print(f"[{stim_id} Adapter] Lỗi: {e}")
            continue

        fpath_b = out_dir / f"{stim_id}_{voice.replace(' ', '_').lower()}_{adapter_emo}_adapter.wav"
        sf.write(str(fpath_b), wav_b, sr)

        f0_mean_b, f0_std_b, f0_max_b, rms_lin_b, rms_db_b = compute_pitch_and_energy(wav_b, sr)
        emb_b = get_ecapa_emb(wav_b)
        s_sim = float(F.cosine_similarity(emb_a, emb_b, dim=0).item())

        segs_b, _ = whisper.transcribe(str(fpath_b), language="vi")
        asr_b = "".join(s.text for s in segs_b).strip()
        cer_b = compute_cer(text, asr_b)

        records.append({
            "stim_id": stim_id, "gender": stim["gender"], "voice": voice,
            "target_emotion": emo_name, "version": "B (Adapter)", "alpha": adapter.current_alpha,
            "cer_pct": cer_b, "s_sim": round(s_sim, 3), "f0_mean_hz": round(f0_mean_b, 1),
            "f0_std_hz": round(f0_std_b, 1), "f0_max_hz": round(f0_max_b, 1),
            "rms_lin": round(rms_lin_b, 4), "rms_db": round(rms_db_b, 2),
            "asr_text": asr_b, "wav_path": str(fpath_b)
        })

        print(f"{stim_id:7s} | {voice:9s} | {emo_name:10s} | {'B (Adapt)':9s} | {cer_b:7.2f}% | {s_sim:6.3f} | {f0_mean_b:6.1f}Hz | {f0_std_b:5.1f}Hz | {rms_db_b:6.2f} | '{asr_b[:28]}...'")
        print("----------------------------------------------------------------------------------------------------------------------------------------")

    adapter.remove_hooks()

    # Lưu kết quả thô
    df = pd.DataFrame(records)
    csv_raw = out_dir / "raw_14_master_metrics.csv"
    df.to_csv(csv_raw, index=False)

    # Tạo bảng so sánh từng cặp A/B
    comparison_pairs = []
    for stim in MASTER_STIMULI:
        s_id = stim["stim_id"]
        row_a = df[(df["stim_id"] == s_id) & (df["version"] == "A (Baseline)")].iloc[0]
        row_b = df[(df["stim_id"] == s_id) & (df["version"] == "B (Adapter)")].iloc[0]

        delta_f0 = row_b["f0_mean_hz"] - row_a["f0_mean_hz"]
        delta_std = row_b["f0_std_hz"] - row_a["f0_std_hz"]
        delta_rms = row_b["rms_db"] - row_a["rms_db"]

        comparison_pairs.append({
            "Mã Mẫu": s_id,
            "Giọng đọc": stim["voice"],
            "Cảm xúc": stim["target_emotion"],
            "CER Bản A (%)": row_a["cer_pct"],
            "CER Bản B (%)": row_b["cer_pct"],
            "S-SIM (B vs A)": row_b["s_sim"],
            "F0 Mean A (Hz)": row_a["f0_mean_hz"],
            "F0 Mean B (Hz)": row_b["f0_mean_hz"],
            "Δ F0 (Hz)": round(delta_f0, 1),
            "F0 Std B (Hz)": row_b["f0_std_hz"],
            "Δ F0 Std (Hz)": round(delta_std, 1),
            "RMS dB A": row_a["rms_db"],
            "RMS dB B": row_b["rms_db"],
            "Δ RMS (dB)": round(delta_rms, 2)
        })

    df_comp = pd.DataFrame(comparison_pairs)
    csv_comp = out_dir / "summary_14_master_comparison.csv"
    df_comp.to_csv(csv_comp, index=False)

    print("\n================================================================================")
    print("   BẢNG TỔNG HỢP SO SÁNH 14 CẶP MẪU MASTER (BẢN A BASELINE vs. BẢN B ADAPTER)   ")
    print("================================================================================")
    print(df_comp.to_string(index=False))
    print(f"\nĐã lưu toàn bộ dữ liệu và file âm thanh vào:\n- {csv_raw}\n- {csv_comp}\n- {out_dir}")

if __name__ == "__main__":
    main()
