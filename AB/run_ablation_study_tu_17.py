"""
Thực nghiệm Bóc tách Thành phần Hệ thống TTS Cảm xúc (Ablation Study Matrix) - Tuần 17.
Mục tiêu học thuật cho Luận văn Tốt nghiệp:
Định lượng đóng góp của từng thành phần kỹ thuật thông qua 5 biến thể (System Variants):
  - V0 (Base VieNeu-TTS): Giọng đọc trung tính tiêu chuẩn, không điều biến (unconditioned).
  - V1 (Vanilla FiLM): Điều biến FiLM thông thường, không có phép chiếu trực giao (no orthogonal projection).
  - V2 (Orthogonal FiLM): Triệt tiêu thiên lệch người nói qua không gian trực giao (speaker-bias elimination).
  - V3 (Orthogonal FiLM + Prosody Punctuation): Điều biến FiLM trực giao + Điều phối ngắt nghỉ nhịp điệu dấu câu ngữ âm.
  - V4 (Full Proposed Architecture): Toàn bộ đề xuất KLTN: Ortho FiLM + Prosody + Calibrated Archetype Gain + Contrastive Alignment.

Kiến trúc thực nghiệm 4 Giai đoạn tuần tự (An toàn VRAM GPU 4GB):
  Giai đoạn 1: Tổng hợp 35 mẫu âm thanh (7 cảm xúc x 5 biến thể) & Trích xuất đặc trưng âm học (F0, RMS, RTF).
  Giai đoạn 2: Đo lường độ rõ lời tự động (ASR CER & WER) qua Faster-Whisper Large-v3.
  Giai đoạn 3: Đánh giá độ chuẩn xác cảm xúc (Emotion Accuracy %) qua Vietnamese Emotion Contrastive Head.
  Giai đoạn 4: Tổng hợp Bảng ma trận đối chứng (Ablation Matrix) & Xuất đồ thị phân tích khoa học.
"""
import sys
import os
import re
import gc
import json
import time
from pathlib import Path
import numpy as np
import soundfile as sf
import pandas as pd
import librosa
import torch
import torch.nn.functional as F
import torchaudio

# Thiết lập UTF-8 và nạp DLLs
sys.stdout.reconfigure(encoding='utf-8')
torch_lib = os.path.join(os.path.dirname(torch.__file__), 'lib')
if os.path.exists(torch_lib):
    try:
        os.add_dll_directory(torch_lib)
    except Exception:
        pass

ROOT_DIR = Path(r"e:\KLTN\AB")
CODE_DIR = ROOT_DIR / "Unified_Dataset_v1"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from v4_vietnamese_contrastive import VietnameseEmotionContrastiveHead, EMOTIONS_7

CONFIG_DIR = ROOT_DIR / "Output_adversarial_pilot_20261022"
CHECKPOINT_PATH = CONFIG_DIR / "conditioner/pilot_adversarial_temporal/best.pt"
E2V_DIR = ROOT_DIR / "external" / "modelscope_cache" / "models" / "iic--emotion2vec_plus_large" / "snapshots" / "master"
CONTRASTIVE_CKPT = ROOT_DIR / "checkpoints" / "vietnamese_emotion_contrastive_head.pt"

OUT_ABLATION_DIR = ROOT_DIR / "Output_Ablation_Study_Tu_17"
OUT_ABLATION_DIR.mkdir(parents=True, exist_ok=True)
AUDIO_DIR = OUT_ABLATION_DIR / "audio_variants"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

# 1. Kịch bản mẫu kiểm thử chuẩn cho 7 cảm xúc (Giọng: Minh Quân)
TEST_UTTERANCES = [
    {
        "emotion_id": 0,
        "emotion": "neutral",
        "text": "Thời tiết hôm nay tại thành phố Hồ Chí Minh có mưa rào rải rác vào chiều tối.",
        "target_punct": "Thời tiết hôm nay tại thành phố Hồ Chí Minh có mưa rào rải rác vào chiều tối.",
        "calibrated_gain": 1.0,
        "temp": 0.40
    },
    {
        "emotion_id": 1,
        "emotion": "happy",
        "text": "Ôi tuyệt vời quá! Hôm nay là một ngày tràn ngập niềm vui và hạnh phúc!",
        "target_punct": "Ôi tuyệt vời quá! Hôm nay là một ngày tràn ngập niềm vui và hạnh phúc!",
        "calibrated_gain": 1.40,
        "temp": 0.50
    },
    {
        "emotion_id": 2,
        "emotion": "sad",
        "text": "Trời ơi, sao mọi chuyện lại cay đắng và đau lòng đến thế này cơ chứ.",
        "target_punct": "Trời ơi... sao mọi chuyện lại cay đắng và đau lòng đến thế này cơ chứ...",
        "calibrated_gain": 1.35,
        "temp": 0.46
    },
    {
        "emotion_id": 3,
        "emotion": "angry",
        "text": "Đồ khốn khiếp! Câm miệng lại ngay, tại sao ngươi dám làm ra chuyện bỉ ổi như vậy hả?",
        "target_punct": "Đồ khốn khiếp! Câm miệng lại ngay, tại sao ngươi dám làm ra chuyện bỉ ổi như vậy hả?!",
        "calibrated_gain": 1.45,
        "temp": 0.50
    },
    {
        "emotion_id": 4,
        "emotion": "fear",
        "text": "Á, cứu tôi với! Có ai ở đây không, bóng tối đang tiến lại gần, sợ quá.",
        "target_punct": "Á... cứu tôi với! Có ai ở đây không... bóng tối đang tiến lại gần... sợ quá...!",
        "calibrated_gain": 1.42,
        "temp": 0.50
    },
    {
        "emotion_id": 5,
        "emotion": "disgust",
        "text": "Kinh tởm thật đấy! Eo ôi, cái thứ bẩn thỉu và tởm lợm này, mau cút đi.",
        "target_punct": "Kinh tởm thật đấy! Eo ôi... cái thứ bẩn thỉu và tởm lợm này, mau cút đi?!",
        "calibrated_gain": 1.35,
        "temp": 0.46
    },
    {
        "emotion_id": 6,
        "emotion": "surprise",
        "text": "Hả, thật không thể tin nổi! Làm sao mà anh lại phát hiện ra bí mật này sớm thế?",
        "target_punct": "Hả?! Thật không thể tin nổi... làm sao mà anh lại phát hiện ra bí mật này sớm thế?!",
        "calibrated_gain": 1.42,
        "temp": 0.50
    }
]

VARIANTS = [
    ("V0", "Base VieNeu-TTS"),
    ("V1", "Vanilla FiLM"),
    ("V2", "Orthogonal FiLM"),
    ("V3", "Ortho FiLM + Prosody"),
    ("V4", "Proposed Full Architecture")
]

def normalize_text_asr(text: str) -> str:
    if not text:
        return ""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s\d]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def analyze_acoustics(audio: np.ndarray, sr: int) -> dict:
    if len(audio.shape) > 1:
        audio = np.mean(audio, axis=1)
    audio = audio.astype(np.float32)
    
    try:
        f0, _, _ = librosa.pyin(
            audio,
            fmin=librosa.note_to_hz('C2'),
            fmax=librosa.note_to_hz('C7'),
            sr=sr
        )
        valid_f0 = f0[~np.isnan(f0)]
    except Exception:
        valid_f0 = np.array([])

    if len(valid_f0) > 0:
        f0_mean = float(np.mean(valid_f0))
        f0_std = float(np.std(valid_f0))
        f0_min = float(np.min(valid_f0))
        f0_max = float(np.max(valid_f0))
        f0_range = float(f0_max - f0_min)
    else:
        f0_mean, f0_std, f0_min, f0_max, f0_range = 0.0, 0.0, 0.0, 0.0, 0.0

    hop = int(0.010 * sr)
    frame = int(0.025 * sr)
    rms_frames = []
    for st in range(0, len(audio) - frame, hop):
        seg = audio[st:st+frame]
        r = np.sqrt(np.mean(seg**2))
        rms_frames.append(r)
    rms_frames = np.array(rms_frames)
    
    rms_mean = float(np.mean(rms_frames)) if len(rms_frames) > 0 else 0.0
    rms_std = float(np.std(rms_frames)) if len(rms_frames) > 0 else 0.0
    
    valid_rms = rms_frames[rms_frames > 1e-4]
    if len(valid_rms) > 10:
        p95 = np.percentile(valid_rms, 95)
        p05 = np.percentile(valid_rms, 5)
        dynamic_range_db = float(20 * np.log10(p95 / max(p05, 1e-6)))
    else:
        dynamic_range_db = 0.0

    return {
        "f0_mean": round(f0_mean, 2),
        "f0_std": round(f0_std, 2),
        "f0_min": round(f0_min, 2),
        "f0_max": round(f0_max, 2),
        "f0_range": round(f0_range, 2),
        "rms_mean": round(rms_mean, 4),
        "rms_std": round(rms_std, 4),
        "dynamic_range_db": round(dynamic_range_db, 2)
    }

def main():
    print("=" * 85)
    print("THỰC NGHIỆM BÓC TÁCH THÀNH PHẦN (ABLATION STUDY MATRIX) - TUẦN 17")
    print("=" * 85)

    samples = []
    voice = "Minh Quân"

    # -------------------------------------------------------------------------
    # GIAI ĐOẠN 1: TỔNG HỢP ÂM THANH 35 MẪU VÀ PHÂN TÍCH ÂM HỌC
    # -------------------------------------------------------------------------
    print("\n[GIAI ĐOẠN 1/4] KHỞI TẠO BỘ TỔNG HỢP VIENEU-TTS VÀ SINH 35 MẪU THỰC NGHIỆM...")
    from v4_calibrated_inference import CalibratedSynthesizer
    import v4_temporal

    cfg = json.loads((CONFIG_DIR / "config.json").read_text(encoding="utf-8"))
    synthesizer = CalibratedSynthesizer(cfg, CHECKPOINT_PATH)
    sr = synthesizer.sample_rate

    for spec in TEST_UTTERANCES:
        emo = spec["emotion"]
        raw_text = spec["text"]
        punct_text = spec["target_punct"]
        gain_val = spec["calibrated_gain"]
        temp_val = spec["temp"]

        print(f"\n--- Tiến hành phân tích cảm xúc: [{emo.upper()}] ---")

        # 1. V0: Base VieNeu-TTS
        t0 = time.time()
        v0_audio, _ = synthesizer.clip_calibrated(
            raw_text, voice, emotion="neutral", strength=0.0, gain=1.0,
            temperature=0.40, use_contextual_punctuation=False
        )
        t_gen = time.time() - t0
        dur = len(v0_audio) / sr
        rtf = t_gen / dur
        path = AUDIO_DIR / f"V0_{emo}_{voice}.wav"
        sf.write(str(path), v0_audio, sr)
        acoustics = analyze_acoustics(v0_audio, sr)
        samples.append({
            "variant": "V0", "variant_name": "Base VieNeu-TTS", "emotion": emo,
            "text": raw_text, "audio_path": str(path), "duration_s": round(dur, 2),
            "rtf": round(rtf, 3), **acoustics
        })
        print(f"  V0 | F0 Std: {acoustics['f0_std']:5.1f} Hz | Range: {acoustics['f0_range']:6.1f} Hz | Dyn: {acoustics['dynamic_range_db']:5.1f} dB | RTF: {rtf:.2f}x")

        # 2. V1: Vanilla FiLM
        t0 = time.time()
        v1_audio, _ = synthesizer.synth.clip(
            raw_text, voice, emotion=emo, strength=1.0, seed=42, gain=1.0,
            baseline=(emo == "neutral")
        )
        t_gen = time.time() - t0
        dur = len(v1_audio) / sr
        rtf = t_gen / dur
        path = AUDIO_DIR / f"V1_{emo}_{voice}.wav"
        sf.write(str(path), v1_audio, sr)
        acoustics = analyze_acoustics(v1_audio, sr)
        samples.append({
            "variant": "V1", "variant_name": "Vanilla FiLM", "emotion": emo,
            "text": raw_text, "audio_path": str(path), "duration_s": round(dur, 2),
            "rtf": round(rtf, 3), **acoustics
        })
        print(f"  V1 | F0 Std: {acoustics['f0_std']:5.1f} Hz | Range: {acoustics['f0_range']:6.1f} Hz | Dyn: {acoustics['dynamic_range_db']:5.1f} dB | RTF: {rtf:.2f}x")

        # 3. V2: Orthogonal FiLM
        t0 = time.time()
        v2_audio, _ = synthesizer.clip_calibrated(
            raw_text, voice, emotion=emo, strength=1.0, gain=1.0,
            temperature=0.40, use_contextual_punctuation=False
        )
        t_gen = time.time() - t0
        dur = len(v2_audio) / sr
        rtf = t_gen / dur
        path = AUDIO_DIR / f"V2_{emo}_{voice}.wav"
        sf.write(str(path), v2_audio, sr)
        acoustics = analyze_acoustics(v2_audio, sr)
        samples.append({
            "variant": "V2", "variant_name": "Orthogonal FiLM", "emotion": emo,
            "text": raw_text, "audio_path": str(path), "duration_s": round(dur, 2),
            "rtf": round(rtf, 3), **acoustics
        })
        print(f"  V2 | F0 Std: {acoustics['f0_std']:5.1f} Hz | Range: {acoustics['f0_range']:6.1f} Hz | Dyn: {acoustics['dynamic_range_db']:5.1f} dB | RTF: {rtf:.2f}x")

        # 4. V3: Ortho FiLM + Prosody Punctuation
        t0 = time.time()
        v3_audio, _ = synthesizer.clip_calibrated(
            raw_text, voice, emotion=emo, strength=1.0, gain=1.0,
            temperature=0.40, use_contextual_punctuation=True
        )
        t_gen = time.time() - t0
        dur = len(v3_audio) / sr
        rtf = t_gen / dur
        path = AUDIO_DIR / f"V3_{emo}_{voice}.wav"
        sf.write(str(path), v3_audio, sr)
        acoustics = analyze_acoustics(v3_audio, sr)
        samples.append({
            "variant": "V3", "variant_name": "Ortho FiLM + Prosody", "emotion": emo,
            "text": punct_text, "audio_path": str(path), "duration_s": round(dur, 2),
            "rtf": round(rtf, 3), **acoustics
        })
        print(f"  V3 | F0 Std: {acoustics['f0_std']:5.1f} Hz | Range: {acoustics['f0_range']:6.1f} Hz | Dyn: {acoustics['dynamic_range_db']:5.1f} dB | RTF: {rtf:.2f}x")

        # 5. V4: Proposed Full Architecture
        t0 = time.time()
        v4_audio, _ = synthesizer.clip_calibrated(
            raw_text, voice, emotion=emo, strength=1.0, gain=gain_val,
            temperature=temp_val, use_contextual_punctuation=True
        )
        t_gen = time.time() - t0
        dur = len(v4_audio) / sr
        rtf = t_gen / dur
        path = AUDIO_DIR / f"V4_{emo}_{voice}.wav"
        sf.write(str(path), v4_audio, sr)
        acoustics = analyze_acoustics(v4_audio, sr)
        samples.append({
            "variant": "V4", "variant_name": "Proposed Full Architecture", "emotion": emo,
            "text": punct_text, "audio_path": str(path), "duration_s": round(dur, 2),
            "rtf": round(rtf, 3), **acoustics
        })
        print(f"  V4 | F0 Std: {acoustics['f0_std']:5.1f} Hz | Range: {acoustics['f0_range']:6.1f} Hz | Dyn: {acoustics['dynamic_range_db']:5.1f} dB | RTF: {rtf:.2f}x")

    # Giải phóng hoàn toàn VieNeu Synthesizer khỏi VRAM
    del synthesizer
    gc.collect()
    torch.cuda.empty_cache()
    print("\nĐã giải phóng mô hình VieNeu-TTS khỏi VRAM GPU.")

    # -------------------------------------------------------------------------
    # GIAI ĐOẠN 2: ĐO LƯỜNG ĐỘ RÕ LỜI ASR CER & WER QUA FASTER-WHISPER
    # -------------------------------------------------------------------------
    print("\n[GIAI ĐOẠN 2/4] NẠP FASTER-WHISPER LARGE-V3 ĐO CER VÀ WER...")
    import faster_whisper
    import jiwer

    model_dir = ROOT_DIR / "MODELS" / "faster-whisper-large-v3-other-ahoy-ctranslate2-v1"
    whisper_model = faster_whisper.WhisperModel(
        str(model_dir) if model_dir.exists() else "large-v3",
        device="cuda",
        compute_type="float16"
    )

    for item in samples:
        segs, _ = whisper_model.transcribe(item["audio_path"], language="vi", beam_size=5)
        hyp = " ".join([s.text for s in segs]).strip()
        ref_norm = normalize_text_asr(item["text"])
        hyp_norm = normalize_text_asr(hyp)
        cer = jiwer.cer(ref_norm, hyp_norm) if ref_norm else 0.0
        wer = jiwer.wer(ref_norm, hyp_norm) if ref_norm else 0.0
        item["cer"] = round(cer, 4)
        item["wer"] = round(wer, 4)
        item["asr_text"] = hyp

    del whisper_model
    gc.collect()
    torch.cuda.empty_cache()
    print("Đã hoàn tất đo CER / WER và giải phóng Whisper khỏi GPU.")

    # -------------------------------------------------------------------------
    # GIAI ĐOẠN 3: ĐÁNH GIÁ ĐỘ CHUẨN XÁC CẢM XÚC QUA CONTRASTIVE HEAD
    # -------------------------------------------------------------------------
    print("\n[GIAI ĐOẠN 3/4] NẠP VIETNAMESE CONTRASTIVE HEAD & E2V ĐÁNH GIÁ ACCURACY...")
    from funasr import AutoModel

    ckpt = torch.load(CONTRASTIVE_CKPT, map_location="cpu", weights_only=False)
    contrastive_head = VietnameseEmotionContrastiveHead(
        input_dim=1024,
        latent_dim=ckpt["latent_dim"],
        adapter_dim=ckpt["adapter_dim"],
        num_classes=7
    )
    contrastive_head.load_state_dict(ckpt["model_state_dict"])
    contrastive_head.eval()

    e2v = AutoModel(model=str(E2V_DIR), hub="ms", disable_update=True, disable_progress_bar=True)
    tmp_16k = ROOT_DIR / "scratch" / "tmp_ablation_16k.wav"

    for item in samples:
        target_emo = item["emotion"]
        y, s_rate = sf.read(item["audio_path"])
        if y.ndim > 1:
            y = y.mean(axis=1)
        tensor = torch.from_numpy(y).unsqueeze(0).float()
        if s_rate != 16000:
            y_16k = torchaudio.functional.resample(tensor, s_rate, 16000).squeeze(0).numpy()
        else:
            y_16k = y
        sf.write(str(tmp_16k), y_16k, 16000)

        res = e2v.generate(input=str(tmp_16k), granularity="utterance", extract_embedding=True)
        feat_1024 = torch.tensor(res[0]["feats"]).unsqueeze(0).float()

        with torch.no_grad():
            z_proj, logits, _ = contrastive_head(feat_1024)
            probs = F.softmax(logits, dim=-1)[0]
            pred_idx = probs.argmax().item()
            pred_emo = EMOTIONS_7[pred_idx]
            conf = probs[pred_idx].item()
            target_prob = probs[EMOTIONS_7.index(target_emo)].item()

        item["pred_emotion"] = pred_emo
        item["pred_conf"] = round(conf, 4)
        item["target_prob"] = round(target_prob, 4)
        item["is_emotion_correct"] = 1 if pred_emo == target_emo else 0

    del e2v, contrastive_head
    gc.collect()
    torch.cuda.empty_cache()
    if tmp_16k.exists():
        tmp_16k.unlink()
    print("Đã hoàn tất đánh giá cảm xúc qua Vietnamese Contrastive Head.")

    # -------------------------------------------------------------------------
    # GIAI ĐOẠN 4: TỔNG HỢP BÁO CÁO VÀ XUẤT BẢNG SỐ LIỆU ĐỐI CHỨNG
    # -------------------------------------------------------------------------
    print("\n[GIAI ĐOẠN 4/4] TỔNG HỢP DỮ LIỆU VÀ XUẤT MA TRẬN ABLATION MATRIX...")
    df_samples = pd.DataFrame(samples)
    df_samples.to_csv(OUT_ABLATION_DIR / "ablation_study_per_sample.csv", index=False, encoding="utf-8-sig")

    summary_rows = []
    for v_code, v_name in VARIANTS:
        sub = df_samples[df_samples["variant"] == v_code]
        f0_std_avg = sub["f0_std"].mean()
        f0_range_avg = sub["f0_range"].mean()
        dyn_avg = sub["dynamic_range_db"].mean()
        cer_avg = sub["cer"].mean() * 100.0
        wer_avg = sub["wer"].mean() * 100.0
        acc_avg = sub["is_emotion_correct"].mean() * 100.0
        rtf_avg = sub["rtf"].mean()

        summary_rows.append({
            "Mã Biến Thể": v_code,
            "Cấu Hình Hệ Thống": v_name,
            "F0 Std (Hz)": round(f0_std_avg, 2),
            "F0 Range (Hz)": round(f0_range_avg, 2),
            "Dải Động RMS (dB)": round(dyn_avg, 2),
            "Độ Rõ Lời CER (%)": round(cer_avg, 2),
            "Độ Rõ Lời WER (%)": round(wer_avg, 2),
            "Độ Chuẩn Cảm Xúc (%)": round(acc_avg, 2),
            "Hệ Số RTF": round(rtf_avg, 3)
        })

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(OUT_ABLATION_DIR / "ablation_study_summary.csv", index=False, encoding="utf-8-sig")

    # Vẽ biểu đồ so sánh khoa học
    try:
        import matplotlib.pyplot as plt
        plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # 1. F0 Dynamics
        ax = axes[0, 0]
        ax.bar(df_summary["Mã Biến Thể"], df_summary["F0 Range (Hz)"], color='#1f77b4', alpha=0.85, width=0.5)
        ax.set_title("1. Dải Biến Thiên Cao Độ F0 Range (Hz) qua 5 Biến Thể", fontsize=11, fontweight='bold')
        ax.set_ylabel("F0 Range (Hz)")
        for i, v in enumerate(df_summary["F0 Range (Hz)"]):
            ax.text(i, v + 5, f"{v:.1f}", ha='center', fontweight='bold')

        # 2. Dynamic Range RMS
        ax = axes[0, 1]
        ax.bar(df_summary["Mã Biến Thể"], df_summary["Dải Động RMS (dB)"], color='#2ca02c', alpha=0.85, width=0.5)
        ax.set_title("2. Dải Động Âm Lượng RMS Dynamic Range (dB)", fontsize=11, fontweight='bold')
        ax.set_ylabel("Dải Động (dB)")
        for i, v in enumerate(df_summary["Dải Động RMS (dB)"]):
            ax.text(i, v + 1, f"{v:.1f}", ha='center', fontweight='bold')

        # 3. Emotion Accuracy
        ax = axes[1, 0]
        ax.bar(df_summary["Mã Biến Thể"], df_summary["Độ Chuẩn Cảm Xúc (%)"], color='#ff7f0e', alpha=0.85, width=0.5)
        ax.set_title("3. Độ Chuẩn Xác Cảm Xúc Tiếng Việt (%) (Contrastive Head)", fontsize=11, fontweight='bold')
        ax.set_ylabel("Độ chính xác (%)")
        ax.set_ylim(0, 100)
        for i, v in enumerate(df_summary["Độ Chuẩn Cảm Xúc (%)"]):
            ax.text(i, v + 2, f"{v:.1f}%", ha='center', fontweight='bold')

        # 4. ASR CER
        ax = axes[1, 1]
        ax.bar(df_summary["Mã Biến Thể"], df_summary["Độ Rõ Lời CER (%)"], color='#d62728', alpha=0.85, width=0.5)
        ax.axhline(2.0, color='black', linestyle='--', linewidth=1.2, label='Ngưỡng chuẩn (2.0%)')
        ax.set_title("4. Tỷ Lệ Lỗi Ký Tự ASR CER (%) (Độ Rõ Lời)", fontsize=11, fontweight='bold')
        ax.set_ylabel("CER (%)")
        ax.legend()
        for i, v in enumerate(df_summary["Độ Rõ Lời CER (%)"]):
            ax.text(i, v + 0.1, f"{v:.2f}%", ha='center', fontweight='bold')

        plt.suptitle("KẾT QUẢ THỰC NGHIỆM BÓC TÁCH THÀNH PHẦN (ABLATION STUDY) - KHOÁ LUẬN TỐT NGHIỆP", fontsize=13, fontweight='bold')
        plt.tight_layout()
        chart_path = OUT_ABLATION_DIR / "ablation_comparison_metrics.png"
        plt.savefig(chart_path, dpi=300)
        plt.close()
        print(f"Đã lưu biểu đồ phân tích khoa học tại: {chart_path}")
    except Exception as e:
        print(f"[CẢNH BÁO] Không thể vẽ biểu đồ: {e}")

    print("\n" + "=" * 85)
    print("BẢNG TỔNG HỢP ĐỐI CHỨNG HỌC THUẬT: ABLATION STUDY MATRIX")
    print("=" * 85)
    print(df_summary.to_string(index=False))
    print("=" * 85)

if __name__ == "__main__":
    main()
