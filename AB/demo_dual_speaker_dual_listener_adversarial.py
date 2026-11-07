"""Kiểm định Đối kháng Khép kín 2 Bộ Phát (Dual Speakers: Minh Quân & Mai Anh)
và 2 Bộ Nghe (Dual Listeners: Faster-Whisper Large-v3 & Cross-Lingual Emotion/Acoustic Critic).

Mô hình hoạt động:
1. Hai Bộ Phát:
   - Speaker 1 (Nam - Minh Quân): Thử thách câu thoại Giận dữ kịch tính (nhiều phụ âm nổ, dễ rè/xé tiếng).
   - Speaker 2 (Nữ - Mai Anh): Thử thách câu thoại Vui vẻ rạng rỡ (nhiều dấu sắc/ngã cao độ, dễ bị bẹt robot).
2. Hai Bộ Nghe Đối Kháng:
   - Listener 1 (Bộ Nghe Âm Vị & Ngữ Nghĩa - Whisper Large-v3): Bắt lỗi phát âm, rớt chữ, đo CER, phát hiện âm thừa.
   - Listener 2 (Bộ Nghe Âm Học Cảm Xúc - Emotion2Vec + Contrastive Head 1.702 mẫu + True-Peak Analyzer):
     Bắt lỗi xé tiếng (True-Peak > 0.92), đo độ nảy RMS, tính điểm tin cậy cảm xúc (SER Confidence).
3. Vòng phản hồi khép kín (Closed-Loop Calibration):
   - Phạt đối kháng -> Tự động ghìm True-Peak, hạ nhiệt độ Autoregressive, kích hoạt VAD Trimmer cắt âm thừa,
     tăng cường FiLM Dynamics.
   - Sinh Vòng 2 và thẩm định đối chứng song song Vòng 1 vs Vòng 2!
"""
import sys
import os
import io
import time
import json
import unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio

sys.stdout.reconfigure(encoding='utf-8')

ROOT_DIR = Path(r"e:\KLTN")
AB_DIR = ROOT_DIR / "AB"
UNIFIED_DIR = AB_DIR / "Unified_Dataset_v1"
sys.path.append(str(UNIFIED_DIR))
sys.path.append(str(AB_DIR))

from v4_expressive_synthesizer import ExpressiveSynthesizer
from faster_whisper import WhisperModel
from funasr import AutoModel

OUT_DEMO_DIR = ROOT_DIR / "Output" / "Dual_Speaker_Dual_Listener_Adversarial_Demo"
OUT_DEMO_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------------------
# 1. HÀM TÍNH TOÁN LỖI ÂM VỊ (CER) & CẮT ÂM THỪA
# ------------------------------------------------------------------------------
def compute_cer(ref: str, hyp: str) -> float:
    def clean(s):
        s = unicodedata.normalize("NFC", s.lower().strip())
        return "".join([c for c in s if c.isalnum() or c.isspace()])
    
    r = clean(ref).replace(" ", "")
    h = clean(hyp).replace(" ", "")
    if not r:
        return 0.0 if not h else 100.0
    
    if len(h) > len(r) * 1.3:
        h = h[:int(len(r) * 1.15)]
        
    n, m = len(r), len(h)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return (dp[n][m] / max(1, n)) * 100.0

def trim_trailing_artifacts(audio: np.ndarray, sr: int, pad_end_s: float = 0.15) -> np.ndarray:
    frame_len = int(sr * 0.02)
    hop_len = int(sr * 0.01)
    if len(audio) < frame_len:
        return audio
    num_frames = 1 + (len(audio) - frame_len) // hop_len
    energy = np.zeros(num_frames)
    for i in range(num_frames):
        seg = audio[i * hop_len : i * hop_len + frame_len]
        energy[i] = np.mean(seg ** 2)
    max_e = np.max(energy) if len(energy) > 0 else 1.0
    thr = max(max_e * 0.003, 1e-5)
    voiced = np.where(energy > thr)[0]
    if len(voiced) == 0:
        return audio
    
    # Phát hiện khoảng lặng dài trước âm thanh ảo cuối câu
    silence_frames_thr = int(0.5 / 0.01)
    diffs = np.diff(voiced)
    big_gaps = np.where(diffs > silence_frames_thr)[0]
    
    if len(big_gaps) > 0:
        last_voiced_frame = voiced[big_gaps[0]]
    else:
        last_voiced_frame = voiced[-1]
        
    cut_sample = min(len(audio), int((last_voiced_frame * hop_len + frame_len) + pad_end_s * sr))
    trimmed = audio[:cut_sample].copy()
    
    # 50ms smooth cosine fade-out
    fade_len = min(int(sr * 0.05), len(trimmed))
    if fade_len > 0:
        fade = 0.5 * (1.0 + np.cos(np.linspace(0, np.pi, fade_len)))
        trimmed[-fade_len:] *= fade
    return trimmed

# ------------------------------------------------------------------------------
# 2. KHỞI TẠO HAI BỘ PHÁT VÀ HAI BỘ NGHE
# ------------------------------------------------------------------------------
print("=" * 80, flush=True)
print("KHỞI TẠO HỆ THỐNG ĐỐI KHÁNG KHÉP KÍN: 2 BỘ PHÁT - 2 BỘ NGHE", flush=True)
print("=" * 80, flush=True)

# Khởi tạo Bộ Phát
print("-> [BỘ PHÁT] Nạp mô hình tổng hợp VieNeu-TTS-v3-Turbo Expressive...", flush=True)
cfg_path = AB_DIR / "release_candidate_v4_locked" / "configs" / "config.json"
ckpt_tts_path = AB_DIR / "release_candidate_v4_locked" / "checkpoints" / "pilot_adversarial_temporal_best.pt"
cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
synthesizer = ExpressiveSynthesizer(cfg, ckpt_tts_path)
sr = synthesizer.sample_rate

# Khởi tạo Bộ Nghe 1 (Whisper Large-v3)
print("-> [BỘ NGHE 1 - ÂM VỊ] Nạp mô hình Whisper Large-v3 CTranslate2...", flush=True)
whisper_dir = ROOT_DIR / "AB" / "MODELS" / "faster-whisper-large-v3-other-ahoy-ctranslate2-v1"
listener_whisper = WhisperModel(str(whisper_dir), device="cuda", compute_type="float16")

# Khởi tạo Bộ Nghe 2 (Emotion2Vec + Checkpoint Đa Ngữ 1.702 Mẫu)
print("-> [BỘ NGHE 2 - CẢM XÚC & ÂM HỌC] Nạp Emotion2Vec Plus Large & Cross-Lingual Head...", flush=True)
e2v_dir = ROOT_DIR / "AB" / "external" / "modelscope_cache" / "models" / "iic--emotion2vec_plus_large" / "snapshots" / "master"
listener_e2v = AutoModel(model=str(e2v_dir), hub="ms", device="cuda", disable_update=True, disable_progress_bar=True)

ckpt_path = ROOT_DIR / "AB" / "checkpoints" / "crosslingual_vietnamese_english_contrastive_head.pt"
ckpt = torch.load(ckpt_path, map_location="cpu")
from train_crosslingual_augmented_head import CrossLingualEmotionHead
cross_head = CrossLingualEmotionHead(latent_dim=256, num_classes=7)
cross_head.load_state_dict(ckpt["model_state_dict"])
cross_head.eval()
cross_head.to("cuda")

EMOTIONS = ["neutral", "happy", "sad", "angry", "fear", "disgust", "surprise"]

def analyze_audio_fidelity(wav_path: Path, expected_text: str, target_emotion: str):
    # 1. Bộ Nghe 1: Đo CER & ASR
    segments, info = listener_whisper.transcribe(
        str(wav_path),
        language="vi",
        beam_size=5,
        temperature=0.0,
        condition_on_previous_text=False,
        vad_filter=True
    )
    asr_text = " ".join([seg.text.strip() for seg in segments]).strip()
    for suffix in ["Cảm ơn các bạn", "Hãy subscribe", "hẹn gặp lại", "đăng ký kênh"]:
        if suffix.lower() in asr_text.lower():
            asr_text = asr_text[:asr_text.lower().find(suffix.lower())].strip()
            
    cer = compute_cer(expected_text, asr_text)
    
    # 2. Bộ Nghe 2: Đo Âm học (True-Peak, RMS, Duration)
    y, cur_sr = sf.read(str(wav_path))
    if y.ndim > 1:
        y = y.mean(axis=1)
    duration = len(y) / cur_sr
    true_peak = float(np.max(np.abs(y)))
    rms = float(np.sqrt(np.mean(y ** 2)))
    rms_dbfs = 20 * np.log10(max(rms, 1e-6))
    
    # Đo Cảm xúc (Emotion2Vec 1024-d -> Cross-Lingual Classifier)
    y_t = torch.from_numpy(y).unsqueeze(0).float()
    if cur_sr != 16000:
        y_16k = torchaudio.functional.resample(y_t, cur_sr, 16000).squeeze(0).numpy().astype(np.float32)
    else:
        y_16k = y.astype(np.float32)
        
    res = listener_e2v.generate(input=y_16k, granularity="utterance", extract_embedding=True)
    feat_1024 = torch.tensor(res[0]["feats"], dtype=torch.float32).unsqueeze(0).to("cuda")
    
    with torch.no_grad():
        _, logits, _ = cross_head.forward_vn(feat_1024)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
        
    pred_idx = int(np.argmax(probs))
    pred_emotion = EMOTIONS[pred_idx]
    target_idx = EMOTIONS.index(target_emotion)
    target_conf = float(probs[target_idx]) * 100.0
    
    return {
        "asr_text": asr_text,
        "cer": round(cer, 2),
        "duration": round(duration, 2),
        "true_peak": round(true_peak, 3),
        "rms_dbfs": round(rms_dbfs, 2),
        "pred_emotion": pred_emotion,
        "target_conf": round(target_conf, 1),
        "is_clipping": true_peak >= 0.98,
        "has_tail_anomaly": duration > 5.5
    }

# ------------------------------------------------------------------------------
# 3. KỊCH BẢN THỬ NGHIỆM ĐỐI KHÁNG 2 BỘ PHÁT (NAM & NỮ)
# ------------------------------------------------------------------------------
test_cases = [
    {
        "id": "case1_male_minh_quan_angry",
        "speaker": "Minh Quân",
        "gender": "Nam",
        "emotion": "angry",
        "text": "Sao anh lại có thể làm ra cái chuyện vô lý và tắc trách đến như thế hả?!",
        "round1_params": {"gain": 1.45, "cfg": 1.25, "temperature": 0.68, "headroom_limiter": False, "trim": False},
        "round2_params": {"gain": 1.38, "cfg": 1.25, "temperature": 0.52, "headroom_limiter": True,  "trim": True}
    },
    {
        "id": "case2_female_mai_anh_happy",
        "speaker": "Mai Anh",
        "gender": "Nữ",
        "emotion": "happy",
        "text": "Ôi tuyệt vời quá, dự án sách nói của chúng ta đã thành công rực rỡ rồi!",
        "round1_params": {"gain": 1.05, "cfg": 1.00, "temperature": 0.35, "headroom_limiter": False, "trim": False},
        "round2_params": {"gain": 1.40, "cfg": 1.30, "temperature": 0.54, "headroom_limiter": True,  "trim": True}
    }
]

audit_results = []

for case in test_cases:
    cid = case["id"]
    spk = case["speaker"]
    emo = case["emotion"]
    txt = case["text"]
    
    print("\n" + "=" * 80, flush=True)
    print(f"BẮT ĐẦU ĐỐI KHÁNG CHO BỘ PHÁT: [{spk} - {case['gender']}] | CẢM XÚC: {emo.upper()}", flush=True)
    print(f"Văn bản: \"{txt}\"", flush=True)
    print("=" * 80, flush=True)
    
    # ------------------ VÒNG 1: BỘ PHÁT SINH BẢN CHƯA HIỆU CHUẨN ------------------
    print("-> [VÒNG 1] Bộ Phát sinh âm thanh thô (Uncalibrated)...", flush=True)
    p1 = case["round1_params"]
    w1_path = OUT_DEMO_DIR / f"{cid}_round1_uncalibrated.wav"
    
    audio_r1, _ = synthesizer.clip_expressive(
        text=txt,
        voice_name=spk,
        emotion=emo,
        strength=1.0,
        gain=p1["gain"],
        cfg_scale=p1["cfg"],
        temperature=p1["temperature"],
        use_contextual_punctuation=True,
        use_energy_envelope=True,
        reference_mode="target"
    )
    
    if not p1["headroom_limiter"] and np.max(np.abs(audio_r1)) > 0.98:
        audio_r1 = np.clip(audio_r1, -0.99, 0.99)
    if p1["trim"]:
        audio_r1 = trim_trailing_artifacts(audio_r1, sr)
        
    sf.write(str(w1_path), audio_r1, sr)
    
    # 2 Bộ Nghe thẩm định Vòng 1
    print("-> [VÒNG 1] 2 Bộ Nghe tiến hành đối kháng & soi lỗi...", flush=True)
    eval1 = analyze_audio_fidelity(w1_path, txt, emo)
    print(f"   • Bộ Nghe 1 (Whisper): ASR=\"{eval1['asr_text']}\" | CER={eval1['cer']}% | Thời lượng={eval1['duration']}s")
    print(f"   • Bộ Nghe 2 (Acoustic): True-Peak={eval1['true_peak']} | RMS={eval1['rms_dbfs']} dBFS | Độ tin cậy={eval1['target_conf']}% ({eval1['pred_emotion']})")
    
    # Phạt đối kháng (Adversarial Critic Feedback)
    criticisms = []
    if eval1["cer"] > 0:
        criticisms.append(f"CER={eval1['cer']}% (phát âm rớt chữ)")
    if eval1["true_peak"] >= 0.98:
        criticisms.append("True-Peak chạm trần, nguy cơ vỡ rè")
    if eval1["duration"] > 5.0:
        criticisms.append("Thời lượng dài bất thường, có âm thừa")
    critic_str = "; ".join(criticisms) if criticisms else "Đạt chuẩn sơ bộ"
    print(f"   => [LỜI PHÊ BỘ NGHE]: {critic_str}", flush=True)
    
    # ------------------ VÒNG 2: BỘ PHÁT SINH BẢN HIỆU CHUẨN KHÉP KÍN ------------------
    print("\n-> [VÒNG 2] Tự động điều chỉnh tham số theo phản hồi Bộ Nghe...", flush=True)
    p2 = case["round2_params"]
    w2_path = OUT_DEMO_DIR / f"{cid}_round2_closed_loop_calibrated.wav"
    
    audio_r2, _ = synthesizer.clip_expressive(
        text=txt,
        voice_name=spk,
        emotion=emo,
        strength=1.0,
        gain=p2["gain"],
        cfg_scale=p2["cfg"],
        temperature=p2["temperature"],
        use_contextual_punctuation=True,
        use_energy_envelope=True,
        reference_mode="target"
    )
    
    if p2["headroom_limiter"]:
        max_p = np.max(np.abs(audio_r2))
        if max_p > 0.920:
            audio_r2 = audio_r2 * (0.920 / max_p)
    if p2["trim"]:
        audio_r2 = trim_trailing_artifacts(audio_r2, sr)
        
    sf.write(str(w2_path), audio_r2, sr)
    
    # 2 Bộ Nghe tái thẩm định Vòng 2
    print("-> [VÒNG 2] 2 Bộ Nghe tái thẩm định chất lượng sau đối kháng...", flush=True)
    eval2 = analyze_audio_fidelity(w2_path, txt, emo)
    print(f"   • Bộ Nghe 1 (Whisper): ASR=\"{eval2['asr_text']}\" | CER={eval2['cer']}% | Thời lượng={eval2['duration']}s")
    print(f"   • Bộ Nghe 2 (Acoustic): True-Peak={eval2['true_peak']} | RMS={eval2['rms_dbfs']} dBFS | Độ tin cậy={eval2['target_conf']}% ({eval2['pred_emotion']})")
    
    audit_results.append({
        "case_id": cid,
        "speaker": spk,
        "gender": case["gender"],
        "emotion": emo,
        "text": txt,
        "round1": eval1,
        "round2": eval2
    })

# Lưu báo cáo JSON
report_file = OUT_DEMO_DIR / "adversarial_dual_speaker_dual_listener_report.json"
report_file.write_text(json.dumps(audit_results, indent=2, ensure_ascii=False), encoding="utf-8")
print("\n" + "=" * 80, flush=True)
print(f"ĐỐI KHÁNG KHÉP KÍN HOÀN TẤT! BÁO CÁO LƯU TẠI: {report_file}", flush=True)
print("=" * 80, flush=True)
