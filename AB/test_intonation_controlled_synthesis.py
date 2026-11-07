"""Thử nghiệm Điều khiển Ngữ điệu & Cao độ (Prosodic Intonation Control Experiment).
Áp dụng Bộ Phân tích Ngữ điệu Tiếng Việt (VietnameseProsodyIntonationAnalyzer)
để điều phối chuẩn xác các phân đoạn LÊN GIỌNG (Rise/Peak) và HẠ GIỌNG (Fall/Cadence).
Đo đạc trực tiếp F0 Contour (Hz) bằng librosa.pyin và thẩm định lại bằng 2 Bộ Nghe.
"""
import sys
import json
import time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import torchaudio
import librosa
from faster_whisper import WhisperModel
from funasr import AutoModel

ROOT_DIR = Path(r"e:\KLTN")
AB_DIR = ROOT_DIR / "AB"
UNIFIED_DIR = AB_DIR / "Unified_Dataset_v1"
sys.path.append(str(UNIFIED_DIR))
sys.path.append(str(AB_DIR))

from v4_expressive_synthesizer import ExpressiveSynthesizer
from vietnamese_prosody_intonation_analyzer import VietnameseProsodyIntonationAnalyzer
from train_crosslingual_augmented_head import CrossLingualEmotionHead

OUT_DIR = ROOT_DIR / "Output" / "Dual_Speaker_Dual_Listener_Adversarial_Demo"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Khởi tạo Mô hình
print("-> Nạp mô hình VieNeu-TTS Turbo Expressive...", flush=True)
cfg_path = AB_DIR / "release_candidate_v4_locked" / "configs" / "config.json"
ckpt_tts_path = AB_DIR / "release_candidate_v4_locked" / "checkpoints" / "pilot_adversarial_temporal_best.pt"
cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
synthesizer = ExpressiveSynthesizer(cfg, ckpt_tts_path)
sr = synthesizer.sample_rate

print("-> Nạp Bộ Nghe 1 (Whisper Large-v3)...", flush=True)
whisper_dir = ROOT_DIR / "AB" / "MODELS" / "faster-whisper-large-v3-other-ahoy-ctranslate2-v1"
whisper = WhisperModel(str(whisper_dir), device="cuda", compute_type="float16")

print("-> Nạp Bộ Nghe 2 (Emotion2Vec + Contrastive Head)...", flush=True)
e2v_dir = ROOT_DIR / "AB" / "external" / "modelscope_cache" / "models" / "iic--emotion2vec_plus_large" / "snapshots" / "master"
e2v = AutoModel(model=str(e2v_dir), hub="ms", device="cuda", disable_update=True, disable_progress_bar=True)
ckpt_head = torch.load(ROOT_DIR / "AB" / "checkpoints" / "crosslingual_vietnamese_english_contrastive_head.pt", map_location="cpu")
cross_head = CrossLingualEmotionHead(latent_dim=256, num_classes=7)
cross_head.load_state_dict(ckpt_head["model_state_dict"])
cross_head.eval().to("cuda")

analyzer = VietnameseProsodyIntonationAnalyzer()
EMOTIONS = ["neutral", "happy", "sad", "angry", "fear", "disgust", "surprise"]

def analyze_f0_contour(audio_path: Path):
    """Tính toán F0 contour bằng pyin để đo cao độ trung bình, đầu câu, thân câu, và đuôi câu."""
    y, rate = sf.read(str(audio_path))
    if y.ndim > 1:
        y = y.mean(axis=1)
    # Trích xuất F0 qua pyin
    f0, voiced_flag, voiced_probs = librosa.pyin(
        y,
        fmin=librosa.note_to_hz('C2'),
        fmax=librosa.note_to_hz('C7'),
        sr=rate,
        frame_length=2048,
        hop_length=512
    )
    # Lọc các frame có tiếng nói (voiced)
    valid_f0 = f0[voiced_flag & ~np.isnan(f0)]
    if len(valid_f0) == 0:
        return {"mean_f0": 0.0, "onset_f0": 0.0, "mid_f0": 0.0, "terminal_f0": 0.0, "contour": "flat"}
    
    n = len(valid_f0)
    onset_f0 = float(np.mean(valid_f0[: max(1, int(n * 0.25))]))
    mid_f0 = float(np.mean(valid_f0[int(n * 0.25) : int(n * 0.75)]))
    terminal_f0 = float(np.mean(valid_f0[int(n * 0.75) :]))
    
    return {
        "mean_f0": round(float(np.mean(valid_f0)), 1),
        "onset_f0": round(onset_f0, 1),
        "mid_f0": round(mid_f0, 1),
        "terminal_f0": round(terminal_f0, 1),
        "f0_delta_terminal_vs_onset": round(terminal_f0 - onset_f0, 1)
    }

def evaluate_audio(audio_path: Path, ref_text: str, target_emo: str):
    # ASR & CER
    import unicodedata
    def clean(s):
        s = unicodedata.normalize("NFC", s.lower().strip())
        return "".join([c for c in s if c.isalnum() or c.isspace()])
    
    segments, _ = whisper.transcribe(str(audio_path), language="vi", beam_size=5, temperature=0.0, condition_on_previous_text=False)
    asr = " ".join([s.text.strip() for s in segments]).strip()
    for sfx in ["cảm ơn", "subscribe", "hẹn gặp lại"]:
        if sfx in asr.lower():
            asr = asr[:asr.lower().find(sfx)].strip()
            
    r = clean(ref_text).replace(" ", "")
    h = clean(asr).replace(" ", "")
    n, m = len(r), len(h)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): dp[i][0] = i
    for j in range(m + 1): dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    cer = round((dp[n][m] / max(1, n)) * 100.0, 2)
    
    # Emotion2Vec
    y, cur_sr = sf.read(str(audio_path))
    if y.ndim > 1: y = y.mean(axis=1)
    y_t = torch.from_numpy(y).unsqueeze(0).float()
    if cur_sr != 16000:
        y_16k = torchaudio.functional.resample(y_t, cur_sr, 16000).squeeze(0).numpy().astype(np.float32)
    else:
        y_16k = y.astype(np.float32)
    res = e2v.generate(input=y_16k, granularity="utterance", extract_embedding=True)
    f1024 = torch.tensor(res[0]["feats"], dtype=torch.float32).unsqueeze(0).to("cuda")
    with torch.no_grad():
        _, logits, _ = cross_head.forward_vn(f1024)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
    pred_emo = EMOTIONS[int(np.argmax(probs))]
    target_conf = round(float(probs[EMOTIONS.index(target_emo)]) * 100.0, 1)
    
    peak = round(float(np.max(np.abs(y))), 3)
    rms = round(float(20 * np.log10(max(np.sqrt(np.mean(y ** 2)), 1e-6))), 2)
    f0_metrics = analyze_f0_contour(audio_path)
    
    return {
        "asr": asr,
        "cer": cer,
        "pred_emo": pred_emo,
        "target_conf": target_conf,
        "true_peak": peak,
        "rms_dbfs": rms,
        "f0": f0_metrics
    }

# ------------------------------------------------------------------------------
# TIẾN HÀNH THỬ NGHIỆM ĐIỀU KHIỂN NGỮ ĐIỆU TRÊN 2 CA
# ------------------------------------------------------------------------------
cases = [
    {
        "id": "case1_male_minh_quan_angry",
        "speaker": "Minh Quân",
        "emotion": "angry",
        "text": "Sao anh lại có thể làm ra cái chuyện vô lý và tắc trách đến như thế hả?!",
        "gain": 1.35, "cfg": 1.25, "temperature": 0.50
    },
    {
        "id": "case2_female_mai_anh_happy",
        "speaker": "Mai Anh",
        "emotion": "happy",
        "text": "Ôi tuyệt vời quá, dự án sách nói của chúng ta đã thành công rực rỡ rồi!",
        "gain": 1.40, "cfg": 1.30, "temperature": 0.52
    }
]

comparison_results = []

for c in cases:
    spk = c["speaker"]
    emo = c["emotion"]
    txt = c["text"]
    cid = c["id"]
    
    print("\n" + "=" * 80, flush=True)
    print(f"XỬ LÝ ĐIỀU KHIỂN NGỮ ĐIỆU: [{spk}] | CẢM XÚC: {emo.upper()}", flush=True)
    print("=" * 80, flush=True)
    
    # 1. Phân tích ngữ điệu qua VietnameseProsodyIntonationAnalyzer
    prosody_plan = analyzer.analyze(txt, emo)
    structured_script = prosody_plan["structured_prosodic_script"]
    print(f"-> Văn bản gốc:        \"{txt}\"", flush=True)
    print(f"-> Kịch bản ngữ điệu: \"{structured_script}\"", flush=True)
    print(f"-> Khúc LÊN GIỌNG ({prosody_plan['summary']['so_luong_len']}): {prosody_plan['summary']['khuc_len_giong']}", flush=True)
    print(f"-> Khúc HẠ GIỌNG ({prosody_plan['summary']['so_luong_ha']}): {prosody_plan['summary']['khuc_ha_giong']}", flush=True)
    
    # 2. Sinh âm thanh với kịch bản ngữ điệu tối ưu
    out_wav_path = OUT_DIR / f"{cid}_prosody_controlled.wav"
    audio_controlled, _ = synthesizer.clip_expressive(
        text=structured_script,
        voice_name=spk,
        emotion=emo,
        strength=1.0,
        gain=c["gain"],
        cfg_scale=c["cfg"],
        temperature=c["temperature"],
        use_contextual_punctuation=False,  # Đã được phân tích và cấu trúc chuẩn xác bởi analyzer!
        use_energy_envelope=True
    )
    sf.write(str(out_wav_path), audio_controlled, sr)
    print(f"-> Đã ghi tệp: {out_wav_path.name}", flush=True)
    
    # 3. Đánh giá chất lượng và so sánh với Vòng 2 trước đó
    res_controlled = evaluate_audio(out_wav_path, txt, emo)
    
    prev_wav_path = OUT_DIR / f"{cid}_round2_closed_loop_calibrated.wav"
    res_prev = evaluate_audio(prev_wav_path, txt, emo) if prev_wav_path.exists() else None
    
    comparison_results.append({
        "case_id": cid,
        "speaker": spk,
        "emotion": emo,
        "prosody_analysis": prosody_plan["summary"],
        "structured_script": structured_script,
        "previous_round2": res_prev,
        "prosody_controlled": res_controlled
    })
    
    print(f"   • [Trước] F0 Onset={res_prev['f0']['onset_f0']}Hz | Terminal={res_prev['f0']['terminal_f0']}Hz | Conf={res_prev['target_conf']}% | CER={res_prev['cer']}%")
    print(f"   • [Ngữ điệu kiểm soát] F0 Onset={res_controlled['f0']['onset_f0']}Hz | Terminal={res_controlled['f0']['terminal_f0']}Hz | Conf={res_controlled['target_conf']}% | CER={res_controlled['cer']}%")

report_json_path = OUT_DIR / "prosody_controlled_comparison_report.json"
report_json_path.write_text(json.dumps(comparison_results, ensure_ascii=False, indent=2), encoding="utf-8")
print("\n" + "=" * 80, flush=True)
print(f"HOÀN TẤT THỰC NGHIỆM! BÁO CÁO LƯU TẠI: {report_json_path}", flush=True)
print("=" * 80, flush=True)

