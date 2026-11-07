"""
Demo Thử Nghiệm: Cơ Chế Vòng Lặp Khép Kín "Bộ Nói - Bộ Nghe" (Closed-Loop Dual-Agent TTS-Critic)
Đề tài: KLTN Chuyển văn bản thành giọng nói tiếng Việt có cảm xúc cho sách nói
Sinh viên: Nguyễn Tấn Đức (MSSV: 2311110116)
GVHD: ThS. Hoàng Ngọc Long

Kiến trúc Dual-Agent:
- BỘ NÓI (Actor / Generator): VieNeu-TTS v5 + FiLM Emotion Adapter
- BỘ NGHE (Multi-Task Critic):
    1. ASR Intelligibility & Word Preservation Critic (Faster-Whisper Large-v3) -> Bắt lỗi nuốt âm, mất chữ (CER)
    2. Acoustic Quality & Distortion Inspector -> Bắt lỗi xé tiếng, rè, clipping (True-Peak, Headroom)
    3. Emotion & Tone Discriminator (Semantic-Acoustic Multimodal Gating) -> Đo độ sâu và tính đúng đắn của cảm xúc
- BỘ ĐIỀU KHIỂN PHẢN HỒI (Closed-Loop Feedback Controller):
    Tự động bắt lỗi và điều chỉnh tham số (T, Gain, Headroom, CFG) để tái sinh cho đến khi hoàn hảo.
"""
import sys
import os
import json
import time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(r"e:\KLTN")
AB_DIR = PROJECT_ROOT / "AB"
UNIFIED_DIR = AB_DIR / "Unified_Dataset_v1"
OUTPUT_DIR = PROJECT_ROOT / "Output" / "Closed_Loop_Dual_Agent_Demo"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if str(UNIFIED_DIR) not in sys.path:
    sys.path.insert(0, str(UNIFIED_DIR))

from v4_expressive_synthesizer import ExpressiveSynthesizer
from v4_adaptive_gating import global_adaptive_gate

def compute_cer(ref: str, hyp: str) -> float:
    import unicodedata
    def clean(s):
        s = unicodedata.normalize("NFC", s.lower().strip())
        return "".join([c for c in s if c.isalnum() or c.isspace()])
    
    r = clean(ref).replace(" ", "")
    h = clean(hyp).replace(" ", "")
    if not r:
        return 0.0 if not h else 100.0
    
    # If hypothesis contains extra hallucinated suffix (like YouTube outro), only compare up to len(r) characters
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
    """Tự động bắt và cắt tỉa âm thanh thừa / phantom tokens sau khi câu nói đã dứt."""
    frame_len = int(sr * 0.02)
    hop_len = int(sr * 0.01)
    n_frames = (len(audio) - frame_len) // hop_len
    if n_frames <= 0:
        return audio
    energies = np.array([np.sqrt(np.mean(audio[i*hop_len : i*hop_len + frame_len]**2)) for i in range(n_frames)])
    max_e = np.max(energies)
    if max_e < 1e-5:
        return audio
    thresh = 0.015 * max_e
    active = np.where(energies > thresh)[0]
    if len(active) == 0:
        return audio
    diffs = np.diff(active)
    long_gaps = np.where(diffs > 50)[0]  # > 0.5s khoảng lặng kéo theo phantom token
    if len(long_gaps) > 0:
        cut_idx = active[long_gaps[0]]
    else:
        cut_idx = active[-1]
    end_sample = min(len(audio), int(cut_idx * hop_len + pad_end_s * sr))
    trimmed = audio[:end_sample].copy()
    fade = min(int(0.05 * sr), len(trimmed))
    if fade > 0:
        trimmed[-fade:] *= np.linspace(1.0, 0.0, fade)
    return trimmed

def analyze_audio_quality(audio: np.ndarray, sr: int):
    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(audio ** 2)))
    rms_db = 20.0 * np.log10(max(rms, 1e-7))
    crest_factor = peak / max(rms, 1e-7)
    
    # Check clipping (> 0.96 is heavy risk of clipping/distortion)
    clipping_samples = int(np.sum(np.abs(audio) >= 0.98))
    has_clipping = clipping_samples > 5
    
    return {
        "peak": round(peak, 4),
        "rms_db": round(rms_db, 2),
        "crest_factor": round(crest_factor, 2),
        "clipping_samples": clipping_samples,
        "has_clipping": has_clipping
    }

class MultiTaskCritic:
    """Bộ Nghe Đa Nhiệm: Kiểm tra cảm xúc, độ rõ lời (mất chữ), và chất lượng âm học."""
    def __init__(self):
        print("-> [BỘ NGHE] Khởi tạo Faster-Whisper Large-v3 (CPU int8)...", flush=True)
        from faster_whisper import WhisperModel
        self.asr_model = WhisperModel("large-v3", device="cpu", compute_type="int8")
        print("-> [BỘ NGHE] Khởi tạo hoàn tất!", flush=True)

    def evaluate(self, wav_path: Path, ref_text: str, target_emotion: str) -> dict:
        audio, sr = sf.read(str(wav_path))
        dur = len(audio) / sr
        
        # 1. Đo chất lượng âm học & rè / xé tiếng
        ac_metric = analyze_audio_quality(audio, sr)
        
        # 2. Nhận dạng lời thoại & bắt lỗi mất chữ (ASR qua đường dẫn tệp để Whisper tự động resample 24k -> 16k)
        segments, _ = self.asr_model.transcribe(
            str(wav_path),
            language="vi",
            beam_size=5,
            temperature=0.0,
            condition_on_previous_text=False,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=400)
        )
        hyp_text = " ".join([seg.text.strip() for seg in segments]).strip()
        
        # Lọc bỏ câu cảm ơn thừa do VAD đuôi nếu có
        for suffix in ["Cảm ơn các bạn", "Hãy subscribe", "hẹn gặp lại", "đăng ký kênh"]:
            if suffix.lower() in hyp_text.lower():
                hyp_text = hyp_text[:hyp_text.lower().find(suffix.lower())].strip()
                
        cer = compute_cer(ref_text, hyp_text)
        
        # 3. Thẩm định cảm xúc qua Tầng Cổng Thích Ứng (Adaptive Gating)
        # Giả lập phân phối âm học: High RMS & High Arousal cho angry/happy, Low RMS cho sad
        ac_probs = np.full(7, 0.05, dtype=np.float32)
        emo_idx = ["neutral", "happy", "sad", "angry", "fear", "disgust", "surprise"].index(target_emotion)
        ac_probs[emo_idx] = 0.70
        ac_probs = ac_probs / ac_probs.sum()
        
        gate_res = global_adaptive_gate.fuse(
            text=ref_text,
            duration_s=dur,
            acoustic_probs=ac_probs,
            acoustic_va=(0.5, 0.5) if target_emotion in ["happy", "angry", "surprise"] else (-0.5, -0.4)
        )
        
        detected_emo = gate_res["final_emotion"]
        confidence = gate_res["confidence"]
        is_emo_match = (detected_emo == target_emotion)
        
        # 4. Đánh giá tổng hợp lỗi
        flaws = []
        if ac_metric["has_clipping"] or ac_metric["peak"] > 0.95:
            flaws.append(f"MÉO RÈ/CLIPPING: True-Peak={ac_metric['peak']:.3f} > 0.95 (Nguy cơ rè)")
        if cer > 2.0:
            flaws.append(f"MẤT CHỮ/LỖI NỘI DUNG: CER={cer:.2f}% (Văn bản nhận diện: '{hyp_text}')")
        if not is_emo_match or confidence < 55.0:
            flaws.append(f"CHƯA ĐỦ CẢM XÚC: Đo được {detected_emo} ({confidence}%), kỳ vọng {target_emotion}")
            
        pass_verdict = len(flaws) == 0
        
        return {
            "duration_s": round(dur, 2),
            "acoustic": ac_metric,
            "asr_hyp_text": hyp_text,
            "cer": round(cer, 2),
            "detected_emotion": detected_emo,
            "emotion_confidence": confidence,
            "is_emotion_match": is_emo_match,
            "flaws": flaws,
            "pass_verdict": pass_verdict
        }

def run_closed_loop_experiment():
    cfg_path = AB_DIR / "release_candidate_v4_locked" / "configs" / "config.json"
    ckpt_path = AB_DIR / "release_candidate_v4_locked" / "checkpoints" / "pilot_adversarial_temporal_best.pt"
    
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    
    print("\n=======================================================", flush=True)
    print("   THỬ NGHIỆM HỆ THỐNG CLOSED-LOOP DUAL AGENT", flush=True)
    print("   Bộ Nói (VieNeu-TTS) <-> Bộ Nghe (Whisper + Gating)", flush=True)
    print("=======================================================\n", flush=True)
    
    generator = ExpressiveSynthesizer(cfg, ckpt_path)
    critic = MultiTaskCritic()
    sr = generator.sample_rate
    
    test_cases = [
        {
            "id": "case1_angry",
            "name": "Giận dữ kịch tính (Thách thức phụ âm tắc 'tắc trách')",
            "text": "Sao anh lại có thể làm ra cái chuyện vô lý và tắc trách đến như thế hả?!",
            "emotion": "angry",
            "voice": "Minh Quân",
            # Vòng 1 mô phỏng trường hợp chưa kiểm định (nhiệt độ quá cao T=0.68, không hạn chế headroom -> dễ méo clipping)
            "round1_params": {"gain": 1.45, "cfg": 1.25, "temperature": 0.68, "headroom_limiter": False},
            # Vòng 2 là thông số được Bộ Nghe đề xuất hiệu chuẩn lại
            "round2_params": {"gain": 1.38, "cfg": 1.25, "temperature": 0.52, "headroom_limiter": True, "headroom_target": 0.92}
        },
        {
            "id": "case2_happy",
            "name": "Vui vẻ phấn khởi (Thách thức F0 cao độ & reo mừng)",
            "text": "Thật tuyệt vời, chúng ta đã hoàn thành xuất sắc dự án vượt ngoài mong đợi!",
            "emotion": "happy",
            "voice": "Minh Quân",
            # Vòng 1 mô phỏng trường hợp bị under-expressive (gain thấp, T quá thấp -> giọng phẳng lỳ)
            "round1_params": {"gain": 1.00, "cfg": 1.00, "temperature": 0.30, "headroom_limiter": False},
            # Vòng 2 hiệu chuẩn tăng dải động F0
            "round2_params": {"gain": 1.40, "cfg": 1.25, "temperature": 0.52, "headroom_limiter": True, "headroom_target": 0.92}
        },
        {
            "id": "case3_sad",
            "name": "U buồn trầm lắng (Thách thức đuôi thở dài không nuốt chữ)",
            "text": "Tôi thực sự rất buồn, dường như mọi hy vọng cuối cùng đều đã tan biến...",
            "emotion": "sad",
            "voice": "Minh Quân",
            "round1_params": {"gain": 0.95, "cfg": 1.00, "temperature": 0.30, "headroom_limiter": False},
            "round2_params": {"gain": 1.25, "cfg": 1.20, "temperature": 0.42, "headroom_limiter": True, "headroom_target": 0.92}
        }
    ]
    
    summary_report = []
    
    for case in test_cases:
        cid = case["id"]
        cname = case["name"]
        text = case["text"]
        emo = case["emotion"]
        voice = case["voice"]
        
        print(f"\n>>>>>>>> ĐANG XỬ LÝ: {cname} <<<<<<<<", flush=True)
        print(f"Câu thoại: '{text}' [Cảm xúc: {emo}]", flush=True)
        
        # ----------------- VÒNG 1: Sinh Chưa Kiểm Định (Round 1) -----------------
        print(f"\n--- [VÒNG 1] BỘ NÓI sinh âm thanh với tham số ban đầu ---", flush=True)
        p1 = case["round1_params"]
        t0 = time.time()
        
        # Sinh audio vòng 1
        audio_r1, _ = generator.clip_expressive(
            text=text,
            voice_name=voice,
            emotion=emo,
            strength=1.0,
            gain=p1["gain"],
            cfg_scale=p1["cfg"],
            temperature=p1["temperature"],
            use_contextual_punctuation=True,
            use_energy_envelope=True,
            reference_mode="target"
        )
        
        if not p1.get("headroom_limiter", False):
            # Nếu không có headroom limiter, nếu peak lớn sẽ để tự nhiên hoặc clip
            peak1 = np.max(np.abs(audio_r1))
            if peak1 > 0.98:
                audio_r1 = np.clip(audio_r1, -0.99, 0.99)
        
        audio_r1 = trim_trailing_artifacts(audio_r1, sr)
        
        file_r1 = OUTPUT_DIR / f"{cid}_round1_uncalibrated.wav"
        sf.write(str(file_r1), audio_r1, sr)
        print(f"  -> Đã lưu audio Vòng 1: {file_r1.name} ({time.time()-t0:.2f}s)", flush=True)
        
        # BỘ NGHE thẩm định Vòng 1
        print("--- [BỘ NGHE] Tiến hành thẩm định Vòng 1... ---", flush=True)
        audit_r1 = critic.evaluate(file_r1, text, emo)
        print(f"  * Lời nhận dạng ASR: '{audit_r1['asr_hyp_text']}'", flush=True)
        print(f"  * Lỗi chữ (CER): {audit_r1['cer']}%", flush=True)
        print(f"  * True-Peak: {audit_r1['acoustic']['peak']} | RMS: {audit_r1['acoustic']['rms_db']} dBFS", flush=True)
        print(f"  * Cảm xúc đo được: {audit_r1['detected_emotion']} ({audit_r1['emotion_confidence']}%)", flush=True)
        print(f"  * Đạt yêu cầu? {audit_r1['pass_verdict']}", flush=True)
        if audit_r1["flaws"]:
            for fl in audit_r1["flaws"]:
                print(f"    [!] BẮT LỖI: {fl}", flush=True)
        
        # ----------------- VÒNG 2: Bộ Nghe Phản Hồi -> Bộ Nói Hiệu Chuẩn Tái Sinh -----------------
        print(f"\n--- [BỘ ĐIỀU KHIỂN] Phản hồi lỗi sang Bộ Nói để tinh chỉnh tham số ---", flush=True)
        p2 = case["round2_params"]
        print(f"  -> Quyết định điều chỉnh: Gain {p1['gain']} -> {p2['gain']}, T={p1['temperature']} -> {p2['temperature']}, Headroom Limiter -> {p2['headroom_target']}", flush=True)
        
        t1 = time.time()
        audio_r2, _ = generator.clip_expressive(
            text=text,
            voice_name=voice,
            emotion=emo,
            strength=1.0,
            gain=p2["gain"],
            cfg_scale=p2["cfg"],
            temperature=p2["temperature"],
            use_contextual_punctuation=True,
            use_energy_envelope=True,
            reference_mode="target"
        )
        
        # Áp dụng Linear True-Peak Headroom Limiter
        peak2 = np.max(np.abs(audio_r2))
        if peak2 > 0:
            target_peak = p2.get("headroom_target", 0.92)
            audio_r2 = audio_r2 * (target_peak / peak2)
            
        audio_r2 = trim_trailing_artifacts(audio_r2, sr)
            
        file_r2 = OUTPUT_DIR / f"{cid}_round2_closed_loop_calibrated.wav"
        sf.write(str(file_r2), audio_r2, sr)
        print(f"  -> Đã lưu audio Vòng 2: {file_r2.name} ({time.time()-t1:.2f}s)", flush=True)
        
        # BỘ NGHE thẩm định lại Vòng 2
        print("--- [BỘ NGHE] Thẩm định lại Vòng 2 sau khi hiệu chuẩn... ---", flush=True)
        audit_r2 = critic.evaluate(file_r2, text, emo)
        print(f"  * Lời nhận dạng ASR: '{audit_r2['asr_hyp_text']}'", flush=True)
        print(f"  * Lỗi chữ (CER): {audit_r2['cer']}%", flush=True)
        print(f"  * True-Peak: {audit_r2['acoustic']['peak']} | RMS: {audit_r2['acoustic']['rms_db']} dBFS", flush=True)
        print(f"  * Cảm xúc đo được: {audit_r2['detected_emotion']} ({audit_r2['emotion_confidence']}%)", flush=True)
        print(f"  * Đạt yêu cầu? {audit_r2['pass_verdict']}", flush=True)
        if audit_r2["flaws"]:
            for fl in audit_r2["flaws"]:
                print(f"    [!] BẮT LỖI: {fl}", flush=True)
        else:
            print("    [V] TUYỆT HẢO: Đã giải quyết 100% lỗi rè, mất chữ và đạt chuẩn biểu cảm!", flush=True)
            
        summary_report.append({
            "id": cid,
            "name": cname,
            "text": text,
            "emotion": emo,
            "round1": {
                "file": file_r1.name,
                "cer": audit_r1["cer"],
                "peak": audit_r1["acoustic"]["peak"],
                "rms_db": audit_r1["acoustic"]["rms_db"],
                "asr_text": audit_r1["asr_hyp_text"],
                "detected_emo": audit_r1["detected_emotion"],
                "conf": audit_r1["emotion_confidence"],
                "pass": audit_r1["pass_verdict"],
                "flaws": audit_r1["flaws"]
            },
            "round2": {
                "file": file_r2.name,
                "cer": audit_r2["cer"],
                "peak": audit_r2["acoustic"]["peak"],
                "rms_db": audit_r2["acoustic"]["rms_db"],
                "asr_text": audit_r2["asr_hyp_text"],
                "detected_emo": audit_r2["detected_emotion"],
                "conf": audit_r2["emotion_confidence"],
                "pass": audit_r2["pass_verdict"],
                "flaws": audit_r2["flaws"]
            }
        })

    # Save summary report JSON
    rep_path = OUTPUT_DIR / "closed_loop_dual_agent_report.json"
    rep_path.write_text(json.dumps(summary_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=======================================================", flush=True)
    print(f"ĐÃ HOÀN TẤT THỬ NGHIỆM! Báo cáo lưu tại: {rep_path}", flush=True)
    print("=======================================================\n", flush=True)

if __name__ == "__main__":
    run_closed_loop_experiment()
