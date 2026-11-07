"""
Kịch bản Thực nghiệm So sánh 3 Chiều (3-Way Benchmark Comparison):
1. Mẫu A: Neutral Baseline (Không gắn Adapter)
2. Mẫu B: Adapter v4 Cũ (Gain tĩnh, không phân đoạn ngữ điệu, không energy envelope)
3. Mẫu C: Adapter v5.1 Cải tiến (Intonation-Guided Phrasing + Dynamic FiLM + Energy Envelope + True-Peak Limiter)

Thực hiện trên 2 giọng:
- Minh Quân (Nam): Giận dữ (Angry)
- Mai Anh (Nữ): Vui vẻ (Happy)
"""
import sys
import os
import json
from pathlib import Path
import soundfile as sf
import numpy as np

PROJECT_ROOT = Path(r"e:\KLTN")
AB_DIR = PROJECT_ROOT / "AB"
UNIFIED_DIR = AB_DIR / "Unified_Dataset_v1"
sys.path.append(str(UNIFIED_DIR))
sys.path.append(str(AB_DIR))

from v4_expressive_synthesizer import ExpressiveSynthesizer
from vietnamese_prosody_intonation_analyzer import VietnameseProsodyIntonationAnalyzer

CFG_PATH = AB_DIR / "release_candidate_v4_locked" / "configs" / "config.json"
CKPT_PATH = AB_DIR / "release_candidate_v4_locked" / "checkpoints" / "pilot_adversarial_temporal_best.pt"
OUT_DIR = PROJECT_ROOT / "Output" / "Adapter_V5_Intonation_Comparison"
OUT_DIR.mkdir(parents=True, exist_ok=True)

cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
synth = ExpressiveSynthesizer(cfg, CKPT_PATH)
analyzer = VietnameseProsodyIntonationAnalyzer()

test_cases = [
    {
        "id": "minh_quan_angry",
        "speaker": "Minh Quân",
        "emotion": "angry",
        "raw_text": "Sao anh lại có thể làm ra cái chuyện vô lý và tắc trách đến như thế hả?!",
        "gain": 1.40,
        "cfg": 1.30,
        "temp": 0.55
    },
    {
        "id": "mai_anh_happy",
        "speaker": "Mai Anh",
        "emotion": "happy",
        "raw_text": "Ôi tuyệt vời quá, dự án sách nói của chúng ta đã thành công rực rỡ rồi!",
        "gain": 1.40,
        "cfg": 1.25,
        "temp": 0.50
    }
]

def safe_limiter(audio: np.ndarray, max_peak: float = 0.90) -> np.ndarray:
    p = float(np.max(np.abs(audio)))
    if p > max_peak:
        return audio * (max_peak / p)
    return audio

def rms_db(audio: np.ndarray) -> float:
    rms = np.sqrt(np.mean(audio**2))
    return float(20 * np.log10(rms + 1e-9))

results = []

for tc in test_cases:
    cid = tc["id"]
    spk = tc["speaker"]
    emo = tc["emotion"]
    raw_txt = tc["raw_text"]
    
    print("\n" + "=" * 80)
    print(f"XỬ LÝ CA THỰC NGHIỆM: {spk} - {emo.upper()}")
    print("Văn bản gốc:", raw_txt)
    print("=" * 80)
    
    # Phân tích ngữ điệu lên/hạ giọng bằng Analyzer
    analysis = analyzer.analyze(raw_txt, emo)
    phrased_txt = analysis["structured_prosodic_script"]
    print("Kịch bản Ngữ điệu (Phrased):", phrased_txt)
    print("Tóm tắt phân tích F0:", analysis["summary"])
    
    # --------------------------------------------------------------------------
    # 1. MẪU A: BASELINE KHÔNG ADAPTER
    # --------------------------------------------------------------------------
    print("\n-> [1/3] Đang sinh Mẫu A (Baseline - Không Adapter)...")
    audio_a, _ = synth.clip_expressive(
        text=raw_txt,
        voice_name=spk,
        emotion="neutral",
        strength=0.0,
        gain=1.0,
        cfg_scale=1.0,
        temperature=0.40,
        use_contextual_punctuation=False,
        use_energy_envelope=False
    )
    audio_a = safe_limiter(audio_a)
    path_a = OUT_DIR / f"{cid}_A_neutral_baseline.wav"
    sf.write(str(path_a), audio_a.astype(np.float32), synth.sample_rate)
    res_a = {"file": path_a.name, "duration": len(audio_a)/synth.sample_rate, "peak": float(np.max(np.abs(audio_a))), "rms_db": rms_db(audio_a)}
    print(f"   Đã lưu: {path_a.name} ({res_a['duration']:.2f}s, Peak: {res_a['peak']:.3f}, RMS: {res_a['rms_db']:.1f} dB)")

    # --------------------------------------------------------------------------
    # 2. MẪU B: ADAPTER V4 CŨ (Gain tĩnh, không ngữ điệu, không envelope)
    # --------------------------------------------------------------------------
    print("\n-> [2/3] Đang sinh Mẫu B (Adapter v4 Cũ - Tĩnh)...")
    audio_b, _ = synth.clip_expressive(
        text=raw_txt,
        voice_name=spk,
        emotion=emo,
        strength=1.0,
        gain=1.35,
        cfg_scale=1.20,
        temperature=0.45,
        use_contextual_punctuation=False,
        use_energy_envelope=False
    )
    audio_b = safe_limiter(audio_b)
    path_b = OUT_DIR / f"{cid}_B_adapter_v4_static.wav"
    sf.write(str(path_b), audio_b.astype(np.float32), synth.sample_rate)
    res_b = {"file": path_b.name, "duration": len(audio_b)/synth.sample_rate, "peak": float(np.max(np.abs(audio_b))), "rms_db": rms_db(audio_b)}
    print(f"   Đã lưu: {path_b.name} ({res_b['duration']:.2f}s, Peak: {res_b['peak']:.3f}, RMS: {res_b['rms_db']:.1f} dB)")

    # --------------------------------------------------------------------------
    # 3. MẪU C: ADAPTER V5.1 CẢI TIẾN (Intonation Phrasing + Dynamic FiLM + Energy Envelope)
    # --------------------------------------------------------------------------
    print("\n-> [3/3] Đang sinh Mẫu C (Adapter v5.1 Cải tiến Mới)...")
    audio_c, _ = synth.clip_expressive(
        text=phrased_txt,
        voice_name=spk,
        emotion=emo,
        strength=1.0,
        gain=tc["gain"],
        cfg_scale=tc["cfg"],
        temperature=tc["temp"],
        use_contextual_punctuation=False, # Đã dùng phrased_txt chuẩn từ analyzer
        use_energy_envelope=True           # Bật tạo hình năng lượng âm học biểu cảm
    )
    audio_c = safe_limiter(audio_c)
    path_c = OUT_DIR / f"{cid}_C_adapter_v5p1_intonation_dynamic.wav"
    sf.write(str(path_c), audio_c.astype(np.float32), synth.sample_rate)
    res_c = {"file": path_c.name, "duration": len(audio_c)/synth.sample_rate, "peak": float(np.max(np.abs(audio_c))), "rms_db": rms_db(audio_c)}
    print(f"   Đã lưu: {path_c.name} ({res_c['duration']:.2f}s, Peak: {res_c['peak']:.3f}, RMS: {res_c['rms_db']:.1f} dB)")
    
    results.append({
        "case": tc,
        "phrased_text": phrased_txt,
        "sample_A": res_a,
        "sample_B": res_b,
        "sample_C": res_c
    })

report_path = OUT_DIR / "comparison_report.json"
report_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
print("\n" + "=" * 80)
print(f"HOÀN TẤT THỰC NGHIỆM! Báo cáo kết xuất tại: {report_path.name}")
print("=" * 80)

