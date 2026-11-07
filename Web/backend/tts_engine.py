"""
Động cơ Tổng hợp Âm thanh & Phân tích Ngữ cảnh Sách nói (Audiobook TTS & Acoustic Engine).
Tích hợp trực tiếp từ gói trọng số khóa cứng: release_candidate_v4_locked.
Cung cấp:
1. Phân tích kịch bản thành các câu phân đoạn (Segments) kèm cảm xúc và nhịp điệu.
2. Tổng hợp giọng nói biểu cảm đa nhân vật theo thời gian thực.
3. Trích xuất dữ liệu âm học chuỗi thời gian (F0 Pitch Contour, RMS Profile) phục vụ biểu đồ tương tác.
"""
import sys
import os
import re
import json
import time
from pathlib import Path
from typing import List, Dict, Any, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Đăng ký DLL paths cho Windows
conda_bin = r"C:\Users\TAN DUC\anaconda3\Library\bin"
if os.path.exists(conda_bin):
    try:
        os.add_dll_directory(conda_bin)
    except Exception:
        pass

import numpy as np
import soundfile as sf
import librosa
import torch

ROOT_DIR = Path(r"e:\KLTN\AB")
RELEASE_DIR = ROOT_DIR / "release_candidate_v4_locked"
CODE_DIR = ROOT_DIR / "Unified_Dataset_v1"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

# Kích hoạt CUDA DLLs cho PyTorch
torch_lib = os.path.join(os.path.dirname(torch.__file__), 'lib')
if os.path.exists(torch_lib):
    try:
        os.add_dll_directory(torch_lib)
    except Exception:
        pass

# Kích hoạt tăng tốc phần cứng NVIDIA Ampere Tensor Cores (RTX 2050)
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

from v4_calibrated_inference import CalibratedSynthesizer
from dynamic_buffer import global_memory_manager

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# Cache mô hình để không phải nạp lại mỗi request
_GLOBAL_SYNTHESIZER = None

def get_synthesizer() -> CalibratedSynthesizer:
    global _GLOBAL_SYNTHESIZER
    if _GLOBAL_SYNTHESIZER is None:
        cfg_path = RELEASE_DIR / "configs" / "config.json"
        ckpt_path = RELEASE_DIR / "checkpoints" / "pilot_adversarial_temporal_best.pt"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        print("[TTS Engine] Đang nạp mô hình VieNeu-TTS từ gói khóa cứng...")
        _GLOBAL_SYNTHESIZER = CalibratedSynthesizer(cfg, ckpt_path)
        print("[TTS Engine] Nạp mô hình hoàn tất.")
    return _GLOBAL_SYNTHESIZER

def split_text_into_dialogue_units(text: str) -> List[Dict[str, Any]]:
    """Phân tách văn bản thô thành các đơn vị câu/thoại kèm gán vai tự động."""
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    segments = []
    seg_idx = 0

    # Từ khóa nhận diện cảm xúc nhanh bằng lexicon ngữ nghĩa
    EMO_KEYWORDS = {
        "happy": ["tuyệt vời", "vui", "hạnh phúc", "sung sướng", "cười", "reo", "hân hoan", "thích thú"],
        "sad": ["buồn", "đau lòng", "cay đắng", "khóc", "nước mắt", "tiếc nuối", "ngậm ngùi", "ân hận"],
        "angry": ["giận", "tức", "căm", "khốn khiếp", "câm miệng", "bỉ ổi", "quát", "gắt", "đập"],
        "fear": ["sợ", "cứu tôi", "hoảng", "kinh hãi", "run", "tối mịt", "nín thở", "chạy trốn"],
        "disgust": ["kinh tởm", "tởm", "eo ôi", "bẩn thỉu", "hèn hạ", "ghê", "nhổ"],
        "surprise": ["hả", "sao", "thật không", "bất ngờ", "kinh ngạc", "không thể tin", "sao lại"]
    }

    for line in lines:
        # 1. Kiểm tra xem dòng có định dạng vai thoại không: "Tên nhân vật: Lời thoại" hoặc "- Lời thoại"
        character = "Người dẫn chuyện"
        voice_name = "Minh Quân"
        clean_line = line

        colon_match = re.match(r"^([^:]{2,25})\s*:\s*(.+)$", line)
        dash_match = re.match(r"^[-–—]\s*(.+)$", line)

        if colon_match:
            cand_char = colon_match.group(1).strip()
            # Nếu tên nhân vật không phải là câu văn quá dài
            if len(cand_char.split()) <= 4:
                character = cand_char
                clean_line = colon_match.group(2).strip()
        elif dash_match:
            clean_line = dash_match.group(1).strip()
            character = "Nhân vật đối thoại"

        # Tự động gán giọng theo nhân vật
        char_lower = character.lower()
        if any(w in char_lower for w in ["nữ", "cô", "bà", "mẹ", "chị", "em gái", "mai anh", "thị"]):
            voice_name = "Mai Anh"
        else:
            voice_name = "Minh Quân"

        # 2. Tách nhỏ các câu nếu đoạn quá dài (> 120 ký tự)
        sentences = re.split(r"(?<=[.!?…])\s+", clean_line)
        for s in sentences:
            s = s.strip()
            if not s:
                continue

            # Đoán cảm xúc dựa trên từ vựng và dấu câu
            detected_emo = "neutral"
            s_lower = s.lower()
            
            for emo, kw_list in EMO_KEYWORDS.items():
                if any(kw in s_lower for kw in kw_list):
                    detected_emo = emo
                    break

            if detected_emo == "neutral":
                if s.endswith("?!") or s.endswith("?"):
                    detected_emo = "surprise"
                elif s.endswith("!"):
                    detected_emo = "angry" if any(w in s_lower for w in ["đồ", "mày", "ngươi", "sao"]) else "happy"
                elif s.endswith("...") or s.endswith("…"):
                    detected_emo = "sad"

            intensity = 0.0 if detected_emo == "neutral" else 0.88
            
            segments.append({
                "segment_order": seg_idx,
                "character": character,
                "voice_name": voice_name,
                "archetype": "Melodic Mezzo / Soprano" if voice_name == "Mai Anh" else "Resonant Tenor",
                "emotion": detected_emo,
                "intensity": intensity,
                "calibrated_gain": 1.0 if detected_emo == "neutral" else (1.40 if detected_emo in ["happy", "angry"] else 1.35),
                "decoding_temperature": 0.40 if detected_emo == "neutral" else 0.48,
                "text": s,
                "applied_text": s
            })
            seg_idx += 1

    return segments

def extract_pitch_and_energy_curves(audio: np.ndarray, sr: int) -> Tuple[List[List[float]], List[List[float]], Dict[str, float]]:
    """Trích xuất F0 contour và RMS profile dưới dạng chuỗi thời gian cho đồ thị."""
    if len(audio.shape) > 1:
        audio = np.mean(audio, axis=1)
    audio = audio.astype(np.float32)
    duration = len(audio) / sr

    # Bước nhảy 50ms cho đồ thị mượt mà
    hop_s = 0.05
    hop = int(hop_s * sr)
    frame = int(0.040 * sr)

    # 1. Trích xuất F0 qua pyin
    try:
        f0, _, _ = librosa.pyin(
            audio,
            fmin=librosa.note_to_hz('C2'),
            fmax=librosa.note_to_hz('C7'),
            sr=sr,
            hop_length=hop
        )
    except Exception:
        f0 = np.array([])

    f0_points = []
    valid_f0 = []
    for i, val in enumerate(f0):
        t = round(i * hop_s, 2)
        if not np.isnan(val) and val > 50:
            f0_points.append([t, round(float(val), 1)])
            valid_f0.append(val)
        else:
            f0_points.append([t, None]) # Khoảng lặng

    f0_mean = float(np.mean(valid_f0)) if len(valid_f0) > 0 else 0.0
    f0_std = float(np.std(valid_f0)) if len(valid_f0) > 0 else 0.0
    f0_range = float(np.max(valid_f0) - np.min(valid_f0)) if len(valid_f0) > 0 else 0.0

    # 2. Trích xuất RMS Energy Curve
    rms_points = []
    valid_rms = []
    for st in range(0, len(audio) - frame, hop):
        seg = audio[st:st+frame]
        r = np.sqrt(np.mean(seg**2))
        t = round((st / sr), 2)
        db = float(20 * np.log10(max(r, 1e-5)))
        rms_points.append([t, round(db, 1)])
        if r > 1e-4:
            valid_rms.append(r)

    if len(valid_rms) > 10:
        p95 = np.percentile(valid_rms, 95)
        p05 = np.percentile(valid_rms, 5)
        dyn_db = float(20 * np.log10(p95 / max(p05, 1e-6)))
    else:
        dyn_db = 0.0

    # 3. Tính Pitch Depth (Octaves) & Acoustic Expressiveness Score (AES 0-100)
    if len(valid_f0) > 10:
        f0_min = float(np.percentile(valid_f0, 5))
        f0_max = float(np.percentile(valid_f0, 95))
        pitch_depth_oct = float(np.log2(max(f0_max, 1.0) / max(f0_min, 1.0)))
    else:
        pitch_depth_oct = 0.5

    aes = float(np.clip(
        pitch_depth_oct * 40.0 +
        (f0_std / 35.0) * 35.0 +
        (dyn_db / 20.0) * 25.0,
        0.0, 100.0
    ))

    stats = {
        "f0_mean": round(f0_mean, 2),
        "f0_std": round(f0_std, 2),
        "f0_range": round(f0_range, 2),
        "pitch_depth_octaves": round(pitch_depth_oct, 2),
        "dynamic_range_db": round(dyn_db, 2),
        "acoustic_expressiveness_score": round(aes, 1)
    }

    return f0_points, rms_points, stats

def synthesize_audiobook_job(project_id: int, segments: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Tổng hợp toàn bộ các phân đoạn sách nói và ghép nối master wav."""
    synth = get_synthesizer()
    sr = synth.sample_rate

    audio_clips = []
    seg_results = []
    t_start_all = time.time()
    pause_samples = np.zeros(int(0.35 * sr), dtype=np.float32)

    mem_status = global_memory_manager.get_memory_status()
    print(f"[TTS Engine] Kích hoạt Hàng đợi trượt RAM Động (Buffer Window K={mem_status.optimal_window_size}, Chừa an toàn={mem_status.safety_margin_gb}GB)...")

    for packet in global_memory_manager.sliding_window_stream(segments):
        seg = packet["item"]
        idx = packet["index"]
        voice = seg.get("voice_name", "Minh Quân")
        emo = seg.get("emotion", "neutral")
        gain = float(seg.get("calibrated_gain", 1.0))
        intensity = float(seg.get("intensity", 0.88))
        temp = float(seg.get("decoding_temperature", 0.40))
        text = seg.get("text", "")

        t0 = time.time()
        audio, trace = synth.clip_calibrated(
            text,
            voice_name=voice,
            emotion=emo,
            strength=intensity,
            gain=gain,
            temperature=temp,
            use_contextual_punctuation=True
        )
        clip_dur = len(audio) / sr
        t_gen = time.time() - t0

        clip_name = f"proj_{project_id}_seg_{seg['segment_order']:03d}_{voice}_{emo}.wav"
        clip_path = OUTPUTS_DIR / clip_name
        sf.write(str(clip_path), audio, sr)

        audio_clips.append(audio)
        audio_clips.append(pause_samples)

        seg_results.append({
            "segment_order": seg["segment_order"],
            "character": seg.get("character", "Người dẫn chuyện"),
            "voice_name": voice,
            "emotion": emo,
            "intensity": intensity,
            "calibrated_gain": gain,
            "decoding_temperature": temp,
            "text": text,
            "applied_text": trace.get("applied_text", text),
            "clip_filename": clip_name,
            "clip_url": f"/api/audio/{clip_name}",
            "duration_s": round(clip_dur, 2)
        })

    # Ghép nối toàn bộ audio clips
    if audio_clips:
        master_audio = np.concatenate(audio_clips[:-1]) # bỏ pause cuối
    else:
        master_audio = np.zeros(sr, dtype=np.float32)

    total_dur = len(master_audio) / sr
    total_gen_time = time.time() - t_start_all
    rtf = total_gen_time / max(total_dur, 0.01)

    master_filename = f"master_audiobook_project_{project_id}.wav"
    master_path = OUTPUTS_DIR / master_filename
    sf.write(str(master_path), master_audio, sr)

    # Trích xuất đường cong F0 & RMS phục vụ biểu đồ tương tác
    f0_curve, rms_curve, acoustic_stats = extract_pitch_and_energy_curves(master_audio, sr)

    # Thống kê phân bố cảm xúc
    emo_counts = {}
    for seg in segments:
        e = seg.get("emotion", "neutral")
        emo_counts[e] = emo_counts.get(e, 0) + 1

    return {
        "project_id": project_id,
        "master_filename": master_filename,
        "master_audio_url": f"/api/audio/{master_filename}",
        "total_duration_s": round(total_dur, 2),
        "generation_time_s": round(total_gen_time, 2),
        "rtf": round(rtf, 3),
        "segments": seg_results,
        "acoustic_stats": acoustic_stats,
        "f0_contour": f0_curve,
        "rms_profile": rms_curve,
        "emotion_distribution": emo_counts
    }

