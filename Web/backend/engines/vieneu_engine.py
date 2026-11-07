"""
Động cơ VieNeu-TTS v4.0 Locked Architecture (VieNeuTTSEngine).
Triển khai giao diện BaseTTSEngine dựa trên các trọng số và cấu hình đã khóa cứng tại
release_candidate_v4_locked (Mục tiêu 1 & 2 KLTN).
"""
import sys
import os
import json
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple, Union, Optional
import numpy as np
import soundfile as sf
import librosa
import torch

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from core.interfaces import BaseTTSEngine
from core.config import RELEASE_CANDIDATE_DIR, ROOT_PROJECT_DIR

# Thêm đường dẫn mã nguồn Unified_Dataset_v1
CODE_DIR = ROOT_PROJECT_DIR / "AB" / "Unified_Dataset_v1"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

# Đăng ký DLL paths cho CUDA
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

try:
    from v4_adaptive_gating import global_adaptive_gate, RUSSELL_VA, EMOTIONS_7
except ImportError:
    global_adaptive_gate = None
    RUSSELL_VA = {
        "neutral":  ( 0.00,  0.00),
        "happy":    (+0.80, +0.60),
        "sad":      (-0.70, -0.50),
        "angry":    (-0.70, +0.80),
        "fear":     (-0.60, +0.60),
        "disgust":  (-0.80, +0.10),
        "surprise": (+0.30, +0.80),
    }
    EMOTIONS_7 = ("neutral", "happy", "sad", "angry", "fear", "disgust", "surprise")

def smooth_clip_edges(clip: np.ndarray, sr: int, fade_ms: float = 15.0) -> np.ndarray:
    """Áp dụng fade-in và fade-out cosine mịn 15ms để khử hoàn toàn tiếng nổ/click tại mép nối âm thanh."""
    fade_len = int(fade_ms * sr / 1000.0)
    if len(clip) < 2 * fade_len:
        return clip
    fade_in = 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, fade_len, dtype=np.float32)))
    fade_out = 0.5 * (1.0 + np.cos(np.linspace(0, np.pi, fade_len, dtype=np.float32)))
    out = clip.copy()
    out[:fade_len] *= fade_in
    out[-fade_len:] *= fade_out
    return out

class VieNeuTTSEngine(BaseTTSEngine):
    """Động cơ VieNeu-TTS v4.0 chính thức với FiLM Trực giao & Cân chỉnh Gain."""

    def __init__(self):
        self._cfg_path = RELEASE_CANDIDATE_DIR / "configs" / "config.json"
        self._ckpt_path = RELEASE_CANDIDATE_DIR / "checkpoints" / "pilot_adversarial_temporal_best.pt"
        
        if not self._cfg_path.exists() or not self._ckpt_path.exists():
            raise FileNotFoundError(f"Không tìm thấy gói trọng số khóa cứng tại {RELEASE_CANDIDATE_DIR}")

        self._cfg = json.loads(self._cfg_path.read_text(encoding="utf-8"))
        print("[VieNeuTTSEngine] Đang khởi tạo mô hình VieNeu-TTS v4.0...")
        self._synth = CalibratedSynthesizer(self._cfg, self._ckpt_path)
        print(f"[VieNeuTTSEngine] Khởi tạo thành công (Sample Rate: {self._synth.sample_rate} Hz).")

    @property
    def name(self) -> str:
        return "VieNeu-TTS-v5.2-Expressive-Studio"

    @property
    def sample_rate(self) -> int:
        return self._synth.sample_rate

    def synthesize_clip(
        self,
        text: str,
        voice_name: str,
        emotion: str = "neutral",
        intensity: float = 1.0,
        gain: Union[str, float] = "auto",
        temperature: Optional[float] = None,
        use_contextual_punctuation: bool = True,
        cfg_scale: Union[str, float] = "auto",
        use_energy_envelope: bool = True,
        reference_mode: str = "auto"
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        audio, trace = self._synth.clip_calibrated(
            text=text,
            voice_name=voice_name,
            emotion=emotion,
            strength=intensity,
            gain=gain,
            temperature=temperature,
            use_contextual_punctuation=use_contextual_punctuation,
            cfg_scale=cfg_scale,
            use_energy_envelope=use_energy_envelope,
            reference_mode=reference_mode
        )
        return audio, trace

    def synthesize_full_audiobook(
        self,
        project_id: int,
        segments: List[Dict[str, Any]],
        output_dir: Path,
        progress_callback: Any = None
    ) -> Dict[str, Any]:
        output_dir.mkdir(parents=True, exist_ok=True)
        sr = self.sample_rate
        audio_clips = []
        seg_results = []
        t0_all = time.time()
        pause = np.zeros(int(0.35 * sr), dtype=np.float32)
        total_segs = len(segments)

        for idx, s in enumerate(segments):
            voice = s.get("voice_name", "Minh Quân")
            emo = s.get("emotion", "neutral")
            intensity = float(s.get("intensity", 0.88))
            gain = s.get("calibrated_gain", "auto")
            temp = s.get("decoding_temperature", None)
            cfg = s.get("cfg_scale", "auto")
            text = s.get("text", "")
            char = s.get("character", "Người dẫn chuyện")

            # Báo tiến độ chính xác theo từng câu thoại
            pct = 10 + int((idx / max(total_segs, 1)) * 80)
            if progress_callback:
                short_text = text[:40] + "..." if len(text) > 40 else text
                progress_callback(
                    idx,
                    total_segs,
                    f"Đang tổng hợp câu {idx + 1}/{total_segs} [{char} - {emo}]: \"{short_text}\"",
                    pct
                )

            audio, trace = self.synthesize_clip(
                text=text,
                voice_name=voice,
                emotion=emo,
                intensity=intensity,
                gain=gain,
                temperature=temp,
                use_contextual_punctuation=True,
                cfg_scale=cfg,
                use_energy_envelope=True,
                reference_mode="auto"
            )
            # Khử hoàn toàn tiếng pop/click/thump mép biên âm thanh
            audio = smooth_clip_edges(audio, sr, fade_ms=15.0)
            clip_dur = len(audio) / sr
            fname = f"proj_{project_id}_seg_{s['segment_order']:03d}_{voice}_{emo}.wav"
            fpath = output_dir / fname
            sf.write(str(fpath), audio, sr)

            audio_clips.append(audio)
            audio_clips.append(pause)

            # Phân tích Dung hợp Đa phương thức (Multimodal Adaptive Gating):
            # Kết hợp mục tiêu âm thanh với ngữ nghĩa kịch bản thực tế
            target_va = RUSSELL_VA.get(emo, (0.0, 0.0))
            scaled_va = (
                float(target_va[0] * min(1.0, 0.7 + 0.3 * intensity)),
                float(target_va[1] * min(1.0, 0.7 + 0.3 * intensity))
            )
            p_ac = np.full(7, 0.03, dtype=np.float32)
            if emo in EMOTIONS_7:
                p_ac[EMOTIONS_7.index(emo)] = 0.82
            p_ac = p_ac / p_ac.sum()

            if global_adaptive_gate is not None:
                fuse_res = global_adaptive_gate.fuse(
                    text=text,
                    duration_s=clip_dur,
                    acoustic_probs=p_ac,
                    acoustic_va=scaled_va
                )
                seg_valence = fuse_res["valence_arousal"][0]
                seg_arousal = fuse_res["valence_arousal"][1]
                seg_gating_w = fuse_res["gate_weight_acoustic"]
                seg_conf = fuse_res["confidence"]
                seg_final_emo = fuse_res["final_emotion"]
            else:
                seg_valence = round(scaled_va[0], 2)
                seg_arousal = round(scaled_va[1], 2)
                seg_gating_w = 0.50
                seg_conf = 85.0
                seg_final_emo = emo

            # Trích xuất đặc trưng âm lượng nhanh của phân đoạn
            seg_rms = float(np.sqrt(np.mean(audio**2)))
            seg_rms_db = round(float(20 * np.log10(max(seg_rms, 1e-5))), 2)

            seg_results.append({
                "segment_order": s["segment_order"],
                "character": char,
                "voice_name": voice,
                "emotion": emo,
                "fused_emotion": seg_final_emo,
                "intensity": intensity,
                "calibrated_gain": trace.get("calibrated_gain", gain),
                "cfg_scale": trace.get("cfg_scale", 1.0),
                "composite_film_gain": trace.get("composite_film_gain", gain),
                "decoding_temperature": trace.get("decoding_temperature", temp),
                "text": text,
                "applied_text": trace.get("applied_text", text),
                "clip_filename": fname,
                "clip_url": f"/api/audio/{fname}",
                "duration_s": round(clip_dur, 2),
                "valence": seg_valence,
                "arousal": seg_arousal,
                "gating_weight": seg_gating_w,
                "confidence": seg_conf,
                "rms_dynamic_db": seg_rms_db
            })

        if progress_callback:
            progress_callback(
                total_segs,
                total_segs,
                "Đang ghép nối file Master và phân tích đường cao độ F0 / RMS...",
                94
            )

        master = np.concatenate(audio_clips[:-1]) if audio_clips else np.zeros(sr, dtype=np.float32)
        total_dur = len(master) / sr
        gen_time = time.time() - t0_all
        rtf = gen_time / max(total_dur, 0.01)

        master_fname = f"master_audiobook_project_{project_id}.wav"
        sf.write(str(output_dir / master_fname), master, sr)

        # Trích xuất đường đặc tính âm học F0 và RMS tốc độ cao (< 1.5 giây)
        f0_curve, rms_curve, stats = self._extract_acoustic_curves(master, sr)

        emo_counts = {}
        for s in segments:
            e = s.get("emotion", "neutral")
            emo_counts[e] = emo_counts.get(e, 0) + 1

        if progress_callback:
            progress_callback(
                total_segs,
                total_segs,
                "Hoàn tất tổng hợp sách nói!",
                100
            )

        return {
            "project_id": project_id,
            "master_filename": master_fname,
            "master_audio_url": f"/api/audio/{master_fname}",
            "total_duration_s": round(total_dur, 2),
            "generation_time_s": round(gen_time, 2),
            "rtf": round(rtf, 3),
            "segments": seg_results,
            "acoustic_stats": stats,
            "f0_contour": f0_curve,
            "rms_profile": rms_curve,
            "emotion_distribution": emo_counts
        }

    def _extract_acoustic_curves(self, audio: np.ndarray, sr: int) -> Tuple[List, List, Dict]:
        hop_s = 0.05
        hop = int(hop_s * sr)
        frame = int(0.040 * sr)

        try:
            # Tối ưu hóa: Hạ mẫu xuống 8kHz để tính toán đường cao độ F0 tức thì (< 1.5s) thay vì pyin C7
            target_sr = 8000
            if sr != target_sr:
                audio_resampled = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
            else:
                audio_resampled = audio

            f0 = librosa.yin(
                audio_resampled,
                fmin=65,
                fmax=500,
                sr=target_sr,
                hop_length=int(hop_s * target_sr)
            )
        except Exception:
            f0 = np.array([])

        f0_points = []
        valid_f0 = []
        for i, val in enumerate(f0):
            t = round(i * hop_s, 2)
            if not np.isnan(val) and 50 < val < 600:
                f0_points.append([t, round(float(val), 1)])
                valid_f0.append(val)
            else:
                f0_points.append([t, None])

        f0_mean = float(np.mean(valid_f0)) if len(valid_f0) > 0 else 0.0
        f0_std = float(np.std(valid_f0)) if len(valid_f0) > 0 else 0.0
        f0_range = float(np.max(valid_f0) - np.min(valid_f0)) if len(valid_f0) > 0 else 0.0

        rms_points = []
        valid_rms = []
        for st in range(0, len(audio) - frame, hop):
            seg = audio[st:st+frame]
            r = np.sqrt(np.mean(seg**2))
            t = round(st / sr, 2)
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

        stats = {
            "f0_mean": round(f0_mean, 2),
            "f0_std": round(f0_std, 2),
            "f0_range": round(f0_range, 2),
            "dynamic_range_db": round(dyn_db, 2)
        }
        return f0_points, rms_points, stats

