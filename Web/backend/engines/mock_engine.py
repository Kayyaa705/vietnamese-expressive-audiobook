"""
Động cơ Giả lập Kiểm thử Nhanh (Mock TTS Engine).
Cho phép kiểm thử toàn bộ giao diện Web, biểu đồ âm học và hàng đợi đệm RAM
ngay lập tức mà không cần GPU CUDA (thuận tiện cho việc phát triển giao diện hoặc demo máy nhẹ).
"""
import sys
import os
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple
import numpy as np
import soundfile as sf

from core.interfaces import BaseTTSEngine

class MockTTSEngine(BaseTTSEngine):
    """Mô hình TTS giả lập âm học mượt mà."""

    def __init__(self, sample_rate: int = 24000):
        self._sr = sample_rate

    @property
    def name(self) -> str:
        return "Mock-Audiobook-Engine (CPU Fast Prototyping)"

    @property
    def sample_rate(self) -> int:
        return self._sr

    def synthesize_clip(
        self,
        text: str,
        voice_name: str,
        emotion: str = "neutral",
        intensity: float = 1.0,
        gain: float = 1.0,
        temperature: float = 0.40,
        use_contextual_punctuation: bool = True
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        # Tạo âm thanh điều hòa êm dịu mô phỏng độ dài lời nói
        dur = max(1.5, min(8.0, len(text.split()) * 0.35))
        t = np.linspace(0, dur, int(dur * self._sr), endpoint=False, dtype=np.float32)
        
        # Tần số cơ bản thay đổi theo cảm xúc
        base_f0 = 145.0 if voice_name == "Minh Quân" else 225.0
        if emotion == "happy": base_f0 *= 1.2
        elif emotion == "sad": base_f0 *= 0.85
        elif emotion == "angry": base_f0 *= 1.3
        
        envelope = np.sin(np.pi * np.linspace(0, 1, len(t))) ** 0.5
        audio = 0.15 * envelope * (np.sin(2 * np.pi * base_f0 * t) + 0.3 * np.sin(4 * np.pi * base_f0 * t))
        
        trace = {
            "applied_text": text,
            "calibrated_gain": gain,
            "decoding_temperature": temperature,
            "archetype": "Mock Archetype"
        }
        return audio.astype(np.float32), trace

    def synthesize_full_audiobook(
        self,
        project_id: int,
        segments: List[Dict[str, Any]],
        output_dir: Path,
        progress_callback: Any = None
    ) -> Dict[str, Any]:
        output_dir.mkdir(parents=True, exist_ok=True)
        sr = self._sr
        clips = []
        seg_results = []
        t0 = time.time()
        pause = np.zeros(int(0.3 * sr), dtype=np.float32)

        for s in segments:
            audio, trace = self.synthesize_clip(
                text=s.get("text", ""),
                voice_name=s.get("voice_name", "Minh Quân"),
                emotion=s.get("emotion", "neutral"),
                intensity=float(s.get("intensity", 0.88)),
                gain=float(s.get("calibrated_gain", 1.0)),
                temperature=float(s.get("decoding_temperature", 0.40))
            )
            clip_dur = len(audio) / sr
            fname = f"proj_{project_id}_seg_{s['segment_order']:03d}_{s.get('voice_name','spk')}.wav"
            fpath = output_dir / fname
            sf.write(str(fpath), audio, sr)
            clips.append(audio)
            clips.append(pause)

            emo = s.get("emotion", "neutral")
            va_defaults = {
                "neutral": (0.0, 0.0),
                "happy": (0.8, 0.6),
                "sad": (-0.7, -0.5),
                "angry": (-0.7, 0.8),
                "fear": (-0.6, 0.6),
                "disgust": (-0.8, 0.1),
                "surprise": (0.3, 0.8)
            }
            v_val, a_val = va_defaults.get(emo, (0.0, 0.0))

            seg_results.append({
                "segment_order": s["segment_order"],
                "character": s.get("character", "Người dẫn chuyện"),
                "voice_name": s.get("voice_name", "Minh Quân"),
                "emotion": emo,
                "fused_emotion": emo,
                "intensity": float(s.get("intensity", 0.88)),
                "calibrated_gain": float(s.get("calibrated_gain", 1.0)),
                "decoding_temperature": float(s.get("decoding_temperature", 0.40)),
                "text": s.get("text", ""),
                "applied_text": trace.get("applied_text", s.get("text", "")),
                "clip_filename": fname,
                "clip_url": f"/api/audio/{fname}",
                "duration_s": round(clip_dur, 2),
                "valence": round(v_val, 2),
                "arousal": round(a_val, 2),
                "gating_weight": 0.50,
                "confidence": 88.0,
                "rms_dynamic_db": -18.5
            })

        master = np.concatenate(clips[:-1]) if clips else np.zeros(sr, dtype=np.float32)
        total_dur = len(master) / sr
        master_fname = f"master_audiobook_project_{project_id}.wav"
        sf.write(str(output_dir / master_fname), master, sr)

        # Mock F0 & RMS curves
        hop_s = 0.05
        n_points = int(total_dur / hop_s)
        f0_curve = [[round(i * hop_s, 2), round(150.0 + 30.0 * np.sin(i * 0.1), 1)] for i in range(n_points)]
        rms_curve = [[round(i * hop_s, 2), round(-20.0 + 6.0 * np.sin(i * 0.15), 1)] for i in range(n_points)]

        emo_counts = {}
        for s in segments:
            e = s.get("emotion", "neutral")
            emo_counts[e] = emo_counts.get(e, 0) + 1

        return {
            "project_id": project_id,
            "master_filename": master_fname,
            "master_audio_url": f"/api/audio/{master_fname}",
            "total_duration_s": round(total_dur, 2),
            "generation_time_s": round(time.time() - t0, 2),
            "rtf": round((time.time() - t0) / max(total_dur, 0.01), 3),
            "segments": seg_results,
            "acoustic_stats": {
                "f0_mean": 150.2, "f0_std": 22.4, "f0_range": 64.5, "dynamic_range_db": 42.1
            },
            "f0_contour": f0_curve,
            "rms_profile": rms_curve,
            "emotion_distribution": emo_counts
        }

