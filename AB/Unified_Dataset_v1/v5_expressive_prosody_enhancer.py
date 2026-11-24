"""
Module Tăng cường Âm điệu Biểu cảm Động & Tạo hình Phổ Sinh lý học (v5.2 Comprehensive Expressive Prosody Engine).
Tác giả: Nguyễn Tấn Đức (MSSV 2311110116) - KLTN HIU 2026-2027.

Kiến trúc đột phá 5 lớp (5-Layer Theatrical Prosody Architecture):
1. Dynamic F0 Pitch Macro-Intonation: Mở rộng dải cao độ F0 theo sinh lý học cảm xúc (Pitch Expansion).
2. Temporal Declination & Attack Dynamics: Tạo hình xung lực mở đầu (attack) và đường dốc suy giảm ngữ điệu cuối câu (focal declination).
3. Multi-band Physiological Formant Resonance: Tạo hình cộng hưởng thanh quản, vòm họng và miệng cười (Smiling acoustic effect & Pharyngeal constriction) cho toàn bộ 7 cảm xúc chuẩn quốc tế.
4. Nonlinear Glottal Drive & Breathiness Injection: Thêm độ gằn gai góc (vocal fry) cho Tức giận / Ghê tởm, và hơi thở thổn thức cho Buồn bã / Sợ hãi.
5. Linear Headroom Limiter 0.92: Đảm bảo biên độ cực đại an toàn, triệt tiêu méo biên độ (clipping).
"""

from __future__ import annotations

import math
import re
from typing import Dict, Any, Tuple, Optional
import numpy as np
import torch
import torchaudio.functional as AF


class ExpressiveProsodyEnhancer:
    """Bộ tăng cường biểu cảm âm học và ngữ điệu sinh lý học 7 cảm xúc đa tầng."""

    def __init__(self, sample_rate: int = 24000):
        self.sr = sample_rate

        # Warm-up fast pitch shift kernel so inference is sub-millisecond
        try:
            _dummy = torch.zeros(1, 2048, dtype=torch.float32)
            _ = AF.pitch_shift(_dummy, self.sr, n_steps=1.0, n_fft=1024, hop_length=256)
        except Exception:
            pass
        self.spectral_profiles = {
            "angry": {
                "pitch_shift_semitones": 2.0,   # Tăng cao độ dồn dập
                "presence_center_hz": 3200.0,
                "presence_q": 1.2,
                "presence_gain_db": 3.6,        # Actor's Ringing Formant đanh thép
                "bass_center_hz": 160.0,
                "bass_gain_db": -1.5,           # Gọn trầm chống ù
                "attack_boost": 1.30,           # Kích nổ xung âm đầu câu
                "attack_ms": 120.0,
                "declination_slope": 0.0,
                "glottal_drive": 0.05,          # Độ gằn méo thanh môn phi tuyến
                "breathiness_db": -99.0,        # Không có hơi thở yếu đuối
                "tremor_rate_hz": 0.0,
                "tremor_depth": 0.0,
                "description": "Gia tăng độ đanh thép, áp lực thanh môn và độ dứt khoát"
            },
            "happy": {
                "pitch_shift_semitones": 2.4,   # Cao độ tươi vui bay bổng
                "presence_center_hz": 2500.0,
                "presence_q": 1.0,
                "presence_gain_db": 2.8,        # Tươi sáng rạng rỡ (Smiling Formant Shift)
                "bass_center_hz": 200.0,
                "bass_gain_db": 0.8,
                "attack_boost": 1.15,
                "attack_ms": 80.0,
                "declination_slope": 0.0,
                "glottal_drive": 0.0,
                "breathiness_db": -99.0,
                "tremor_rate_hz": 0.0,
                "tremor_depth": 0.0,
                "description": "Nâng cao hài âm tươi sáng, độ mở khóe môi rạng rỡ"
            },
            "sad": {
                "pitch_shift_semitones": -2.4,  # Trầm buồn buông xuôi
                "presence_center_hz": 3400.0,
                "presence_q": 0.9,
                "presence_gain_db": -3.8,       # Cắt dải cao mềm mại (Roll-off)
                "bass_center_hz": 160.0,
                "bass_gain_db": 2.4,            # Ấm ngực nghẹn ngào
                "attack_boost": 0.85,           # Mở đầu chậm rãi yếu ớt
                "attack_ms": 250.0,
                "declination_slope": -0.28,     # Suy giảm năng lượng đuôi câu (Focal Declination)
                "glottal_drive": 0.0,
                "breathiness_db": -38.0,        # Hơi thở thổn thức
                "tremor_rate_hz": 3.2,          # Nấc nghẹn nhẹ
                "tremor_depth": 0.005,
                "description": "Nghẹn ngào, trầm tối, suy giảm năng lượng đuôi câu"
            },
            "fear": {
                "pitch_shift_semitones": 1.4,   # Cao độ thảng thốt
                "presence_center_hz": 2800.0,
                "presence_q": 1.3,
                "presence_gain_db": 2.2,
                "bass_center_hz": 150.0,
                "bass_gain_db": -1.0,
                "attack_boost": 1.10,
                "attack_ms": 60.0,
                "declination_slope": 0.0,
                "glottal_drive": 0.0,
                "breathiness_db": -36.0,        # Tiếng thở dốc hoảng loạn
                "tremor_rate_hz": 5.8,          # Vi chấn động sinh lý 5.8 Hz
                "tremor_depth": 0.012,
                "description": "Run rẩy, dồn dập, bất an và hồi hộp"
            },
            "surprise": {
                "pitch_shift_semitones": 3.2,   # Cao độ vút cao kinh ngạc
                "presence_center_hz": 2700.0,
                "presence_q": 1.1,
                "presence_gain_db": 3.2,
                "bass_center_hz": 220.0,
                "bass_gain_db": 0.5,
                "attack_boost": 1.25,
                "attack_ms": 50.0,
                "declination_slope": 0.15,      # Đẩy mạnh năng lượng đuôi câu (nghi vấn)
                "glottal_drive": 0.0,
                "breathiness_db": -99.0,
                "tremor_rate_hz": 0.0,
                "tremor_depth": 0.0,
                "description": "Năng lượng bùng nổ, cao độ vút lên bất ngờ"
            },
            "disgust": {
                "pitch_shift_semitones": -2.0,  # Hạ giọng khinh khi
                "presence_center_hz": 750.0,    # Co thắt vùng hầu họng (Pharyngeal constriction)
                "presence_q": 1.6,
                "presence_gain_db": 3.0,        # Tạo chất giọng đục ở cổ họng
                "bass_center_hz": 180.0,
                "bass_gain_db": 1.2,
                "attack_boost": 0.90,
                "attack_ms": 180.0,
                "declination_slope": -0.15,
                "glottal_drive": 0.04,          # Rè hạt cổ khinh miệt (Vocal Fry)
                "breathiness_db": -99.0,
                "tremor_rate_hz": 0.0,
                "tremor_depth": 0.0,
                "description": "Khinh miệt, co thắt hầu họng, rè hạt cổ"
            },
            "neutral": {
                "pitch_shift_semitones": 0.0,
                "presence_center_hz": 1000.0,
                "presence_q": 1.0,
                "presence_gain_db": 0.0,
                "bass_center_hz": 150.0,
                "bass_gain_db": 0.0,
                "attack_boost": 1.0,
                "attack_ms": 50.0,
                "declination_slope": 0.0,
                "glottal_drive": 0.0,
                "breathiness_db": -99.0,
                "tremor_rate_hz": 0.0,
                "tremor_depth": 0.0,
                "description": "Chuẩn mực, tự nhiên, cân bằng âm học"
            }
        }

    def _apply_parametric_eq(
        self,
        audio: np.ndarray,
        center_freq: float,
        gain_db: float,
        q: float = 1.0
    ) -> np.ndarray:
        """Bộ lọc tham số sinh lý học (Peaking/Bell Filter) 2nd order biquad qua torchaudio (C++/CUDA)."""
        if abs(gain_db) < 0.05 or len(audio) == 0:
            return audio

        try:
            tx = torch.from_numpy(audio.copy()).unsqueeze(0)
            out_tx = AF.equalizer_biquad(tx, self.sr, center_freq=float(center_freq), gain=float(gain_db), Q=float(q))
            return out_tx.squeeze(0).cpu().numpy().astype(np.float32)
        except Exception:
            return audio

    def _apply_pitch_expansion(self, audio: np.ndarray, shift_semitones: float) -> Tuple[np.ndarray, bool]:
        """Điều biến dịch chuyển cao độ bằng Torchaudio phase vocoder."""
        if abs(shift_semitones) < 0.05 or len(audio) == 0:
            return audio, False

        try:
            tx = torch.from_numpy(audio.copy()).unsqueeze(0)
            shifted_tx = AF.pitch_shift(tx, self.sr, n_steps=float(shift_semitones), n_fft=1024, hop_length=256)
            return shifted_tx.squeeze(0).cpu().numpy().astype(np.float32), True
        except Exception:
            return audio, False

    def _apply_vocal_tremor(self, audio: np.ndarray, rate_hz: float, depth: float) -> np.ndarray:
        """Mô phỏng vi chấn động dây thanh quản (Micro-Pitch/Amplitude Tremor) khi hoảng loạn hoặc nghẹn ngào."""
        if rate_hz <= 0.1 or depth <= 0.0001:
            return audio

        t = np.arange(len(audio), dtype=np.float32) / self.sr
        mod_envelope = 1.0 + depth * np.sin(2.0 * np.pi * rate_hz * t)
        return audio * mod_envelope

    def _apply_temporal_dynamics(
        self,
        audio: np.ndarray,
        attack_boost: float,
        attack_ms: float,
        declination_slope: float
    ) -> np.ndarray:
        """Tạo hình đường bao xung lực tấn công đầu câu và suy giảm năng lượng cuối câu."""
        n = len(audio)
        if n == 0:
            return audio

        envelope = np.ones(n, dtype=np.float32)

        # 1. Attack shaping
        attack_samples = int(min(n * 0.3, (attack_ms / 1000.0) * self.sr))
        if attack_samples > 10 and abs(attack_boost - 1.0) > 0.02:
            t_att = np.linspace(0.0, 1.0, attack_samples, dtype=np.float32)
            # Attack boost curve decays back to 1.0
            curve = 1.0 + (attack_boost - 1.0) * np.exp(-3.0 * t_att)
            envelope[:attack_samples] *= curve

        # 2. Focal declination (đuôi câu)
        if abs(declination_slope) > 0.02 and n > int(self.sr * 0.5):
            tail_samples = int(n * 0.35)
            t_tail = np.linspace(0.0, 1.0, tail_samples, dtype=np.float32)
            tail_curve = 1.0 + declination_slope * (t_tail ** 1.5)
            envelope[-tail_samples:] *= tail_curve

        return audio * envelope

    def _apply_glottal_drive(self, audio: np.ndarray, drive_amount: float) -> np.ndarray:
        """Gằn thanh môn phi tuyến tính (Odd Harmonic Saturation) tạo độ đanh thép, gai góc."""
        if drive_amount <= 0.005:
            return audio

        # Cubic soft-saturation: y = x - drive * tanh(2.5 * x)
        driven = audio - drive_amount * np.tanh(2.5 * audio)
        return driven.astype(np.float32)

    def _apply_breathiness(self, audio: np.ndarray, breath_db: float, seed: int = 42) -> np.ndarray:
        """Bổ sung dải nhiễu hơi thở mô phỏng (Micro Breathiness) có cố định seed tái lập."""
        if breath_db <= -60.0 or len(audio) == 0:
            return audio

        n = len(audio)
        rng = np.random.RandomState(seed)
        noise = rng.randn(n).astype(np.float32)
        # Bandpass noise 1800 - 3800 Hz
        b_noise = self._apply_parametric_eq(noise, center_freq=2800.0, gain_db=6.0, q=1.5)
        noise_gain = 10.0 ** (breath_db / 20.0)

        # Modulate by envelope of speech so noise only occurs when speaking
        envelope = np.abs(audio)
        envelope = np.convolve(envelope, np.ones(512) / 512, mode="same")
        return audio + b_noise * envelope * noise_gain

    def enhance_audio(
        self,
        audio: np.ndarray,
        emotion: str,
        intensity: float = 1.0,
        enable_pitch_shift: bool = False,      # Mốc M2: Tắt hoàn toàn phase vocoder để bảo toàn 100% âm sắc tự nhiên
        enable_spectral_shaping: bool = True,
        enable_temporal_dynamics: bool = True,
        enable_glottal_drive: bool = False,    # Mốc M2: Tắt bão hòa phi tuyến khử hoàn toàn méo tiếng
        enable_breathiness: bool = False,
        enable_tremor: bool = False,
        max_peak: float = 0.92,
        seed: int = 42
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Nâng cao độ tương phản âm học của sóng âm qua 5 nhóm thao tác DSP chẩn đoán.
        Trả về: (audio_enhanced, trace_info)
        """
        emo = emotion.lower()
        if emo not in self.spectral_profiles or emo == "neutral" or len(audio) == 0:
            return audio, {"applied": False, "emotion": emo}

        profile = self.spectral_profiles[emo]
        eff_intensity = float(np.clip(intensity, 0.0, 1.5))
        out = audio.copy().astype(np.float32)

        # Lớp 1: Dynamic F0 Macro-Intonation (Pitch Expansion)
        shift_applied = 0.0
        pitch_success = False
        if enable_pitch_shift and abs(profile["pitch_shift_semitones"]) > 0.1:
            eff_shift = profile["pitch_shift_semitones"] * eff_intensity
            out, pitch_success = self._apply_pitch_expansion(out, shift_semitones=eff_shift)
            shift_applied = eff_shift if pitch_success else 0.0

        # Lớp 2: Temporal Declination & Attack Dynamics
        if enable_temporal_dynamics:
            out = self._apply_temporal_dynamics(
                out,
                attack_boost=1.0 + (profile["attack_boost"] - 1.0) * eff_intensity,
                attack_ms=profile["attack_ms"],
                declination_slope=profile["declination_slope"] * eff_intensity
            )

        # Lớp 3: Multi-band Parametric Formant EQ
        if enable_spectral_shaping:
            presence_gain = profile["presence_gain_db"] * eff_intensity
            bass_gain = profile["bass_gain_db"] * eff_intensity

            out = self._apply_parametric_eq(
                out,
                center_freq=profile["presence_center_hz"],
                gain_db=presence_gain,
                q=profile["presence_q"]
            )
            out = self._apply_parametric_eq(
                out,
                center_freq=profile["bass_center_hz"],
                gain_db=bass_gain,
                q=1.0
            )

        # Lớp 4A: Nonlinear Glottal Over-Drive Saturation
        if enable_glottal_drive and profile["glottal_drive"] > 0.0:
            out = self._apply_glottal_drive(out, drive_amount=profile["glottal_drive"] * eff_intensity)

        # Lớp 4B: Breathiness Noise Injection (Deterministic Seed)
        if enable_breathiness and profile["breathiness_db"] > -60.0:
            out = self._apply_breathiness(out, breath_db=profile["breathiness_db"], seed=seed)

        # Lớp 4C: Vocal Tremor
        if enable_tremor and profile["tremor_rate_hz"] > 0.0:
            tremor_depth = profile["tremor_depth"] * eff_intensity
            out = self._apply_vocal_tremor(out, rate_hz=profile["tremor_rate_hz"], depth=tremor_depth)

        # Lớp 5: Sample Peak Normalization (Giới hạn trần biên độ)
        peak = float(np.max(np.abs(out)))
        if peak > max_peak:
            out = out * (max_peak / max(peak, 1e-6))

        trace = {
            "applied": True,
            "emotion": emo,
            "effective_intensity": round(eff_intensity, 2),
            "pitch_shift_semitones": round(shift_applied, 2),
            "presence_gain_applied_db": round(profile["presence_gain_db"] * eff_intensity, 2) if enable_spectral_shaping else 0.0,
            "bass_gain_applied_db": round(profile["bass_gain_db"] * eff_intensity, 2) if enable_spectral_shaping else 0.0,
            "glottal_drive_applied": bool(enable_glottal_drive and profile["glottal_drive"] > 0),
            "breathiness_applied": bool(enable_breathiness and profile["breathiness_db"] > -60),
            "tremor_applied": bool(enable_tremor and profile["tremor_rate_hz"] > 0),
            "final_peak": round(float(np.max(np.abs(out))), 4),
            "final_rms_db": round(float(20 * math.log10(max(np.sqrt(np.mean(out**2)), 1e-5))), 2)
        }
        return out.astype(np.float32), trace


# Khởi tạo singleton toàn cục
global_expressive_enhancer = ExpressiveProsodyEnhancer(sample_rate=24000)
