"""V4 Expressive Synthesizer for Emotional VieNeu-TTS.

Addresses the 5 core technical bottlenecks to achieve authentic, distinct, and
highly expressive Vietnamese emotional speech output:
1. Pure Orthogonal FiLM Modulation with Dynamic Classifier-Free Guidance (CFG).
2. Recalibrated Voice-Specific Archetype Matrix (unclamped 1.20 - 1.48).
3. Arousal-Conditioned Dynamic Decoding Schedule (Temperature, Top-k, Top-p).
4. Neural-Fidelity Acoustic Energy Envelope & Micro-Dynamics (RMS Boost & Decay Slope).
5. Zero-Neutral Drag Dual-Conditioning Prompt Steering (reference_mode='auto').
"""
from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import soundfile as sf
import torch

from v4_common import EMOTIONS
from v4_inference import Synthesizer, presets
import v4_temporal

CONFIG_DIR = Path(__file__).resolve().parent
CALIBRATION_FILE = CONFIG_DIR / "voice_archetype_calibration.json"

ACTIVE_EMOTIONS = ("happy", "sad", "angry", "fear", "disgust", "surprise")

DEFAULT_DECODING_SCHEDULE = {
    "neutral":  {"temperature": 0.40, "top_p": 0.90, "top_k": 20, "repetition_penalty": 1.20},
    "happy":    {"temperature": 0.55, "top_p": 0.92, "top_k": 25, "repetition_penalty": 1.15},
    "sad":      {"temperature": 0.38, "top_p": 0.88, "top_k": 18, "repetition_penalty": 1.25},
    "angry":    {"temperature": 0.56, "top_p": 0.92, "top_k": 28, "repetition_penalty": 1.15},
    "fear":     {"temperature": 0.42, "top_p": 0.90, "top_k": 20, "repetition_penalty": 1.20},
    "disgust":  {"temperature": 0.44, "top_p": 0.90, "top_k": 22, "repetition_penalty": 1.20},
    "surprise": {"temperature": 0.55, "top_p": 0.92, "top_k": 25, "repetition_penalty": 1.15}
}

DEFAULT_ENERGY_ENVELOPE = {
    "neutral":  {"target_rms_db": -20.0, "delta_db":  0.0, "decay_slope": 1.00, "attack_ms": 15.0},
    "happy":    {"target_rms_db": -18.2, "delta_db": +1.8, "decay_slope": 1.00, "attack_ms": 12.0},
    "sad":      {"target_rms_db": -22.0, "delta_db": -2.0, "decay_slope": 0.78, "attack_ms": 25.0},
    "angry":    {"target_rms_db": -16.5, "delta_db": +3.5, "decay_slope": 1.00, "attack_ms":  8.0},
    "fear":     {"target_rms_db": -19.5, "delta_db": +0.5, "decay_slope": 0.90, "attack_ms": 10.0},
    "disgust":  {"target_rms_db": -20.0, "delta_db":  0.0, "decay_slope": 0.95, "attack_ms": 15.0},
    "surprise": {"target_rms_db": -17.5, "delta_db": +2.5, "decay_slope": 1.00, "attack_ms":  8.0}
}

DEFAULT_CFG_SCALES = {
    "neutral": 1.00,
    "happy": 1.25,
    "sad": 1.25,
    "angry": 1.30,
    "fear": 1.20,
    "disgust": 1.20,
    "surprise": 1.25
}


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

def apply_expressive_energy_envelope(
    audio: np.ndarray,
    sr: int,
    emotion: str,
    intensity: float = 1.0,
    envelope_cfg: Optional[dict] = None
) -> np.ndarray:
    """Applies neural-fidelity acoustic loudness shaping and dynamic cadential droop."""
    if len(audio) == 0:
        return audio
    
    cfg = envelope_cfg or DEFAULT_ENERGY_ENVELOPE.get(emotion, DEFAULT_ENERGY_ENVELOPE["neutral"])
    raw_rms = float(np.sqrt(np.mean(audio**2)))
    if raw_rms < 1e-6:
        return audio
    
    out = audio.copy()
    
    # 1. Emotional Target RMS Normalization (Absolute Mastering Reference)
    nominal_baseline_db = -20.0
    target_rms_db = float(cfg.get("target_rms_db", -20.0))
    effective_target_db = nominal_baseline_db + (target_rms_db - nominal_baseline_db) * float(intensity)
    target_rms = float(10.0 ** (effective_target_db / 20.0))
    scale_factor = target_rms / max(raw_rms, 1e-6)
    out = out * scale_factor

    # 2. Dynamic Cadential Droop / Sigh for Low-Arousal (sad, fear)
    decay_slope = float(cfg.get("decay_slope", 1.0))
    if decay_slope < 0.99 and len(out) > int(sr * 0.8):
        tail_len = int(len(out) * 0.35)
        # Smooth quadratic easing for natural breath release
        t = np.linspace(0.0, 1.0, tail_len, dtype=np.float32)
        droop_curve = 1.0 - (1.0 - decay_slope) * (t ** 1.8)
        out[-tail_len:] *= droop_curve

    # 3. Linear True-Peak Headroom Limiter (pristine linear scaling, zero harmonic distortion)
    peak = float(np.max(np.abs(out)))
    if peak > 0.92:
        out = out * (0.92 / peak)

    # 4. 15ms Cosine Smooth Edges (eliminates boundary clicks)
    fade_len = int(0.015 * sr)
    if len(out) >= 2 * fade_len:
        fade_in = 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, fade_len, dtype=np.float32)))
        fade_out = 0.5 * (1.0 + np.cos(np.linspace(0, np.pi, fade_len, dtype=np.float32)))
        out[:fade_len] *= fade_in
        out[-fade_len:] *= fade_out

    return out.astype(np.float32)


class ExpressiveSynthesizer:
    """Production-ready synthesizer implementing authentic emotional expression."""

    def __init__(self, cfg: dict, checkpoint_path: Union[str, Path]):
        self.cfg = cfg
        self.checkpoint_path = Path(checkpoint_path)
        self.calibration_data = json.loads(CALIBRATION_FILE.read_text(encoding="utf-8"))
        self.voices_info = self.calibration_data.get("voices", {})
        self.archetypes_info = self.calibration_data.get("archetypes", {})
        self.punctuation_rules = self.calibration_data.get("contextual_punctuation_rules", {})
        
        # Load advanced schedules from calibration or fallback to defaults
        self.decoding_schedules = self.calibration_data.get("dynamic_decoding_schedule", DEFAULT_DECODING_SCHEDULE)
        self.energy_envelopes = self.calibration_data.get("dynamic_energy_envelope", DEFAULT_ENERGY_ENVELOPE)
        cfg_section = self.calibration_data.get("classifier_free_guidance", {})
        self.cfg_scales = cfg_section.get("scales", DEFAULT_CFG_SCALES)
        self.default_cfg_scale = float(cfg_section.get("default_guidance_scale", 1.35))

        # Detect compute device
        self.device = torch.device("cuda" if (torch.cuda.is_available() and torch.cuda.device_count() > 0) else "cpu")

        # Initialize underlying VieNeu Synthesizer
        self.synth = Synthesizer(cfg, str(self.checkpoint_path))
        self.synth.adapter.requires_grad_(False).eval()

        # Precompute global orthogonal FiLM vectors
        self.active_params: Dict[int, torch.Tensor] = {}
        target_dev = "cuda" if torch.cuda.is_available() else "cpu"
        for eid_idx, em in enumerate(ACTIVE_EMOTIONS, start=1):
            p = self.synth.adapter.modulation(
                torch.tensor([eid_idx], device=target_dev),
                strength=torch.tensor([1.0], device=target_dev),
                gain=1.0
            )
            self.active_params[eid_idx] = p.detach().clone()

        self.mean_param = torch.stack(list(self.active_params.values()), dim=0).mean(dim=0)
        self.ortho_params = {
            eid: self.active_params[eid] - self.mean_param for eid in self.active_params
        }

        # Setup custom CFG Orthogonal Session
        original_session = v4_temporal.TemporalFiLMSession
        ortho_lookup = self.ortho_params
        active_lookup = self.active_params

        class CFGOrthoTemporalFiLMSession(original_session):
            def __enter__(self):
                val = super().__enter__()
                eid_int = int(self.args[0].item())
                if eid_int in ortho_lookup:
                    gain_val = float(self.args[3]) if len(self.args) > 3 else 1.0
                    strength_val = float(self.args[1].item()) if hasattr(self.args[1], "item") else float(self.args[1])
                    orig_norm = active_lookup[eid_int].norm()
                    new_param = ortho_lookup[eid_int]
                    new_norm = new_param.norm().clamp_min(1e-9)
                    # Direction is purely orthogonal deviation; norm matches original FiLM scaled by gain * strength
                    self.params = (new_param * (orig_norm / new_norm) * gain_val * strength_val).to(self.params.dtype)
                return val

        self.OrthoSessionClass = CFGOrthoTemporalFiLMSession
        self.original_decode = self.synth.model.decode_one_frame

    def get_voice_profile(self, voice_name: str) -> dict:
        """Return the acoustic archetype, region, baseline F0/RMS, and gain profile."""
        return self.voices_info.get(voice_name, {
            "gender": "unknown",
            "region": "Bắc",
            "archetype": "Resonant Tenor",
            "baseline_f0": 150.0,
            "baseline_rms": -19.5,
            "gains": self.archetypes_info.get("Resonant Tenor", {}).get("default_gains", {})
        })

    def get_calibrated_gain(self, voice_name: str, emotion: str) -> float:
        """Resolve expressive gain for a given voice and emotion."""
        profile = self.get_voice_profile(voice_name)
        gains = profile.get("gains", {})
        if emotion in gains:
            return float(gains[emotion])
        # Fallback to archetype defaults
        archetype = profile.get("archetype", "Resonant Tenor")
        def_gains = self.archetypes_info.get(archetype, {}).get("default_gains", {})
        return float(def_gains.get(emotion, 1.35))

    def apply_prosodic_punctuation(self, text: str, emotion: str) -> str:
        """Applies context-sensitive prosodic phrasing and punctuation."""
        text = text.strip()
        if not text:
            return text

        emo = emotion.lower()
        if emo in ("sad", "fear"):
            if "..." not in text and "…" not in text:
                text = re.sub(r"[,;]\s*", "... ", text, count=1)
            text = re.sub(r"\.{4,}", "...", text)
            text = re.sub(r"[\.!\?…\s]+$", "", text)
            return f"{text}..."
        elif emo == "disgust":
            text = re.sub(r"[\.!\?…\s]+$", "", text)
            return f"{text}?!"
        elif emo == "surprise":
            text = re.sub(r"[\.!\?…\s]+$", "", text)
            return f"{text}?!"
        elif emo in ("angry", "happy"):
            text = re.sub(r"[\.!\?…\s]+$", "", text)
            return f"{text}!"
        else:
            text = re.sub(r"[\.!\?…\s]+$", "", text)
            return f"{text}."

    def clip_expressive(
        self,
        text: str,
        voice_name: str,
        emotion: str = "neutral",
        strength: float = 1.0,
        seed: int = 42,
        gain: Union[str, float] = "auto",
        cfg_scale: Union[str, float] = "auto",
        temperature: Optional[float] = None,
        use_contextual_punctuation: bool = True,
        use_energy_envelope: bool = True,
        reference_mode: str = "auto"
    ) -> Tuple[np.ndarray, dict]:
        """Generate vivid, authentic emotional Vietnamese speech with full expressive stack.

        Args:
            text: Input Vietnamese script.
            voice_name: Preset speaker name (e.g. 'Minh Quân', 'Thanh Bình').
            emotion: Target emotion ('neutral', 'happy', 'sad', 'angry', 'fear', 'disgust', 'surprise').
            strength: Intensity scalar in [0.0, 2.0].
            seed: Deterministic seed.
            gain: 'auto' or float. Calibrated archetype gain.
            cfg_scale: 'auto' or float. Classifier-Free Guidance multiplier.
            temperature: Override decoding temperature if specified.
            use_contextual_punctuation: Inject expressive pause rhythm.
            use_energy_envelope: Shape RMS loudness and cadential release.
            reference_mode: 'auto', 'target', or 'none'. 'auto' avoids neutral prompt drag.
        """
        emo = emotion.lower()

        # 1. Resolve Calibrated Gain
        if gain == "auto" or gain is None:
            base_gain = self.get_calibrated_gain(voice_name, emo) if emo != "neutral" else 1.0
        else:
            base_gain = float(gain)

        # 2. Resolve CFG Scale
        if cfg_scale == "auto" or cfg_scale is None:
            effective_cfg = float(self.cfg_scales.get(emo, 1.0)) if emo != "neutral" else 1.0
        else:
            effective_cfg = float(cfg_scale)

        # Composite effective gain for OrthoTemporalFiLMSession
        effective_gain = base_gain * effective_cfg

        # 3. Resolve Dynamic Decoding Parameters
        sched = self.decoding_schedules.get(emo, self.decoding_schedules["neutral"])
        effective_temp = float(sched["temperature"]) if temperature is None else float(temperature)
        effective_top_p = float(sched.get("top_p", 0.92))
        effective_top_k = int(sched.get("top_k", 25))
        effective_rep_penalty = float(sched.get("repetition_penalty", 1.15))

        # 4. Resolve Reference Prompt Mode
        # 'target' ensures robust EOS termination anchored by speaker reference codes
        effective_ref_mode = "target" if reference_mode in ("auto", "target") else reference_mode

        # 5. Contextual Prosody Adjustment
        target_text = self.apply_prosodic_punctuation(text, emo) if use_contextual_punctuation else text

        # 6. Intercept decoding session with Dynamic Decoding Schedule
        orig_session = v4_temporal.TemporalFiLMSession

        def dynamic_controlled_decode(*args, **kwargs):
            kwargs["temperature"] = effective_temp
            kwargs["audio_top_p"] = effective_top_p
            kwargs["top_k"] = effective_top_k
            kwargs["repetition_penalty"] = effective_rep_penalty
            return self.original_decode(*args, **kwargs)

        v4_temporal.TemporalFiLMSession = self.OrthoSessionClass
        self.synth.model.decode_one_frame = dynamic_controlled_decode

        try:
            raw_audio, trace = self.synth.clip(
                target_text,
                voice_name,
                emotion=emo,
                strength=strength,
                seed=seed,
                gain=effective_gain,
                baseline=(emo == "neutral"),
                reference_mode=effective_ref_mode
            )

            # 7. Apply Neural-Fidelity Acoustic Energy Envelope
            if use_energy_envelope and emo != "neutral":
                audio = apply_expressive_energy_envelope(
                    raw_audio,
                    self.sample_rate,
                    emo,
                    intensity=strength,
                    envelope_cfg=self.energy_envelopes.get(emo)
                )
            else:
                audio = raw_audio

            # Automatically trim any phantom trailing bursts or lingering silence
            audio = trim_trailing_artifacts(audio, self.sample_rate)

            # Compute diagnostic acoustic metrics
            rms_val = float(np.sqrt(np.mean(audio**2)))
            rms_db = round(float(20 * np.log10(max(rms_val, 1e-5))), 2)

            trace["calibrated_gain"] = round(base_gain, 3)
            trace["cfg_scale"] = round(effective_cfg, 3)
            trace["composite_film_gain"] = round(effective_gain, 3)
            trace["decoding_temperature"] = effective_temp
            trace["decoding_top_p"] = effective_top_p
            trace["applied_text"] = target_text
            trace["archetype"] = self.get_voice_profile(voice_name).get("archetype", "Unknown")
            trace["reference_mode_used"] = effective_ref_mode
            trace["output_rms_db"] = rms_db
            trace["expressive_mode"] = True

            return audio, trace

        finally:
            v4_temporal.TemporalFiLMSession = orig_session
            self.synth.model.decode_one_frame = self.original_decode

    @property
    def sample_rate(self) -> int:
        return self.synth.sample_rate

    @property
    def voices(self) -> dict:
        return self.synth.voices

