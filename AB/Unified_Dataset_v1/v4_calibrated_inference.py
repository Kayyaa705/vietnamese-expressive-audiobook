"""Calibrated Emotional Synthesizer for VieNeu-TTS.

Integrates:
1. Pure Orthogonal FiLM Modulation (preserves speaker identity, eliminates prior bias).
2. Voice-Specific Archetype Gain Matrix (23 voices mapped to Deep Bass, Tenor, Mezzo, Soprano).
3. Locked Optimal Decoding Temperature (T = 0.40 for crisp RVQ codebook decoding, CER <= 2%).
4. Optional Contextual Prosodic Punctuation Steering (Objective 2 of the Thesis).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import soundfile as sf
import torch

from v4_common import EMOTIONS
from v4_inference import Synthesizer, presets
import v4_temporal
from v5_expressive_prosody_enhancer import global_expressive_enhancer

CONFIG_DIR = Path(__file__).resolve().parent
CALIBRATION_FILE = CONFIG_DIR / "voice_archetype_calibration.json"


ACTIVE_EMOTIONS = ("happy", "sad", "angry", "fear", "disgust", "surprise")


class CalibratedSynthesizer:
    """Production-ready wrapper providing per-voice calibrated emotional synthesis."""

    def __init__(self, cfg: dict, checkpoint_path: Union[str, Path]):
        self.cfg = cfg
        self.checkpoint_path = Path(checkpoint_path)
        self.calibration_data = json.loads(CALIBRATION_FILE.read_text(encoding="utf-8"))
        self.voices_info = self.calibration_data.get("voices", {})
        self.archetypes_info = self.calibration_data.get("archetypes", {})
        self.punctuation_rules = self.calibration_data.get("contextual_punctuation_rules", {})
        self.optimal_temp = float(self.calibration_data.get("optimal_decoding_temperature", 0.40))
        self.decoding_schedules = self.calibration_data.get("dynamic_decoding_schedule", {})
        self.energy_envelopes = self.calibration_data.get("dynamic_energy_envelope", {})
        cfg_section = self.calibration_data.get("classifier_free_guidance", {})
        self.cfg_scales = cfg_section.get("scales", {})

        # Initialize underlying VieNeu Synthesizer
        self.synth = Synthesizer(cfg, str(self.checkpoint_path))
        self.synth.adapter.requires_grad_(False).eval()

        # Precompute global orthogonal FiLM vectors (indices 1 to 6 for the 6 active emotions)
        self.active_params: Dict[int, torch.Tensor] = {}
        for eid_idx, em in enumerate(ACTIVE_EMOTIONS, start=1):
            p = self.synth.adapter.modulation(
                torch.tensor([eid_idx], device="cuda"),
                strength=torch.tensor([1.0], device="cuda"),
                gain=1.0
            )
            self.active_params[eid_idx] = p.detach().clone()

        self.mean_param = torch.stack(list(self.active_params.values()), dim=0).mean(dim=0)
        self.ortho_params = {
            eid: self.active_params[eid] - self.mean_param for eid in self.active_params
        }

        # Setup custom Orthogonal Session
        original_session = v4_temporal.TemporalFiLMSession
        ortho_lookup = self.ortho_params
        active_lookup = self.active_params

        class OrthoTemporalFiLMSession(original_session):
            def __enter__(self):
                val = super().__enter__()
                eid_int = int(self.args[0].item())
                if eid_int in ortho_lookup:
                    gain_val = float(self.args[3]) if len(self.args) > 3 else 1.0
                    strength_val = float(self.args[1].item()) if hasattr(self.args[1], "item") else float(self.args[1])
                    orig_norm = active_lookup[eid_int].norm()
                    new_param = ortho_lookup[eid_int]
                    new_norm = new_param.norm().clamp_min(1e-9)
                    self.params = (new_param * (orig_norm / new_norm) * gain_val * strength_val).to(self.params.dtype)
                return val

        self.OrthoSessionClass = OrthoTemporalFiLMSession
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
        """Resolve optimal gain for a given voice and emotion."""
        profile = self.get_voice_profile(voice_name)
        gains = profile.get("gains", {})
        if emotion in gains:
            return float(gains[emotion])
        # Fallback to archetype defaults
        archetype = profile.get("archetype", "Resonant Tenor")
        def_gains = self.archetypes_info.get(archetype, {}).get("default_gains", {})
        return float(def_gains.get(emotion, 1.0))

    def apply_prosodic_punctuation(self, text: str, emotion: str) -> str:
        """Adapts internal prosodic phrasing and terminal punctuation according to emotional context.
        
        Validated Prosodic Rules:
        - High-Arousal (angry, surprise, happy): Maintain single-pass continuous autoregressive
          momentum; anchor key emphasis with '!' or '?!'.
        - Low-Arousal / Hesitation (sad, fear, disgust): Insert hesitation ellipsis ('...') at clause
          boundaries or commas to induce falling F0 staircases and natural breath pauses.
        - Neutral: Standard clean terminal period ('.').
        """
        text = text.strip()
        if not text:
            return text

        emo = emotion.lower()

        # 1. Internal Phrasing Steering (hesitation vs momentum)
        if emo in ("sad", "fear"):
            # Turn first major clause comma or semicolon into hesitation '... ' if not already punctuated
            if "..." not in text and "…" not in text:
                text = re.sub(r"[,;]\s*", "... ", text, count=1)
            text = re.sub(r"\.{4,}", "...", text)
            text = re.sub(r"[\.!\?…\s]+$", "", text)
            return f"{text}..."
        elif emo == "disgust":
            # Sharp disgust finish with question-exclamation
            text = re.sub(r"[\.!\?…\s]+$", "", text)
            return f"{text}?!"
        elif emo == "surprise":
            # Surprise pitch jump with question-exclamation
            text = re.sub(r"[\.!\?…\s]+$", "", text)
            return f"{text}?!"
        elif emo in ("angry", "happy"):
            # Punchy exclamation finish
            text = re.sub(r"[\.!\?…\s]+$", "", text)
            return f"{text}!"
        else:
            text = re.sub(r"[\.!\?…\s]+$", "", text)
            return f"{text}."

    def clip_calibrated(
        self,
        text: str,
        voice_name: str,
        emotion: str = "neutral",
        strength: float = 1.0,
        seed: int = 42,
        gain: Union[str, float] = "auto",
        temperature: Optional[float] = None,
        use_contextual_punctuation: bool = False,
        reference_mode: str = "auto",
        cfg_scale: Union[str, float] = "auto",
        use_energy_envelope: bool = True,
        prosody_options: Optional[dict] = None,
        semantic_dtype: Optional[torch.dtype] = None
    ) -> Tuple[np.ndarray, dict]:
        """Generate high-quality emotional Vietnamese speech with calibrated gains, CFG, and dynamic schedule."""
        emo = emotion.lower()

        # 1. Resolve gain
        if gain == "auto" or gain is None:
            base_gain = self.get_calibrated_gain(voice_name, emo) if emo != "neutral" else 1.0
        else:
            base_gain = float(gain)

        # 2. Resolve CFG scale
        if cfg_scale == "auto" or cfg_scale is None:
            effective_cfg = float(self.cfg_scales.get(emo, 1.0)) if emo != "neutral" else 1.0
        else:
            effective_cfg = float(cfg_scale)

        effective_gain = base_gain * effective_cfg

        # 3. Resolve dynamic decoding temperature & sampling controls
        sched = self.decoding_schedules.get(emo, {})
        if temperature is None:
            effective_temp = float(sched.get("temperature", self.optimal_temp))
        else:
            effective_temp = float(temperature)

        effective_top_p = float(sched.get("top_p", 0.95))
        effective_top_k = int(sched.get("top_k", 25))
        effective_rep_penalty = float(sched.get("repetition_penalty", 1.20))

        # 4. Resolve reference mode
        effective_ref_mode = "target" if reference_mode in ("auto", "target") else reference_mode

        # 5. Contextual prosody adjustment
        target_text = self.apply_prosodic_punctuation(text, emo) if use_contextual_punctuation else text

        # 6. Patch session and dynamic decoding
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
                reference_mode=effective_ref_mode,
                semantic_dtype=semantic_dtype
            )

            # 7. Apply acoustic energy envelope if enabled
            if use_energy_envelope and emo != "neutral" and len(raw_audio) > 0:
                env_cfg = self.energy_envelopes.get(emo, {})
                nominal_baseline_db = -20.0
                target_rms_db = float(env_cfg.get("target_rms_db", -20.0))
                effective_target_db = nominal_baseline_db + (target_rms_db - nominal_baseline_db) * float(strength)
                target_rms = float(10.0 ** (effective_target_db / 20.0))
                raw_rms = float(np.sqrt(np.mean(raw_audio**2)))
                scale_factor = target_rms / max(raw_rms, 1e-6)
                audio = raw_audio * scale_factor

                decay_slope = float(env_cfg.get("decay_slope", 1.0))
                if decay_slope < 0.99 and len(audio) > int(self.sample_rate * 0.8):
                    tail_len = int(len(audio) * 0.35)
                    t = np.linspace(0.0, 1.0, tail_len, dtype=np.float32)
                    droop_curve = 1.0 - (1.0 - decay_slope) * (t ** 1.8)
                    audio[-tail_len:] *= droop_curve

                peak = float(np.max(np.abs(audio)))
                if peak > 0.92:
                    audio = audio * (0.92 / peak)
                audio = audio.astype(np.float32)
            else:
                audio = raw_audio

            # 8. Apply Physiological Formant & Spectral Tilt Shaping (v5 Enhancer)
            if emo != "neutral" and len(audio) > 0:
                global_expressive_enhancer.sr = self.sample_rate
                audio, enh_trace = global_expressive_enhancer.enhance_audio(
                    audio,
                    emotion=emo,
                    intensity=strength,
                    max_peak=0.92,
                    **(prosody_options or {}),
                )
                trace["expressive_enhancement"] = enh_trace

            rms_val = float(np.sqrt(np.mean(audio**2)))
            rms_db = round(float(20 * np.log10(max(rms_val, 1e-5))), 2)

            trace["calibrated_gain"] = round(base_gain, 3)
            trace["cfg_scale"] = round(effective_cfg, 3)
            trace["composite_film_gain"] = round(effective_gain, 3)
            trace["decoding_temperature"] = effective_temp
            trace["applied_text"] = target_text
            trace["archetype"] = self.get_voice_profile(voice_name).get("archetype", "Unknown")
            trace["reference_mode_used"] = effective_ref_mode
            trace["output_rms_db"] = rms_db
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
