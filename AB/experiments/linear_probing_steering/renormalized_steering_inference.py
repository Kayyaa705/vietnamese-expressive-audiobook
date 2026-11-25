"""Renormalized Activation Steering for VieNeu-TTS (Qwen3 Backbone).

Theoretical Foundation:
1. Standard / Naive Steering:
      h' = h + alpha * v_unit
   Problem: Causes Norm Explosion (||h'|| >> ||h||), leading to LayerNorm saturation,
   acoustic distortion, and phonetic hallucination.

2. Renormalized Steering (Thesis Core Contribution):
      h_steered = h + alpha * v_unit
      h_renorm = h_steered * ( ||h||_2 / (||h_steered||_2 + eps) )
   Benefit: Pure angular steering towards the emotion subspace without energy inflation,
   preserving 100% of the backbone's original acoustic dynamic range and intelligibility.
"""
from __future__ import annotations

import os
import sys
import json
from pathlib import Path
from typing import List, Dict, Optional, Tuple

anac_bin = r"C:\Users\TAN DUC\anaconda3\Library\bin"
if os.path.exists(anac_bin):
    try:
        os.add_dll_directory(anac_bin)
    except Exception:
        pass

import numpy as np
import soundfile as sf
import torch

ROOT = Path(r"E:\KLTN\AB")
CODE_DIR = ROOT / "Unified_Dataset_v1"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from v4_calibrated_inference import CalibratedSynthesizer

class RenormalizedSteeringSession:
    """Context manager for Renormalized Activation Steering on Qwen3 Decoder Layers."""

    def __init__(
        self,
        model,
        steering_vectors_dict: Dict[int, torch.Tensor],
        target_layers: List[int],
        alpha: float = 1.0,
        renormalize: bool = True,
        eps: float = 1e-8
    ):
        self.model = model
        self.vectors = steering_vectors_dict  # layer_idx -> unit_vector (768,)
        self.target_layers = target_layers
        self.alpha = float(alpha)
        self.renormalize = renormalize
        self.eps = float(eps)
        self.handles = []

        # Tracking metrics for academic logging
        self.stats = {
            "orig_norms": [],
            "steered_norms": [],
            "final_norms": [],
            "angular_shifts_deg": []
        }

    def __enter__(self):
        for layer_idx in self.target_layers:
            if layer_idx not in self.vectors:
                continue
            v_unit = self.vectors[layer_idx].to(device="cuda", dtype=torch.float32)
            alpha_val = self.alpha
            renorm_flag = self.renormalize
            eps_val = self.eps
            stats_ref = self.stats

            def make_hook(unit_v):
                def hook(module, args, output):
                    is_tuple = isinstance(output, tuple)
                    h = output[0] if is_tuple else output
                    v = unit_v.to(device=h.device, dtype=h.dtype)

                    # 1. Compute original L2 norm
                    norm_orig = torch.norm(h, p=2, dim=-1, keepdim=True)

                    # 2. Add steering vector
                    h_steered = h + alpha_val * v

                    # 3. Compute steered L2 norm
                    norm_steered = torch.norm(h_steered, p=2, dim=-1, keepdim=True)

                    # 4. Renormalization or Naive
                    if renorm_flag:
                        scale = norm_orig / (norm_steered + eps_val)
                        h_final = h_steered * scale
                    else:
                        h_final = h_steered

                    norm_final = torch.norm(h_final, p=2, dim=-1, keepdim=True)

                    # 5. Measure angular shift (Cosine similarity)
                    dot = (h * h_final).sum(dim=-1)
                    denom = (norm_orig.squeeze(-1) * norm_final.squeeze(-1)) + eps_val
                    cos_sim = torch.clamp(dot / denom, -0.99999, 0.99999)
                    angle_deg = torch.rad2deg(torch.acos(cos_sim))

                    # Collect stats (no grad)
                    stats_ref["orig_norms"].append(norm_orig.mean().item())
                    stats_ref["steered_norms"].append(norm_steered.mean().item())
                    stats_ref["final_norms"].append(norm_final.mean().item())
                    stats_ref["angular_shifts_deg"].append(torch.nanmean(angle_deg).item())

                    if is_tuple:
                        return (h_final, *output[1:])
                    return h_final
                return hook

            h_obj = self.model.semantic_backbone.layers[layer_idx].register_forward_hook(make_hook(v_unit))
            self.handles.append(h_obj)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def get_summary(self) -> dict:
        if not self.stats["orig_norms"]:
            return {}
        orig = np.mean(self.stats["orig_norms"])
        steered = np.mean(self.stats["steered_norms"])
        final = np.mean(self.stats["final_norms"])
        shift = np.mean(self.stats["angular_shifts_deg"])
        inflation_pct = ((final - orig) / orig) * 100.0
        return {
            "mean_orig_norm": round(float(orig), 4),
            "mean_steered_norm": round(float(steered), 4),
            "mean_final_norm": round(float(final), 4),
            "norm_inflation_pct": round(float(inflation_pct), 2),
            "mean_angular_shift_deg": round(float(shift), 2),
            "renormalized": self.renormalize
        }

def run_comparative_synthesis(
    text: str,
    emotion: str = "angry",
    voice_name: Optional[str] = None,
    target_layers: List[int] = [4, 8, 10],
    alpha: float = 1.8
):
    output_dir = Path(__file__).resolve().parent / "synthesis_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n=======================================================")
    print(f"RUNNING ACTIVATION STEERING SYNTHESIS COMPARISON")
    print(f"Text: '{text}'")
    print(f"Emotion: {emotion.upper()} | Target Layers: {target_layers} | Alpha: {alpha}")
    print("=======================================================")

    # 1. Load Model
    CONFIG_DIR = ROOT / "Output_adversarial_pilot_20261022"
    CHECKPOINT_PATH = CONFIG_DIR / "conditioner/pilot_adversarial_temporal/best.pt"
    cfg = json.loads((CONFIG_DIR / "config.json").read_text(encoding="utf-8"))
    synth = CalibratedSynthesizer(cfg, CHECKPOINT_PATH)
    model = synth.synth.model
    sr = synth.synth.sample_rate

    if voice_name is None:
        voice_name = list(synth.synth.voices.keys())[0]

    # 2. Load Empirical Steering Vectors
    vectors_file = Path(__file__).resolve().parent / "emotion_steering_vectors_12layers.pt"
    if not vectors_file.exists():
        raise FileNotFoundError(f"Steering vectors not found at: {vectors_file}. Run linear_probing_12_layers.py first!")

    all_vectors = torch.load(vectors_file, map_location="cpu", weights_only=False)
    if emotion not in all_vectors:
        raise ValueError(f"Emotion '{emotion}' not found in saved vectors. Available: {list(all_vectors.keys())}")

    # Extract unit vectors for target layers
    target_units = {l: all_vectors[emotion][l]["unit_vector"] for l in target_layers if l in all_vectors[emotion]}
    print(f"Loaded unit vectors for layers: {list(target_units.keys())}")

    # Condition A: Baseline (Neutral / Unsteered)
    print("\n[A] Generating Baseline Audio (Unsteered, Neutral)...")
    wav_base, _ = synth.synth.clip(text, voice_name=voice_name, baseline=True, seed=42)
    path_base = output_dir / f"A_baseline_neutral.wav"
    sf.write(str(path_base), wav_base, sr)
    print(f"  -> Saved: {path_base} (Duration: {len(wav_base)/sr:.2f}s)")

    # Condition B: Naive Steering (No Renormalization: h' = h + alpha * v)
    print("\n[B] Generating Naive Steered Audio (h' = h + alpha * v, NO Renormalization)...")
    naive_session = RenormalizedSteeringSession(
        model, target_units, target_layers=target_layers, alpha=alpha, renormalize=False
    )
    with naive_session:
        wav_naive, _ = synth.synth.clip(text, voice_name=voice_name, baseline=True, seed=42)
    path_naive = output_dir / f"B_naive_steering_alpha_{alpha}_{emotion}.wav"
    sf.write(str(path_naive), wav_naive, sr)
    stats_naive = naive_session.get_summary()
    print(f"  -> Saved: {path_naive} (Duration: {len(wav_naive)/sr:.2f}s)")
    print(f"  -> Norm Inflation: +{stats_naive['norm_inflation_pct']}% (Orig: {stats_naive['mean_orig_norm']}, Final: {stats_naive['mean_final_norm']})")

    # Condition C: Renormalized Steering (Thesis Core: ||h'|| = ||h||)
    print("\n[C] Generating Renormalized Steered Audio (||h'|| = ||h||, Angular Rotation Only)...")
    renorm_session = RenormalizedSteeringSession(
        model, target_units, target_layers=target_layers, alpha=alpha, renormalize=True
    )
    with renorm_session:
        wav_renorm, _ = synth.synth.clip(text, voice_name=voice_name, baseline=True, seed=42)
    path_renorm = output_dir / f"C_renormalized_steering_alpha_{alpha}_{emotion}.wav"
    sf.write(str(path_renorm), wav_renorm, sr)
    stats_renorm = renorm_session.get_summary()
    print(f"  -> Saved: {path_renorm} (Duration: {len(wav_renorm)/sr:.2f}s)")
    print(f"  -> Norm Inflation: {stats_renorm['norm_inflation_pct']}% (Orig: {stats_renorm['mean_orig_norm']}, Final: {stats_renorm['mean_final_norm']})")
    print(f"  -> Pure Angular Shift: {stats_renorm['mean_angular_shift_deg']} degrees")

    # Save Metrics Comparison JSON
    summary_report = {
        "text": text,
        "emotion": emotion,
        "voice": voice_name,
        "target_layers": target_layers,
        "alpha": alpha,
        "baseline": {"path": str(path_base), "duration_s": round(len(wav_base)/sr, 2)},
        "naive_steering": {"path": str(path_naive), "stats": stats_naive, "duration_s": round(len(wav_naive)/sr, 2)},
        "renormalized_steering": {"path": str(path_renorm), "stats": stats_renorm, "duration_s": round(len(wav_renorm)/sr, 2)}
    }
    report_file = output_dir / f"steering_comparison_report_{emotion}.json"
    report_file.write_text(json.dumps(summary_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved empirical comparison report to: {report_file}")
    print("=======================================================")

if __name__ == "__main__":
    test_text = "Tại sao ngươi dám làm điều kinh khủng này với ta? Ta không thể nào tha thứ được!"
    run_comparative_synthesis(
        text=test_text,
        emotion="angry",
        target_layers=[4, 8, 10],  # Empirically discovered optimal layers!
        alpha=1.8
    )
