"""Module 3: Hook Renormalized Activation Steering (renormalized_steering.py)

Training-free Activation Steering với Activation Renormalization (CoCoEmo-style)
cho VieNeu-TTS v3 Turbo (Qwen3Model 12 tầng).
Hỗ trợ:
  - Cảm xúc đơn lẻ ("angry") hoặc pha trộn ({"sad": 0.6, "angry": 0.4})
  - Chọn chế độ can thiệp: 'decode_only' (an toàn cho thanh điệu/CER), 'all', 'prefill_only'
  - Tính toán chuẩn L2 bằng float32 để chống tràn số khi chạy fp16 trên RTX 2050
"""
from __future__ import annotations

import os
import sys
import json
from pathlib import Path
from contextlib import contextmanager
from typing import Dict, Iterable, Optional, Union

anac_bin = r"C:\Users\TAN DUC\anaconda3\Library\bin"
if os.path.exists(anac_bin):
    try:
        os.add_dll_directory(anac_bin)
    except Exception:
        pass

import torch
import soundfile as sf
import numpy as np

ROOT = Path(r"E:\KLTN\AB")
CODE_DIR = ROOT / "Unified_Dataset_v1"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from v4_calibrated_inference import CalibratedSynthesizer

class RenormalizedEmotionSteerer:
    """Training-free Activation Steering với Activation Renormalization (CoCoEmo-style)
    cho VieNeu-TTS v3 Turbo (Qwen3Model 12 tầng).
    """
    def __init__(self, model, vector_bank_path: str):
        self.model = model
        self.bank = torch.load(vector_bank_path, map_location="cpu", weights_only=False)
        self.delta_vectors: Dict[str, torch.Tensor] = self.bank["delta_vectors"]
        self.top_recommended_layers = self.bank["meta"].get("top_recommended_layers", [5, 6, 10, 11])
        self.handles = []

    def _compose_vector(self, emotion: Union[str, Dict[str, float]]) -> torch.Tensor:
        """Trả về Tensor (12, D) cho cảm xúc đơn hoặc tổ hợp pha trộn."""
        if isinstance(emotion, str):
            if emotion not in self.delta_vectors:
                raise KeyError(f"Không có vector cho cảm xúc '{emotion}'. Có sẵn: {list(self.delta_vectors.keys())}")
            return self.delta_vectors[emotion].float()

        # Mixed Emotion: ví dụ {"sad": 0.6, "angry": 0.4}
        total = None
        for emo_name, weight in emotion.items():
            vec = self.delta_vectors[emo_name].float() * float(weight)
            total = vec if total is None else total + vec
        return total

    def _make_steering_hook(
        self,
        delta_vec_1d: torch.Tensor,
        alpha: float,
        steer_mode: str = "decode_only",
        renormalize: bool = True,
        eps: float = 1e-6,
    ):
        # Cache vector theo device để tránh copy CPU->GPU lặp lại ở mỗi AR step
        cached = {"device": None, "vec": None}

        def hook(module, inputs, output):
            if alpha == 0.0:
                return output

            is_tuple = isinstance(output, tuple)
            h = output[0] if is_tuple else output
            seq_len = h.shape[1]

            # Lọc pha Prefill vs Decode
            if steer_mode == "decode_only" and seq_len > 1:
                return output
            if steer_mode == "prefill_only" and seq_len == 1:
                return output

            if cached["device"] != h.device:
                cached["device"] = h.device
                cached["vec"] = delta_vec_1d.to(device=h.device, dtype=torch.float32).view(1, 1, -1)

            orig_dtype = h.dtype
            h_f32 = h.float()

            # 1. Phép cộng định hướng kích hoạt
            h_raw = h_f32 + alpha * cached["vec"]

            # 2. Activation Renormalization: bảo toàn chuẩn ||h''|| == ||h||
            if renormalize:
                orig_norm = torch.linalg.vector_norm(h_f32, dim=-1, keepdim=True)
                new_norm = torch.linalg.vector_norm(h_raw, dim=-1, keepdim=True)
                h_steered = h_raw * (orig_norm / (new_norm + eps))
            else:
                h_steered = h_raw

            h_out = h_steered.to(orig_dtype)
            return (h_out, *output[1:]) if is_tuple else h_out

        return hook

    @contextmanager
    def steer(
        self,
        emotion: Union[str, Dict[str, float]],
        target_layers: Optional[Iterable[int]] = None,
        alpha: float = 0.8,
        steer_mode: str = "decode_only",
        renormalize: bool = True,
    ):
        """Context manager để đảm bảo gỡ sạch hook sau mỗi câu:
            with steerer.steer("angry", target_layers=[5, 6, 10, 11], alpha=1.0):
                wav = synth.synth.clip(...)
        """
        if target_layers is None:
            target_layers = self.top_recommended_layers

        composed = self._compose_vector(emotion)  # (12, D)
        layers = self.model.semantic_backbone.layers

        handles = []
        try:
            for l in target_layers:
                hook_fn = self._make_steering_hook(
                    delta_vec_1d=composed[l],
                    alpha=alpha,
                    steer_mode=steer_mode,
                    renormalize=renormalize,
                )
                handles.append(layers[l].register_forward_hook(hook_fn))
            yield
        finally:
            for h in handles:
                h.remove()

def run_sweep():
    exp_dir = Path(__file__).resolve().parent
    vec_path = exp_dir / "artifacts" / "probing_v5" / "steering_vectors_12layers.pt"
    out_dir = exp_dir / "artifacts" / "sweep_v5"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== BƯỚC 3: QUÉT LƯỚI ALPHA & STEER_MODE CHO MINH QUÂN VÀ THÙY DUNG ===")
    CONFIG_DIR = ROOT / "Output_adversarial_pilot_20261022"
    CHECKPOINT_PATH = CONFIG_DIR / "conditioner/pilot_adversarial_temporal/best.pt"
    cfg = json.loads((CONFIG_DIR / "config.json").read_text(encoding="utf-8"))
    
    synth = CalibratedSynthesizer(cfg, CHECKPOINT_PATH)
    steerer = RenormalizedEmotionSteerer(synth.synth.model, str(vec_path))
    sr = synth.synth.sample_rate

    target_layers = steerer.top_recommended_layers
    print(f"Top recommended target layers: {target_layers}")

    test_cases = [
        {
            "voice": "Minh Quân",
            "emotion": "angry",
            "text": "Tại sao ngươi dám làm điều kinh khủng này với ta? Ta không thể nào tha thứ được!",
            "alphas": [0.5, 0.8, 1.0, 1.3]
        },
        {
            "voice": "Thùy Dung",
            "emotion": "fear",
            "text": "Em sợ lắm, xin anh đừng bỏ em lại một mình trong bóng tối này!",
            "alphas": [0.5, 0.8, 1.0, 1.3]
        }
    ]

    manifest = []
    for tc in test_cases:
        v_name = tc["voice"]
        emo = tc["emotion"]
        text = tc["text"]
        print(f"\n--- Testing Voice: {v_name} | Emotion: {emo.upper()} ---")

        # 1. Baseline Neutral (alpha = 0.0)
        wav_base, _ = synth.synth.clip(text, voice_name=v_name, baseline=True, seed=42)
        base_file = out_dir / f"{v_name}_baseline_neutral.wav"
        sf.write(str(base_file), wav_base, sr)
        print(f"  [Base] Saved: {base_file.name} ({len(wav_base)/sr:.2f}s)")
        manifest.append({"voice": v_name, "emotion": "neutral", "alpha": 0.0, "mode": "none", "renorm": False, "file": base_file.name})

        # 2. Alpha sweep with Renormalized decode_only
        for a in tc["alphas"]:
            with steerer.steer(emo, target_layers=target_layers, alpha=a, steer_mode="decode_only", renormalize=True):
                wav_renorm, _ = synth.synth.clip(text, voice_name=v_name, baseline=True, seed=42)
            fname_renorm = f"{v_name}_{emo}_alpha{a}_decode_renorm.wav"
            sf.write(str(out_dir / fname_renorm), wav_renorm, sr)
            print(f"  [Renorm decode_only] alpha={a}: {fname_renorm} ({len(wav_renorm)/sr:.2f}s)")
            manifest.append({"voice": v_name, "emotion": emo, "alpha": a, "mode": "decode_only", "renorm": True, "file": fname_renorm})

        # 3. Direct comparison: decode_only vs all, and renorm vs naive at alpha = 1.0
        with steerer.steer(emo, target_layers=target_layers, alpha=1.0, steer_mode="all", renormalize=True):
            wav_all, _ = synth.synth.clip(text, voice_name=v_name, baseline=True, seed=42)
        fname_all = f"{v_name}_{emo}_alpha1.0_all_renorm.wav"
        sf.write(str(out_dir / fname_all), wav_all, sr)
        print(f"  [Renorm all] alpha=1.0: {fname_all} ({len(wav_all)/sr:.2f}s)")

        with steerer.steer(emo, target_layers=target_layers, alpha=1.0, steer_mode="decode_only", renormalize=False):
            wav_naive, _ = synth.synth.clip(text, voice_name=v_name, baseline=True, seed=42)
        fname_naive = f"{v_name}_{emo}_alpha1.0_decode_naive.wav"
        sf.write(str(out_dir / fname_naive), wav_naive, sr)
        print(f"  [Naive decode_only] alpha=1.0: {fname_naive} ({len(wav_naive)/sr:.2f}s)")

    # Save summary manifest
    summary_path = out_dir / "sweep_manifest.json"
    summary_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[OK] Đã hoàn thành quét ma trận đối chứng! Báo cáo: {summary_path}")

if __name__ == "__main__":
    run_sweep()
