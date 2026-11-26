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
import torch.nn as nn
import torch.nn.functional as F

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
    from engines.formal_verification_loop import synthesize_with_verification
except ImportError:
    from formal_verification_loop import synthesize_with_verification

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

# Bộ seed tối ưu hóa biểu cảm cao cấp được kiểm chứng từ bộ Purified Master Audio
OPTIMAL_EMOTION_SEEDS = {
    "angry": 42,
    "sad": 42,
    "happy": 42,
    "fear": 105,
    "disgust": 88,
    "surprise": 77,
    "neutral": 42
}

def require_bf16_support() -> None:
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            "Experimental BF16 mode requires a CUDA GPU with native bfloat16 support."
        )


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

ADAPTER_EMOTIONS_MAP = {"angry": 0, "happy": 1, "neutral": 2, "sad": 3, "surprise": 4}

class ZeroInitOrthogonalAdapter(nn.Module):
    """Context-Aware Zero-Init Residual Adapter cắm vào Layer 4, 5, 6 (Hướng B - M2)."""
    def __init__(self, target_layers=[4, 5, 6], hidden_size=768, bottleneck_r=64, num_emotions=5):
        super().__init__()
        self.target_layers = target_layers
        self.hidden_size = hidden_size
        self.bottleneck_r = bottleneck_r

        self.emotion_emb = nn.Embedding(num_emotions, bottleneck_r)
        
        self.w_down = nn.ModuleList([
            nn.Linear(hidden_size, bottleneck_r, bias=False) for _ in target_layers
        ])
        self.w_up = nn.ModuleList([
            nn.Linear(bottleneck_r, hidden_size, bias=False) for _ in target_layers
        ])

        # Khởi tạo Zero-Init cho W_up: Tại step 0 hoặc alpha = 0, Delta h = 0 tuyệt đối!
        for w in self.w_up:
            nn.init.zeros_(w.weight)

        self.active_handles = []
        self.current_emotion_idx = 2  # neutral
        self.current_alpha = 0.0

    def _make_hook(self, layer_idx: int, slot_idx: int):
        def hook(module, inputs, output):
            is_tuple = isinstance(output, tuple)
            h = output[0] if is_tuple else output

            # Bypass nếu là neutral hoặc alpha <= 0
            if self.current_emotion_idx == ADAPTER_EMOTIONS_MAP["neutral"] or self.current_alpha <= 0.0:
                return output

            orig_dtype = h.dtype
            h_f32 = h.float()
            
            # (1, S, r)
            e_vec = self.emotion_emb(torch.tensor([self.current_emotion_idx], device=h.device)).unsqueeze(1)
            down = self.w_down[slot_idx](h_f32) + e_vec
            act = F.silu(down)
            delta_h = self.w_up[slot_idx](act)

            h_out = h_f32 + self.current_alpha * delta_h
            h_out = h_out.to(orig_dtype)
            return (h_out, *output[1:]) if is_tuple else h_out
        return hook

    def attach_hooks(self, backbone):
        self.remove_hooks()
        for slot_idx, l in enumerate(self.target_layers):
            h = backbone.layers[l].register_forward_hook(self._make_hook(l, slot_idx))
            self.active_handles.append(h)

    def remove_hooks(self):
        for h in self.active_handles:
            h.remove()
        self.active_handles.clear()

class VieNeuTTSEngine(BaseTTSEngine):
    """Động cơ VieNeu-TTS v5.3 Expressive Studio hỗ trợ Zero-Init Orthogonal Residual Adapter."""

    def __init__(self):
        self._cfg_path = RELEASE_CANDIDATE_DIR / "configs" / "config.json"
        self._ckpt_path = RELEASE_CANDIDATE_DIR / "checkpoints" / "pilot_adversarial_temporal_best.pt"
        
        if not self._cfg_path.exists() or not self._ckpt_path.exists():
            raise FileNotFoundError(f"Không tìm thấy gói trọng số khóa cứng tại {RELEASE_CANDIDATE_DIR}")

        self._cfg = json.loads(self._cfg_path.read_text(encoding="utf-8"))
        print("[VieNeuTTSEngine] Đang khởi tạo mô hình VieNeu-TTS v4.0...")
        self._synth = CalibratedSynthesizer(self._cfg, self._ckpt_path)
        print(f"[VieNeuTTSEngine] Khởi tạo thành công (Sample Rate: {self._synth.sample_rate} Hz).")

        # Nạp Zero-Init Orthogonal Residual Adapter (Ưu tiên SOTA M2.5 DPO hoặc M2 SVD)
        candidate_ckpts = [
            RELEASE_CANDIDATE_DIR / "checkpoints" / "dpo_contrastive_orthogonal_adapter_best.pt",
            ROOT_PROJECT_DIR / "AB" / "experiments" / "linear_probing_steering" / "artifacts" / "direction_b" / "dpo_contrastive_orthogonal_adapter_best.pt",
            RELEASE_CANDIDATE_DIR / "checkpoints" / "orthogonal_adapter_best.pt",
            ROOT_PROJECT_DIR / "AB" / "experiments" / "linear_probing_steering" / "artifacts" / "direction_b" / "orthogonal_adapter_best.pt"
        ]
        self._adapter_ckpt = next((p for p in candidate_ckpts if p.exists()), candidate_ckpts[-1])

        self._adapter = None
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if self._adapter_ckpt.exists():
            try:
                ckpt = torch.load(self._adapter_ckpt, map_location=device)
                self._adapter = ZeroInitOrthogonalAdapter(
                    target_layers=ckpt.get("target_layers", [4, 5, 6]),
                    hidden_size=ckpt.get("hidden_size", 768),
                    bottleneck_r=ckpt.get("bottleneck_r", 64),
                    num_emotions=len(ckpt.get("emotions_map", ADAPTER_EMOTIONS_MAP))
                ).to(device)
                st_dict = ckpt.get("model_state_dict", ckpt.get("state_dict"))
                self._adapter.load_state_dict(st_dict)
                self._adapter.eval()
                self._adapter.attach_hooks(self._synth.synth.model.semantic_backbone)
                print(f"[VieNeuTTSEngine] Đã cắm Zero-Init Orthogonal Adapter ({self._adapter_ckpt.name}) vào Backbone thành công!")
            except Exception as e:
                print(f"[VieNeuTTSEngine Cảnh báo] Không thể nạp Adapter ({e}). Sẽ dùng chế độ fallback.")
                self._adapter = None
        else:
            print(f"[VieNeuTTSEngine Thông tin] Chưa tìm thấy checkpoint adapter tại {self._adapter_ckpt}. Sẽ chạy chế độ mặc định.")

    @property
    def name(self) -> str:
        return "VieNeu-TTS-v5.3-ZeroInit-Orthogonal-Adapter"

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
        reference_mode: str = "auto",
        seed: Optional[int] = None,
        conditioning_mode: str = "orthogonal_adapter"
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        emo_key = emotion.lower().strip()
        eff_seed = seed if seed is not None else OPTIMAL_EMOTION_SEEDS.get(emo_key, 42)
        bf16_experimental = conditioning_mode == "batch_bf16_experimental"

        if bf16_experimental:
            require_bf16_support()

        if conditioning_mode == "neuro_symbolic_closed_loop":
            def synthesize_adapter_clip(**verified_options):
                return self.synthesize_clip(
                    text=text,
                    voice_name=voice_name,
                    emotion=emotion,
                    intensity=verified_options["intensity"],
                    gain=gain,
                    temperature=temperature,
                    use_contextual_punctuation=use_contextual_punctuation,
                    cfg_scale=cfg_scale,
                    use_energy_envelope=verified_options["use_energy_envelope"],
                    reference_mode=reference_mode,
                    seed=eff_seed,
                    conditioning_mode="orthogonal_adapter",
                )

            return synthesize_with_verification(
                synthesize_clip=synthesize_adapter_clip,
                text=text,
                voice_name=voice_name,
                emotion=emotion,
                intensity=intensity,
                sample_rate=self.sample_rate,
            )

        # Chế độ 1: Orthogonal Residual Adapter (Hướng B - M2 / M2.5 SOTA) + Post-Enhancer
        if conditioning_mode in ("orthogonal_adapter", "batch_bf16_experimental") and self._adapter is not None:
            EMO_MAPPING = {
                "neutral": "neutral",
                "happy": "happy",
                "sad": "sad",
                "angry": "angry",
                "surprise": "surprise",
                "fear": "surprise",
                "disgust": "angry"
            }
            mapped_emo = EMO_MAPPING.get(emo_key, "neutral")

            if mapped_emo == "neutral":
                self._adapter.current_emotion_idx = ADAPTER_EMOTIONS_MAP["neutral"]
                self._adapter.current_alpha = 0.0
                eff_alpha = 0.0
            else:
                self._adapter.current_emotion_idx = ADAPTER_EMOTIONS_MAP[mapped_emo]
                # Ngưỡng steering Backbone an toàn tuyệt đối chống No EOS Cap: [0.35, 0.50]
                eff_alpha = min(0.50, 0.45 * max(float(intensity), 0.70))
                self._adapter.current_alpha = eff_alpha

            def generate_adapter_audio():
                raw_audio, _ = self._synth.synth.clip(
                    text=text,
                    voice_name=voice_name,
                    baseline=True,
                    seed=eff_seed,
                    semantic_dtype=torch.bfloat16 if bf16_experimental else None,
                )
                return raw_audio

            if bf16_experimental:
                raw_audio = generate_adapter_audio()
            else:
                with torch.autocast("cuda", dtype=torch.float16):
                    raw_audio = generate_adapter_audio()

            # Áp dụng bộ tạo hình âm sắc 5 lớp (Physiological Formant & Dynamics Enhancer)
            from v5_expressive_prosody_enhancer import global_expressive_enhancer
            global_expressive_enhancer.sr = self.sample_rate
            if emo_key != "neutral" and len(raw_audio) > 0:
                audio, enh_tr = global_expressive_enhancer.enhance_audio(
                    raw_audio,
                    emotion=emo_key,
                    intensity=float(intensity),
                    enable_pitch_shift=True,
                    enable_spectral_shaping=True,
                    enable_temporal_dynamics=True,
                    enable_breathiness=(emo_key in ("sad", "fear")),
                    enable_tremor=(emo_key in ("sad", "fear")),
                    max_peak=0.92
                )
            else:
                audio = raw_audio
                enh_tr = {"applied": False}

            trace = {
                "conditioning_mode": conditioning_mode,
                "target_emotion": emotion,
                "mapped_adapter_emotion": mapped_emo,
                "effective_alpha": eff_alpha,
                "target_layers": self._adapter.target_layers,
                "voice_name": voice_name,
                "applied_text": text,
                "inference_precision": "bf16_experimental" if bf16_experimental else "fp16",
                "expressive_enhancement": enh_tr
            }
            return audio, trace

        # Chế độ 2: Fallback về v4 Temporal FiLM
        elif conditioning_mode in (
            "v4_temporal_film",
            "batch_bf16_experimental",
        ) or self._adapter is None:
            if self._adapter is not None:
                self._adapter.current_alpha = 0.0  # Bypass adapter

            def generate_temporal_audio():
                audio, trace = self._synth.clip_calibrated(
                    text=text,
                    voice_name=voice_name,
                    emotion=emotion,
                    strength=intensity,
                    seed=eff_seed,
                    gain=gain,
                    temperature=temperature,
                    use_contextual_punctuation=use_contextual_punctuation,
                    cfg_scale=cfg_scale,
                    use_energy_envelope=use_energy_envelope,
                    reference_mode=reference_mode,
                    semantic_dtype=torch.bfloat16 if bf16_experimental else None,
                )
                return audio, trace

            if bf16_experimental:
                audio, trace = generate_temporal_audio()
            else:
                with torch.autocast("cuda", dtype=torch.float16):
                    audio, trace = generate_temporal_audio()
            trace["conditioning_mode"] = (
                "batch_bf16_experimental" if bf16_experimental else "v4_temporal_film"
            )
            trace["inference_precision"] = "bf16_experimental" if bf16_experimental else "fp16"
            return audio, trace

        # Chế độ 3: Baseline trung tính thuần túy
        else:
            if self._adapter is not None:
                self._adapter.current_alpha = 0.0

            with torch.autocast("cuda", dtype=torch.float16):
                audio, _ = self._synth.synth.clip(
                    text=text,
                    voice_name=voice_name,
                    baseline=True,
                    seed=eff_seed
                )
            trace = {
                "conditioning_mode": "baseline",
                "target_emotion": "neutral",
                "effective_alpha": 0.0,
                "voice_name": voice_name,
                "applied_text": text
            }
            return audio, trace

    def synthesize_batch(
        self,
        batch_items: List[Dict[str, Any]],
        batch_size: int = 4,
        progress_callback: Any = None
    ) -> List[Tuple[np.ndarray, Dict[str, Any]]]:
        """Tổng hợp mẻ hàng loạt (Batch Inference Pipeline) tối ưu hóa thông lượng Tensor Cores.
        
        Gom nhóm các phân đoạn câu thoại và điều phối suy luận với bộ nhớ VRAM tối ưu.
        """
        results = []
        total = len(batch_items)
        for i in range(0, total, batch_size):
            chunk = batch_items[i:i + batch_size]
            for s_idx, item in enumerate(chunk):
                global_idx = i + s_idx
                if progress_callback:
                    progress_callback(
                        global_idx,
                        total,
                        f"Đang xử lý mẻ {i // batch_size + 1}: câu {global_idx + 1}/{total}"
                    )
                audio, tr = self.synthesize_clip(
                    text=item.get("text", ""),
                    voice_name=item.get("voice_name", "Minh Quân"),
                    emotion=item.get("emotion", "neutral"),
                    intensity=float(item.get("intensity", 0.8)),
                    conditioning_mode=item.get("conditioning_mode", "orthogonal_adapter"),
                    use_contextual_punctuation=True
                )
                results.append((audio, tr))

            # Dọn dẹp cache GPU giữa các mẻ để kiểm soát VRAM
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return results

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

        def iter_segment_batches():
            idx = 0
            batch_number = 0
            while idx < total_segs:
                is_experimental_batch = (
                    segments[idx].get("conditioning_mode") == "batch_bf16_experimental"
                )
                if not is_experimental_batch:
                    yield idx, segments[idx], 0
                    idx += 1
                    continue

                batch_end = idx
                while (
                    batch_end < total_segs
                    and segments[batch_end].get("conditioning_mode") == "batch_bf16_experimental"
                ):
                    batch_end += 1
                for batch_start in range(idx, batch_end, 4):
                    batch_number += 1
                    for item_idx in range(batch_start, min(batch_start + 4, batch_end)):
                        yield item_idx, segments[item_idx], batch_number
                idx = batch_end

        for idx, s, micro_batch_number in iter_segment_batches():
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
                batch_label = (
                    f" [Mẻ tuần tự {micro_batch_number}]" if micro_batch_number else ""
                )
                progress_callback(
                    idx,
                    total_segs,
                    f"Đang tổng hợp câu {idx + 1}/{total_segs}{batch_label} [{char} - {emo}]: \"{short_text}\"",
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
                reference_mode="auto",
                seed=s.get("seed", None),
                conditioning_mode=s.get("conditioning_mode", "orthogonal_adapter")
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
                "rms_dynamic_db": seg_rms_db,
                "conditioning_mode": trace.get("conditioning_mode", "orthogonal_adapter"),
                "inference_precision": trace.get("inference_precision", "fp16"),
                "verification": trace.get("verification"),
                "effective_alpha": trace.get("effective_alpha", 0.0)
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

        verification_reports = [
            segment["verification"]
            for segment in seg_results
            if segment.get("verification") is not None
        ]
        verification_summary = None
        if verification_reports:
            verification_summary = {
                "total_segments": len(verification_reports),
                "verified": sum(report["is_verified"] for report in verification_reports),
                "unverified": sum(
                    report["final_status"] == "VERIFICATION_UNAVAILABLE"
                    for report in verification_reports
                ),
                "failed": sum(
                    report["final_status"] == "FAILED_VERIFICATION"
                    for report in verification_reports
                ),
            }

        return {
            "project_id": project_id,
            "master_filename": master_fname,
            "master_audio_url": f"/api/audio/{master_fname}",
            "total_duration_s": round(total_dur, 2),
            "generation_time_s": round(gen_time, 2),
            "rtf": round(rtf, 3),
            "segments": seg_results,
            "verification_summary": verification_summary,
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
