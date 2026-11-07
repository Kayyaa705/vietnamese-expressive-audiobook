"""Thử nghiệm Điều hướng Ngữ điệu Động bằng Prosody Head (Dynamic Neural Prosody Guidance).
Can thiệp trực tiếp vào Hidden States của Decoder trong quá trình Autoregressive Generation:
- Đoạn đầu ("Ôi tuyệt vời quá"): Ép cao độ F0 bổng lên (+0.55 octaves) -> LÊN GIỌNG rõ rệt.
- Đoạn giữa ("dự án sách nói..."): Cao độ bình ổn (+0.10 octaves).
- Đoạn đuôi ("rực rỡ rồi"): Ép cao độ F0 trượt sâu xuống (-0.45 octaves) -> HẠ GIỌNG buông câu tự nhiên, không khựng!
"""
import sys
import json
import time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

ROOT_DIR = Path(r"e:\KLTN")
AB_DIR = ROOT_DIR / "AB"
UNIFIED_DIR = AB_DIR / "Unified_Dataset_v1"
sys.path.append(str(UNIFIED_DIR))
sys.path.append(str(AB_DIR))

from v4_inference import Synthesizer
from v4_common import EMOTIONS

CFG_PATH = AB_DIR / "release_candidate_v4_locked" / "configs" / "config.json"
CKPT_PATH = AB_DIR / "release_candidate_v4_locked" / "checkpoints" / "pilot_adversarial_temporal_best.pt"
OUT_DIR = ROOT_DIR / "Output" / "Dual_Speaker_Dual_Listener_Adversarial_Demo"
OUT_DIR.mkdir(parents=True, exist_ok=True)

cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
synth = Synthesizer(cfg, CKPT_PATH)

if not hasattr(synth.adapter, "prosody_head"):
    raise RuntimeError("Checkpoint adapter does not have prosody_head!")

synth.adapter.requires_grad_(False).eval()
original_decode = synth.model.decode_one_frame

text = "Ôi tuyệt vời quá, dự án sách nói của chúng ta đã thành công rực rỡ rồi."
voice = "Mai Anh"
emotion = "happy"

# Tham số chuẩn
PITCH_SCALE_OCTAVES = 0.5
ENERGY_SCALE_LOG10 = 0.75
ENERGY_ACTIVE_THRESHOLD = -1.5

# 1. Sinh bản Baseline (Không có Prosody Guidance)
print("-> [1] Đang sinh bản Baseline (Không can thiệp F0)...", flush=True)
audio_base, _ = synth.clip(text, voice, emotion, strength=1.0, seed=42, gain=1.38, baseline=False, reference_mode="target")
p_base = OUT_DIR / "test_mai_anh_baseline_no_guidance.wav"
sf.write(str(p_base), audio_base, synth.sample_rate)
print(f"   Đã lưu: {p_base.name} ({len(audio_base)/synth.sample_rate:.2f}s)")

# 2. Sinh bản Dynamic Neural Prosody Guidance (Bản có can thiệp Lên giọng đầu, Hạ giọng đuôi)
# Dự kiến khoảng 55-60 frame (~4.4s)
# Frame 0 -> 22 (0-1.8s): "Ôi tuyệt vời quá" -> Target F0 = +0.55 octaves (LÊN GIỌNG BỔNG)
# Frame 23 -> 42 (1.8-3.4s): "dự án sách nói của chúng ta đã thành công" -> Target F0 = +0.10 octaves
# Frame 43 -> 65 (3.4-5.0s): "rực rỡ rồi." -> Target F0 = -0.45 octaves (HẠ GIỌNG BUÔNG CÂU)

for radius in [0.7, 1.2]:
    print(f"\n-> [2] Đang sinh bản Dynamic Prosody Guidance (Radius = {radius})...", flush=True)
    current_frame = [0]
    
    def dynamic_prosody_guided_decode(hidden, *args, **kwargs):
        f_idx = current_frame[0]
        current_frame[0] += 1
        
        # Xác định target F0 động theo mốc thời gian
        if f_idx < 22:
            target_f0 = 0.55   # Lên giọng mạnh ở đầu
            target_rms = 0.20  # Năng lượng tươi sáng
        elif f_idx < 42:
            target_f0 = 0.10   # Cao độ trung bình ở thân câu
            target_rms = 0.05
        else:
            target_f0 = -0.50  # Hạ giọng sâu ở đuôi ("rực rỡ rồi")
            target_rms = -0.25 # Buông lỏng năng lượng
            
        target_tensor = torch.tensor([target_f0, target_rms], device="cuda", dtype=torch.float32)
        
        with torch.inference_mode(False), torch.enable_grad():
            source = hidden.detach().float()
            probe = source.requires_grad_(True)
            prediction = synth.adapter.prosody_head(probe)
            
            predicted_voice = torch.sigmoid(prediction[:, 2]).detach() > 0.5
            predicted_active = prediction[:, 1].detach() > ENERGY_ACTIVE_THRESHOLD
            
            terms = []
            if bool(predicted_voice.any()):
                terms.append(((prediction[predicted_voice, 0] - target_tensor[0]) / PITCH_SCALE_OCTAVES).square().mean())
            if bool(predicted_active.any()):
                terms.append(((prediction[predicted_active, 1] - target_tensor[1]) / ENERGY_SCALE_LOG10).square().mean())
                
            if terms:
                objective = torch.stack(terms).mean()
                gradient = torch.autograd.grad(objective, probe, only_inputs=True)[0]
                norm = gradient.flatten(1).norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)
                delta = -float(radius) * gradient / norm.view(-1, 1)
                adjusted = (source + delta).to(hidden.dtype)
            else:
                adjusted = hidden
                
        return original_decode(adjusted, *args, **kwargs)

    synth.model.decode_one_frame = dynamic_prosody_guided_decode
    try:
        audio_guided, _ = synth.clip(text, voice, emotion, strength=1.0, seed=42, gain=1.38, baseline=False, reference_mode="target")
        # Headroom limiter
        peak = float(np.max(np.abs(audio_guided)))
        if peak > 0.92:
            audio_guided = audio_guided * (0.92 / peak)
            
        p_guided = OUT_DIR / f"test_mai_anh_dynamic_guidance_r{str(radius).replace('.', 'p')}.wav"
        sf.write(str(p_guided), audio_guided, synth.sample_rate)
        print(f"   Đã lưu: {p_guided.name} ({len(audio_guided)/synth.sample_rate:.2f}s)")
    finally:
        synth.model.decode_one_frame = original_decode

print("\n" + "=" * 80, flush=True)
print("HOÀN TẤT THỬ NGHIỆM ĐIỀU HƯỚNG CAO ĐỘ ĐỘNG!", flush=True)
print("=" * 80, flush=True)

