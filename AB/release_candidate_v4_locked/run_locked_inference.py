"""
Script Suy luận Tiêu chuẩn hóa từ Gói Trọng số Khóa cứng (Locked Candidate Inference).
Chạy: python run_locked_inference.py
Tự động tải cấu hình và trọng số từ candidate_model_manifest.json để tổng hợp âm thanh.
"""
import sys
import os
import json
import time
from pathlib import Path
import soundfile as sf
import torch

sys.stdout.reconfigure(encoding='utf-8')
BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
CODE_DIR = ROOT_DIR / "Unified_Dataset_v1"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

# Kích hoạt CUDA DLLs nếu có
torch_lib = os.path.join(os.path.dirname(torch.__file__), 'lib')
if os.path.exists(torch_lib):
    try:
        os.add_dll_directory(torch_lib)
    except Exception:
        pass

from v4_calibrated_inference import CalibratedSynthesizer

MANIFEST_PATH = BASE_DIR / "candidate_model_manifest.json"
manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

print("=" * 80)
print(f"KHỞI ĐỘNG SUY LUẬN TỪ BẢN KHÓA CỨNG: {manifest['release_metadata']['candidate_id']}")
print("=" * 80)

cfg_path = BASE_DIR / "configs" / "config.json"
ckpt_path = BASE_DIR / "checkpoints" / "pilot_adversarial_temporal_best.pt"

cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
synthesizer = CalibratedSynthesizer(cfg, ckpt_path)

demo_texts = [
    ("Minh Quân", "happy", "Ôi tuyệt vời làm sao! Dự án khóa luận tốt nghiệp của chúng ta đã chính thức hoàn thành!"),
    ("Minh Quân", "angry", "Đồ hèn nhát! Đã đến lúc phải hành động quyết liệt, không thể chần chừ thêm được nữa!"),
    ("Mai Anh", "sad", "Trời ơi... Sao nỗi buồn này cứ mãi đeo bám tâm can không dứt thế này...")
]

out_demo_dir = BASE_DIR / "demo_outputs"
out_demo_dir.mkdir(parents=True, exist_ok=True)

for i, (voice, emo, txt) in enumerate(demo_texts, start=1):
    t0 = time.time()
    audio, trace = synthesizer.clip_calibrated(
        txt, voice, emotion=emo, strength=1.0, gain="auto",
        temperature=None, use_contextual_punctuation=True
    )
    dur = len(audio) / synthesizer.sample_rate
    rtf = (time.time() - t0) / dur
    out_file = out_demo_dir / f"demo_{i:02d}_{voice}_{emo}.wav"
    sf.write(str(out_file), audio, synthesizer.sample_rate)
    print(f"Sample {i:02d} [{voice:9s} | {emo:8s} | Gain={trace['calibrated_gain']:.2f}]: {dur:.2f}s (RTF={rtf:.2f}x) -> Lưu tại: {out_file.name}")

print("=" * 80)
print(f"Đã hoàn thành sinh {len(demo_texts)} file mẫu từ mô hình khóa cứng. Thư mục: {out_demo_dir}")
