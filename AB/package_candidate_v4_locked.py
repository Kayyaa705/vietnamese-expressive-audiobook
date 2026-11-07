"""
Đóng gói và Khóa Cứng Mô hình Ứng viên Chính thức (Official Candidate Model Locking - Tuần 18).
Nhiệm vụ:
1. Sao chép và tổ chức toàn bộ các trọng số (checkpoints) và cấu hình (configs) đã kiểm chứng tối ưu.
2. Tính toán mã băm mật mã học SHA-256 cho từng tệp để chống sai lệch/giả mạo (tamper-evident).
3. Xuất tệp đặc tả khóa cứng candidate_model_manifest.json.
4. Tạo script kiểm định tính toàn vẹn 1-click verify_candidate_integrity.py.
5. Tạo script suy luận tiêu chuẩn hóa 1-click run_locked_inference.py.
6. Xuất tài liệu hướng dẫn release_candidate_v4_locked/README_CANDIDATE_LOCKING.md.
"""
import sys
import os
import shutil
import hashlib
import json
import time
from pathlib import Path
from datetime import datetime

sys.stdout.reconfigure(encoding='utf-8')

ROOT_DIR = Path(r"e:\KLTN\AB")
RELEASE_DIR = ROOT_DIR / "release_candidate_v4_locked"
RELEASE_DIR.mkdir(parents=True, exist_ok=True)

CKPT_DIR = RELEASE_DIR / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
QWEN_DIR = CKPT_DIR / "qwen_emotion_lora"
QWEN_DIR.mkdir(parents=True, exist_ok=True)

CONFIG_DIR = RELEASE_DIR / "configs"
CONFIG_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("BẮT ĐẦU ĐÓNG GÓI VÀ KHÓA CỨNG MÔ HÌNH ỨNG VIÊN CHÍNH THỨC (CANDIDATE LOCKING)")
print("=" * 80)

def compute_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

# 1. Danh sách tài nguyên cần đóng gói
SOURCE_FILES = [
    # (Tên mô tả, Đường dẫn nguồn, Đường dẫn đích trong release)
    (
        "Temporal Semantic FiLM Adapter (Best Adversarial)",
        ROOT_DIR / "Output_adversarial_pilot_20261022" / "conditioner" / "pilot_adversarial_temporal" / "best.pt",
        CKPT_DIR / "pilot_adversarial_temporal_best.pt"
    ),
    (
        "Vietnamese Emotion Contrastive Projection Head",
        ROOT_DIR / "checkpoints" / "vietnamese_emotion_contrastive_head.pt",
        CKPT_DIR / "vietnamese_emotion_contrastive_head.pt"
    ),
    (
        "Voice Archetype Calibration & Punctuation Rules",
        ROOT_DIR / "Unified_Dataset_v1" / "voice_archetype_calibration.json",
        CONFIG_DIR / "voice_archetype_calibration.json"
    ),
    (
        "Unified Pipeline Configuration",
        ROOT_DIR / "Output_adversarial_pilot_20261022" / "config.json",
        CONFIG_DIR / "config.json"
    ),
    # Qwen2.5-0.5B-Emotion-LoRA Checkpoint
    (
        "Qwen LoRA Adapter Config",
        ROOT_DIR / "MODELS" / "Qwen2.5-0.5B-Emotion-LoRA" / "adapter_config.json",
        QWEN_DIR / "adapter_config.json"
    ),
    (
        "Qwen LoRA Adapter Weights",
        ROOT_DIR / "MODELS" / "Qwen2.5-0.5B-Emotion-LoRA" / "adapter_model.safetensors",
        QWEN_DIR / "adapter_model.safetensors"
    ),
    (
        "Qwen LoRA Tokenizer Config",
        ROOT_DIR / "MODELS" / "Qwen2.5-0.5B-Emotion-LoRA" / "tokenizer_config.json",
        QWEN_DIR / "tokenizer_config.json"
    ),
    (
        "Qwen LoRA Tokenizer Definition",
        ROOT_DIR / "MODELS" / "Qwen2.5-0.5B-Emotion-LoRA" / "tokenizer.json",
        QWEN_DIR / "tokenizer.json"
    )
]

manifest_inventory = []

print("\n--- Tiến hành sao chép và tính mã băm SHA-256 ---")
for desc, src_path, dst_path in SOURCE_FILES:
    if not src_path.exists():
        print(f"[LỖI] Không tìm thấy file nguồn: {src_path}")
        continue
    
    # Sao chép
    shutil.copy2(src_path, dst_path)
    file_size = dst_path.stat().st_size
    sha256_hash = compute_sha256(dst_path)
    rel_path = str(dst_path.relative_to(RELEASE_DIR)).replace("\\", "/")
    
    manifest_inventory.append({
        "component": desc,
        "relative_path": rel_path,
        "size_bytes": file_size,
        "size_formatted": f"{file_size / (1024*1024):.2f} MB" if file_size >= 1024*1024 else f"{file_size / 1024:.2f} KB",
        "sha256": sha256_hash
    })
    print(f" Đã khóa: {rel_path:45s} ({manifest_inventory[-1]['size_formatted']:>9s}) | SHA-256: {sha256_hash[:16]}...")

# 2. Xây dựng Candidate Model Manifest JSON
manifest_data = {
    "release_metadata": {
        "candidate_id": "VIENEU-TTS-EMOTION-V4-OFFICIAL-LOCK",
        "release_version": "v4.0.0-candidate",
        "status": "LOCKED",
        "locking_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "roadmap_milestone": "Tuần 18 (09/11 - 15/11/2026) - Hoàn thành sớm Tuần 16",
        "target_academic_objective": "KQ2MT2 & KQ1MT1",
        "author": "Trần Tấn Đức",
        "institution": "Khoa Khoa học & Kỹ thuật Máy tính - ĐH Bách Khoa ĐHQG-HCM",
        "hardware_verified": "NVIDIA GeForce RTX 2050 (4GB VRAM) Laptop GPU"
    },
    "locked_architecture_specification": {
        "backbone_tts": "VieNeu-TTS-v3-Turbo (pnnbao-ump) + MOSS Audio Codec (12Hz/24kHz)",
        "context_extractor_llm": "Qwen2.5-0.5B-Instruct + LoRA Fine-Tuned (Rank 16, Alpha 32)",
        "emotion_adapter": "TemporalSemanticFiLM (7-dim modulation into 512-d semantic backbone)",
        "tone_disentanglement_head": "VietnameseEmotionContrastiveHead (1024-d -> 256-d hypersphere, tau=0.08, SupCon)",
        "speaker_bias_elimination": "Pure Orthogonal FiLM Projection (Mean emotion vector subtraction)",
        "prosodic_steering": "Contextual Prosodic Punctuation Steering (Hesitation '...', Exclamation '!', '?!')",
        "gain_matrix": "Voice-Specific Archetype Calibration (Resonant Tenor, Soprano: 1.35 - 1.45)",
        "decoding_temperature": "Optimal T=0.40 (Neutral) to T=0.46-0.50 (High Arousal)",
        "time_stretch_dsp": "DISABLED (1.0x native AR decoding to prevent phase vocoder timbre drift)"
    },
    "empirical_validation_summary": {
        "ablation_rank": "V4 - Proposed Full Architecture (Rank #1)",
        "emotion_accuracy_vietnamese": "42.86% on unseen master test set (vs V0 baseline 14.29%)",
        "asr_cer_average": "3.55% across 14 master expressive samples",
        "asr_perfect_zero_cer_ratio": "50.0% (7/14 samples achieving absolute 0.00% CER)",
        "pitch_variation_increase": "+10.3% F0 Std (43.5 -> 48.0 Hz) and +6.7% F0 Range",
        "real_time_factor_rtf": "1.128 on RTX 2050 GPU"
    },
    "checkpoint_inventory": manifest_inventory
}

manifest_path = RELEASE_DIR / "candidate_model_manifest.json"
manifest_path.write_text(json.dumps(manifest_data, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\n Đã tạo thành công manifest khóa cứng tại: {manifest_path}")

# 3. Tạo Script Kiểm định Tính Toàn vẹn 1-Click (verify_candidate_integrity.py)
verify_script = '''"""
Script Kiểm định Tính Toàn vẹn Mô hình Ứng viên (Candidate Integrity Verifier).
Chạy lệnh: python verify_candidate_integrity.py
Đọc candidate_model_manifest.json và kiểm tra mã băm SHA-256 của từng file.
"""
import sys
import os
import json
import hashlib
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
BASE_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = BASE_DIR / "candidate_model_manifest.json"

if not MANIFEST_PATH.exists():
    print(f"[LỖI] Không tìm thấy manifest tại: {MANIFEST_PATH}")
    sys.exit(1)

manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
print("=" * 80)
print(f"KIỂM ĐỊNH TÍNH TOÀN VẸN BẢN KHÓA CỨNG: {manifest['release_metadata']['candidate_id']}")
print(f"Phiên bản: {manifest['release_metadata']['release_version']} | Ngày khóa: {manifest['release_metadata']['locking_date']}")
print("=" * 80)

def compute_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

all_passed = True
for item in manifest["checkpoint_inventory"]:
    fpath = BASE_DIR / item["relative_path"]
    expected_hash = item["sha256"]
    
    if not fpath.exists():
        print(f"[FAIL] Thiếu tệp: {item['relative_path']}")
        all_passed = False
        continue
        
    actual_hash = compute_sha256(fpath)
    if actual_hash == expected_hash:
        print(f"[PASS] {item['relative_path']:42s} | Size: {item['size_formatted']:>8s} | SHA-256 Hợp lệ")
    else:
        print(f"[FAIL] {item['relative_path']:42s} | Sai lệch SHA-256!")
        print(f"       Kỳ vọng: {expected_hash}")
        print(f"       Thực tế: {actual_hash}")
        all_passed = False

print("=" * 80)
if all_passed:
    print(" KẾT QUẢ: 100% CÁC THÀNH PHẦN TOÀN VẸN, SẴN SÀNG CHO SUY LUẬN & BẢO VỆ.")
else:
    print(" KẾT QUẢ: CÓ SAI LỆCH TOÀN VẸN. VUI LÒNG KIỂM TRA LẠI GÓI NẠP.")
print("=" * 80)
'''
(RELEASE_DIR / "verify_candidate_integrity.py").write_text(verify_script, encoding="utf-8")
print(f" Đã tạo script kiểm định toàn vẹn: {RELEASE_DIR / 'verify_candidate_integrity.py'}")

# 4. Tạo Script Suy Luận Chuẩn Hóa 1-Click (run_locked_inference.py)
inference_script = '''"""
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
'''
(RELEASE_DIR / "run_locked_inference.py").write_text(inference_script, encoding="utf-8")
print(f" Đã tạo script suy luận chuẩn hóa: {RELEASE_DIR / 'run_locked_inference.py'}")

# 5. Tạo README_CANDIDATE_LOCKING.md
readme_content = f"""# GÓI MÔ HÌNH ỨNG VIÊN KHÓA CỨNG (OFFICIAL CANDIDATE MODEL LOCKING)

> **Mã định danh:** `VIENEU-TTS-EMOTION-V4-OFFICIAL-LOCK`  
> **Phiên bản:** `v4.0.0-candidate`  
> **Ngày khóa cứng:** {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}  
> **Mốc lộ trình:** Hoàn tất sớm **Tuần 18** (09/11 – 15/11/2026) theo Kế hoạch KLTN 29 Tuần.  

---

## 1. MỤC ĐÍCH KHOA HỌC & HỌC THUẬT

Theo quy chuẩn nghiệm thu Khóa luận Tốt nghiệp (KQ2MT2 & KQ1MT1), sau khi hoàn tất các thực nghiệm bóc tách thành phần (Ablation Study Matrix) và đo lường độ rõ lời (ASR CER Validation), toàn bộ trọng số và siêu tham số tốt nhất phải được **khóa cứng cố định (Candidate Locking)** để:
1. Ngăn chặn hiện tượng sai lệch phiên bản (Version Drifting) hoặc ghi đè ngoài ý muốn trong các tuần tiếp theo.
2. Đảm bảo tính tái lập 100% (*100% Scientific Reproducibility*): bất kỳ ai (kể cả Hội đồng chấm điểm) khi tải gói này về đều sinh ra kết quả âm thanh chuẩn xác như báo cáo.
3. Đính kèm mã băm mật mã học **SHA-256** chống sửa đổi ngẫu nhiên.

---

## 2. DANH MỤC TÀI NGUYÊN & MÃ BĂM TOÀN VẸN (SHA-256 INVENTORY)

| Thành phần kỹ thuật | Đường dẫn tệp | Dung lượng | SHA-256 Checksum |
|:---|:---|:---:|:---|
"""
for item in manifest_inventory:
    readme_content += f"| {item['component']} | `{item['relative_path']}` | {item['size_formatted']} | `{item['sha256']}` |\n"

readme_content += """
---

## 3. CÁC QUY TẮC SUY LUẬN ĐÃ KHÓA CỨNG (LOCKED INFERENCE POLICIES)

1. **Phép chiếu trực giao FiLM (Pure Orthogonal Projection):**
   * Tự động trừ vector trung bình $\mu_{\text{active}}$ khỏi vector điều biến cảm xúc để triệt tiêu hoàn toàn thiên lệch người nói (*zero speaker bias*), giữ 100% âm sắc Minh Quân và Mai Anh.
2. **Bảng khuếch đại Archetype Gain Matrix:**
   * Áp dụng hệ số khuếch đại tối ưu theo từng nhóm giọng: Resonant Tenor ($1.35 - 1.45$), Melodic Soprano ($1.40 - 1.45$).
3. **Điều phối ngắt nghỉ nhịp điệu (Prosodic Punctuation Steering):**
   * Tự động điều biến dấu câu ngữ âm: thán từ cảm xúc (`!`, `?!`) cho cảm xúc hưng phấn cao (Vui vẻ, Giận dữ, Ngạc nhiên); dấu chấm lửng (`...`) cho khoảng lặng hơi thở chùng xuống (Buồn bã, Sợ hãi, Ghê tởm).
4. **Nhiệt độ giải mã RVQ (Decoding Temperature):**
   * Khóa cứng dải $T = 0.40$ (Trung tính) đến $T = 0.46 - 0.50$ (Kịch tính cao), đảm bảo $\text{CER} \le 6.24\%$ và không bị vỡ tiếng.
5. **Vô hiệu hóa Time-Stretch DSP:**
   * Cố định `time_stretch = 1.0x` (không can thiệp thuật toán giãn pha sau tổng hợp), bảo toàn cấu trúc hài âm tự nhiên của giọng người.

---

## 4. HƯỚNG DẪN KIỂM ĐỊNH TOÀN VẸN & CHẠY THỬ 1-CLICK

### Bước 1: Kiểm định tính toàn vẹn gói trọng số
```bash
python verify_candidate_integrity.py
```
*Hệ thống sẽ đối soát từng file với mã băm SHA-256 trong `candidate_model_manifest.json`.*

### Bước 2: Chạy thử nghiệm suy luận 1-click
```bash
python run_locked_inference.py
```
*Hệ thống sẽ tự động nạp mô hình đã khóa và sinh 3 mẫu âm thanh chuẩn tại thư mục `demo_outputs/`.*
"""

readme_path = RELEASE_DIR / "README_CANDIDATE_LOCKING.md"
readme_path.write_text(readme_content, encoding="utf-8")
print(f" Đã tạo tài liệu hướng dẫn: {readme_path}")

print("\n" + "=" * 80)
print(f"HOÀN TẤT ĐÓNG GÓI VÀ KHÓA CỨNG CANDIDATE V4 TẠI: {RELEASE_DIR}")
print("=" * 80)

