"""Tạo các cặp âm thanh Thẩm Âm Mù A/B Chuẩn hóa (Pristine A/B Blind Listening Pairs).
Quy chuẩn kiểm thử khoa học:
- Cùng một giọng đọc, cùng một câu văn.
- Mẫu A (Baseline): KHÔNG gắn FiLM Adapter (Giọng đọc trung tính chuẩn phòng thu gốc).
- Mẫu B (Proposed): CÓ gắn FiLM Adapter (Điều biến cảm xúc nội tại, không gradient perturbation, không rè).
"""
import sys
import json
from pathlib import Path
import soundfile as sf
import numpy as np

ROOT_DIR = Path(r"e:\KLTN")
AB_DIR = ROOT_DIR / "AB"
UNIFIED_DIR = AB_DIR / "Unified_Dataset_v1"
sys.path.append(str(UNIFIED_DIR))
sys.path.append(str(AB_DIR))

from v4_expressive_synthesizer import ExpressiveSynthesizer

CFG_PATH = AB_DIR / "release_candidate_v4_locked" / "configs" / "config.json"
CKPT_PATH = AB_DIR / "release_candidate_v4_locked" / "checkpoints" / "pilot_adversarial_temporal_best.pt"
OUT_DIR = ROOT_DIR / "Output" / "AB_Blind_Listening_Pristine"
OUT_DIR.mkdir(parents=True, exist_ok=True)

cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
synth = ExpressiveSynthesizer(cfg, CKPT_PATH)

cases = [
    {
        "id": "pair1_minh_quan_angry",
        "speaker": "Minh Quân",
        "gender": "Nam",
        "emotion": "angry",
        "text": "Sao anh lại có thể làm ra cái chuyện vô lý và tắc trách đến như thế hả?!",
        "params": {"gain": 1.35, "cfg": 1.25, "temperature": 0.45}
    },
    {
        "id": "pair2_mai_anh_happy",
        "speaker": "Mai Anh",
        "gender": "Nữ",
        "emotion": "happy",
        "text": "Ôi tuyệt vời quá, dự án sách nói của chúng ta đã thành công rực rỡ rồi!",
        "params": {"gain": 1.35, "cfg": 1.25, "temperature": 0.45}
    }
]

for c in cases:
    cid = c["id"]
    spk = c["speaker"]
    emo = c["emotion"]
    txt = c["text"]
    
    print(f"\n-> Đang tạo cặp A/B: {spk} ({emo})...", flush=True)
    
    # 1. MẪU A: BASELINE KHÔNG GẮN ADAPTER CẢM XÚC
    audio_a, _ = synth.clip_expressive(
        text=txt,
        voice_name=spk,
        emotion="neutral",
        strength=0.0,
        gain=1.0,
        cfg_scale=1.0,
        temperature=0.40,
        use_contextual_punctuation=False,
        use_energy_envelope=False
    )
    # Headroom an toàn
    peak_a = float(np.max(np.abs(audio_a)))
    if peak_a > 0.92: audio_a = audio_a * (0.92 / peak_a)
    path_a = OUT_DIR / f"{cid}_sample_A_no_adapter_baseline.wav"
    sf.write(str(path_a), audio_a.astype(np.float32), synth.sample_rate)
    print(f"   [Mẫu A - Không Adapter] Đã lưu: {path_a.name} ({len(audio_a)/synth.sample_rate:.2f}s)")

    # 2. MẪU B: CÓ GẮN ADAPTER CẢM XÚC (FiLM Orthogonal)
    audio_b, _ = synth.clip_expressive(
        text=txt,
        voice_name=spk,
        emotion=emo,
        strength=1.0,
        gain=c["params"]["gain"],
        cfg_scale=c["params"]["cfg"],
        temperature=c["params"]["temperature"],
        use_contextual_punctuation=False,
        use_energy_envelope=False
    )
    peak_b = float(np.max(np.abs(audio_b)))
    if peak_b > 0.92: audio_b = audio_b * (0.92 / peak_b)
    path_b = OUT_DIR / f"{cid}_sample_B_with_adapter_emotional.wav"
    sf.write(str(path_b), audio_b.astype(np.float32), synth.sample_rate)
    print(f"   [Mẫu B - Có Adapter]    Đã lưu: {path_b.name} ({len(audio_b)/synth.sample_rate:.2f}s)")

print("\n" + "=" * 80, flush=True)
print("HOÀN TẤT TẠO CÁC CẶP ÂM THANH THẨM ÂM MÙ A/B SẠCH TIẾNG!", flush=True)
print("=" * 80, flush=True)

