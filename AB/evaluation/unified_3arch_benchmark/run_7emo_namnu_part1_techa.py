"""
Bước 1 (Kịch bản 7 Cảm xúc × 2 Giọng Nam/Nữ × 3 Kỹ thuật A, B, C):
  1) Nạp CalibratedSynthesizer + ZeroInitOrthogonalAdapter (orthogonal_adapter_best.pt).
  2) Sinh 14 Anchor Reference clips (7 cảm xúc × Nam Minh Quân / Nữ Thùy Dung) tại
     E:\\KLTN\\AB\\DATASETS\\Unified_7Emotions_NamNu_Refs\\refs_7emo_namnu.json.
  3) Sinh 14 tệp thành phẩm + 2 tệp ghép liền mạch cho Kỹ thuật A tại:
     E:\\Báo cáo\\07_Kho_Am_Thanh_Thuc_Nghiem_Phan_Loai_Theo_Ky_Thuat\\14_KyThuat_A_VieNeu_ContrastiveCFG_Adapter_7CamXuc_NamNu
  4) Hoàn thiện 7 tệp Nữ Thùy Dung + 1 tệp liền mạch Nữ vào thư mục GD13:
     E:\\Báo cáo\\07_Kho_Am_Thanh_Thuc_Nghiem_Phan_Loai_Theo_Ky_Thuat\\13_GD13_Hieu_Chinh_Bieu_Cam_Calibrated_7_Cam_Xuc
"""
from __future__ import annotations

import os
import sys
import json
import time
import shutil
from pathlib import Path

conda_bin = r"C:\Users\TAN DUC\anaconda3\Library\bin"
if os.path.exists(conda_bin):
    try:
        os.add_dll_directory(conda_bin)
    except Exception:
        pass

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(r"E:\KLTN\AB")
CODE_DIR = ROOT / "Unified_Dataset_v1"
STEER_DIR = ROOT / "experiments" / "linear_probing_steering"
for p in (CODE_DIR, STEER_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import soundfile as sf
import torch

from v4_calibrated_inference import CalibratedSynthesizer
from train_orthogonal_adapter import ZeroInitOrthogonalAdapter, EMOTIONS_MAP

ANCHOR_DIR = ROOT / "DATASETS" / "Unified_7Emotions_NamNu_Refs"
ANCHOR_DIR.mkdir(parents=True, exist_ok=True)

OUT_ROOT = Path(r"E:\Báo cáo\07_Kho_Am_Thanh_Thuc_Nghiem_Phan_Loai_Theo_Ky_Thuat")
TECHA_DIR = OUT_ROOT / "14_KyThuat_A_VieNeu_ContrastiveCFG_Adapter_7CamXuc_NamNu"
GD13_DIR = OUT_ROOT / "13_GD13_Hieu_Chinh_Bieu_Cam_Calibrated_7_Cam_Xuc"
TECHA_DIR.mkdir(parents=True, exist_ok=True)
GD13_DIR.mkdir(parents=True, exist_ok=True)

# Ánh xạ 7 cảm xúc chuẩn B0 -> Adapter ESD (5 lớp lõi + 2 ánh xạ dự phòng an toàn)
EMOTION_SPEC = [
    ("01", "neutral",  "Neutral",  "Trung tính", "neutral",  0.00),
    ("02", "happy",    "Happy",    "Vui vẻ",     "happy",    0.40),
    ("03", "sad",      "Sad",      "Buồn bã",    "sad",      0.40),
    ("04", "angry",    "Angry",    "Giận dữ",    "angry",    0.40),
    ("05", "fear",     "Fear",     "Sợ hãi",     "surprise", 0.35),
    ("06", "disgust",  "Disgust",  "Ghê tởm",    "angry",    0.25),
    ("07", "surprise", "Surprise", "Ngạc nhiên", "surprise", 0.40),
]

ANCHOR_CARRIER_TEXTS = {
    "neutral":  "Buổi sáng hôm nay bầu trời trong xanh, từng đàn chim sẻ ríu rít chuyền cành trên hàng cây xanh mát dọc lối đi.",
    "happy":    "Tuyệt vời quá đi mất! Cuối cùng thì cả đội chúng ta đã hoàn thành xuất sắc nhiệm vụ được giao trước thời hạn rồi!",
    "sad":      "Lòng tôi trĩu nặng nỗi buồn khôn nguôi khi nhìn bóng dáng quen thuộc ấy lặng lẽ khuất dần sau màn mưa chiều.",
    "angry":    "Thật không thể chấp nhận nổi thái độ vô trách nhiệm như vậy! Anh hãy dừng ngay những lời biện hộ vô lý đó lại!",
    "fear":     "Cánh cửa gỗ bất ngờ kẽo kẹt mở ra trong bóng tối đặc quánh khiến tim tôi đập thình thịch đầy hoảng loạn!",
    "disgust":  "Thật sự quá kinh tởm và giả tạo! Tôi không muốn nhìn thấy bất kỳ hành động dối trá nào trước mặt mình nữa!",
    "surprise": "Ồ thật không thể ngờ được! Chỉ sau một đêm mà cả khu phố nhỏ đã thay đổi rực rỡ đến ngỡ ngàng như thế này!",
}

TARGET_LITERARY_TEXTS = {
    "neutral":  "Trời về chiều, sương thu phủ mờ con đường đất đỏ dẫn vào xóm vắng ven sông, tiếng lá khô xào xạc theo từng cơn gió thoảng.",
    "happy":    "Trời ơi, thắng lợi rồi anh em ơi! Bao nhiêu công sức thức đêm thức hôm cuối cùng cũng được đền đáp xứng đáng rồi!",
    "sad":      "Khổ thân tôi, ai cho tôi lương thiện đây. Những vết sẹo chằng chịt trên mặt này làm sao xóa được nỗi cay đắng này đây.",
    "angry":    "Câm mồm ngay! Chính các người đã ép tôi đến bước đường cùng, đừng hòng giở cái giọng đạo đức giả ấy ra nữa!",
    "fear":     "Có ai không, cứu tôi với! Tiếng ai rên rỉ giữa đêm khuya thanh vắng thế kia, bóng đen kia đang tiến lại gần tôi rồi!",
    "disgust":  "Hừ, thật bẩn thỉu và đê tiện đến cùng cực! Cút đi ngay, đừng có đem cái thói dối trá ấy lại gần người khác!",
    "surprise": "Ôi thật thế sao trời! Không thể nào tin nổi một kẻ lạnh lùng như hắn mà hôm nay lại biết rơi nước mắt ư!",
}

VOICES = [
    ("Minh Quân", "MinhQuan", "Nam"),
    ("Thùy Dung", "ThuyDung", "Nữ"),
]


def lock_seed(seed: int = 42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def apply_limiter(wav: np.ndarray, limit: float = 0.92) -> np.ndarray:
    pk = float(np.max(np.abs(wav))) if len(wav) else 1.0
    if pk > limit:
        wav = wav * (limit / pk)
    return wav.astype(np.float32)


def main():
    t0 = time.time()
    print("=" * 84)
    print("BƯỚC 1: SINH 14 ANCHOR REF + KỸ THUẬT A (7 CẢM XÚC × 2 GIỌNG NAM/NỮ) + GD13 NỮ")
    print("=" * 84)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        raise RuntimeError("Cần GPU CUDA để chạy VieNeu-TTS.")

    CONFIG_DIR = ROOT / "Output_adversarial_pilot_20261022"
    CHECKPOINT_PATH = CONFIG_DIR / "conditioner/pilot_adversarial_temporal/best.pt"
    cfg = json.loads((CONFIG_DIR / "config.json").read_text(encoding="utf-8"))
    synth = CalibratedSynthesizer(cfg, CHECKPOINT_PATH)
    model = synth.synth.model.to(device)
    sr = synth.synth.sample_rate

    ckpt_path = STEER_DIR / "artifacts" / "direction_b" / "orthogonal_adapter_best.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    adapter = ZeroInitOrthogonalAdapter(
        target_layers=ckpt["target_layers"],
        hidden_size=ckpt["hidden_size"],
        bottleneck_r=ckpt["bottleneck_r"],
    ).to(device)
    adapter.load_state_dict(ckpt["state_dict"])
    adapter.eval()
    adapter.attach_hooks(model.semantic_backbone)

    torch.cuda.reset_peak_memory_stats()
    # Warmup
    adapter.current_emotion_idx = EMOTIONS_MAP["neutral"]
    adapter.current_alpha = 0.0
    lock_seed(42)
    with torch.autocast("cuda", dtype=torch.float16):
        _, _ = synth.synth.clip("Xin chào.", voice_name="Minh Quân", baseline=True, seed=42)

    refs_manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sr": sr,
        "voices": {},
        "target_texts": TARGET_LITERARY_TEXTS,
        "emotion_spec": EMOTION_SPEC,
    }
    techa_timings = []

    for voice_disp, voice_tag, gender_vn in VOICES:
        refs_manifest["voices"][voice_tag] = {
            "voice_display": voice_disp,
            "gender": gender_vn,
            "anchors": {},
        }
        stitched_techa = []
        stitched_gd13_female = []
        pause_arr = np.zeros(int(sr * 0.45), dtype=np.float32)

        print(f"\n--- Giọng {gender_vn}: {voice_disp} ({voice_tag}) ---")
        for code, emo, emo_cap, emo_vn, adapt_emo, alpha_val in EMOTION_SPEC:
            adapter.current_emotion_idx = EMOTIONS_MAP[adapt_emo]
            adapter.current_alpha = alpha_val

            # 1) Sinh Anchor Reference clip ngắn cho giọng & cảm xúc này
            ref_txt = ANCHOR_CARRIER_TEXTS[emo]
            ref_wav_path = ANCHOR_DIR / f"anchor_{voice_tag}_{code}_{emo}.wav"
            lock_seed(42)
            with torch.autocast("cuda", dtype=torch.float16):
                wav_ref, _ = synth.synth.clip(ref_txt, voice_name=voice_disp, baseline=True, seed=42)
            wav_ref = apply_limiter(wav_ref, 0.92)
            sf.write(str(ref_wav_path), wav_ref, sr)
            refs_manifest["voices"][voice_tag]["anchors"][emo] = {
                "wav": str(ref_wav_path),
                "text": ref_txt,
                "sr": sr,
                "dur_s": round(len(wav_ref) / sr, 2),
                "adapter_emo": adapt_emo,
                "alpha": alpha_val,
            }

            # 2) Sinh Tech A target clip
            tgt_txt = TARGET_LITERARY_TEXTS[emo]
            lock_seed(42)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.float16):
                wav_tgt, _ = synth.synth.clip(tgt_txt, voice_name=voice_disp, baseline=True, seed=42)
            torch.cuda.synchronize()
            wall = time.perf_counter() - ts
            wav_tgt = apply_limiter(wav_tgt, 0.92)
            dur = len(wav_tgt) / sr
            rtf = wall / max(dur, 1e-6)

            out_name = f"TechA_{code}_{emo_cap}_{voice_tag}.wav"
            out_path = TECHA_DIR / out_name
            sf.write(str(out_path), wav_tgt, sr)
            stitched_techa.append(wav_tgt)
            stitched_techa.append(pause_arr)
            techa_timings.append({
                "technique": "Tech A",
                "gender": gender_vn,
                "voice": voice_disp,
                "voice_tag": voice_tag,
                "code": code,
                "emotion": emo,
                "emotion_vn": emo_vn,
                "file": str(out_path),
                "dur_s": round(dur, 2),
                "wall_s": round(wall, 3),
                "rtf": round(rtf, 3),
                "sr": sr,
            })

            # Bổ sung Nữ Thùy Dung cho GD13
            if voice_tag == "ThuyDung":
                gd_name = f"GD13_{emo_cap}_ThuyDung_{code}.wav"
                shutil.copy2(out_path, GD13_DIR / gd_name)
                stitched_gd13_female.append(wav_tgt)
                stitched_gd13_female.append(pause_arr)

            print(f"  [TechA|{voice_tag}|{code}_{emo:8s}] a={alpha_val:.2f} -> {adapt_emo:8s} | dur={dur:.2f}s | RTF={rtf:.2f} | {out_name}")

        # Xuất file liền mạch cho mỗi giọng
        stitched_wav = np.concatenate(stitched_techa[:-1])
        stitched_path = TECHA_DIR / f"TechA_LienMach_7CamXuc_{voice_tag}.wav"
        sf.write(str(stitched_path), apply_limiter(stitched_wav, 0.92), sr)
        print(f"  -> Đã xuất ghép liền mạch: {stitched_path.name} ({len(stitched_wav)/sr:.2f}s)")

        if voice_tag == "ThuyDung" and stitched_gd13_female:
            gd_stitched = np.concatenate(stitched_gd13_female[:-1])
            gd_stitched_path = GD13_DIR / "GD13_Doan_Van_Lien_Mach_7_Cam_Xuc_ThuyDung.wav"
            sf.write(str(gd_stitched_path), apply_limiter(gd_stitched, 0.92), sr)
            print(f"  -> Đã bổ sung GD13 Nữ liền mạch: {gd_stitched_path.name}")

    vram_peak = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    refs_manifest["techa_vram_peak_mb"] = vram_peak
    refs_manifest["techa_timings"] = techa_timings

    manifest_path = ANCHOR_DIR / "refs_7emo_namnu.json"
    manifest_path.write_text(json.dumps(refs_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    adapter.remove_hooks()
    print(f"\n[OK] Hoàn tất Bước 1 trong {time.time() - t0:.1f}s (VRAM Peak={vram_peak} MB)")
    print(f"     - Manifest Anchor: {manifest_path}")
    print(f"     - Thư mục Tech A : {TECHA_DIR}")


if __name__ == "__main__":
    main()
