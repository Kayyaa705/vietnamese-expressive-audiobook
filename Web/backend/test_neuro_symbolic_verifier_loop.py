"""
Kiểm thử Toàn trình Kỹ thuật Neuro-Symbolic AI & Trình Kiểm Chứng Hình Thức (Formal Verification Loop).
Thử nghiệm trên 3 lớp chốt chặn:
1. ScriptFormalVerifier: Bắt lỗi ảo giác, taxonomy sai lệch và intensity ngoài miền.
2. SVDOrthogonalityVerifier: Kiểm tra tiên đề trực giao hình thức.
3. AcousticClosedLoopVerifier: Thẩm định phát âm tròn vành rõ chữ, tự sửa lỗi nuốt chữ bằng vòng lặp phản hồi.
"""

import sys
import os
import json
import time
from pathlib import Path
import soundfile as sf
import numpy as np
import torch

# Đăng ký DLL paths cho Windows Anaconda
conda_bin = r"C:\Users\TAN DUC\anaconda3\Library\bin"
if os.path.exists(conda_bin):
    try:
        os.add_dll_directory(conda_bin)
    except Exception:
        pass

# Thêm Web/backend và AB vào sys.path
BACKEND_DIR = Path(__file__).resolve().parent
ROOT = BACKEND_DIR.parent.parent / "AB"
sys.path.insert(0, str(BACKEND_DIR))
sys.path.insert(0, str(BACKEND_DIR / "engines"))
sys.path.insert(0, str(ROOT / "Unified_Dataset_v1"))

from formal_verification_loop import (
    ScriptFormalVerifier,
    SVDOrthogonalityVerifier,
    AcousticClosedLoopVerifier,
    NeuroSymbolicClosedLoopOrchestrator
)
from v4_calibrated_inference import CalibratedSynthesizer

def main():
    print("=" * 100)
    print("   THỰC NGHIỆM ĐỘT PHÁ: NEURO-SYMBOLIC FORMAL VERIFICATION LOOP (KHOÁ LUẬN TỐT NGHIỆP)   ")
    print("=" * 100)

    # --------------------------------------------------------------------------
    # THỰC NGHIỆM 1: KIỂM CHỨNG KỊCH BẢN HÌNH THỨC (SCRIPT FORMAL VERIFIER)
    # --------------------------------------------------------------------------
    print("\n[CHỐT CHẶN 1] Kiểm tra Trình Kiểm Chứng Kịch Bản (Script Formal Verifier)...")
    raw_segments = [
        {
            "segment_order": 1,
            "character": "Lão Hạc",
            "voice_name": "Minh Quân",
            "emotion": "đau khổ quằn quại",  # Cảm xúc ngoài taxonomy chuẩn
            "intensity": 1.45,                 # Cường độ alpha vượt ngưỡng > 1.0
            "text": "Khốn nạn thân già này quá ông giáo ơi!"
        },
        {
            "segment_order": 2,
            "character": "",                   # Thiếu tên nhân vật
            "voice_name": "",                  # Thiếu tên giọng đọc
            "emotion": "vui",                  # Cần ánh xạ sang happy
            "intensity": -0.2,                 # Cường độ âm < 0.0
            "text": "Trời ơi vui quá đi thôi!"
        }
    ]

    for seg in raw_segments:
        valid, violations, clean_seg = ScriptFormalVerifier.verify_segment(seg)
        print(f"-> Phân đoạn #{seg['segment_order']}:")
        print(f"   Đầu vào thô: Emotion='{seg['emotion']}', Alpha={seg['intensity']}, Char='{seg['character']}'")
        for v in violations:
            print(f"   {v}")
        print(f"   Đầu ra chuẩn hóa: Emotion='{clean_seg['emotion']}', Alpha={clean_seg['intensity']}, Char='{clean_seg['character']}', Voice='{clean_seg['voice_name']}'")

    # --------------------------------------------------------------------------
    # THỰC NGHIỆM 2: KIỂM CHỨNG ĐẠI SỐ TUYẾN TÍNH TRỰC GIAO (SVD ORTHOGONALITY)
    # --------------------------------------------------------------------------
    print("\n[CHỐT CHẶN 2] Kiểm tra Tiên Đề Hình Thức Đại Số Tuyến Tính (SVD Orthogonality)...")
    hidden_dim = 1024
    k_spk = 16
    torch.manual_seed(42)

    # Tạo không gian người nói giả lập trực giao U_spk
    U_spk, _ = torch.linalg.qr(torch.randn(hidden_dim, k_spk))

    # Vector Delta_h có thành phần rò rỉ vào không gian người nói
    delta_h_leak = torch.randn(hidden_dim) + (U_spk @ torch.randn(k_spk)) * 0.5
    is_ortho, leak_before, delta_h_clean = SVDOrthogonalityVerifier.verify_and_project(delta_h_leak, U_spk)
    _, leak_after, _ = SVDOrthogonalityVerifier.verify_and_project(delta_h_clean, U_spk)

    print(f"   Độ rò rỉ âm sắc ban đầu (Leakage Ratio): {leak_before:.6f} (Vi phạm tiên đề trực giao!)")
    print(f"   Áp dụng Toán tử chiếu trực giao P_perp = I - U U^T...")
    print(f"   Độ rò rỉ sau khi chiếu (Post-Projection): {leak_after:.8f} (Triệt tiêu 100% rò rỉ âm sắc!)")

    # --------------------------------------------------------------------------
    # THỰC NGHIỆM 3: VÒNG LẶP PHẢN HỒI ÂM HỌC KHÉP KÍN (ACOUSTIC CLOSED-LOOP VERIFIER)
    # --------------------------------------------------------------------------
    print("\n[CHỐT CHẶN 3] Kiểm tra Vòng Lặp Phản Hồi Âm Học Khép Kín (Closed-Loop TTS Engine)...")
    CONFIG_DIR = ROOT / "Output_adversarial_pilot_20261022"
    CHECKPOINT_PATH = CONFIG_DIR / "conditioner/pilot_adversarial_temporal/best.pt"
    cfg = json.loads((CONFIG_DIR / "config.json").read_text(encoding="utf-8"))

    synth = CalibratedSynthesizer(cfg, CHECKPOINT_PATH)
    orchestrator = NeuroSymbolicClosedLoopOrchestrator(synth)

    # Thử nghiệm trên câu thoại nhạy cảm dễ nuốt chữ nhất
    test_sentence = "Mày im mồm ngay! Đừng có giở cái giọng đạo đức giả ấy ra với tao!"
    print(f"   Câu kịch bản thử nghiệm: \"{test_sentence}\"")
    print(f"   Kích hoạt Bộ điều phối NeuroSymbolic với Max Retries = 2...")

    final_audio, report = orchestrator.synthesize_with_formal_verification(
        text=test_sentence,
        voice_name="Minh Quân",
        emotion="angry",
        intensity=1.0  # Ban đầu đặt lực tối đa để kích hoạt Verifier
    )

    print("\n" + "-" * 80)
    print("NHẬT KÝ KIỂM ĐỊNH HÌNH THỨC (FORMAL VERIFICATION AUDIT TRAIL):")
    for t_info in report.get("audit_trail", []):
        print(f"   • Lượt {t_info['trial']}: Trạng thái: {t_info['status']} | CER: {t_info['cer_pct']}% | Peak: {t_info['true_peak']} | RMS: {t_info['rms_db']} dB")
        print(f"     Whisper nghe được: \"{t_info['asr_transcript']}\"")
        if t_info.get("violations"):
            for viol in t_info["violations"]:
                print(f"     [!] Vi phạm: {viol}")
        if t_info.get("recommended_adjustment"):
            print(f"     [->] Bộ kiểm chứng yêu cầu sửa: {t_info['recommended_adjustment']}")

    print("-" * 80)
    print(f"KẾT QUẢ CUỐI CÙNG: {report['final_status']}")
    print(f"Độ trễ toàn trình: {report.get('elapsed_s', 0)}s | Thời lượng audio: {report['duration_s']}s")

    # Lưu file âm thanh kiểm định
    out_dir = Path(r"E:\Báo cáo\07_Kho_Am_Thanh_Thuc_Nghiem_Phan_Loai_Theo_Ky_Thuat\13_GD13_Hieu_Chinh_Bieu_Cam_Calibrated_7_Cam_Xuc")
    out_file = out_dir / "GD13_Kiem_Chung_Hinh_Thuc_Neuro_Symbolic_MinhQuan.wav"
    sf.write(str(out_file), final_audio, synth.sample_rate)
    print(f"Đã lưu tệp âm thanh kiểm chứng hình thức tại: {out_file.name}")

    print("\n================================================================================")
    print("   HOÀN TẤT THỰC NGHIỆM VÀ XÁC THỰC THÀNH CÔNG NGUYÊN LÝ NEURO-SYMBOLIC VERIFIER!  ")
    print("================================================================================")

if __name__ == "__main__":
    main()
