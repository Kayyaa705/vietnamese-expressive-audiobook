"""Đồng bộ các minh chứng kỹ thuật mới nhất vào thư mục:
E:\KLTN\KLTN_HIU_NguyenTanDuc_2311110116_MinhChung\

Danh mục cập nhật:
1. Thư mục 04 (Lớp chiếu đối chiếu SupCon tiếng Việt):
   - Trọng số mới: crosslingual_vietnamese_english_contrastive_head.pt (Val Acc 61.33%)
   - Danh mục mở rộng: vietnamese_manifest_augmented.csv (1.702 mẫu từ VieNeu 140h)
   - Mã nguồn: train_crosslingual_augmented_head.py & extract_vieneu_neutral_anchor.py
2. Thư mục 06 (Kết quả thực nghiệm âm học & Báo cáo M1):
   - Tiến độ Excel mới nhất: Tien_Do_29_Tuan.xlsx
   - Các file Word báo cáo M1 & Tuần 17: Phieu_Chuan_Bi_Bao_Cao_M1, Phieu_Chuan_Bi_Tuan_17, Bao_Cao_Moc_M1
   - Báo cáo đối kháng 2 Bộ Phát & 2 Bộ Nghe: adversarial_dual_speaker_dual_listener_report.json
3. Thư mục 07 (Cặp âm thanh đối chứng A/B):
   - Bổ sung 2 cặp A/B sạch tiếng đối chứng Nam & Nữ (Minh Quân - Angry & Mai Anh - Happy)
"""
import shutil
from pathlib import Path

ROOT = Path(r"e:\KLTN")
MINH_CHUNG = ROOT / "KLTN_HIU_NguyenTanDuc_2311110116_MinhChung"

print("=" * 80)
print("ĐỒNG BỘ MINH CHỨNG VÀO THƯ MỤC GOOGLE DRIVE STAGING")
print("=" * 80)

# 1. Thư mục 04
f04 = MINH_CHUNG / "04_Lop_Chieu_Doi_Chieu_Tieng_Viet_MT2"
files_04 = [
    ROOT / "AB" / "checkpoints" / "crosslingual_vietnamese_english_contrastive_head.pt",
    ROOT / "AB" / "DATASETS" / "Vietnamese_Contrastive_Corpus" / "vietnamese_manifest_augmented.csv",
    ROOT / "AB" / "train_crosslingual_augmented_head.py",
    ROOT / "AB" / "extract_vieneu_neutral_anchor.py"
]
for src in files_04:
    if src.exists():
        dst = f04 / src.name
        shutil.copy2(src, dst)
        print(f"-> [04] Đã chép: {src.name} ({dst.stat().st_size / 1024:.1f} KB)")

# 2. Thư mục 06
f06 = MINH_CHUNG / "06_Ket_Qua_Thuc_Nghiem_Am_Thanh_MOS_CER_KQ4"
files_06 = [
    ROOT / "docs" / "Excel" / "Tien_Do_29_Tuan.xlsx",
    ROOT / "docs" / "Word" / "Phieu_Chuan_Bi_Bao_Cao_M1_NguyenTanDuc_2311110116.docx",
    ROOT / "docs" / "Word" / "Phieu_Chuan_Bi_Tuan_17_NguyenTanDuc_2311110116.docx",
    ROOT / "docs" / "Word" / "Bao_Cao_Moc_M1_NguyenTanDuc_2311110116.docx",
    ROOT / "Output" / "Dual_Speaker_Dual_Listener_Adversarial_Demo" / "adversarial_dual_speaker_dual_listener_report.json"
]
for src in files_06:
    if src.exists():
        dst = f06 / src.name
        shutil.copy2(src, dst)
        print(f"-> [06] Đã chép: {src.name} ({dst.stat().st_size / 1024:.1f} KB)")

# 3. Thư mục 07
f07 = MINH_CHUNG / "07_5_Cap_Am_Thanh_Doi_Chung_A_B"
ab_clean_dir = ROOT / "Output" / "AB_Blind_Listening_Pristine"
for wav in ab_clean_dir.glob("*.wav"):
    dst = f07 / wav.name
    shutil.copy2(wav, dst)
    print(f"-> [07] Đã chép cặp A/B: {wav.name} ({dst.stat().st_size / 1024:.1f} KB)")

print("\n" + "=" * 80)
print("HOÀN TẤT ĐỒNG BỘ TOÀN BỘ MINH CHỨNG LÊN THƯ MỤC DRIVE SẴN SÀNG!")
print("=" * 80)

