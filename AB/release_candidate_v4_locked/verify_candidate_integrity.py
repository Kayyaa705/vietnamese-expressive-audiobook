"""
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
