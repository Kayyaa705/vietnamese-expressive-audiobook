import subprocess, os

REPO = r"E:\KLTN"
TOKEN = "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"
REMOTE = f"https://Kayyaa705:{TOKEN}@github.com/Kayyaa705/vietnamese-expressive-audiobook.git"

def run(cmd, cwd=REPO):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding='utf-8', errors='replace')
    out = r.stdout.strip() + ("\n" + r.stderr.strip() if r.stderr.strip() else "")
    print(out[-800:] if len(out) > 800 else out)
    return r.returncode

# 1) Xóa script tạm (chỉ xóa những file không cần giữ)
to_delete = [
    r"E:\KLTN\setup_git_workflow.py",
    r"E:\KLTN\sync_06_gd11.py",
    r"E:\KLTN\compare_06_07.py",
    r"E:\KLTN\check_gd11_content.py",
    r"E:\KLTN\update_csv_gd11.py",
    r"E:\KLTN\final_push.py",
]
for f in to_delete:
    if os.path.exists(f):
        os.remove(f)
        print(f"[DEL] {os.path.basename(f)}")

# Script hữu ích giữ lại: refine_giai_dap_doc.py, push_to_github.bat, health_check_v5_system.py

# 2) Stage mọi thứ còn lại (loại trừ wav lớn qua .gitignore)
print("\n=== git add ===")
run(['git', 'add', '-A'])

print("\n=== staged stat ===")
run(['git', 'diff', '--cached', '--stat'])

# 3) Commit
print("\n=== commit ===")
rc = run(['git', 'commit', '-m',
    'chore(metadata): update GD11 CSV — KichTinh v5.2 + TienNghich FP16-batch entry\n\n'
    '- danh_muc_am_thanh_chuan_hoa_11_ky_thuat.csv: 15→16 entries GD11\n'
    '  * GD11_KichTinh_LaoHac_NamCao_01: 540KB→3129.5KB, kỹ thuật v5.2\n'
    '  * ADD GD11_TienNghich_NhiCan_Chuong01_05_HoiDau: 237585KB, FP16+Batch RTF3.02x\n'
    '- Remove temp scripts: setup_git_workflow, sync_06_gd11, compare_06_07, check_gd11_content\n'
    '- Keep: refine_giai_dap_doc.py, push_to_github.bat, health_check_v5_system.py'
])
print(f"Commit exit: {rc}")

# 4) Push master
print("\n=== push master ===")
rc2 = run(['git', 'push', REMOTE, 'master'])
print(f"Push exit: {rc2}")

# 5) Kiểm tra log cuối
print("\n=== last 3 commits ===")
run(['git', 'log', '--oneline', '-3'])
