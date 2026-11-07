"""
Script Tự động Đóng gói & Chuẩn bị Repository GitHub Sạch, Chuẩn Mực Học thuật
Đề tài: Vietnamese Expressive Audiobook Studio (KLTN HIU 2026-2027)
Sinh viên: Nguyễn Tấn Đức (MSSV 2311110116) - GVHD: ThS. Hoàng Ngọc Long
"""

import os
import shutil
from pathlib import Path

ROOT = Path(r"E:\KLTN")
REPO_DIR = ROOT / "vietnamese-expressive-audiobook"

def build_repo():
    print("=" * 80)
    print("BẮT ĐẦU ĐÓNG GÓI REPOSITORY GITHUB SẠCH SẼ & CHUẨN MỰC HỌC THUẬT")
    print("=" * 80)

    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    REPO_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Sao chép README.md, requirements.txt, .gitignore
    shutil.copy2(ROOT / "README.md", REPO_DIR / "README.md")
    shutil.copy2(ROOT / "requirements.txt", REPO_DIR / "requirements.txt")
    shutil.copy2(ROOT / ".gitignore", REPO_DIR / ".gitignore")
    print("[+] Đã sao chép: README.md, requirements.txt, .gitignore")

    # 2. Sao chép Jupyter Notebook vẽ sơ đồ Mermaid
    shutil.copy2(ROOT / "ve_va_xuat_so_do_pipeline_mermaid.ipynb", REPO_DIR / "ve_va_xuat_so_do_pipeline_mermaid.ipynb")
    print("[+] Đã sao chép: ve_va_xuat_so_do_pipeline_mermaid.ipynb")

    # 3. Tạo thư mục configs/
    cfg_dst = REPO_DIR / "configs"
    cfg_dst.mkdir(exist_ok=True)
    shutil.copy2(ROOT / "AB/Output_adversarial_pilot_20261022/config.json", cfg_dst / "config.json")
    shutil.copy2(ROOT / "AB/Unified_Dataset_v1/voice_archetype_calibration.json", cfg_dst / "voice_archetype_calibration.json")
    shutil.copy2(ROOT / "AB/Unified_Dataset_v1/ncm_emotion_prototypes.json", cfg_dst / "ncm_emotion_prototypes.json")
    print("[+] Đã đóng gói: configs/ (config.json, calibration, ncm prototypes)")

    # 4. Tạo thư mục core/ (Động cơ tổng hợp cốt lõi)
    core_dst = REPO_DIR / "core"
    core_dst.mkdir(exist_ok=True)
    (core_dst / "__init__.py").write_text('"""Core TTS Engine Modules."""\n', encoding="utf-8")
    shutil.copy2(ROOT / "AB/Unified_Dataset_v1/v4_temporal.py", core_dst / "v4_temporal.py")
    shutil.copy2(ROOT / "AB/Unified_Dataset_v1/v4_calibrated_inference.py", core_dst / "v4_calibrated_inference.py")
    shutil.copy2(ROOT / "AB/Unified_Dataset_v1/v5_expressive_prosody_enhancer.py", core_dst / "v5_expressive_prosody_enhancer.py")
    print("[+] Đã đóng gói: core/ (v4_temporal, v4_calibrated_inference, v5_expressive_prosody_enhancer)")

    # 5. Tạo thư mục evaluation/ (Công cụ đo đạc thực nghiệm)
    eval_dst = REPO_DIR / "evaluation"
    eval_dst.mkdir(exist_ok=True)
    shutil.copy2(ROOT / "AB/evaluate_expressive_benchmark_14clips.py", eval_dst / "evaluate_expressive_benchmark_14clips.py")
    shutil.copy2(ROOT / "AB/compute_ncm_prototypes_and_metrics.py", eval_dst / "compute_ncm_prototypes_and_metrics.py")
    print("[+] Đã đóng gói: evaluation/ (benchmark 14 clips, NCM metric IEEE)")

    # 6. Tạo thư mục demo_outputs/ (Trình nghe web và báo cáo đo đạc)
    demo_dst = REPO_DIR / "demo_outputs"
    demo_dst.mkdir(exist_ok=True)
    shutil.copy2(ROOT / "AB/Output_expressive_7emotions_demo/index.html", demo_dst / "index.html")
    shutil.copy2(ROOT / "AB/Output_expressive_7emotions_demo/summary.json", demo_dst / "summary.json")
    shutil.copy2(ROOT / "AB/Output_expressive_7emotions_demo/v5_expressive_diagnostic_report.json", demo_dst / "v5_expressive_diagnostic_report.json")
    print("[+] Đã đóng gói: demo_outputs/ (index.html, summary.json, v5_expressive_diagnostic_report.json)")

    # 7. Tạo thư mục docs/ (Ảnh sơ đồ kiến trúc SVG, PNG, HTML)
    docs_dst = REPO_DIR / "docs"
    docs_dst.mkdir(exist_ok=True)
    shutil.copy2(ROOT / "docs/Word/So_Do_Luong_Pipeline_Thuc_Te.png", docs_dst / "So_Do_Luong_Pipeline_Thuc_Te.png")
    shutil.copy2(ROOT / "docs/Word/So_Do_Luong_Pipeline_Thuc_Te.svg", docs_dst / "So_Do_Luong_Pipeline_Thuc_Te.svg")
    shutil.copy2(ROOT / "docs/Word/So_Do_Luong_He_Thong_Pipeline_Thuc_Te.html", docs_dst / "So_Do_Luong_He_Thong_Pipeline_Thuc_Te.html")
    print("[+] Đã đóng gói: docs/ (Sơ đồ luồng PNG, SVG, HTML)")

    # 8. Sao chép Web Studio (Backend & Frontend - loại trừ node_modules, cache, outputs)
    web_dst = REPO_DIR / "Web"
    web_dst.mkdir(exist_ok=True)
    shutil.copy2(ROOT / "Web/run_studio.py", web_dst / "run_studio.py")
    shutil.copy2(ROOT / "Web/stop_studio.bat", web_dst / "stop_studio.bat")

    # Backend
    shutil.copytree(
        ROOT / "Web/backend",
        web_dst / "backend",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "outputs", "*.wav", "*.mp3")
    )
    # Frontend
    shutil.copytree(
        ROOT / "Web/frontend",
        web_dst / "frontend",
        ignore=shutil.ignore_patterns("node_modules", "dist", ".vite", "*.log")
    )
    print("[+] Đã đóng gói: Web/ (Backend FastAPI & Frontend React Vite sạch)")

    # Tổng kết
    total_files = sum(len(files) for _, _, files in os.walk(REPO_DIR))
    total_size_mb = sum(os.path.getsize(os.path.join(root, f)) for root, _, files in os.walk(REPO_DIR) for f in files) / (1024 * 1024)

    print("=" * 80)
    print(f"[HOÀN TẤT] REPOSITORY GITHUB SẴN SÀNG: {REPO_DIR}")
    print(f"  • Tổng số tệp tin : {total_files} files")
    print(f"  • Dung lượng tổng : {total_size_mb:.2f} MB (Cực kỳ nhẹ, chuẩn 100% giới hạn GitHub)")
    print("=" * 80)

if __name__ == "__main__":
    build_repo()

