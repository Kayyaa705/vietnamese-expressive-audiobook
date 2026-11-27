"""
Bước 4: Kiểm định chéo tự động toàn bộ sản phẩm thực nghiệm, biểu đồ và hồ sơ Word/Markdown/TXT.
Đảm bảo 0 lỗi thiếu file, 0 chuỗi mô phỏng/sai sự thật, đầy đủ hình ảnh, DOI IEEE và khai báo AI.
"""
from __future__ import annotations

import os
import sys
import json
from pathlib import Path

conda_bin = r"C:\Users\TAN DUC\anaconda3\Library\bin"
if os.path.exists(conda_bin):
    try:
        os.add_dll_directory(conda_bin)
    except Exception:
        pass

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import docx

EVAL_DIR = Path(r"E:\KLTN\AB\evaluation")
FIG_DIR = Path(r"E:\KLTN\docs\Figures")

FORBIDDEN_STRINGS = [
    "4.22 ± 0.05",
    "0.752",
    "88.21%",
    "Qwen2 LM",
    "Local NAR",
    "kịch truyền thanh",
    "E:\\Báo cáo",
    "152.4 →",
    "182.9",
    "emotion2vec+radar",
    "70.00%",
    "37.50%",
    "3.92%",
    "Rule-Lexicon chỉ đạt",
]


def extract_docx_text(path: Path):
    d = docx.Document(str(path))
    chunks = [p.text for p in d.paragraphs if p.text]
    for tb in d.tables:
        for row in tb.rows:
            for c in row.cells:
                chunks.append(c.text)
    full_txt = "\n".join(chunks)
    n_imgs = len(d.inline_shapes)
    return full_txt, len(d.paragraphs), len(d.tables), n_imgs


def main():
    errors = []
    print("=" * 80)
    print("KIỂM ĐỊNH CHÉO TỰ ĐỘNG TOÀN BỘ HỒ SƠ & THỰC NGHIỆM KLTN")
    print("=" * 80)

    # 1. Kiểm tra 4 JSON thực nghiệm
    req_jsons = [
        "mcd_vieneu140h_report.json",
        "llm_eval_report.json",
        "ablation_s0_s1_s3b_report.json",
        "six_tones_f0_data.json",
        "unified_3arch_report.json",
        "defense_forensic_proof_report.json",
    ]
    for jname in req_jsons:
        jp = EVAL_DIR / jname
        if not jp.exists():
            errors.append(f"Thiếu JSON thực nghiệm: {jp}")
            continue
        data = json.loads(jp.read_text(encoding="utf-8"))
        print(f"[JSON OK] {jname} ({jp.stat().st_size} bytes)")
        if jname == "mcd_vieneu140h_report.json":
            diff = data.get("max_abs_mcd_diff_s0_vs_s3b_alpha0", 999)
            mcd_s0 = data["summary_by_config"]["CFG-S0-BASE"]["mcd_mean_db"]
            if diff != 0.0 or not (0.5 < mcd_s0 < 20.0):
                errors.append(f"MCD không hợp lệ: s0={mcd_s0}, diff={diff}")

    # 2. Kiểm tra 13 hình 300 DPI
    req_figs = [
        "fig_2_1_pipeline_architecture.png",
        "fig_2_2_emotion_circumplex_and_7profiles.png",
        "fig_3_1_zero_init_adapter_mechanism.png",
        "fig_3_2_steering_vs_adapter_collapse.png",
        "fig_3_3_dpo_vs_sft_convergence.png",
        "fig_3_4_local_edit_and_knowledge_map.png",
        "fig_3_5_emotion_validation_protocol.png",
        "fig_4_1_ablation_s0_s1_s3b.png",
        "fig_4_2_six_tones_f0_preservation.png",
        "fig_4_3_llm_confusion_and_40lit.png",
        "fig_4_4_unified_3arch_comparison.png",
        "fig_4_5_mcd_and_14master_verification.png",
        "fig_4_6_longform_and_rt_profiling.png",
    ]
    for fn in req_figs:
        fp = FIG_DIR / fn
        if not fp.exists() or fp.stat().st_size < 30000:
            errors.append(f"Hình vẽ thiếu hoặc quá nhỏ: {fp}")
        else:
            print(f"[FIG OK] {fn} ({fp.stat().st_size // 1024} KB)")

    # 3. Kiểm tra tất cả các file Word đồng bộ
    word_targets = [
        (Path(r"E:\KLTN\docs\Word\Cam_Nang_He_Thong_Kien_Thuc_Va_Giai_Dap_GVHD_NguyenTanDuc_2311110116.docx"), 13, True),
        (Path(r"E:\Báo cáo\Cam_Nang_He_Thong_Kien_Thuc_Va_Giai_Dap_GVHD_NguyenTanDuc_2311110116.docx"), 13, True),
        (Path(r"E:\Báo cáo\KLTN_HIU_NguyenTanDuc_2311110116_MinhChung\06_Ket_Qua_Thuc_Nghiem_Am_Thanh_MOS_CER_KQ4\Cam_Nang_He_Thong_Kien_Thuc_Va_Giai_Dap_GVHD_NguyenTanDuc_2311110116.docx"), 13, True),
        (Path(r"E:\KLTN\docs\Word\Khoa_Luan_Tot_Nghiep_NguyenTanDuc_2311110116.docx"), 13, True),
        (Path(r"E:\Báo cáo\Khoa_Luan_Tot_Nghiep_NguyenTanDuc_2311110116.docx"), 13, True),
        (Path(r"E:\Báo cáo\KLTN_HIU_NguyenTanDuc_2311110116_MinhChung\06_Ket_Qua_Thuc_Nghiem_Am_Thanh_MOS_CER_KQ4\Khoa_Luan_Tot_Nghiep_NguyenTanDuc_2311110116.docx"), 13, True),
        (Path(r"E:\KLTN\docs\Word\Giai_Dap_8_Cau_Hoi_Uu_Tien_M1_NguyenTanDuc.docx"), 0, False),
        (Path(r"E:\Báo cáo\Giai_Dap_8_Cau_Hoi_Uu_Tien_M1_NguyenTanDuc.docx"), 0, False),
        (Path(r"E:\Báo cáo\KLTN_HIU_NguyenTanDuc_2311110116_MinhChung\06_Ket_Qua_Thuc_Nghiem_Am_Thanh_MOS_CER_KQ4\Giai_Dap_8_Cau_Hoi_Uu_Tien_M1_NguyenTanDuc.docx"), 0, False),
        (Path(r"E:\KLTN\docs\Word\Bao_Cao_Tuan_20_NguyenTanDuc_2311110116.docx"), 0, False),
        (Path(r"E:\Báo cáo\Bao_Cao_Tuan_20_NguyenTanDuc_2311110116.docx"), 0, False),
        (Path(r"E:\Báo cáo\KLTN_HIU_NguyenTanDuc_2311110116_MinhChung\06_Ket_Qua_Thuc_Nghiem_Am_Thanh_MOS_CER_KQ4\Bao_Cao_Tuan_20_NguyenTanDuc_2311110116.docx"), 0, False),
    ]

    for wp, exp_imgs, need_doi in word_targets:
        if not wp.exists():
            errors.append(f"Thiếu DOCX: {wp}")
            continue
        txt, n_p, n_t, n_i = extract_docx_text(wp)
        bad = [s for s in FORBIDDEN_STRINGS if s in txt]
        if bad:
            errors.append(f"{wp.name} chứa chuỗi cấm: {bad}")
        if n_i < exp_imgs:
            errors.append(f"{wp.name} chỉ có {n_i} ảnh (< {exp_imgs})")
        if "Sử dụng AI" not in txt and "Khai báo sử dụng AI" not in txt:
            errors.append(f"{wp.name} thiếu dòng Khai báo sử dụng AI")
        if need_doi and "10.1080/02699939208411068" not in txt:
            errors.append(f"{wp.name} thiếu DOI Ekman 1992")
        print(f"[DOCX OK] {wp} | para={n_p}, tbl={n_t}, imgs={n_i}")

    # 4. Kiểm tra TXT & Markdown
    for tf in [
        Path(r"E:\Báo cáo\Giai_Dap_8_Cau_Hoi_Uu_Tien_M1_NguyenTanDuc_2311110116.txt"),
        Path(r"E:\KLTN\docs\Cam_Nang_He_Thong_Kien_Thuc_Cam_Xuc_KLTN.md"),
    ]:
        if not tf.exists():
            errors.append(f"Thiếu file: {tf}")
            continue
        content = tf.read_text(encoding="utf-8")
        bad = [s for s in FORBIDDEN_STRINGS if s in content]
        if bad:
            errors.append(f"{tf.name} chứa chuỗi cấm: {bad}")
        print(f"[TEXT OK] {tf} ({len(content)} chars)")

    print("-" * 80)
    if errors:
        print(f"[THẤT BẠI] Có {len(errors)} lỗi:")
        for e in errors:
            print("  -", e)
        sys.exit(1)
    else:
        print("[THÀNH CÔNG 100%] Toàn bộ thực nghiệm, hình vẽ và tài liệu đồng bộ đã vượt qua kiểm định chéo.")


if __name__ == "__main__":
    main()
