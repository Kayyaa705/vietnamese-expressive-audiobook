import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

DOCS_DIR = Path(r"E:\KLTN\docs\Word")
W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

def update_docx_paragraph(docx_path: Path, target_substr: str, append_text: str):
    if not docx_path.exists():
        print("Not found:", docx_path)
        return

    temp_path = docx_path.with_suffix(".tmp.zip")
    with zipfile.ZipFile(docx_path, "r") as zin:
        with zipfile.ZipFile(temp_path, "w") as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename == "word/document.xml":
                    root = ET.fromstring(data.decode("utf-8"))
                    matched = False
                    for p in root.iter(f"{W_NS}p"):
                        full_text = "".join(p.itertext())
                        if target_substr in full_text:
                            # Add a new run to this paragraph
                            r = ET.SubElement(p, f"{W_NS}r")
                            t = ET.SubElement(r, f"{W_NS}t")
                            t.text = " " + append_text
                            matched = True
                            print(f"[OK] Added to paragraph in {docx_path.name}")
                            break
                    if matched:
                        data = ET.tostring(root, encoding="utf-8")
                zout.writestr(item, data)
    temp_path.replace(docx_path)

def main():
    target = "Áp dụng đồng đều cho cả bản A (trung tính) và bản B (có cảm xúc)."
    add_str = "Thực nghiệm đo đạc v5.2 trên 14 clip đối chứng xác nhận: Chỉ số Phân tách Fisher (ESI) nhảy vọt từ 0.0365 (baseline phẳng) lên 3.5436 (tăng 97.1 lần), dải F0 bung tỏa rõ rệt từ 154.3 Hz (Buồn) lên 243.6 Hz (Giận dữ, F0 Std 53.6 Hz), điểm AES đạt 99.8/100, trong khi biên độ cực đại luôn được khóa an toàn tại 0.92 Peak (-0.72 dBFS), triệt tiêu hoàn toàn hiện tượng rè méo/clipping."

    for name in [
        "Giai_Dap_8_Cau_Hoi_Uu_Tien_M1_NguyenTanDuc.docx",
        "Bao_Cao_Tuan_18_Moc_M1_NguyenTanDuc_2311110116.docx",
        "Bao_Cao_Moc_M1_NguyenTanDuc_2311110116.docx"
    ]:
        p = DOCS_DIR / name
        update_docx_paragraph(p, target, add_str)

if __name__ == "__main__":
    main()

