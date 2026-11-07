import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

files = [
    r"e:\KLTN\docs\Word\Phieu_Chuan_Bi_Tuan_17_NguyenTanDuc_2311110116.docx",
    r"e:\KLTN\docs\Word\Phieu_Chuan_Bi_Bao_Cao_M1_NguyenTanDuc_2311110116.docx",
    r"e:\KLTN\docs\Word\Bao_Cao_Moc_M1_NguyenTanDuc_2311110116.docx",
    r"e:\KLTN\docs\Word\Kich_Ban_Chi_Tiet_Kiem_Thu_Nghe_Mu_MOS.docx",
    r"e:\KLTN\docs\Excel\Tien_Do_29_Tuan.xlsx",
    r"e:\KLTN\docs\Excel\Gantt_Project_Planner.xlsx"
]

print(f"{'Tên tệp':<50} | {'Tác giả (Author)':<25} | {'Last Save By':<15}")
print("-" * 95)
for f in files:
    p = Path(f)
    with zipfile.ZipFile(p, "r") as zin:
        core_xml = zin.read("docProps/core.xml").decode("utf-8")
        root = ET.fromstring(core_xml)
        creator = ""
        last_mod = ""
        for elem in root:
            if elem.tag.endswith("creator"):
                creator = elem.text
            elif elem.tag.endswith("lastModifiedBy"):
                last_mod = elem.text
        print(f"{p.name:<50} | {creator:<25} | {last_mod:<15}")

