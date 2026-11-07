"""
Cập nhật Metadata cho các tệp Word và Excel:
- Tác giả (Author / dc:creator): Nguyễn; Tấn; Đức;
- Người lưu cuối cùng (Last Save By / cp:lastModifiedBy): Đức Nguyễn
"""
import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
import shutil
import os

target_author = "Nguyễn; Tấn; Đức;"
target_last_save = "Đức Nguyễn"

files_to_update = [
    r"e:\KLTN\docs\Word\Phieu_Chuan_Bi_Tuan_17_NguyenTanDuc_2311110116.docx",
    r"e:\KLTN\docs\Word\Phieu_Chuan_Bi_Bao_Cao_M1_NguyenTanDuc_2311110116.docx",
    r"e:\KLTN\docs\Word\Bao_Cao_Moc_M1_NguyenTanDuc_2311110116.docx",
    r"e:\KLTN\docs\Word\Kich_Ban_Chi_Tiet_Kiem_Thu_Nghe_Mu_MOS.docx",
    r"e:\KLTN\docs\Word\Khoa_Luan_Tot_Nghiep_NguyenTanDuc_2311110116.docx",
    r"e:\KLTN\docs\Excel\Tien_Do_29_Tuan.xlsx",
    r"e:\KLTN\docs\Excel\Gantt_Project_Planner.xlsx",
    r"E:\KLTN\KLTN_HIU_NguyenTanDuc_2311110116_MinhChung\06_Ket_Qua_Thuc_Nghiem_Am_Thanh_MOS_CER_KQ4\Bao_Cao_Moc_M1_NguyenTanDuc_2311110116.docx",
    r"E:\KLTN\KLTN_HIU_NguyenTanDuc_2311110116_MinhChung\06_Ket_Qua_Thuc_Nghiem_Am_Thanh_MOS_CER_KQ4\Phieu_Chuan_Bi_Bao_Cao_M1_NguyenTanDuc_2311110116.docx",
    r"E:\KLTN\KLTN_HIU_NguyenTanDuc_2311110116_MinhChung\06_Ket_Qua_Thuc_Nghiem_Am_Thanh_MOS_CER_KQ4\Phieu_Chuan_Bi_Tuan_17_NguyenTanDuc_2311110116.docx",
    r"E:\KLTN\KLTN_HIU_NguyenTanDuc_2311110116_MinhChung\06_Ket_Qua_Thuc_Nghiem_Am_Thanh_MOS_CER_KQ4\Kich_Ban_Chi_Tiet_Kiem_Thu_Nghe_Mu_MOS.docx",
    r"E:\KLTN\KLTN_HIU_NguyenTanDuc_2311110116_MinhChung\06_Ket_Qua_Thuc_Nghiem_Am_Thanh_MOS_CER_KQ4\Khoa_Luan_Tot_Nghiep_NguyenTanDuc_2311110116.docx",
    r"E:\KLTN\KLTN_HIU_NguyenTanDuc_2311110116_MinhChung\06_Ket_Qua_Thuc_Nghiem_Am_Thanh_MOS_CER_KQ4\Tien_Do_29_Tuan.xlsx",
    r"E:\KLTN\KLTN_HIU_NguyenTanDuc_2311110116_MinhChung\06_Ket_Qua_Thuc_Nghiem_Am_Thanh_MOS_CER_KQ4\Gantt_Project_Planner.xlsx"
]

ns = {
    'cp': 'http://schemas.openxmlformats.org/package/2006/metadata/core-properties',
    'dc': 'http://purl.org/dc/elements/1.1/',
    'dcterms': 'http://purl.org/dc/terms/',
    'xsi': 'http://www.w3.org/2001/XMLSchema-instance'
}

for prefix, uri in ns.items():
    ET.register_namespace(prefix, uri)

now_iso = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

for fpath in files_to_update:
    if not os.path.exists(fpath):
        continue
    
    temp_zip = fpath + ".tmp"
    try:
        with zipfile.ZipFile(fpath, "r") as zin, zipfile.ZipFile(temp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                content = zin.read(item.filename)
                if item.filename == "docProps/core.xml":
                    root = ET.fromstring(content)
                    
                    # Creator (Author)
                    creator_elem = root.find(f"{{{ns['dc']}}}creator")
                    if creator_elem is None:
                        creator_elem = ET.SubElement(root, f"{{{ns['dc']}}}creator")
                    creator_elem.text = target_author
                    
                    # LastModifiedBy (Last Save By)
                    mod_elem = root.find(f"{{{ns['cp']}}}lastModifiedBy")
                    if mod_elem is None:
                        mod_elem = ET.SubElement(root, f"{{{ns['cp']}}}lastModifiedBy")
                    mod_elem.text = target_last_save
                    
                    # Modified date
                    mod_date = root.find(f"{{{ns['dcterms']}}}modified")
                    if mod_date is None:
                        mod_date = ET.SubElement(root, f"{{{ns['dcterms']}}}modified")
                        mod_date.set(f"{{{ns['xsi']}}}type", "dcterms:W3CDTF")
                    mod_date.text = now_iso
                    
                    new_xml = ET.tostring(root, encoding="utf-8", xml_declaration=True)
                    zout.writestr(item, new_xml)
                else:
                    zout.writestr(item, content)
                    
        shutil.move(temp_zip, fpath)
        print(f"SUCCESS: {os.path.basename(fpath)} [{os.path.basename(os.path.dirname(fpath))}]")
    except Exception as e:
        print(f"FAILED (likely file locked): {os.path.basename(fpath)} --> {e}")
        if os.path.exists(temp_zip):
            try:
                os.remove(temp_zip)
            except:
                pass

print("\n--- HOÀN TẤT THỰC THI ---")
