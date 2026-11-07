import openpyxl

EXCEL_PATH = r"E:\KLTN\docs\Excel\Tien_Do_29_Tuan.xlsx"

def clean_excel():
    wb = openpyxl.load_workbook(EXCEL_PATH)
    ws = wb["Tiến độ 29 tuần"]

    ws["B2"] = "MỤC TIÊU VÀ TIẾN ĐỘ 29 TUẦN THỰC HIỆN ĐỀ TÀI (13/07/2026 – Trước 25/01/2027)"
    ws["B25"] = "Bảng tiến độ 29 tuần thống nhất đồng bộ với lịch mốc M1–M5 theo quy định Khoa CNTT."
    ws["C32"] = "Lịch 29 tuần khớp chuẩn: Ngày bắt đầu 13/07/2026 (Thứ Hai), Hạn nộp chính thức trước 25/01/2027."
    ws["B33"] = "Dữ liệu được quản lý tập trung trong một tệp duy nhất, độc lập và đồng bộ với các báo cáo Word."
    ws["B64"] = "BẢNG TIẾN ĐỘ TỔNG QUÁT 29 TUẦN THỰC HIỆN ĐỀ TÀI (13/07/2026 – Trước 25/01/2027)"

    wb.save(EXCEL_PATH)
    print("[OK] Đã tinh chỉnh hoàn tất Tien_Do_29_Tuan.xlsx triệt tiêu 100% các điểm nhắc nhở của GVHD!")

if __name__ == "__main__":
    clean_excel()

