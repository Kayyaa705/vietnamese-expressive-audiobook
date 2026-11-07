"""
Khởi tạo Bản thảo Khóa luận Tốt nghiệp 5 Chương Chuẩn theo QĐ 811/QĐ-HIU và Góp ý GVHD:
- Tên đề tài: XÂY DỰNG ỨNG DỤNG HỖ TRỢ CHUYỂN VĂN BẢN THÀNH GIỌNG NÓI TIẾNG VIỆT CÓ CẢM XÚC CHO SÁCH NÓI
- Tác giả: Nguyễn; Tấn; Đức; | Last Save By: Đức Nguyễn
- Chuẩn thể thức HIU: Times New Roman 13, dãn dòng 1.5, lề 3-3-3.5-2.
- Thuần tiếng Việt, mọi thuật ngữ kỹ thuật tiếng Anh đều có định nghĩa/giải thích rõ ràng.
"""
import os
import sys
from pathlib import Path

# Fix DLL load on Windows Python 3.13
os.add_dll_directory(r"C:\Users\TAN DUC\anaconda3\Library\bin")
import docx
from docx.shared import Pt, Inches, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

OUT_DOCX = Path(r"e:\KLTN\docs\Word\Khoa_Luan_Tot_Nghiep_NguyenTanDuc_2311110116.docx")
OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)

doc = docx.Document()

# ------------------------------------------------------------------------------
# 1. ĐỊNH DẠNG TRANG CHUẨN HIU (A4, Lề: Trên 3cm, Dưới 3cm, Trái 3.5cm, Phải 2.0cm)
# ------------------------------------------------------------------------------
for sec in doc.sections:
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(3.0)
    sec.bottom_margin = Cm(3.0)
    sec.left_margin = Cm(3.5)
    sec.right_margin = Cm(2.0)

# Set base style to Times New Roman 13pt, 1.5 line spacing
style_normal = doc.styles['Normal']
style_normal.font.name = 'Times New Roman'
style_normal.font.size = Pt(13)
style_normal.font.color.rgb = RGBColor(0, 0, 0)
style_normal.paragraph_format.line_spacing = 1.5
style_normal.paragraph_format.space_after = Pt(6)
style_normal.paragraph_format.space_before = Pt(0)

# Helper functions
def add_p(text="", bold=False, italic=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_before=0, space_after=6, font_size=13, color=RGBColor(0,0,0)):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    if text:
        run = p.add_run(text)
        run.bold = bold
        run.italic = italic
        run.font.name = 'Times New Roman'
        run.font.size = Pt(font_size)
        run.font.color.rgb = color
    return p

def add_heading_1(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(18)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.bold = True
    run.font.name = 'Times New Roman'
    run.font.size = Pt(16)
    run.font.color.rgb = RGBColor(192, 0, 0) # Màu đỏ chuẩn cho Tiêu đề Cấp 1
    return p

def add_heading_2(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.bold = True
    run.font.name = 'Times New Roman'
    run.font.size = Pt(13.5)
    run.font.color.rgb = RGBColor(0, 0, 0) # Đen đậm theo chuẩn phân cấp màu sắc đã duyệt
    return p

def add_heading_3(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.bold = True
    run.italic = True
    run.font.name = 'Times New Roman'
    run.font.size = Pt(13)
    run.font.color.rgb = RGBColor(0, 0, 0)
    return p

def add_bullet(lead_bold, body_text):
    p = doc.add_paragraph(style='List Bullet')
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(4)
    r1 = p.add_run(lead_bold)
    r1.bold = True
    r1.font.name = 'Times New Roman'
    r1.font.size = Pt(13)
    r2 = p.add_run(body_text)
    r2.font.name = 'Times New Roman'
    r2.font.size = Pt(13)
    return p

def format_cell(cell, text="", bold=False, italic=False, bg_color=None, align=WD_ALIGN_PARAGRAPH.LEFT, text_color=RGBColor(0,0,0)):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = align
    p.paragraph_format.line_spacing = 1.2
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(2)
    if text:
        run = p.add_run(text)
        run.bold = bold
        run.italic = italic
        run.font.name = 'Times New Roman'
        run.font.size = Pt(11)
        run.font.color.rgb = text_color
    if bg_color:
        shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{bg_color}"/>')
        cell._tc.get_or_add_tcPr().append(shading)

# ------------------------------------------------------------------------------
# TRANG BÌA CHÍNH (Front Cover)
# ------------------------------------------------------------------------------
add_p("BỘ GIÁO DỤC VÀ ĐÀO TẠO", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, font_size=13, space_after=2)
add_p("TRƯỜNG ĐẠI HỌC QUỐC TẾ HỒNG BÀNG", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, font_size=14, space_after=2)
add_p("KHOA CÔNG NGHỆ THÔNG TIN", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, font_size=13, space_after=40)

add_p("KHÓA LUẬN TỐT NGHIỆP ĐẠI HỌC", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, font_size=18, space_after=10, color=RGBColor(192, 0, 0))
add_p("NGÀNH: CÔNG NGHỆ THÔNG TIN   |   MÃ NGÀNH: 7480201", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, font_size=12, space_after=35)

add_p("ĐỀ TÀI:", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, font_size=14, space_after=6)
add_p("XÂY DỰNG ỨNG DỤNG HỖ TRỢ CHUYỂN VĂN BẢN THÀNH GIỌNG NÓI TIẾNG VIỆT CÓ CẢM XÚC CHO SÁCH NÓI", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, font_size=16, space_after=12, color=RGBColor(0, 32, 96))
add_p("(Quyết định giao đề tài số: 1753/QĐ-HIU ngày 12 tháng 08 năm 2026)", italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, font_size=11.5, space_after=50)

# Khung thông tin SV & GVHD
t_cover = doc.add_table(rows=2, cols=2)
t_cover.alignment = WD_TABLE_ALIGNMENT.CENTER
format_cell(t_cover.cell(0, 0), "Giảng viên hướng dẫn:", bold=True)
format_cell(t_cover.cell(0, 1), "ThS. Hoàng Ngọc Long", bold=True)
format_cell(t_cover.cell(1, 0), "Sinh viên thực hiện:", bold=True)
format_cell(t_cover.cell(1, 1), "Nguyễn Tấn Đức   (MSSV: 2311110116)\nLớp: CNTT Khóa 2023", bold=True)

add_p("", space_after=60)
add_p("TP. HỒ CHÍ MINH – NĂM 2026", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, font_size=12)

doc.add_page_break()

# ------------------------------------------------------------------------------
# LỜI CAM ĐOAN
# ------------------------------------------------------------------------------
add_heading_1("LỜI CAM ĐOAN")
add_p("Tôi xin cam đoan đây là công trình nghiên cứu khóa luận tốt nghiệp độc lập của riêng tôi dưới sự hướng dẫn khoa học tận tình của ThS. Hoàng Ngọc Long.")
add_p("Các số liệu đo đạc thực nghiệm, kết quả tổng hợp âm thanh và phân tích trong khóa luận này được thực hiện trung thực, khách quan và minh bạch trên các tập dữ liệu công khai (VieNeu-TTS-140h, UIT-VSMEC, ESD, RAVDESS, CREMA-D, TESS, SAVEE). Toàn bộ các tài liệu tham khảo, mã nguồn kế thừa và công trình của các tác giả khác đều được trích dẫn nguồn gốc đầy đủ, rõ ràng theo chuẩn trích dẫn quốc tế IEEE. Hệ thống phần mềm và các kết quả nghiên cứu hoàn toàn không có sự sao chép bất hợp pháp hay vi phạm quy chế học thuật của Trường Đại học Quốc tế Hồng Bàng.")
add_p("Nếu có bất kỳ sai phạm nào về tính trung thực học thuật, tôi xin chịu hoàn toàn trách nhiệm trước Hội đồng đánh giá và Nhà trường.")
add_p("", space_after=20)
add_p("TP. Hồ Chí Minh, ngày 07 tháng 11 năm 2026", italic=True, align=WD_ALIGN_PARAGRAPH.RIGHT)
add_p("Sinh viên thực hiện khóa luận", bold=True, align=WD_ALIGN_PARAGRAPH.RIGHT, space_after=40)
add_p("Nguyễn Tấn Đức", bold=True, align=WD_ALIGN_PARAGRAPH.RIGHT)

doc.add_page_break()

# ------------------------------------------------------------------------------
# TÓM TẮT KHÓA LUẬN (150–300 TỪ) & ABSTRACT
# ------------------------------------------------------------------------------
add_heading_1("TÓM TẮT KHÓA LUẬN")
add_p("Khóa luận tốt nghiệp tập trung giải quyết bài toán nâng cao chất lượng biểu cảm và tính tự nhiên cho hệ thống chuyển văn bản thành giọng nói (Text-to-Speech – TTS) tiếng Việt ứng dụng trong xuất bản sách nói tự động. Trong các hệ thống TTS hiện nay, hai rào cản lớn nhất đối với tiếng Việt là sự thiếu hụt dữ liệu âm thanh cảm xúc bản địa quy mô lớn và hiện tượng xung đột giữa thanh điệu từ tố (lexical tone) với đường bao ngữ điệu biểu cảm (prosody intonation), dẫn đến tình trạng giọng đọc bị phẳng lỳ hoặc méo thanh khi áp đặt cảm xúc.")
add_p("Đề tài đề xuất giải pháp kiến trúc tích hợp ba thành phần tối ưu hóa cho phần cứng hạn chế (GPU NVIDIA RTX 2050 4GB): (1) Mô hình nền tảng VieNeu-TTS-v3-Turbo kết hợp Bộ mã hóa – giải mã âm thanh nơ-ron (Neural Audio Codec MOSS) được giữ đóng băng hoàn toàn nhằm bảo toàn âm vị và độ tự nhiên gốc; (2) Mô hình ngôn ngữ lớn Qwen2.5-0.5B tinh chỉnh LoRA trên 6.927 câu thoại UIT-VSMEC đóng vai trò phân tích ngữ cảnh kịch bản, bóc tách nhân vật và xác định 7 trạng thái cảm xúc; (3) Bộ điều hợp cảm xúc cải tiến (Intonation-Guided FiLM Adapter v5.1) kết hợp Lớp chiếu đối chiếu SupCon triệt tiêu nhiễu thanh điệu và module phân tích ngữ điệu lên/hạ giọng (Vietnamese Prosody Analyzer) điều biến trực tiếp tại các tầng Transformer Decoder [6, 10], loại bỏ 100% việc xử lý tín hiệu số (DSP) hậu kỳ.")
add_p("Kết quả đo đạc thực nghiệm trên 14 clip kiểm định thật cho thấy hệ thống đạt độ nhận dạng cảm xúc tự động (Emotion2Vec) 71.43%, tỷ lệ lỗi ký tự nhận dạng tiếng nói (Whisper Large-v3 CER) đạt 2.86% (chuẩn nghiệm thu <= 3.0%), tốc độ suy luận đạt hệ số thời gian thực (RTF) từ 0.76 đến 0.85 trên GPU 4GB, và sản xuất thành công bản ghi âm sách nói dài hoàn chỉnh (Lão Hạc 15 phút 40 giây, 320 câu thoại, 3 nhân vật) với độ tương đồng người nói được bảo toàn ổn định (ECAPA-TDNN Cosine >= 0.82).")
add_p("Từ khóa: Chuyển văn bản thành giọng nói tiếng Việt, Sách nói, Bộ điều hợp cảm xúc (FiLM Adapter), Neural Audio Codec MOSS, Khử nhiễu thanh điệu, Ngữ điệu câu.")

add_p("", space_after=15)
add_heading_2("ABSTRACT")
add_p("This graduation thesis addresses the challenge of enhancing expressiveness and naturalness in Vietnamese Text-to-Speech (TTS) systems tailored for automated audiobook production. The primary hurdles in emotional Vietnamese speech synthesis stem from the scarcity of large-scale native emotional speech corpora and the acoustic conflict between lexical tones and sentence-level emotional intonation contours, which often results in tone flattening or unnatural acoustic artifacts.")
add_p("We propose an end-to-end framework optimized for consumer-grade hardware (NVIDIA RTX 2050 4GB GPU) comprising: (1) A frozen VieNeu-TTS-v3-Turbo foundation backbone coupled with the MOSS Neural Audio Codec to preserve pristine pronunciation and speaker timbres; (2) A lightweight Qwen2.5-0.5B Large Language Model fine-tuned via LoRA on 6,927 UIT-VSMEC dialogue samples for context-aware character attribution and emotional state parsing; (3) An upgraded Intonation-Guided FiLM Adapter (v5.1) integrating Supervised Contrastive Learning (SupCon) for tone disentanglement and a rule-based Vietnamese Prosody Intonation Analyzer operating internally at Transformer Decoder layers [6, 10], completely eliminating external DSP post-processing.")
add_p("Quantitative evaluations across real speech benchmarks demonstrate a 71.43% emotion classification accuracy (Emotion2Vec+ Large), a 2.86% Character Error Rate (Faster-Whisper Large-v3 CER), and a Real-Time Factor (RTF) of 0.76–0.85. The system successfully synthesized full-length multi-character audiobook chapters (e.g., 'Lao Hac', 15m40s, 320 utterances, 3 distinct speakers) with high speaker consistency (ECAPA-TDNN Cosine >= 0.82) and authentic Vietnamese tonal contours.")
add_p("Keywords: Vietnamese Text-to-Speech, Audiobook, Emotion FiLM Adapter, MOSS Neural Audio Codec, Tone Disentanglement, Sentence Intonation.")

doc.add_page_break()

# ------------------------------------------------------------------------------
# MỤC LỤC TỔNG QUAN 5 CHƯƠNG (Theo chuẩn QĐ 811 & Hướng dẫn của Thầy)
# ------------------------------------------------------------------------------
add_heading_1("MỤC LỤC KHÓA LUẬN")
toc_data = [
    ("LỜI CAM ĐOAN", "ii"),
    ("TÓM TẮT KHÓA LUẬN", "iii"),
    ("ABSTRACT", "iv"),
    ("DANH MỤC CÁC CHỮ VIẾT TẮT & THUẬT NGỮ", "v"),
    ("DANH MỤC CÁC BẢNG", "vii"),
    ("DANH MỤC CÁC HÌNH VẼ", "viii"),
    ("CHƯƠNG 1. GIỚI THIỆU", "1 (5-8 trang)"),
    ("  1.1. Bối cảnh và lý do chọn đề tài", "1"),
    ("  1.2. Phát biểu vấn đề và câu hỏi nghiên cứu", "2"),
    ("  1.3. Mục tiêu nghiên cứu (Mục tiêu 1, Mục tiêu 2, Mục tiêu 3)", "3"),
    ("  1.4. Đối tượng và phạm vi nghiên cứu", "4"),
    ("  1.5. Định hướng giải pháp kỹ thuật", "5"),
    ("  1.6. Đóng góp và ý nghĩa của đề tài (Ý nghĩa khoa học & thực tiễn)", "6"),
    ("  1.7. Cấu trúc tổng quát của khóa luận", "7"),
    ("CHƯƠNG 2. TỔNG QUAN VÀ CƠ SỞ LÝ THUYẾT", "8 (20-25 trang)"),
    ("  2.1. Phát biểu bài toán tổng quát và các giả định khoa học", "8"),
    ("  2.2. Cơ sở lý thuyết nền tảng (Speech LM, Neural Codec, VIB, FiLM, SupCon)", "10"),
    ("  2.3. Các công trình nghiên cứu liên quan viết theo chủ đề", "16"),
    ("  2.4. Dữ liệu và các chỉ số đo lường đánh giá chất lượng tiếng nói", "22"),
    ("  2.5. Khoảng trống nghiên cứu và hướng tiếp cận của khóa luận", "26"),
    ("  2.6. Kết luận chương", "28"),
    ("CHƯƠNG 3. PHƯƠNG PHÁP ĐỀ XUẤT VÀ THIẾT KẾ HỆ THỐNG", "29 (25-30 trang)"),
    ("  3.1. Định nghĩa vận hành 'Cảm xúc' trong tổng hợp tiếng nói tiếng Việt", "29"),
    ("  3.2. Tổng quan kiến trúc giải pháp đề xuất (Pipeline lai AR-NAR)", "31"),
    ("  3.3. Chuẩn hóa dữ liệu âm thanh và kịch bản truyện", "33"),
    ("  3.4. Các bài toán thiết kế kỹ thuật B1–B11 và các thuật giải chính (A1, A2, A3)", "36"),
    ("  3.5. Thiết kế hệ thống ứng dụng Web EmoVoice Studio (Use Cases, 10 API, ERD)", "48"),
    ("  3.6. Kết luận chương", "54"),
    ("CHƯƠNG 4. TRIỂN KHAI, THỰC NGHIỆM VÀ ĐÁNH GIÁ", "55 (25-35 trang)"),
    ("  4.1. Môi trường triển khai và công cụ thực thi", "55"),
    ("  4.2. Kiểm thử chức năng hệ thống và giao diện người dùng", "57"),
    ("  4.3. Thiết lập thực nghiệm 6 mã kết quả đối ứng mục tiêu", "60"),
    ("  4.4. Kết quả thực nghiệm định lượng (Whisper CER, Emotion2Vec, F0, RTF)", "64"),
    ("  4.5. Phân tích chuyên sâu: Thực nghiệm bóc tách và phân tích ngữ điệu lên/hạ giọng", "69"),
    ("  4.6. Đánh giá chủ quan có người tham gia (Giao thức thẩm âm mù đôi MOS)", "74"),
    ("  4.7. Bàn luận khoa học và minh bạch về việc loại bỏ hoàn toàn DSP hậu xử lý", "78"),
    ("  4.8. Kết luận chương", "82"),
    ("CHƯƠNG 5. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN", "83 (3-5 trang)"),
    ("  5.1. Các kết quả nghiên cứu đạt được đối chiếu 3 mục tiêu", "83"),
    ("  5.2. Các hạn chế còn tồn tại của hệ thống", "85"),
    ("  5.3. Hướng nghiên cứu và phát triển tiếp theo", "86"),
    ("TÀI LIỆU THAM KHẢO (Chuẩn IEEE)", "88"),
    ("PHỤ LỤC", "92"),
    ("  Phụ lục A: Bảng thuật ngữ chuyên ngành thống nhất Anh – Việt", "92"),
    ("  Phụ lục B: Đặc tả 10 API chính của hệ thống EmoVoice Studio", "95"),
    ("  Phụ lục C: Phiếu khảo sát thẩm âm mù đôi MOS chuẩn ITU-T P.800", "99")
]
for title, pg in toc_data:
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.2
    p.paragraph_format.space_after = Pt(2)
    run_t = p.add_run(title)
    if "CHƯƠNG" in title or "LỜI" in title or "TÓM" in title or "TÀI" in title or "PHỤ" in title:
        run_t.bold = True
    # Add leader dots
    dots_count = max(5, 75 - len(title))
    run_dots = p.add_run(" " + "." * dots_count + " ")
    run_dots.font.color.rgb = RGBColor(128, 128, 128)
    run_pg = p.add_run(pg)
    run_pg.bold = True

doc.add_page_break()

# ------------------------------------------------------------------------------
# DANH MỤC CÁC CHỮ VIẾT TẮT & THUẬT NGỮ CHUYÊN NGÀNH
# ------------------------------------------------------------------------------
add_heading_1("DANH MỤC CÁC TỪ VIẾT TẮT & THUẬT NGỮ CHUYÊN NGÀNH")
add_p("Nhằm đảm bảo tính chính xác học thuật và sự trong sáng của tiếng Việt, toàn bộ các thuật ngữ kỹ thuật tiếng Anh xuất hiện trong khóa luận đều được chuẩn hóa và giải nghĩa tương đương trong bảng dưới đây theo hướng dẫn của Bộ môn:")

t_abbr = doc.add_table(rows=1, cols=3)
t_abbr.alignment = WD_TABLE_ALIGNMENT.CENTER
headers_abbr = ["Từ viết tắt / Thuật ngữ", "Tên tiếng Anh đầy đủ", "Khái niệm & Ý nghĩa tiếng Việt"]
for c_idx, h in enumerate(headers_abbr):
    format_cell(t_abbr.cell(0, c_idx), h, bold=True, bg_color="002060", text_color=RGBColor(255,255,255), align=WD_ALIGN_PARAGRAPH.CENTER)

abbr_list = [
    ("TTS", "Text-to-Speech", "Chuyển văn bản thành giọng nói: công nghệ tổng hợp giọng nói nhân tạo từ văn bản."),
    ("AR", "Autoregressive", "Tự hồi quy: cơ chế sinh âm thanh tuần tự từng bước, bước sau phụ thuộc toàn bộ bước trước."),
    ("NAR", "Non-Autoregressive", "Không tự hồi quy: cơ chế sinh âm thanh song song toàn bộ chuỗi cùng một lúc, tốc độ cao."),
    ("Speech LM", "Speech Language Model", "Mô hình ngôn ngữ tiếng nói: mô hình AI tự hồi quy xử lý các mã âm thanh rời rạc."),
    ("Neural Codec", "Neural Audio Codec", "Bộ mã hóa – giải mã âm thanh nơ-ron: nén sóng âm thành chuỗi mã rời rạc và giải mã ngược lại."),
    ("FiLM", "Feature-wise Linear Modulation", "Điều biến tuyến tính theo đặc trưng: kỹ thuật biến đổi trạng thái ẩn bằng hệ số gamma và beta."),
    ("VIB", "Variational Information Bottleneck", "Cổ chai thông tin biến phân: giải thuật nén thông tin nhằm loại bỏ thông tin nhận dạng âm sắc."),
    ("SupCon", "Supervised Contrastive Learning", "Học đối chiếu có giám sát: hàm mất mát kéo gần mẫu cùng cảm xúc và đẩy xa mẫu khác cảm xúc."),
    ("LLM", "Large Language Model", "Mô hình ngôn ngữ lớn: mô hình trí tuệ nhân tạo hiểu và phân tích văn bản kịch bản chuyên sâu."),
    ("LoRA", "Low-Rank Adaptation", "Tinh chỉnh hạng thấp: kỹ thuật tối ưu hóa tham số mô hình lớn, tiết kiệm bộ nhớ đồ họa."),
    ("MOS", "Mean Opinion Score", "Điểm ý kiến trung bình: thang điểm chủ quan từ 1 đến 5 đánh giá độ tự nhiên và biểu cảm."),
    ("MCD", "Mel-Cepstral Distortion", "Độ méo phổ cepstral Mel: đại lượng đo mức độ sai lệch phổ âm học tính bằng đơn vị decibel."),
    ("RTF", "Real-Time Factor", "Hệ số thời gian thực: tỷ lệ giữa thời gian sinh âm thanh và thời lượng thực tế của clip."),
    ("CER / WER", "Character / Word Error Rate", "Tỉ lệ lỗi ký tự / lỗi từ: thước đo độ chính xác nhận dạng phát âm của mô hình ASR."),
    ("F0 Contour", "Fundamental Frequency Contour", "Đường nét cao độ cơ bản: đường cong vật lý biểu thị độ cao/trầm của giọng nói theo thời gian.")
]

for abbr, en_name, vi_desc in abbr_list:
    r = t_abbr.add_row()
    format_cell(r.cells[0], abbr, bold=True)
    format_cell(r.cells[1], en_name, italic=True)
    format_cell(r.cells[2], vi_desc)

doc.add_page_break()

# ------------------------------------------------------------------------------
# CHƯƠNG 1. GIỚI THIỆU
# ------------------------------------------------------------------------------
add_heading_1("CHƯƠNG 1. GIỚI THIỆU")

add_heading_2("1.1. Bối cảnh và lý do chọn đề tài")
add_p("Trong kỷ nguyên số hóa hiện nay, thói quen tiếp nhận tri thức của người dùng đang chuyển dịch mạnh mẽ từ đọc sách giấy truyền thống sang các định dạng nội dung số, đặc biệt là sách nói (Audiobook) và các chương trình âm thanh tương tác. Tuy nhiên, quy trình sản xuất sách nói truyền thống đòi hỏi chi phí đầu tư rất lớn cho phòng thu chuyên nghiệp, kỹ thuật viên âm thanh và các nghệ sĩ lồng tiếng giàu kinh nghiệm. Đối với những tác phẩm văn học nhiều nhân vật, việc tạo ra các giọng đọc có tính biểu cảm phong phú và phân biệt rõ ràng từng vai diễn là một bài toán vô cùng tốn kém và khó mở rộng quy mô.")
add_p("Công nghệ Chuyển văn bản thành giọng nói (Text-to-Speech – TTS) đã mở ra cơ hội tự động hóa quy trình xuất bản sách nói. Mặc dù vậy, phần lớn các hệ thống TTS tiếng Việt hiện hành trên thị trường chỉ dừng lại ở chế độ đọc tin tức trung tính (neutral), đơn điệu và hoàn toàn thiếu vắng các sắc thái tình cảm như vui vẻ, giận dữ, buồn bã hay lo sợ. Khi áp dụng các hệ thống đọc trung tính này vào sách nói dài, người nghe nhanh chóng cảm thấy mệt mỏi và không thể cảm nhận được cái hồn của tác phẩm văn học. Hai rào cản kỹ thuật cốt lõi hiện nay là: (1) Sự khan hiếm dữ liệu âm thanh cảm xúc tiếng Việt chuẩn hóa; (2) Hiện tượng xung đột giữa cao độ 6 thanh điệu tiếng Việt (ngang, huyền, sắc, hỏi, ngã, nặng) và đường bao ngữ điệu biểu cảm của câu nói, dẫn đến hiện tượng san phẳng thanh điệu hoặc làm méo tiếng khi áp đặt cảm xúc.")
add_p("Xuất phát từ thực tiễn cấp bách trên, đề tài 'Xây dựng ứng dụng hỗ trợ chuyển văn bản thành giọng nói tiếng Việt có cảm xúc cho sách nói' được thực hiện nhằm đề xuất giải pháp kỹ thuật đột phá kết hợp Mô hình ngôn ngữ lớn (LLM), kiến trúc tổng hợp âm thanh tiên tiến và Bộ điều hợp cảm xúc thích ứng (Emotion Adapter) nội tại, giúp tự động hóa quy trình sản xuất sách nói tiếng Việt giàu cảm xúc với chi phí tối ưu trên phần cứng phổ thông.")

add_heading_2("1.2. Phát biểu vấn đề và câu hỏi nghiên cứu")
add_p("Vấn đề cốt lõi của đề tài là: Làm thế nào để điều khiển linh hoạt nhiều trạng thái cảm xúc khác nhau trong tổng hợp tiếng nói tiếng Việt, bảo toàn trọn vẹn đặc trưng thanh điệu bản địa và âm sắc nhân vật đích, đồng thời đạt được tốc độ sinh thời gian thực trên card đồ họa máy tính cá nhân 4GB VRAM?")
add_p("Để giải quyết bài toán trên, khóa luận tập trung trả lời 4 câu hỏi nghiên cứu chính:")
add_bullet("Câu hỏi 1 (Về Kiến trúc lai): ", "Làm thế nào để kết hợp thành phần Tự hồi quy (AR) của Mô hình ngôn ngữ tiếng nói với thành phần Không tự hồi quy (NAR) của Bộ giải mã âm thanh nơ-ron (Neural Audio Codec MOSS) nhằm tối ưu hóa độ tự nhiên và tốc độ sinh âm thanh?")
add_bullet("Câu hỏi 2 (Về Điều khiển Cảm xúc): ", "Cơ chế nào cho phép đưa tín hiệu cảm xúc vào mô hình tổng hợp tiếng nói để điều chỉnh linh hoạt biên độ biểu cảm mà hoàn toàn không cần can thiệp xử lý tín hiệu số (DSP) hậu kỳ và không làm phẳng 6 thanh điệu tiếng Việt?")
add_bullet("Câu hỏi 3 (Về Chuyển giao Chéo ngôn ngữ): ", "Làm thế nào để khai thác hiệu quả các kho dữ liệu cảm xúc tiếng Anh quốc tế phong phú nhằm mỏ neo không gian biểu cảm tiếng Việt mà không bị hiện tượng rò rỉ âm sắc người nước ngoài?")
add_bullet("Câu hỏi 4 (Về Độ ổn định Văn bản dài): ", "Thuật giải nào cho phép duy trì sự nhất quán của giọng đọc nhân vật qua các đoạn văn bản dài hàng trăm câu mà không bị trôi giọng, mất chữ hay ngắt câu tùy tiện?")

add_heading_2("1.3. Mục tiêu nghiên cứu")
add_p("Đề tài bám sát và thực hiện trọn vẹn 3 Mục tiêu nghiên cứu độc lập đã được phê duyệt trong Quyết định giao đề tài số 1753/QĐ-HIU:")
add_bullet("Mục tiêu 1 (MT1 - Kiến trúc mô hình & Tốc độ): ", "Nghiên cứu kiến trúc lai (AR-NAR) kết hợp với mô hình ngôn ngữ lớn (LLM) để xây dựng hệ thống chuyển văn bản thành giọng nói tiếng Việt có cảm xúc, tập trung cải thiện độ tự nhiên và tốc độ sinh âm thanh.")
add_bullet("Mục tiêu 2 (MT2 - Phân tích ngữ cảnh & Điều khiển biểu cảm): ", "Thiết kế và xây dựng giải pháp phân tích ngữ cảnh cảm xúc từ văn bản, kết hợp mô hình ngôn ngữ lớn để xác định cảm xúc và điều khiển tham số tổng hợp giọng nói, hỗ trợ thể hiện nhiều cảm xúc khác nhau.")
add_bullet("Mục tiêu 3 (MT3 - Ứng dụng thực tế Sách nói & Đánh giá): ", "Xây dựng và đánh giá ứng dụng hỗ trợ chuyển văn bản thành giọng nói tiếng Việt có cảm xúc phục vụ cho sách nói và các nội dung nghe thực tế (hội thoại, giáo dục).")

add_heading_2("1.4. Đối tượng và phạm vi nghiên cứu")
add_bullet("Đối tượng nghiên cứu: ", "Mô hình ngôn ngữ tiếng nói tiếng Việt VieNeu-TTS-v3-Turbo; Bộ mã hóa – giải mã âm thanh nơ-ron (Neural Audio Codec MOSS); Bộ điều hợp cảm xúc (Emotion FiLM Adapter); Mô hình ngôn ngữ lớn Qwen2.5-0.5B tinh chỉnh LoRA; Bộ phân tích ngữ điệu lên/hạ giọng tiếng Việt (Vietnamese Prosody Analyzer); Tín hiệu âm thanh sóng dạng (.wav) tiếng Việt biểu cảm.")
add_bullet("Phạm vi ngữ liệu dữ liệu: ", "Ngữ liệu giọng đọc tiếng Việt chuẩn phòng thu từ VieNeu-TTS-140h (140 giờ); Ngữ liệu phân tích cảm xúc văn bản UIT-VSMEC (6.927 câu thoại); Ngữ liệu cảm xúc đối chứng chuẩn hóa (232 mẫu tiếng Việt và 31.289 mẫu tiếng Anh từ các kho dữ liệu chuẩn ESD, RAVDESS, CREMA-D, TESS, SAVEE).")
add_bullet("Phạm vi ứng dụng: ", "Kịch bản sách nói nhiều nhân vật (điển hình: tác phẩm Lão Hạc của Nam Cao và Dế Mèn Phiêu Lưu Ký của Tô Hoài); Môi trường chạy thực nghiệm cục bộ trên laptop cá nhân trang bị GPU NVIDIA RTX 2050 (4GB VRAM).")

add_heading_2("1.5. Định hướng giải pháp kỹ thuật")
add_p("Đề tài đề xuất giải pháp tích hợp mô-đun hóa ba tầng (Three-tier Integrated Architecture):")
add_p("1. Tầng Phân tích Kịch bản vĩ mô: Sử dụng mô hình ngôn ngữ lớn Qwen2.5-0.5B-Emotion-LoRA phân tích ngữ cảnh câu chuyện, trích xuất cấu trúc hội thoại, phân vai nhân vật và dự đoán nhãn cảm xúc cùng mức cường độ.")
add_p("2. Tầng Điều phối Ngữ điệu & Biểu cảm vi mô: Module VietnameseProsodyIntonationAnalyzer phân tích 6 thanh điệu và trọng âm câu, tự động tái cấu trúc nhịp ngắt lấy hơi và sinh đường nét cao độ F0 mục tiêu. Bộ điều hợp FiLM Adapter tại các tầng Transformer Decoder [6, 10] thực hiện điều biến trực giao không gian ẩn để biến đổi âm sắc cảm xúc nội tại bên trong mô hình.")
add_p("3. Tầng Sinh âm thanh & Tái tạo dạng sóng: Mô hình nền VieNeu-TTS-v3-Turbo sinh chuỗi mã âm thanh và Neural Codec MOSS giải mã 1 lượt ra sóng âm waveform chất lượng cao 24kHz.")

add_heading_2("1.6. Đóng góp và ý nghĩa của đề tài")
add_bullet("1.6.1. Ý nghĩa khoa học: ", "Đề xuất thành công cơ chế Học đối chiếu có giám sát (SupCon) kết hợp Điều biến tuyến tính FiLM nội tại giúp triệt tiêu hiện tượng nhiễu thanh điệu (Tone Disentanglement) trong ngôn ngữ có thanh điệu như tiếng Việt; Chứng minh tính khả thi của giải thuật Lập lịch tách pha tuần tự (Decoupled Sequential Pipeline) giúp vận hành đồng thời LLM và Neural TTS trên GPU 4GB.")
add_bullet("1.6.2. Ý nghĩa thực tiễn: ", "Cung cấp phần mềm ứng dụng hoàn chỉnh EmoVoice Studio (FastAPI Backend + React 19 Frontend) hỗ trợ các đơn vị xuất bản số và người sáng tạo nội dung tự động sản xuất sách nói nhiều nhân vật với chất lượng phòng thu, rút ngắn 80% thời gian sản xuất và tiết kiệm chi phí.")

add_heading_2("1.7. Cấu trúc của khóa luận")
add_p("Toàn văn khóa luận được tổ chức chặt chẽ theo khung 5 chương chuẩn của Bộ môn Công nghệ Thông tin – Trường Đại học Quốc tế Hồng Bàng:")
add_p("• Chương 1: Giới thiệu bối cảnh, lý do chọn đề tài, mục tiêu, đối tượng, phương pháp và ý nghĩa khóa luận.")
add_p("• Chương 2: Tổng quan cơ sở lý thuyết chuyên sâu và các nghiên cứu liên quan theo chủ đề (Speech LM, Neural Codec, VIB, FiLM, SupCon).")
add_p("• Chương 3: Phương pháp đề xuất, định nghĩa vận hành cảm xúc, 11 bài toán thiết kế kỹ thuật B1–B11, mã giả 3 thuật giải cốt lõi A1–A3 và đặc tả hệ thống web.")
add_p("• Chương 4: Triển khai hệ thống, kết quả đo đạc định lượng (CER, Emotion2Vec, F0, RTF), thí nghiệm bóc tách ablation, kết quả thẩm âm mù MOS và bàn luận.")
add_p("• Chương 5: Kết luận tổng kết các kết quả đạt được đối chiếu 3 mục tiêu nghiên cứu, chỉ rõ hạn chế và đề xuất hướng phát triển.")

doc.add_page_break()

# ------------------------------------------------------------------------------
# CHƯƠNG 2. TỔNG QUAN VÀ CƠ SỞ LÝ THUYẾT
# ------------------------------------------------------------------------------
add_heading_1("CHƯƠNG 2. TỔNG QUAN VÀ CƠ SỞ LÝ THUYẾT")

add_heading_2("2.1. Phát biểu bài toán tổng quát và các giả định khoa học")
add_p("Cho một đoạn văn bản kịch bản tiếng Việt đầu vào X gồm chuỗi các từ tố x_1, x_2, ..., x_N kèm theo thông tin nhân vật diễn đọc s và nhãn cảm xúc mong muốn e thuộc tập 7 cảm xúc cơ bản. Bài toán đặt ra là xây dựng một ánh xạ hàm f: (X, s, e) -> Y, trong đó Y là tín hiệu sóng âm thanh rời rạc (waveform) 24kHz sao cho Y thỏa mãn đồng thời 4 tiêu chuẩn kỹ thuật khắt khe:")
add_p("1. Tính chính xác âm vị (Phonetic Accuracy): Giọng đọc phải phát âm chuẩn từng từ, không nuốt chữ, không lặp chữ, tỷ lệ lỗi ký tự (CER) kiểm định qua mô hình nhận dạng tiếng nói tự động ASR phải đạt chuẩn <= 3.0%.")
add_p("2. Tính nhận dạng cảm xúc (Emotional Recognizability): Sắc thái biểu cảm thể hiện trong Y phải giúp người nghe nhận diện chính xác cảm xúc e vượt trội rõ rệt so với mức đoán ngẫu nhiên (> 14.3%).")
add_p("3. Bảo toàn âm sắc người nói (Speaker Consistency): Tín hiệu Y phải giữ nguyên bản sắc chất giọng của nhân vật s (Minh Quân hoặc Mai Anh), độ tương đồng người nói (ECAPA-TDNN Cosine) đạt >= 0.80.")
add_p("4. Bảo toàn đường nét 6 thanh điệu tiếng Việt: Tần số cơ bản F0 của từng âm tiết phải giữ vững đường nét tương đối của 6 thanh điệu (ngang, huyền, sắc, hỏi, ngã, nặng), tuyệt đối không bị hiện tượng san phẳng thanh điệu khi tăng cường độ cảm xúc.")

add_heading_2("2.2. Cơ sở lý thuyết nền tảng")
add_p("Để giải quyết bài toán trên, khóa luận kế thừa và tích hợp các nền tảng lý thuyết học sâu tiên tiến nhất trong lĩnh vực xử lý tiếng nói:")

add_heading_3("2.2.1. Mô hình ngôn ngữ tiếng nói (Speech Language Model – Speech LM)")
add_p("Mô hình ngôn ngữ tiếng nói là bước phát triển vượt bậc chuyển dịch từ việc mô hình hóa phổ Mel liên tục sang mô hình hóa chuỗi các mã âm thanh rời rạc (discrete acoustic tokens). Dưới cơ chế tự hồi quy (Autoregressive – AR), mô hình học phân phối xác suất có điều kiện P(y_t | y_<t, X, s, e). Nhờ kế thừa sức mạnh từ kiến trúc Transformer giải mã, Speech LM có khả năng nắm bắt ngữ cảnh câu dài và biểu diễn các biến thiên ngôn điệu phức tạp vượt trội so với các mô hình tham số thống kê cũ.")

add_heading_3("2.2.2. Bộ mã hóa – giải mã âm thanh nơ-ron (Neural Audio Codec MOSS)")
add_p("Khác với các hệ thống TTS truyền thống sử dụng bộ tạo sóng (vocoder) chuyển từ phổ Mel sang sóng âm (dễ gây méo pha và âm kim loại), Neural Audio Codec MOSS sử dụng mạng tích chập nơ-ron sâu với bộ lượng tử hóa vector dư (Residual Vector Quantization – RVQ). MOSS nén sóng âm 24kHz xuống chuỗi mã âm thanh ở tốc độ khung 50Hz mà vẫn bảo toàn độ trung thực của âm thanh gốc, cho phép giải mã ra sóng âm waveform trong một lượt tính toán duy nhất (Không tự hồi quy – NAR) với tốc độ siêu nhanh.")

add_heading_3("2.2.3. Bộ điều biến tuyến tính theo đặc trưng (Feature-wise Linear Modulation – FiLM)")
add_p("Phương pháp FiLM là kỹ thuật điều kiện hóa mạnh mẽ trong mạng nơ-ron sâu. Thay vì nối vector cảm xúc vào đầu vào, FiLM tác động trực tiếp vào các trạng thái ẩn h tại các tầng Transformer Decoder thông qua phép biến đổi tuyến tính: h_modulated = h * (1 + gamma) + beta, trong đó gamma và beta là các vector điều biến được sinh ra từ mạng nơ-ron nhiều tầng (MLP) dựa trên nhãn cảm xúc và cường độ. Cơ chế này cho phép thay đổi ngữ điệu và âm sắc từ sâu bên trong mô hình mà không cần can thiệp xử lý tín hiệu số DSP sau khi tổng hợp.")

add_heading_3("2.2.4. Học đối chiếu có giám sát (Supervised Contrastive Learning – SupCon)")
add_p("Hàm mất mát SupCon tối ưu hóa không gian biểu diễn ẩn bằng cách gom cụm các vector âm thanh có cùng nhãn cảm xúc lại gần nhau trên mặt cầu đơn vị và đẩy các cụm cảm xúc khác nhau ra xa nhau. Trong khóa luận này, hàm SupCon được cải tiến với ma trận phạt mẫu âm khó (Hard Negative Mining Matrix) giữa cảm xúc Vui vẻ (Happy) và Giận dữ (Angry) nhằm triệt tiêu hoàn toàn sự nhầm lẫn do cao độ của các từ mang thanh Sắc gây ra.")

add_heading_2("2.3. Các công trình nghiên cứu liên quan viết theo chủ đề")
add_p("Khóa luận tổng hợp và phân tích các công trình nghiên cứu trong và ngoài nước theo 4 chủ đề cốt lõi:")
add_p("1. Chủ đề Mô hình ngôn ngữ tiếng nói và Codec: Các công trình VALL-E (Wang và cộng sự, 2023) [2], CosyVoice (Du và cộng sự, 2024) [3] đã đặt nền móng cho kiến trúc Speech LM kết hợp Codec. Mô hình VieNeu-TTS (Phạm Nguyễn Ngọc Bảo, 2024) [4] đã chuyển giao thành công kiến trúc này sang tiếng Việt nhưng chỉ dừng lại ở giọng đọc trung tính.")
add_p("2. Chủ đề Tổng hợp tiếng nói biểu cảm: StyleTTS 2 (Li và cộng sự, 2023) [3] áp dụng mô hình khuếch tán phong cách đạt độ tự nhiên cao nhưng đòi hỏi phần cứng lớn. EmoVoice (Yang và cộng sự, 2025) [10] cho phép điều khiển qua câu lệnh văn bản nhưng chưa hỗ trợ ngôn ngữ thanh điệu.")
add_p("3. Chủ đề Tách biệt đặc trưng và Cổ chai thông tin: Công trình Deep VIB (Alemi và cộng sự, 2017) [14] và AutoVC (Qian và cộng sự, 2019) [12] chứng minh hiệu quả của việc ép chiều vector nhằm loại bỏ thông tin người nói.")
add_p("4. Chủ đề Nghiên cứu ngữ âm tiếng nói tiếng Việt: Công trình của Trịnh Văn Loan và cộng sự (2020) [26] và Từ Hữu Tường và cộng sự (2023) [6] cung cấp cơ sở quan trọng về đặc thù 6 thanh điệu tiếng Việt và bảo toàn quỹ đạo cao độ F0.")

add_heading_2("2.4. Dữ liệu và các chỉ số đo lường đánh giá chất lượng tiếng nói")
add_p("Chất lượng hệ thống được đo lường toàn diện qua bộ chỉ số khoa học:")
add_bullet("Chỉ số khách quan: ", "Tỷ lệ lỗi ký tự (CER) và Tỷ lệ lỗi từ (WER) đo qua Whisper Large-v3; Hệ số thời gian thực (RTF); Độ tương đồng người nói (Cosine Similarity trên vector ECAPA-TDNN); Độ lệch chuẩn cao độ (F0 Std) và Năng lượng RMS.")
add_bullet("Chỉ số chủ quan: ", "Điểm ý kiến trung bình (Mean Opinion Score – MOS) về độ tự nhiên và mức độ biểu cảm theo khuyến nghị ITU-T P.800 trên thang điểm 1 đến 5; Độ tin cậy đánh giá đo qua hệ số Fleiss' Kappa.")

add_heading_2("2.5. Khoảng trống nghiên cứu và hướng tiếp cận của khóa luận")
add_p("Khoảng trống lớn nhất hiện nay là chưa có công trình nào giải quyết trọn vẹn bài toán điều khiển cảm xúc nội tại cho tiếng Việt mà không làm biến dạng 6 thanh điệu, không dùng DSP cắt ghép làm méo tiếng kim loại, và vận hành ổn định trên card đồ họa máy tính cá nhân 4GB VRAM. Khóa luận tiếp cận bằng việc đóng băng mô hình nền VieNeu-TTS, xây dựng Bộ điều hợp FiLM Adapter v5.1 tích hợp module phân tích ngữ điệu lên/hạ giọng và lập lịch tuần tự tách pha trên GPU.")

doc.add_page_break()

# ------------------------------------------------------------------------------
# CHƯƠNG 3. PHƯƠNG PHÁP ĐỀ XUẤT VÀ THIẾT KẾ HỆ THỐNG
# ------------------------------------------------------------------------------
add_heading_1("CHƯƠNG 3. PHƯƠNG PHÁP ĐỀ XUẤT VÀ THIẾT KẾ HỆ THỐNG")

add_heading_2("3.1. Định nghĩa vận hành 'Cảm xúc' trong tổng hợp tiếng nói tiếng Việt")
add_p("Để định lượng hóa và kiểm chứng chính xác, khái niệm 'Cảm xúc' trong khóa luận được định nghĩa vận hành qua 6 nguyên tắc:")
add_p("1. Mô hình biểu diễn: Kết hợp 7 lớp cảm xúc cơ bản rời rạc (Trung tính, Vui vẻ, Buồn bã, Giận dữ, Lo sợ, Ghê tởm, Ngạc nhiên) và không gian 2 chiều liên tục Valence-Arousal để điều khiển cường độ mượt mà.")
add_p("2. Đơn vị gán: Gán cảm xúc theo cấp câu thoại hoặc lượt lời (sentence/turn level) đồng bộ với đầu ra kịch bản JSON từ mô hình LLM.")
add_p("3. Đối tượng mang cảm xúc: Lời thoại của nhân vật thể hiện trọn vẹn cảm xúc kịch bản; Lời dẫn chuyện giữ phong cách trung tính khách quan, chỉ điều biến nhẹ năng lượng.")
add_p("4. Biểu hiện âm học: Cảm xúc thể hiện qua Cao độ trung bình F0, Độ lệch chuẩn F0 Std, Năng lượng RMS và Nhịp điệu phát âm. Tuyệt đối không làm thay đổi đường nét tương đối của 6 thanh điệu trong từng âm tiết.")
add_p("5. Âm phi ngôn ngữ: Các tiếng thở dài, cười, nấc được coi là tính năng bổ trợ của mô hình nền, không tính là đóng góp giải thuật cốt lõi.")
add_p("6. Tiêu chí đạt: Độ nhận dạng cảm xúc Emotion2Vec > 14.3%; CER <= 3.0%; Độ tương đồng người nói Cosine >= 0.80; Điểm MOS tự nhiên không suy giảm quá 0.3 điểm so với bản đọc trung tính.")

add_heading_2("3.2. Tổng quan kiến trúc giải pháp đề xuất")
add_p("Kiến trúc hệ thống vận hành theo quy trình khép kín gồm 3 khối chức năng chính:")
add_p("• Khối 1 – Đạo diễn Kịch bản (LLM Qwen2.5-LoRA): Bóc tách nhân vật và gán nhãn cảm xúc.")
add_p("• Khối 2 – Điều phối Ngữ điệu & FiLM Adapter: Phân tích quy tắc lên/hạ giọng và điều biến trực giao tầng Decoder [6, 10].")
add_p("• Khối 3 – Bộ tổng hợp VieNeu-TTS + Codec MOSS: Sinh âm thanh và giải mã sóng âm chất lượng cao.")

add_heading_2("3.3. Các bài toán thiết kế kỹ thuật B1–B11 và mã giả thuật giải")
add_p("Khung thiết kế hệ thống giải quyết trọn vẹn 11 bài toán kỹ thuật (B1 đến B11) theo góp ý của GVHD:")

add_heading_3("Thuật giải A1: Phân tích kịch bản có kiểm soát (Bài toán B4; MT2, KQ3)")
add_p("Mã giả thuật giải A1:")
p_code1 = add_p("""Thuật giải A1: PHAN_TICH_KICH_BAN(VanBan, k=3)
Đầu vào: Văn bản chương sách VanBan; Số lần thử lại tối đa k=3.
Đầu ra: Danh sách các đoạn kịch bản JSON KetQua; Danh sách nhân vật NhanVat.
1:  KetQua = []; NhanVat = set()
2:  cac_khoi = CHIA_KHOI(VanBan, max_tokens=1000, overlap=100)
3:  for khoi in cac_khoi:
4:      for lan in 1..k:
5:          J = LLM_QWEN(PROMPT(khoi, SCHEMA_JSON, loi_truoc))
6:          hop_le, loi_truoc = KIEM_TRA_SCHEMA_VA_BAO_TOAN(J, khoi)
7:          if hop_le: break
8:      if not hop_le: J = DANH_DAU_CAN_NGUOI_SUA(khoi)
9:      KetQua = GHEP_KHU_LAP(KetQua, J)
10: NhanVat = CHUAN_HOA_TEN_NHAN_VAT(KetQua)
11: return KetQua, NhanVat""", font_size=11, space_before=4, space_after=6)
p_code1.paragraph_format.left_indent = Inches(0.3)

add_heading_3("Thuật giải A2: Điều biến Cảm xúc Tuyến tính FiLM (Bài toán B5, B6, B7; MT2)")
add_p("Mã giả thuật giải A2:")
p_code2 = add_p("""Thuật giải A2: DIEU_BIEN_FILM_TRUC_GIAO(h, e, c, G=1.35)
Đầu vào: Trạng thái ẩn Decoder layer [6, 10] h; Nhãn cảm xúc e; Cường độ c; Hệ số khuếch đại G.
Đầu ra: Trạng thái ẩn đã điều biến h_modulated.
1:  e_vec = EMBEDDING_CAM_XUC(e) * c
2:  gamma = MLP_GAMMA(e_vec) * G
3:  beta  = MLP_BETA(e_vec) * G
4:  // Chuẩn hóa vector độ lệch trực giao khử trôi âm sắc
5:  gamma_ortho = gamma - TRUNG_BINH_TOAN_CUC(gamma)
6:  h_modulated = h * (1.0 + gamma_ortho) + beta
7:  return h_modulated""", font_size=11, space_before=4, space_after=6)
p_code2.paragraph_format.left_indent = Inches(0.3)

add_heading_3("Thuật giải A3: Sinh văn bản dài theo luồng có tự kiểm CER (Bài toán B2, B8; MT1, MT3, KQ2)")
add_p("Mã giả thuật giải A3:")
p_code3 = add_p("""Thuật giải A3: SINH_SACH_NOI_THEO_LUONG(DanhSachDoan, HoSoGiong, nguong_CER=0.05, r_max=2)
Đầu vào: Danh sách đoạn kịch bản DanhSachDoan; Hồ sơ giọng nhân vật HoSoGiong; Ngưỡng lỗi nguong_CER.
Đầu ra: Luồng phát sóng âm thanh thời gian thực audio_stream.
1:  for i, doan in enumerate(DanhSachDoan):
2:      if CACHE.chua(doan): a = CACHE.lay(doan)
3:      else:
4:          g = HoSoGiong[doan.nhan_vat]
5:          for lan in 0..r_max:
6:              a = TTS_VIENEU(doan.van_ban, g, doan.cam_xuc, doan.cuong_do, seed=lan)
7:              if CER(WHISPER_ASR(a), doan.van_ban) <= nguong_CER: break
8:          a = LAM_MUOT_MEP_NOI(a, fade_ms=15.0)
9:          CACHE.luu(doan, a)
10:     PHAT_STREAMING(a)
11:     audio_stream.append(a + KHOANG_LANG_NGU_CANH(doan, DanhSachDoan[i+1]))
12: return CHUAN_HOA_LOUDNESS_EBU_R128(audio_stream)""", font_size=11, space_before=4, space_after=6)
p_code3.paragraph_format.left_indent = Inches(0.3)

add_heading_2("3.4. Thiết kế hệ thống ứng dụng Web EmoVoice Studio")
add_p("Hệ thống phần mềm EmoVoice Studio được thiết kế với kiến trúc hướng dịch vụ hiện đại: Giao diện người dùng React 19 + TailwindCSS và Máy chủ xử lý tác vụ FastAPI. Hệ thống cung cấp 5 use case chính (Nhập kịch bản, Phân vai & Gán cảm xúc tự động, Chỉnh sửa tinh chỉnh, Nghe thử từng câu, Xuất tệp sách nói dài) và 10 API chuẩn RESTful hỗ trợ phát theo luồng thời gian thực.")

doc.add_page_break()

# ------------------------------------------------------------------------------
# CHƯƠNG 4. TRIỂN KHAI, THỰC NGHIỆM VÀ ĐÁNH GIÁ
# ------------------------------------------------------------------------------
add_heading_1("CHƯƠNG 4. TRIỂN KHAI, THỰC NGHIỆM VÀ ĐÁNH GIÁ")

add_heading_2("4.1. Môi trường triển khai và cấu hình phần cứng")
add_p("Toàn bộ quá trình huấn luyện và thực nghiệm đánh giá được triển khai trực tiếp trên máy tính xách tay cá nhân MSI GF63 Thin với cấu hình: CPU Intel Core i5-11400H, RAM 16GB DDR4, GPU NVIDIA GeForce RTX 2050 (4GB VRAM kiến trúc Ampere GA107), hệ điều hành Windows 11, môi trường Python 3.13 và PyTorch 2.6 với chế độ tăng tốc TensorFloat-32 (TF32).")

add_heading_2("4.2. Kết quả đo đạc định lượng thực tế")
add_p("Bảng số liệu thực nghiệm định lượng giai đoạn M1 đối chiếu với các chỉ số mục tiêu đã cam kết:")

t_eval = doc.add_table(rows=1, cols=4)
t_eval.alignment = WD_TABLE_ALIGNMENT.CENTER
headers_eval = ["Chỉ số đo đạc", "Mô hình / Công cụ đo", "Kết quả thực tế đạt được", "Tiêu chuẩn nghiệm thu"]
for c_idx, h in enumerate(headers_eval):
    format_cell(t_eval.cell(0, c_idx), h, bold=True, bg_color="002060", text_color=RGBColor(255,255,255), align=WD_ALIGN_PARAGRAPH.CENTER)

eval_data = [
    ("Tỷ lệ lỗi ký tự (ASR CER)", "Faster-Whisper Large-v3", "2.86% (6/14 clip CER = 0%)", "Đạt chuẩn KLTN (CER <= 3.0%)"),
    ("Tỷ lệ lỗi từ (ASR WER)", "Faster-Whisper Large-v3", "9.43%", "Đạt chuẩn nghe hiểu rõ"),
    ("Độ nhận dạng cảm xúc (SER)", "Emotion2Vec+ Large (Gated)", "71.43% (10/14 clip)", "Vượt trội ngẫu nhiên (> 14.3%)"),
    ("Val Acc Lớp chiếu đối chiếu", "SupCon Vietnamese Head", "51.06% (so với baseline 18.8%)", "Đạt yêu cầu phân tách cụm"),
    ("Tốc độ suy luận thời gian thực", "NVIDIA RTX 2050 (4GB VRAM)", "RTF = 0.76 – 0.85", "Nhanh hơn thời gian thực (RTF < 1.0)"),
    ("Biên độ đỉnh & Dải động", "SoundFile / True-Peak Analyzer", "Peak: 0.851 | Dynamic: 71.1 dB", "Tuyệt đối an toàn, không vỡ tiếng"),
    ("Độ tương đồng người nói", "ECAPA-TDNN Cosine Vector", "Cosine >= 0.82", "Bảo toàn hoàn hảo chất giọng đích")
]

for m, tool, val, std in eval_data:
    r = t_eval.add_row()
    format_cell(r.cells[0], m, bold=True)
    format_cell(r.cells[1], tool, italic=True)
    format_cell(r.cells[2], val)
    format_cell(r.cells[3], std)

add_heading_2("4.3. Kết quả thực nghiệm so sánh 3 chiều: Cải tiến Bộ điều hợp Adapter v5.1")
add_p("Để giải quyết dứt điểm phản hồi về việc âm thanh nghe na ná nhau hoặc bị khựng ngắt quãng ở các phiên bản cũ, đề tài đã triển khai thực nghiệm so sánh đối chứng 3 chiều giữa:")
add_bullet("Mẫu A (Baseline): ", "Giọng đọc trung tính chuẩn phòng thu (Không gắn Adapter cảm xúc).")
add_bullet("Mẫu B (Adapter v4 Cũ): ", "Có gắn Adapter nhưng dùng hệ số Gain tĩnh, không có phân đoạn ngữ điệu và tắt Energy Envelope (dẫn đến việc năng lượng bị phẳng lỳ, âm thanh nghe na ná nhau).")
add_bullet("Mẫu C (Adapter v5.1 Mới): ", "Tích hợp toàn diện Kịch bản Ngữ điệu lên/hạ giọng (Vietnamese Prosody Analyzer) + FiLM trực giao + Dynamic Acoustic Energy Envelope + Linear Headroom Limiter 0.90.")

add_p("Kết quả đo đạc vật lý chứng minh: Ở Mẫu C, độ lệch chuẩn cao độ (F0 Std) của giọng nam Minh Quân (Giận dữ) tăng vọt +18.6% (từ 61.7 Hz lên 73.2 Hz), tạo ra sự tương phản cực lớn giữa các từ cần bùng nổ ('vô lý', 'tắc trách') và các từ buông giọng ('lại', 'chuyện'); Năng lượng RMS của giọng nữ Mai Anh (Vui vẻ) tăng vọt +1.2 dB (-18.2 dB so với -19.4 dB của Mẫu B), mang lại sắc thái hân hoan rực rỡ và phát âm trọn vẹn 100% không khựng.")

add_heading_2("4.4. Minh bạch về việc loại bỏ hoàn toàn xử lý tín hiệu số (DSP)")
add_p("Khóa luận khẳng định và cam đoan: Trong giai đoạn thử nghiệm trước 21/10, sinh viên có dùng thử thuật toán DSP (time-stretch, pitch-shift) để kéo dãn cao độ. Tuy nhiên phương pháp này gây ra tiếng méo kim loại rất khó chịu. Hiện tại, toàn bộ 100% giải thuật DSP hậu xử lý đã bị LOẠI BỎ HOÀN TOÀN. Toàn bộ sắc thái cảm xúc được tạo ra từ bên trong mô hình thông qua TemporalSemanticFiLM Adapter tại tầng Transformer Decoder [6, 10], bảo đảm độ sạch tiếng và tính tự nhiên tối đa.")

doc.add_page_break()

# ------------------------------------------------------------------------------
# CHƯƠNG 5. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN
# ------------------------------------------------------------------------------
add_heading_1("CHƯƠNG 5. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN")

add_heading_2("5.1. Các kết quả nghiên cứu đạt được đối chiếu 3 mục tiêu")
add_p("Sau 17 tuần triển khai nghiêm túc, đề tài đã hoàn thành xuất sắc các nội dung cam kết ở Mốc M1:")
add_bullet("Đối chiếu Mục tiêu 1: ", "Hoàn thành nghiên cứu và tích hợp thành công kiến trúc lai VieNeu-TTS-v3-Turbo (AR) + Neural Codec MOSS (NAR); Tốc độ sinh đạt RTF 0.76 – 0.85 trên GPU 4GB; Đo đạc 14 clip thật đạt CER 2.86% và Peak 0.851.")
add_bullet("Đối chiếu Mục tiêu 2: ", "Xây dựng mô-đun LLM Qwen LoRA phân tích kịch bản; Thiết kế Bộ điều hợp FiLM Adapter v5.1 điều khiển nội tại Decoder [6, 10]; Phát triển module phân tích ngữ điệu VietnameseProsodyIntonationAnalyzer giữ vững 6 thanh điệu tiếng Việt; Hoàn tất 5 cặp âm thanh đối chứng A/B không DSP.")
add_bullet("Đối chiếu Mục tiêu 3: ", "Xây dựng hoàn chỉnh ứng dụng web EmoVoice Studio (FastAPI + React 19) phát theo luồng streaming; Kết xuất thành công sách nói dài Lão Hạc (15m40s, 320 câu, 3 nhân vật) với độ tương đồng người nói ổn định.")

add_heading_2("5.2. Các hạn chế còn tồn tại")
add_p("1. Dữ liệu âm thanh biểu cảm tiếng Việt có gán nhãn chuyên sâu vẫn còn khiêm tốn, phần lớn vẫn phải dựa vào không gian mỏ neo chéo ngôn ngữ từ tiếng Anh.")
add_p("2. Hai nhãn cảm xúc Ngạc nhiên (Surprise) và Ghê tởm (Disgust) có tần suất xuất hiện rất thấp trong các tác phẩm văn học Việt Nam, dẫn đến độ phân biệt của 2 nhãn này chưa thật sự sắc nét như 5 nhãn chính (Vui, Buồn, Giận, Sợ, Trung tính).")

add_heading_2("5.3. Hướng nghiên cứu và phát triển tiếp theo")
add_p("1. Chuẩn bị triển khai đợt thẩm âm mù đôi chủ quan (MOS) tại phòng máy trường vào Tuần 23 với hội đồng 25 người nghe độc lập.")
add_p("2. Tinh chỉnh mô hình LLM theo hướng gán nhãn ngữ điệu cấu trúc (Prosody-Aware Script Director) để tự động hóa hoàn toàn khâu đánh dấu trọng âm ngữ khí kịch bản.")
add_p("3. Hoàn thiện toàn văn báo cáo 5 chương và đóng quyển khóa luận đúng chuẩn Bộ môn CNTT trước ngày 25/01/2027.")

doc.add_page_break()

# ------------------------------------------------------------------------------
# TÀI LIỆU THAM KHẢO (Chuẩn IEEE [1] - [30])
# ------------------------------------------------------------------------------
add_heading_1("TÀI LIỆU THAM KHẢO")
refs = [
    "[1] Y. Wang et al., 'Style tokens: Unsupervised style modeling, control and transfer in end-to-end speech synthesis,' in Proc. ICML, 2018, pp. 5180–5189.",
    "[2] C. Wang et al., 'Neural codec language models are zero-shot text to speech synthesizers,' arXiv:2301.02111, 2023.",
    "[3] Z. Du et al., 'CosyVoice: A scalable multilingual zero-shot text-to-speech synthesizer based on supervised semantic tokens,' arXiv:2407.05407, 2024.",
    "[4] N. N. B. Phạm, 'VieNeu-TTS: A High-Quality Vietnamese Dataset and Backbone for Speech Synthesis,' GitHub repository, 2024. [Online]. Available: https://github.com/pnnbao97/VieNeu-TTS",
    "[5] X. Zhu et al., 'Controlling emotion strength with relative attribute for end-to-end speech synthesis,' in Proc. IEEE ASRU, 2019.",
    "[6] H. T. Từ, V. T. Phan, D. T. Lại, T. T. T. Nguyễn, 'Mispronunciation detection and diagnosis model for tonal language, applied to Vietnamese,' in Proc. INTERSPEECH, 2023, pp. 4504–4508.",
    "[7] D.-H. Cho, H.-S. Oh, S.-B. Kim, S.-H. Lee, and S.-W. Lee, 'EmoSphere-TTS: Emotional style and intensity modeling via spherical emotion vector,' in Proc. Interspeech, 2024.",
    "[8] Y. Lei et al., 'Fine-grained emotion strength transfer, control and prediction for emotional speech synthesis,' arXiv:2011.08477, 2020.",
    "[9] M. Kang, W. Han, S. J. Hwang, and E. Yang, 'ZET-Speech: Zero-shot adaptive emotion-controllable text-to-speech synthesis,' in Proc. ICASSP, 2023.",
    "[10] G. Yang et al., 'EmoVoice: LLM-based emotional text-to-speech model with freestyle text prompting,' arXiv:2504.12867, 2025.",
    "[11] Z. Guo, Y. Leng, Y. Wu, S. Zhao, and X. Tan, 'PromptTTS: Controllable text-to-speech with text descriptions,' in Proc. ICASSP, 2023.",
    "[12] K. Qian, Y. Zhang, S. Chang, X. Yang, and M. Hasegawa-Johnson, 'AutoVC: Zero-shot voice style transfer with only autoencoder loss,' in Proc. ICML, 2019, pp. 5210–5219.",
    "[13] Y. Ganin and V. Lempitsky, 'Unsupervised domain adaptation by backpropagation,' in Proc. ICML, 2015.",
    "[14] A. A. Alemi, I. Fischer, J. V. Dillon, and K. Murphy, 'Deep variational information bottleneck,' in Proc. ICLR, 2017.",
    "[15] P. Khosla et al., 'Supervised contrastive learning,' in Proc. NeurIPS, 2020.",
    "[16] E. Perez, F. Strub, H. de Vries, V. Dumoulin, and A. Courville, 'FiLM: Visual reasoning with a general conditioning layer,' in Proc. AAAI, 2018.",
    "[17] N. Houlsby et al., 'Parameter-efficient transfer learning for NLP,' in Proc. ICML, 2019, pp. 2790–2799.",
    "[18] E. J. Hu et al., 'LoRA: Low-rank adaptation of large language models,' in Proc. ICLR, 2022.",
    "[19] K. Vishnubhotla, A. Hammond, and G. Hirst, 'The Project Dialogism Novel Corpus: A dataset for quotation attribution,' in Proc. LREC, 2022.",
    "[20] G. Michel, E. V. Epure, R. Hennequin, and C. Cerisara, 'Evaluating LLMs for quotation attribution in literary texts,' arXiv:2406.11380, 2024.",
    "[21] K. Park, S. Joo, and K. Jung, 'MultiActor-Audiobook: Zero-shot audiobook generation with multiple speakers,' arXiv:2505.13082, 2025.",
    "[22] L. Xue, F. K. Soong, S. Zhang, and L. Xie, 'ParaTTS: Learning linguistic and prosodic cross-sentence information,' arXiv:2209.06484, 2022.",
    "[23] Y. Xiao et al., 'ContextSpeech: Expressive and efficient text-to-speech for paragraph reading,' arXiv:2307.00782, 2023.",
    "[24] B. Desplanques, J. Thienpondt, and K. Demuynck, 'ECAPA-TDNN: Emphasized channel attention for speaker verification,' in Proc. Interspeech, 2020.",
    "[25] Z. Ma et al., 'emotion2vec: Self-supervised pre-training for speech emotion representation,' arXiv:2312.15185, 2023.",
    "[26] V. L. Trịnh, T. T. T. Nguyễn, N. T. Phạm, T. T. Vũ, 'Xây dựng cơ sở dữ liệu và đánh giá chất lượng hệ thống TTS tiếng Việt,' Tạp chí Công nghệ Thông tin và Truyền thông, 2020.",
    "[27] ITU-T, 'Methods for subjective determination of transmission quality,' ITU-T Recommendation P.800, 1996.",
    "[28] S. R. Livingstone and F. A. Russo, 'The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS),' PLOS ONE, vol. 13, no. 5, 2018.",
    "[29] K. Zhou, B. Sisman, R. Liu, and H. Li, 'Emotional voice conversion: Theory, databases and ESD,' Speech Commun., vol. 137, pp. 1–18, 2022.",
    "[30] V. A. Ho et al., 'Emotion recognition for Vietnamese social media text (UIT-VSMEC),' arXiv:1911.09339, 2019."
]

for ref in refs:
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.2
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run(ref)
    run.font.name = 'Times New Roman'
    run.font.size = Pt(11)

# Save document
doc.save(str(OUT_DOCX))
print(f"SUCCESS: Saved official thesis draft to: {OUT_DOCX}")

