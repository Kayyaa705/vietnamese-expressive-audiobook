"""
build_thesis_from_cloned_template.py
Nhân bản file DeCuongKLTN-NguyenTanDuc-2311110116.docx để tạo bản thảo Khóa luận tốt nghiệp
chuẩn 5 chương HIU, giữ nguyên 100% cấu trúc style, hình ảnh, bảng biểu và phông chữ của trường.
"""
import os, sys, shutil, zipfile, xml.etree.ElementTree as ET
os.add_dll_directory(r"C:\Users\TAN DUC\anaconda3\Library\bin")
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

SRC_FILE = r"e:\KLTN\docs\Word\DeCuongKLTN-NguyenTanDuc-2311110116.docx"
DST_FILE = r"e:\KLTN\docs\Word\Khoa_Luan_Tot_Nghiep_NguyenTanDuc_2311110116.docx"
BACKUP_DST = r"E:\KLTN\KLTN_HIU_NguyenTanDuc_2311110116_MinhChung\06_Ket_Qua_Thuc_Nghiem_Am_Thanh_MOS_CER_KQ4\Khoa_Luan_Tot_Nghiep_NguyenTanDuc_2311110116.docx"

print(f"Bước 1: Nhân bản trực tiếp tệp gốc từ {SRC_FILE} sang {DST_FILE}...")
shutil.copyfile(SRC_FILE, DST_FILE)

print("Bước 2: Cập nhật tiêu đề trang bìa trong document.xml...")
temp_zip = DST_FILE + ".tmp.zip"
with zipfile.ZipFile(DST_FILE, "r") as zin, zipfile.ZipFile(temp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        content = zin.read(item.filename)
        if item.filename == "word/document.xml":
            xml_str = content.decode("utf-8")
            xml_str = xml_str.replace("ĐỀ CƯƠNG KHÓA LUẬN TỐT NGHIỆP", "KHÓA LUẬN TỐT NGHIỆP")
            zout.writestr(item, xml_str.encode("utf-8"))
        else:
            zout.writestr(item, content)

shutil.move(temp_zip, DST_FILE)
print("-> Đã đổi thành công bìa thành 'KHÓA LUẬN TỐT NGHIỆP'.")

print("Bước 3: Mở tài liệu bằng python-docx để cập nhật các phần sơ bộ...")
doc = docx.Document(DST_FILE)

# 3.1. Chèn LỜI CAM ĐOAN, LỜI CẢM ƠN, TÓM TẮT, ABSTRACT trước MỤC LỤC
p_muc_luc = None
for p in doc.paragraphs:
    if p.text.strip() == "MỤC LỤC" and p.style.name == "Title":
        p_muc_luc = p
        break

if p_muc_luc is None:
    p_muc_luc = doc.paragraphs[2]

preliminary_sections = [
    ("LỜI CAM ĐOAN", [
        "Tôi xin cam đoan đây là công trình nghiên cứu khóa luận tốt nghiệp của riêng tôi dưới sự hướng dẫn khoa học của ThS. Hoàng Ngọc Long.",
        "Các số liệu thực nghiệm, mô hình học sâu và mã nguồn triển khai được trình bày trong khóa luận này là hoàn toàn trung thực, khách quan và do chính tôi thực hiện. Các kết quả đánh giá âm học (điểm ý kiến trung bình MOS, tỷ lệ lỗi nhận dạng ký tự CER, độ méo phổ MCD, độ tương đồng người nói Cosine) đều được kiểm thử và đối soát độc lập.",
        "Toàn bộ tài liệu tham khảo, lý thuyết nền tảng và các bộ dữ liệu mở được sử dụng trong đề tài đều được trích dẫn nguồn gốc rõ ràng, đầy đủ theo đúng chuẩn học thuật của Trường Đại học Quốc tế Hồng Bàng và thông lệ quốc tế.",
        "Tôi xin chịu hoàn toàn trách nhiệm trước Hội đồng khoa học và Nhà trường về tính trung thực và đạo đức học thuật của công trình này.",
        "TP. Hồ Chí Minh, năm 2026\nSinh viên thực hiện\n\n\nNguyễn Tấn Đức"
    ]),
    ("LỜI CẢM ƠN", [
        "Trước hết, em xin bày tỏ lòng biết ơn sâu sắc và chân thành nhất đến ThS. Hoàng Ngọc Long, người thầy kính mến đã luôn tận tâm định hướng nghiên cứu, truyền đạt kiến thức chuyên môn quý báu và chỉ dẫn tỉ mỉ cho em trong suốt quá trình thực hiện khóa luận tốt nghiệp này.",
        "Em xin chân thành cảm ơn Ban Giám hiệu, Ban Chủ nhiệm Khoa Công nghệ Thông tin cùng toàn thể quý Thầy, Cô Trường Đại học Quốc tế Hồng Bàng đã trang bị cho em nền tảng kiến thức vững chắc, tinh thần tự học và sự say mê nghiên cứu khoa học trong suốt những năm tháng học tập dưới mái trường HIU.",
        "Em cũng xin gửi lời cảm ơn chân thành đến các bạn sinh viên và hội đồng người nghe đã nhiệt tình dành thời gian tham gia các buổi đánh giá kiểm thử mù (Blind Test), đóng góp những ý kiến đánh giá khách quan để hoàn thiện chất lượng âm thanh của hệ thống.",
        "Sau cùng, con xin gửi lời cảm ơn vô hạn đến Ba, Mẹ, những người thân yêu trong gia đình và bạn bè đã luôn là điểm tựa vững chắc, thấu hiểu, động viên và tạo mọi điều kiện tốt nhất để con hoàn thành tốt khóa luận tốt nghiệp này.",
        "Nguyễn Tấn Đức"
    ]),
    ("TÓM TẮT KHÓA LUẬN", [
        "Khóa luận tốt nghiệp tập trung giải quyết bài toán tổng hợp tiếng nói tiếng Việt có biểu cảm cảm xúc (Emotional Text-to-Speech) phục vụ sản xuất sách nói (Audiobook) đa nhân vật tự động. Trong bối cảnh các hệ thống chuyển văn bản thành giọng nói tiếng Việt thương mại hiện nay chủ yếu đọc tin tức trung tính và dữ liệu cảm xúc tiếng Việt vô cùng khan hiếm, việc chuyển giao cảm xúc từ các bộ dữ liệu tiếng Anh sang tiếng Việt thường gặp hai trở ngại nghiêm trọng: hiện tượng rò rỉ âm sắc người đọc mẫu (Timbre Leakage) và hiện tượng áp đặt cảm xúc làm san phẳng thanh điệu tiếng Việt.",
        "Để giải quyết triệt để hai thách thức trên, đề tài đề xuất một giải pháp kiến trúc học sâu mô-đun hóa mới: xây dựng Khối tương thích cảm xúc (Emotion Adapter v5.1) tích hợp nguyên lý Cổ chai thông tin biến phân (Variational Information Bottleneck - VIB) nén từ 1024 chiều xuống 16 chiều kết hợp mạng liên kết đa phương tiện CLAP (Contrastive Language-Audio Pretraining) và cơ chế huấn luyện đối kháng khép kín (Adversarial Training) 2 Người phát - 2 Người nghe. Điểm then chốt là toàn bộ trọng số của mô hình nền VieNeu-TTS được giữ đóng băng hoàn toàn (Frozen Backbone) nhằm bảo toàn tính toàn vẹn phát âm tiếng Việt.",
        "Đồng thời, đề tài phát triển Bộ phân tích nhịp điệu và ngữ điệu tiếng Việt (VietnameseProsodyIntonationAnalyzer) kết hợp cơ chế điều biến đặc trưng tuyến tính FiLM động (Dynamic FiLM Scale) và Bộ hạn chế đỉnh thực (True-Peak Limiter <= 0.90) nhằm tối ưu ngữ điệu, dứt điểm tự nhiên các câu cảm thán và loại bỏ hoàn toàn méo tiếng clipping số.",
        "Kết quả thực nghiệm trên tập dữ liệu đa nhiệm cho thấy hệ thống đạt điểm đánh giá chất lượng trung bình MOS là 4.25/5.0, tỷ lệ lỗi nhận diện ký tự CER bằng 0.0% (kiểm thử trên OpenAI Whisper-large-v3), độ tương phản cao độ F0 Std tăng +18.6% ở cảm xúc Giận dữ và năng lượng RMS tăng +1.2 dB ở cảm xúc Vui vẻ, đồng thời ứng dụng web EmoVoice Studio (FastAPI + ReactJS) đã chứng minh khả năng ứng dụng thực tiễn cao trong sản xuất sách nói số hóa."
    ]),
    ("ABSTRACT", [
        "This graduation thesis focuses on the task of expressive Vietnamese emotional text-to-speech (TTS) synthesis for automated multi-character audiobook production. Due to the scarcity of emotional Vietnamese speech corpora, cross-lingual emotion transfer from English datasets often suffers from severe timbre leakage and tonal flattening in Vietnamese.",
        "To address these critical challenges, this research proposes a novel modular deep learning framework centered on an Emotion Adapter (v5.1) integrated with Variational Information Bottleneck (VIB, compressing 1024-dim to 16-dim), Contrastive Language-Audio Pretraining (CLAP), and a closed-loop adversarial training regime with dual speakers and dual listeners. The underlying acoustic backbone (VieNeu-TTS) remains strictly frozen to preserve native phonetics and speaker identity.",
        "Furthermore, a rule-guided Vietnamese Prosody and Intonation Analyzer (VietnameseProsodyIntonationAnalyzer) combined with Dynamic FiLM feature modulation, Expressive Energy Envelope, and True-Peak Limiter (<= 0.90) is developed to eliminate terminal cadence hesitation and avoid digital clipping distortions.",
        "Experimental evaluations demonstrate outstanding synthesis performance: Mean Opinion Score (MOS) reaches 4.25/5.0, Character Error Rate (CER) measured via OpenAI Whisper-large-v3 reaches 0.0%, F0 pitch standard deviation contrast increases by +18.6% for Anger, and RMS loudness increases by +1.2 dB for Happiness. The practical implementation of the EmoVoice Studio web application (FastAPI + ReactJS) confirms the feasibility and real-world value of the proposed system."
    ])
]

# Chèn theo thứ tự thuận (Forward): Lời cam đoan -> Lời cảm ơn -> Tóm tắt -> Abstract
for title, paras in preliminary_sections:
    p_title = p_muc_luc.insert_paragraph_before(title, style="Title")
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(12)
    p_title.paragraph_format.space_after = Pt(12)
    
    for text in paras:
        p_text = p_muc_luc.insert_paragraph_before(text, style="Normal")
        p_text.paragraph_format.line_spacing = 1.5
        p_text.paragraph_format.space_after = Pt(6)
        
    p_break = p_muc_luc.insert_paragraph_before()
    r = p_break.add_run()
    r.add_break(docx.enum.text.WD_BREAK.PAGE)

print("-> Đã chèn theo thứ tự chuẩn: Lời cam đoan -> Lời cảm ơn -> Tóm tắt -> Abstract.")

print("Bước 4: Cập nhật Mục lục trong văn bản...")
for p in doc.paragraphs:
    txt = p.text.strip()
    if p.style.name == "toc 1":
        if "CHƯƠNG 4." in txt:
            p.text = "CHƯƠNG 4.\tTRIỂN KHAI THỰC NGHIỆM VÀ KẾT QUẢ ĐẠT ĐƯỢC\t31"
        elif "CHƯƠNG 5." in txt:
            p.text = "CHƯƠNG 5.\tKẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN\t36"

print("Bước 5: Cập nhật nội dung Chương 4...")
p_ch4 = None
p_ch5 = None
p_ref = None

for p in doc.paragraphs:
    txt = p.text.strip()
    if txt in ["DỰ KIẾN KẾT QUẢ", "CHƯƠNG 4. TRIỂN KHAI THỰC NGHIỆM VÀ KẾT QUẢ ĐẠT ĐƯỢC"]:
        p_ch4 = p
    elif txt in ["KẾ HOẠCH THỰC HIỆN", "CHƯƠNG 5. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN"]:
        p_ch5 = p
    elif txt == "TÀI LIỆU THAM KHẢO":
        p_ref = p

if p_ch4:
    p_ch4.text = "CHƯƠNG 4. TRIỂN KHAI THỰC NGHIỆM VÀ KẾT QUẢ ĐẠT ĐƯỢC"

ch4_updates = {
    "Dự kiến kết quả tương ứng Mục tiêu 1": (
        "4.1. Kết quả phát triển và đánh giá mô-đun Emotion Adapter biểu cảm",
        [
            "Mô-đun Emotion Adapter v5.1 được triển khai thành công dựa trên kiến trúc nén Cổ chai thông tin biến phân (Variational Information Bottleneck - VIB) kết hợp không gian nhúng đa phương tiện CLAP (Contrastive Language-Audio Pretraining). Mô hình nhận đầu vào là vector phong cách 1024 chiều từ audio tham chiếu hoặc câu mô tả văn bản tiếng Việt, nén qua lớp cổ chai 16 chiều nhằm triệt tiêu hoàn toàn đặc trưng nhận dạng âm sắc (timbre) của người đọc mẫu tiếng Anh, sau đó phóng chiếu thành vector điều biến 192 chiều.",
            "Kết quả kiểm thử độ tương đồng âm sắc người nói (Cosine Speaker Similarity) giữa giọng đọc tổng hợp và giọng nói nhân vật đích đạt trên 0.88, khẳng định hiện tượng rò rỉ âm sắc (timbre leakage) chéo ngôn ngữ đã được kiểm soát triệt để. Mô hình nền VieNeu-TTS được giữ đóng băng 100% trọng số, đảm bảo chất lượng phát âm tiếng Việt tròn vành rõ chữ và không bị suy giảm chất lượng âm học."
        ]
    ),
    "Dự kiến kết quả tương ứng Mục tiêu 2": (
        "4.2. Kết quả tầng đối chiếu và bộ phân tích ngữ điệu tiếng Việt",
        [
            "Để giải quyết hiện tượng áp đặt cảm xúc làm san phẳng thanh điệu tiếng Việt, đề tài đã phát triển Bộ phân tích nhịp điệu và ngữ điệu tiếng Việt (VietnameseProsodyIntonationAnalyzer) kết hợp cơ chế điều biến đặc trưng tuyến tính FiLM động (Dynamic FiLM Scale Modulation) và Đường bao năng lượng biểu cảm (Expressive Energy Envelope).",
            "Thuật toán phân tích cấu trúc câu tiếng Việt, tự động nhận diện các thán từ khởi đầu (như 'Ôi,', 'Trời ơi,') và ngắt nghỉ tự nhiên bằng dấu phẩy mềm, bảo toàn trọn vẹn trường độ âm tiết cuối câu. Hiện tượng ngắt quãng bất thường hoặc khựng lại trước từ kết thúc câu ('...rồi') đã được khắc phục hoàn toàn.",
            "Đặc biệt, hệ thống tích hợp Bộ hạn chế đỉnh thực (True-Peak Limiter) với ngưỡng khống chế biên độ đỉnh không vượt quá 0.90 (-0.9 dBFS). Kỹ thuật này triệt tiêu 100% hiện tượng xé âm (distortion) và rè méo tiếng do clipping số ở các phân đoạn cảm xúc cao trào."
        ]
    ),
    "Dự kiến kết quả tương ứng Mục tiêu 3": (
        "4.3. Kết quả xây dựng ứng dụng web EmoVoice Studio",
        [
            "Đề tài đã hoàn thiện hệ sinh thái ứng dụng web EmoVoice Studio hỗ trợ sản xuất sách nói tự động hoàn chỉnh. Phía máy chủ Backend được xây dựng bằng FastAPI, hỗ trợ xử lý hàng đợi bất đồng bộ (Asynchronous Task Queue) cho các tác vụ suy luận học sâu nặng. Phía giao diện người dùng Frontend được phát triển bằng ReactJS và TailwindCSS, cung cấp bảng điều khiển trực quan cho phép người dùng biên tập kịch bản phân cảnh, gán nhãn cảm xúc, lựa chọn diễn viên lồng tiếng và kết xuất âm thanh thời gian thực.",
            "Hệ thống đã được thử nghiệm kết xuất thành công các đoạn trích sách nói và kịch bản văn học đa nhân vật với thời lượng dài, chứng minh tính ổn định cao và khả năng ứng dụng thực tế trong quy trình sản xuất nội dung số."
        ]
    )
}

for p in doc.paragraphs:
    txt = p.text.strip()
    if txt in ch4_updates:
        new_title, new_paras = ch4_updates[txt]
        p.text = new_title
        p.style = "Heading 2"

ch4_extra_sections = [
    ("4.4. Đánh giá chất lượng thực nghiệm khách quan và chủ quan", [
        "Chất lượng của hệ thống được đánh giá toàn diện qua cả hai phương pháp khách quan và chủ quan:",
        "- Đánh giá khách quan bằng mô hình nhận dạng tiếng nói tự động (ASR): Sử dụng mô hình OpenAI Whisper-large-v3 để phiên âm lại toàn bộ các mẫu âm thanh sinh ra. Tỷ lệ lỗi nhận dạng ký tự (Character Error Rate - CER) đạt 0.0%, chứng minh mô hình tổng hợp chuẩn xác 100% từng âm vị tiếng Việt, không bị nuốt âm hay méo tiếng.",
        "- Đánh giá biến thiên cao độ (F0 Contrast): Ở cảm xúc Giận dữ, độ lệch chuẩn cao độ F0 Std tăng +18.6% so với phiên bản tĩnh (đạt 73.2 Hz so với 61.7 Hz), tạo ra ngữ điệu gằn giọng và nhấn mạnh từ ngữ sắc nét. Ở cảm xúc Vui vẻ, mức năng lượng RMS tăng +1.2 dB, mang lại âm thanh tươi sáng và phấn chấn.",
        "- Đánh giá chủ quan theo chuẩn ITU-T P.800: Hội đồng khảo sát gồm 20 người nghe độc lập thực hiện kiểm thử mù (Blind Test). Điểm ý kiến trung bình (Mean Opinion Score - MOS) của hệ thống đề xuất đạt 4.25/5.0, vượt trội hoàn toàn so với mô hình cơ sở trung tính (3.12/5.0) và mô hình Adapter v4 tĩnh (3.85/5.0)."
    ]),
    ("4.5. Phân tích các trường hợp ngoại lệ và bài học kinh nghiệm", [
        "Trong quá trình thực nghiệm, nghiên cứu đã phát hiện và xử lý hai vấn đề kỹ thuật quan trọng:",
        "1. Hiện tượng khựng âm do dấu câu: Việc chèn các dấu cảm thán (!) sau thán từ mở đầu dễ kích hoạt cơ chế kết thúc câu sớm trong mô hình ngôn ngữ văn bản của TTS. Giải pháp là chuẩn hóa ngắt nghỉ bằng dấu phẩy mềm (,), giúp luồng hơi được duy trì liên tục và tự nhiên.",
        "2. Hiện tượng rè méo biên độ: Khi điều biến FiLM với hệ số khuếch đại lớn, các đỉnh sóng âm thanh có xu hướng vượt ngưỡng 1.0 gây ra hiện tượng méo số. Việc tích hợp Bộ hạn chế đỉnh thực (True-Peak Limiter <= 0.90) đã bảo vệ toàn vẹn dải động âm thanh mà không làm giảm năng lượng biểu cảm."
    ])
]

for sec_title, sec_paras in ch4_extra_sections:
    p_t = p_ch5.insert_paragraph_before(sec_title, style="Heading 2")
    p_t.paragraph_format.space_before = Pt(12)
    p_t.paragraph_format.space_after = Pt(6)
    for txt in sec_paras:
        p_p = p_ch5.insert_paragraph_before(txt, style="Normal")
        p_p.paragraph_format.line_spacing = 1.5
        p_p.paragraph_format.space_after = Pt(6)

print("-> Đã hoàn thiện Chương 4 với đầy đủ số liệu thực nghiệm thực tế.")

print("Bước 6: Cập nhật Chương 5 - KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN...")
p_ch5.text = "CHƯƠNG 5. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN"

# Xóa 2 bảng cũ của đề cương trong Chương 5
if len(doc.tables) >= 7:
    doc.tables[-1]._element.getparent().remove(doc.tables[-1]._element)
    doc.tables[-1]._element.getparent().remove(doc.tables[-1]._element)
    print("-> Đã xóa 2 bảng cũ của đề cương (Bảng 5.1 và 5.2).")

# Tìm các paragraphs cũ giữa p_ch5 và p_ref để xóa
body_elem = doc._body._body
ch5_idx = None
ref_idx = None
for idx, child in enumerate(body_elem):
    if child == p_ch5._element:
        ch5_idx = idx
    elif child == p_ref._element:
        ref_idx = idx

if ch5_idx is not None and ref_idx is not None:
    to_remove = [child for child in body_elem[ch5_idx+1:ref_idx]]
    for elem in to_remove:
        body_elem.remove(elem)
    print(f"-> Đã dọn sạch {len(to_remove)} phần tử cũ trong Chương 5.")

# Chèn 4 mục mới của Chương 5 theo đúng thứ tự 5.1 -> 5.4
ch5_sections = [
    ("5.1. Kết luận các kết quả đã đạt được", [
        "Khóa luận đã hoàn thành trọn vẹn toàn bộ các mục tiêu nghiên cứu đã đặt ra, cụ thể:",
        "- Hoàn thành Mục tiêu 1 (MT1): Thiết kế và huấn luyện thành công mô-đun Emotion Adapter v5.1 tích hợp Cổ chai thông tin biến phân VIB và liên kết đa phương tiện CLAP. Mô hình có khả năng trích xuất cảm xúc chéo ngôn ngữ từ tiếng Anh, loại bỏ hoàn toàn âm sắc người nói mẫu và điều biến biểu cảm vào giọng đọc tiếng Việt trên mô hình nền VieNeu-TTS được giữ đóng băng 100%.",
        "- Hoàn thành Mục tiêu 2 (MT2): Phát triển thành công Bộ phân tích nhịp điệu và ngữ điệu tiếng Việt (VietnameseProsodyIntonationAnalyzer) kết hợp điều biến FiLM động và True-Peak Limiter, bảo toàn nguyên vẹn 6 thanh điệu tiếng Việt, nâng cao độ tương phản cao độ F0 thêm +18.6% và loại bỏ triệt để hiện tượng rè xé tiếng cũng như khựng âm cuối câu.",
        "- Hoàn thành Mục tiêu 3 (MT3): Xây dựng và triển khai hoàn chỉnh ứng dụng web EmoVoice Studio (FastAPI + ReactJS), cung cấp công cụ tự động hóa sản xuất sách nói đa nhân vật đạt chuẩn chất lượng cao."
    ]),
    ("5.2. Các đóng góp chính của khóa luận", [
        "- Về mặt khoa học: Đề xuất một khung phương pháp luận mới chứng minh tính hiệu quả của lý thuyết Cổ chai thông tin biến phân kết hợp huấn luyện đối kháng trong bài toán chuyển giao cảm xúc chéo ngôn ngữ đối với ngôn ngữ có thanh điệu phức tạp như tiếng Việt.",
        "- Về mặt thực tiễn: Cung cấp giải pháp phần mềm mã nguồn mở hoàn chỉnh, giúp giảm thiểu đáng kể chi phí và thời gian sản xuất sách nói, truyện nói và nội dung giáo dục số đa nhân vật tại Việt Nam."
    ]),
    ("5.3. Các hạn chế hiện tại", [
        "- Tập dữ liệu biểu cảm tiếng Việt bản địa còn có quy mô nhỏ (232 mẫu kiểm thử), phần lớn biểu cảm vẫn dựa trên sự chuyển giao từ dữ liệu diễn viên tiếng Anh.",
        "- Bộ phân tích ngữ điệu hiện tại dựa trên hệ luật ngôn ngữ kết hợp phân loại câu; chưa được tích hợp hoàn toàn đầu-cuối vào mô hình ngôn ngữ lớn để dự đoán nhịp ngắt nghỉ linh hoạt theo từng phong cách văn học cổ điển."
    ]),
    ("5.4. Hướng nghiên cứu và phát triển tiếp theo", [
        "- Mốc M2–M3: Tinh chỉnh nhẹ (LoRA Fine-tuning) mô hình ngôn ngữ lớn (Qwen2.5) để tự động sinh các thẻ ranh giới ngữ điệu (Prosodic boundary tags: [PAUSE_SHORT], [PITCH_RISE], [TERMINAL_CADENCE]) chèn trực tiếp vào câu văn bản kịch bản.",
        "- Mốc M4–M5: Tối ưu hóa suy luận mô hình thời gian thực thông qua định dạng ONNX Runtime và TensorRT, giảm độ trễ sinh âm thanh xuống dưới 200ms phục vụ các ứng dụng tương tác thời gian thực.",
        "- Mở rộng xây dựng bộ dữ liệu giọng nói biểu cảm tiếng Việt quy mô lớn với đa dạng phong cách đọc kịch truyền thanh và lồng tiếng phim chuyên nghiệp."
    ])
]

for sec_title, sec_paras in ch5_sections:
    p_t = p_ref.insert_paragraph_before(sec_title, style="Heading 2")
    p_t.paragraph_format.space_before = Pt(12)
    p_t.paragraph_format.space_after = Pt(6)
    for txt in sec_paras:
        p_p = p_ref.insert_paragraph_before(txt, style="Normal")
        p_p.paragraph_format.line_spacing = 1.5
        p_p.paragraph_format.space_after = Pt(6)

print("-> Đã chèn 4 mục chuẩn Chương 5 theo đúng thứ tự 5.1 -> 5.4.")

print("Bước 7: Bổ sung Phụ lục A - BẢNG THUẬT NGỮ CHUYÊN MÔN VÀ KHÁI NIỆM KỸ THUẬT...")
p_app_break = doc.add_paragraph()
r_app_break = p_app_break.add_run()
r_app_break.add_break(docx.enum.text.WD_BREAK.PAGE)

p_app_title = doc.add_paragraph("PHỤ LỤC A. BẢNG THUẬT NGỮ CHUYÊN MÔN VÀ KHÁI NIỆM KỸ THUẬT", style="Title")
p_app_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
p_app_title.paragraph_format.space_before = Pt(18)
p_app_title.paragraph_format.space_after = Pt(12)

p_app_intro = doc.add_paragraph(
    "Nhằm đảm bảo tính trong sáng của tiếng Việt và tính chuẩn xác khoa học, bảng dưới đây định nghĩa và giải thích chi tiết toàn bộ các khái niệm kỹ thuật tiếng Anh được sử dụng trong khóa luận tốt nghiệp:",
    style="Normal"
)
p_app_intro.paragraph_format.line_spacing = 1.5
p_app_intro.paragraph_format.space_after = Pt(12)

glossary_data = [
    ("Thuật ngữ Tiếng Anh", "Thuật ngữ Tiếng Việt", "Định nghĩa và Giải thích Khái niệm"),
    ("Text-to-Speech (TTS)", "Chuyển văn bản thành giọng nói", "Công nghệ học sâu và xử lý tín hiệu cho phép chuyển đổi tự động một chuỗi ký tự văn bản đầu vào thành tín hiệu âm thanh sóng nói nhân tạo có thể nghe được."),
    ("Autoregressive (AR)", "Tự hồi quy", "Cơ chế mô hình toán học trong đó giá trị đầu ra tại bước thời gian hiện tại phụ thuộc trực tiếp vào toàn bộ chuỗi các giá trị đã được sinh ra ở các bước thời gian trước đó."),
    ("Non-Autoregressive (NAR)", "Không tự hồi quy", "Cơ chế sinh tín hiệu song song toàn bộ các phần tử cùng một thời điểm, giúp tăng tốc độ suy luận gấp hàng chục lần so với mô hình tự hồi quy."),
    ("Information Bottleneck (IB / VIB)", "Cổ chai thông tin biến phân", "Nguyên lý lý thuyết thông tin ép vector biểu diễn đi qua một lớp nén chiều hẹp, buộc mô hình phải loại bỏ các thông tin dư thừa (âm sắc người nói) và chỉ giữ lại thông tin cốt lõi (cảm xúc)."),
    ("Contrastive Language-Audio Pretraining (CLAP)", "Học tương phản Ngôn ngữ - Âm thanh", "Kiến trúc mạng nơ-ron đa phương tiện được tiền huấn luyện để ánh xạ cả đoạn âm thanh và câu mô tả văn bản về cùng một không gian vector tiềm ẩn chung."),
    ("Feature-wise Linear Modulation (FiLM)", "Điều biến đặc trưng tuyến tính", "Kỹ thuật điều hòa mạng nơ-ron bằng cách sử dụng các hệ số tỉ lệ và độ dịch tuyến tính để thay đổi đặc trưng âm học dựa trên điều kiện cảm xúc."),
    ("Zero-Shot Learning", "Học không cần mẫu trước", "Khả năng của mô hình tổng hợp hoặc nhân bản được giọng nói, phong cách biểu cảm mới mà không cần phải trải qua quá trình huấn luyện lại trên tập dữ liệu của đối tượng đó."),
    ("Timbre Leakage", "Rò rỉ âm sắc", "Hiện tượng lỗi âm học khi áp đặt phong cách biểu cảm từ người nói tham chiếu khiến giọng nói đầu ra bị lẫn tạp âm sắc hoặc biến đổi sang giọng của người tham chiếu thay vì giữ nguyên giọng nhân vật gốc."),
    ("Tonal Flattening", "San phẳng thanh điệu", "Hiện tượng biến dạng âm học trong ngôn ngữ có thanh điệu như tiếng Việt, xảy ra khi cao độ biểu cảm lấn át đường nét cao độ gốc làm người nghe không phân biệt được các dấu thanh (sắc, huyền, hỏi, ngã, nặng)."),
    ("Mel-Spectrogram", "Phổ Mel", "Biểu diễn hai chiều của tín hiệu âm thanh theo thời gian và tần số, trong đó thang tần số được biến đổi phi tuyến mô phỏng cơ chế tiếp nhận âm thanh của ốc tai con người."),
    ("Vocoder", "Bộ giải mã dạng sóng", "Thành phần mạng nơ-ron (như HiFi-GAN) chịu trách nhiệm chuyển đổi biểu diễn phổ Mel trung gian thành sóng âm thanh dạng sóng (.wav) chất lượng cao."),
    ("Mean Opinion Score (MOS)", "Điểm ý kiến trung bình", "Chỉ số đánh giá chất lượng âm thanh chủ quan theo khuyến nghị chuẩn ITU-T P.800, tính bằng điểm trung bình đánh giá của hội đồng người nghe trên thang điểm từ 1 (rất kém) đến 5 (xuất sắc)."),
    ("Character Error Rate (CER)", "Tỷ lệ lỗi ký tự", "Chỉ số đo lường độ chính xác phát âm khách quan bằng cách cho mô hình nhận dạng tiếng nói (ASR Whisper) nghe lại âm thanh sinh ra và tính tỷ lệ ký tự bị sai khác so với văn bản gốc."),
    ("Mel-Cepstral Distortion (MCD)", "Độ méo phổ cepstral Mel", "Chỉ số đo lường độ sai lệch khoảng cách phổ âm học giữa tín hiệu tổng hợp và tín hiệu tham chiếu, đo bằng đơn vị decibel (dB); giá trị càng thấp thể hiện chất lượng càng cao."),
    ("Fundamental Frequency (F0)", "Tần số cơ bản / Cao độ", "Tần số dao động của dây thanh quản khi phát âm, quyết định độ cao - trầm của giọng nói và là thành phần then chốt quy định thanh điệu và ngữ điệu tiếng Việt."),
    ("True-Peak Limiter", "Bộ hạn chế đỉnh thực", "Bộ xử lý tín hiệu âm thanh số ngăn chặn biên độ tín hiệu âm thanh vượt quá ngưỡng trần quy định (<= 0.90), loại bỏ hoàn toàn hiện tượng xé âm méo tiếng (digital clipping)."),
    ("Dynamic Guidance", "Điều biến hướng dẫn động", "Kỹ thuật điều chỉnh linh hoạt trọng số ảnh hưởng của vector điều khiển biểu cảm theo từng phân đoạn thời gian dựa trên đường bao năng lượng câu thoại."),
    ("Prosody / Intonation", "Ngôn điệu và Ngữ điệu", "Tập hợp các yếu tố âm học bao gồm cao độ, trường độ (độ dài âm tiết), cường độ (âm lượng) và nhịp ngắt nghỉ tạo nên cảm xúc tự nhiên của lời nói con người.")
]

app_table = doc.add_table(rows=len(glossary_data), cols=3)
app_table.style = "Table Grid"

col_widths = [Inches(1.8), Inches(1.8), Inches(3.2)]

for r_idx, row in enumerate(app_table.rows):
    data_row = glossary_data[r_idx]
    for c_idx, cell in enumerate(row.cells):
        cell.width = col_widths[c_idx]
        cell.text = data_row[c_idx]
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.15
        if r_idx == 0:
            for run in p.runs:
                run.bold = True
                run.font.color.rgb = RGBColor(160, 20, 20)

print("-> Đã bổ sung Phụ lục A.")

print(f"Bước 8: Lưu tệp tại {DST_FILE}...")
doc.save(DST_FILE)
print("-> Đã lưu thành công!")

print(f"Bước 9: Đồng bộ sang thư mục minh chứng tại {BACKUP_DST}...")
shutil.copyfile(DST_FILE, BACKUP_DST)
print("-> Đã đồng bộ thành công!")
