"""
Dịch vụ Thu thập & Trích xuất Kịch bản Đa nguồn (Multi-Source Ingest Service).
Hỗ trợ:
1. Cào nội dung từ URL Web (báo chí, blog, trang truyện chữ).
2. Trích xuất tài liệu từ tệp tải lên: .docx, .pdf, .txt, .md.
3. Chuẩn hóa văn bản tiếng Việt sạch sẽ, tách đoạn tự nhiên.
"""
import sys
import os
import re
from pathlib import Path
from typing import Dict, Any

# Đăng ký DLL directory cho Windows Anaconda
conda_bin = r"C:\Users\TAN DUC\anaconda3\Library\bin"
if os.path.exists(conda_bin):
    try:
        os.add_dll_directory(conda_bin)
    except Exception:
        pass

import requests
from bs4 import BeautifulSoup
import pypdf

try:
    import docx
except Exception:
    docx = None

def clean_story_boilerplate(text: str) -> str:
    """Tự động phát hiện và loại bỏ các đoạn rác bản quyền, metadata wiki, header/footer của trang truyện."""
    if not text:
        return ""

    # 1. Cắt phần chân trang (Public domain, License, categories, 'Lấy từ...', 'Creative Commons')
    footer_patterns = [
        r'(?i)\n\s*tác phẩm này thuộc\s+phạm vi công cộng.*$',
        r'(?i)\n\s*public domain.*$',
        r'(?i)\n\s*lấy từ\s*[\"“\']https?://.*$',
        r'(?i)\n\s*thể loại\s*:.*$',
        r'(?i)\n\s*giấy phép\s+creative commons.*$',
        r'(?i)\n\s*xem thêm\s*:.*$'
    ]
    for pat in footer_patterns:
        text = re.sub(pat, '', text, flags=re.DOTALL)

    # 2. Cắt phần đầu trang (Wikisource / Wikipedia metadata header)
    header_markers = [
        r'(?s)^.*?Trích dẫn từ\s+.*?\s+bách khoa toàn thư mở\.\s*\d*',
        r'(?s)^.*?Văn thư lưu trữ mở Wikisource.*?(?=\n\n[A-ZÀ-Ỹ])',
        r'(?s)^.*?các dự án wiki khác\s*:.*?(?=\n\n[A-ZÀ-Ỹ])'
    ]
    for hpat in header_markers:
        m = re.search(hpat, text)
        if m:
            text = text[m.end():]

    # 3. Lọc bỏ các dòng siêu ngắn liên tiếp (< 5 từ) ở đầu văn bản trước khi vào truyện thực sự
    lines = [l.strip() for l in text.split('\n') if l.strip()]
    start_idx = 0
    for i, line in enumerate(lines[:35]):
        # Truyện thực sự thường bắt đầu bằng câu văn hoàn chỉnh dài >= 6 từ kết thúc bằng dấu câu
        if len(line.split()) >= 6 and any(line.endswith(punct) for punct in ['.', '...', '!', '?', ':']):
            start_idx = i
            break

    cleaned_story = '\n\n'.join(lines[start_idx:])
    return cleaned_story

def format_dialogue_script(text: str) -> str:
    """Tự động chuyển đổi văn bản văn xuôi thành kịch bản phân vai chuẩn 'Nhân vật: Lời thoại'."""
    if not text:
        return ""

    lines = [l.strip() for l in text.split("\n") if l.strip()]
    formatted = []
    last_speaker = "Người dẫn chuyện"

    # Từ điển nhận diện nhân vật phổ biến trong văn học VN
    known_chars = {
        "Lão Hạc": ["lão", "lão hạc", "ông lão"],
        "Ông giáo": ["ông giáo", "tôi"],
        "Chí Phèo": ["chí", "chí phèo", "hắn"],
        "Thị Nở": ["thị nở", "thị"],
        "Bá Kiến": ["cụ bá", "bá kiến"],
        "Chị Dậu": ["chị dậu", "chị"],
        "Cai lệ": ["cai lệ", "hắn", "tên cai"],
        "Binh Tư": ["binh tư", "hắn"],
        "Vợ ông giáo": ["vợ tôi", "vợ", "thị"]
    }

    for idx, line in enumerate(lines):
        # Nếu dòng đã có dạng 'Nhân vật: Lời thoại', giữ nguyên
        if re.match(r"^[^:]{2,25}\s*:\s*.+$", line):
            formatted.append(line)
            colon_match = re.match(r"^([^:]{2,25})\s*:", line)
            if colon_match:
                last_speaker = colon_match.group(1).strip()
            continue

        # Nếu dòng bắt đầu bằng gạch ngang thoại (- hoặc — hoặc –)
        dash_m = re.match(r"^[-–—]\s*(.+)$", line)
        if dash_m:
            spoken_text = dash_m.group(1).strip()
            speaker = "Nhân vật đối thoại"

            # Dò câu dẫn trước đó để tìm chủ ngữ phát ngôn
            prev_line = lines[idx - 1] if idx > 0 else ""
            prev_lower = prev_line.lower()

            speech_verbs = ["bảo:", "nói:", "hỏi:", "đáp:", "kể:", "nghĩa:", "dọa:", "thì thầm:", "quát:", "thốt:", "than:"]
            if any(term in prev_lower for term in speech_verbs):
                for char_name, kws in known_chars.items():
                    if any(kw in prev_lower for kw in kws):
                        speaker = char_name
                        break
            elif "ông giáo" in spoken_text.lower():
                speaker = "Lão Hạc"
            elif any(voc in spoken_text.lower() for voc in ["cụ", "lão hạc", "bác hạc"]):
                speaker = "Ông giáo"
            elif "không nghe" in prev_lower or "lão" in prev_lower:
                speaker = "Lão Hạc"
            elif "cho tôi" in prev_lower or "tôi mời" in prev_lower:
                speaker = "Ông giáo"
            else:
                # Luân phiên người nói nếu là cuộc đối thoại 2 người
                if last_speaker == "Lão Hạc":
                    speaker = "Ông giáo"
                elif last_speaker == "Ông giáo":
                    speaker = "Lão Hạc"
                elif last_speaker == "Chí Phèo":
                    speaker = "Bá Kiến"
                elif last_speaker == "Bá Kiến":
                    speaker = "Chí Phèo"
                elif last_speaker == "Chị Dậu":
                    speaker = "Cai lệ"
                else:
                    speaker = "Nhân vật đối thoại"

            last_speaker = speaker
            formatted.append(f"{speaker}: {spoken_text}")
        else:
            # Câu dẫn chuyện tự sự
            last_speaker = "Người dẫn chuyện"
            formatted.append(f"Người dẫn chuyện: {line}")

    return "\n\n".join(formatted)

def clean_extracted_text(text: str) -> str:
    """Loại bỏ ký tự rác, chuẩn hóa dòng trống và khoảng trắng thừa."""
    if not text:
        return ""
    # Chuẩn hóa ngắt dòng
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Loại bỏ khoảng trắng thừa từng dòng
    lines = [line.strip() for line in text.split("\n")]
    # Bỏ các dòng rác ngắn vô nghĩa (như 'chia sẻ', 'quảng cáo', 'trang chủ')
    cleaned_lines = []
    for line in lines:
        if line:
            cleaned_lines.append(line)
    return "\n\n".join(cleaned_lines)

def scrape_url(url: str) -> Dict[str, Any]:
    """Cào nội dung bài viết/truyện từ đường dẫn web bất kỳ."""
    url = url.strip()
    if not url.startswith("http://") and not url.startswith("https://"):
        url = "https://" + url

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "vi,en-US;q=0.9,en;q=0.8"
    }

    try:
        response = requests.get(url, headers=headers, timeout=12)
        response.raise_for_status()
        response.encoding = response.apparent_encoding or "utf-8"
        html = response.text
    except Exception as e:
        raise ValueError(f"Không thể truy cập đường dẫn web ({e})")

    soup = BeautifulSoup(html, "html.parser")

    # Loại bỏ các thẻ rác
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript", "iframe", "form"]):
        tag.decompose()

    # Tìm tiêu đề
    title = ""
    if soup.title and soup.title.string:
        title = soup.title.string.strip()
    elif soup.find("h1"):
        title = soup.find("h1").get_text().strip()

    # Tìm khối nội dung chính
    content_candidates = []
    # 1. Các thẻ thường chứa bài viết
    for selector in ["article", ".post-content", ".entry-content", ".content", "#content", ".detail-content", ".chapter-c"]:
        found = soup.select_one(selector)
        if found:
            text = found.get_text(separator="\n")
            if len(text.strip()) > 100:
                content_candidates.append(text)

    # 2. Nếu không có selector đặc thù, gom toàn bộ thẻ <p>
    if not content_candidates:
        paragraphs = [p.get_text().strip() for p in soup.find_all("p") if len(p.get_text().strip()) > 20]
        if paragraphs:
            content_candidates.append("\n\n".join(paragraphs))

    # 3. Fallback lấy body
    if not content_candidates and soup.body:
        content_candidates.append(soup.body.get_text(separator="\n"))

    raw_text = max(content_candidates, key=len) if content_candidates else ""
    cleaned = clean_extracted_text(raw_text)
    # Lọc bỏ sạch sẽ header metadata, license, public domain của các trang truyện
    cleaned = clean_story_boilerplate(cleaned)

    if not cleaned:
        raise ValueError("Không thể bóc tách nội dung văn bản từ trang web này.")

    return {
        "source_type": "url",
        "url": url,
        "title": title or "Trích đoạn Web",
        "word_count": len(cleaned.split()),
        "character_count": len(cleaned),
        "content": cleaned
    }

def extract_from_file(file_path: Path, original_filename: str) -> Dict[str, Any]:
    """Trích xuất văn bản từ tệp Word (.docx), PDF (.pdf), hoặc Text (.txt, .md)."""
    ext = file_path.suffix.lower()
    text = ""
    title = Path(original_filename).stem

    if ext == ".docx":
        if docx is None:
            raise RuntimeError("Thư viện python-docx chưa khả dụng.")
        doc = docx.Document(file_path)
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        # Đọc cả bảng nếu có
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    ctext = cell.text.strip()
                    if ctext and ctext not in paragraphs:
                        paragraphs.append(ctext)
        text = "\n\n".join(paragraphs)

    elif ext == ".pdf":
        reader = pypdf.PdfReader(str(file_path))
        pages_text = []
        for page in reader.pages:
            ptxt = page.extract_text()
            if ptxt:
                pages_text.append(ptxt.strip())
        text = "\n\n".join(pages_text)

    elif ext in [".txt", ".md", ".json"]:
        try:
            text = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            text = file_path.read_text(encoding="utf-8-sig", errors="ignore")

    else:
        raise ValueError(f"Định dạng tệp '{ext}' không được hỗ trợ. Vui lòng tải file .docx, .pdf, .txt, hoặc .md.")

    cleaned = clean_extracted_text(text)
    if not cleaned:
        raise ValueError(f"Không tìm thấy nội dung văn bản trong tệp '{original_filename}'.")

    return {
        "source_type": "file",
        "filename": original_filename,
        "title": title,
        "word_count": len(cleaned.split()),
        "character_count": len(cleaned),
        "content": cleaned
    }
