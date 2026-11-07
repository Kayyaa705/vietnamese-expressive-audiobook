import docx
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls
import re
import os

def add_page_number(run):
    fldChar1 = OxmlElement('w:fldChar')
    fldChar1.set(qn('w:fldCharType'), 'begin')
    instrText = OxmlElement('w:instrText')
    instrText.set(qn('xml:space'), 'preserve')
    instrText.text = "PAGE"
    fldChar2 = OxmlElement('w:fldChar')
    fldChar2.set(qn('w:fldCharType'), 'separate')
    fldChar3 = OxmlElement('w:fldChar')
    fldChar3.set(qn('w:fldCharType'), 'end')
    
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)

def set_margins(section, top=3.5, bottom=3.0, left=3.5, right=2.0):
    section.top_margin = Inches(top / 2.54)
    section.bottom_margin = Inches(bottom / 2.54)
    section.left_margin = Inches(left / 2.54)
    section.right_margin = Inches(right / 2.54)

def set_cell_shading(cell, color_hex):
    shading_xml = f'<w:shd {nsdecls("w")} w:fill="{color_hex}"/>'
    cell._tc.get_or_add_tcPr().append(parse_xml(shading_xml))

def set_cell_borders(cell, color="CCCCCC", sz="4"):
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders_xml = f'''
    <w:tcBorders {nsdecls('w')}>
        <w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>
        <w:left w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>
        <w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>
        <w:right w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>
    </w:tcBorders>
    '''
    tcPr.append(parse_xml(tcBorders_xml))

def set_cell_margins(cell, top=120, bottom=120, left=160, right=160):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar_xml = f'''
    <w:tcMar {nsdecls('w')}>
        <w:top w:w="{top}" w:type="dxa"/>
        <w:bottom w:w="{bottom}" w:type="dxa"/>
        <w:left w:w="{left}" w:type="dxa"/>
        <w:right w:w="{right}" w:type="dxa"/>
    </w:tcMar>
    '''
    tcPr.append(parse_xml(tcMar_xml))

def clean_latex(text):
    # Simple substring replacements
    replacements = {
        '$L_{cls}$': 'L_cls',
        '$L_{ib}$': 'L_ib',
        '$L_{adv}$': 'L_adv',
        '$L_{rec}$': 'L_rec',
        '$Z$': 'Z',
        '$X$': 'X',
        '$Y$': 'Y',
        '$10^{-5}$': '10⁻⁵',
        '$< 0.15$': '< 0.15',
        '$< 0.40$': '< 0.40',
        '$0.35 - 0.50$': '0.35 - 0.50',
        '$< 0.08$': '< 0.08',
        'F_0': 'F₀',
        'F0': 'F₀'
    }
    cleaned = text
    for lat, uni in replacements.items():
        cleaned = cleaned.replace(lat, uni)
    # Strip any remaining dollar signs
    cleaned = cleaned.replace('$', '')
    return cleaned

def add_runs(paragraph, text):
    text = clean_latex(text)
    # Pattern to match bold-italic (***), bold (**), italic (*), and inline code (`)
    pattern = re.compile(r'(\*\*\*.*?\*\*\*|\*\*.*?\*\*|\*.*?\*|`.*?`)')
    parts = pattern.split(text)
    for part in parts:
        if not part:
            continue
        if part.startswith('***') and part.endswith('***'):
            run = paragraph.add_run(part[3:-3])
            run.bold = True
            run.italic = True
        elif part.startswith('**') and part.endswith('**'):
            run = paragraph.add_run(part[2:-2])
            run.bold = True
        elif part.startswith('*') and part.endswith('*'):
            run = paragraph.add_run(part[1:-1])
            run.italic = True
        elif part.startswith('`') and part.endswith('`'):
            run = paragraph.add_run(part[1:-1])
            run.font.name = 'Consolas'
            run.font.size = Pt(10)
        else:
            # Match links [text](url) and clean them, but style as links
            sub_parts = re.split(r'(\[[^\]]+\]\([^\)]+\))', part)
            for sub in sub_parts:
                if not sub:
                    continue
                m = re.match(r'\[([^\]]+)\]\([^\)]+\)', sub)
                if m:
                    run = paragraph.add_run(m.group(1))
                    run.underline = True
                    run.font.color.rgb = RGBColor(0, 102, 204)
                else:
                    paragraph.add_run(sub)

def process_markdown_content(doc, text_content):
    lines = text_content.split('\n')
    i = 0
    n = len(lines)
    
    while i < n:
        line = lines[i]
        stripped = line.strip()
        
        if not stripped:
            i += 1
            continue
            
        # Clean HTML markers like <br/>
        if stripped == '<br/>' or stripped == '<br>' or stripped == '<br/> <br/>':
            i += 1
            continue
            
        # Page breaks
        if stripped == '\\pagebreak':
            doc.add_page_break()
            i += 1
            continue
            
        # Horizontal rules
        if stripped == '***' or stripped == '---':
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(6)
            r_hr = p.add_run("———————————————")
            r_hr.font.color.rgb = RGBColor(128, 128, 128)
            i += 1
            continue
            
        # Code Blocks (ASCII flowcharts)
        if stripped.startswith('```'):
            code_lines = []
            i += 1
            while i < n and not lines[i].strip().startswith('```'):
                code_lines.append(lines[i])
                i += 1
            if i < n:
                i += 1 # Skip closing ```
                
            code_text = '\n'.join(code_lines)
            tbl = doc.add_table(rows=1, cols=1)
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            cell = tbl.cell(0, 0)
            
            set_cell_shading(cell, "F9F9F9")
            set_cell_borders(cell, color="DDDDDD", sz="4")
            set_cell_margins(cell, top=100, bottom=100, left=150, right=150)
            
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.0
            
            run = p.add_run(code_text)
            run.font.name = 'Consolas'
            run.font.size = Pt(9.0)
            run.font.color.rgb = RGBColor(30, 30, 30)
            
            # Spacer after code block
            p_after = doc.add_paragraph()
            p_after.paragraph_format.space_before = Pt(0)
            p_after.paragraph_format.space_after = Pt(6)
            
            continue

        # Markdown Tables
        if stripped.startswith('|'):
            table_lines = []
            while i < n and lines[i].strip().startswith('|'):
                table_lines.append(lines[i].strip())
                i += 1
                
            rows_data = []
            for tl in table_lines:
                cells = [c.strip() for c in tl.split('|')]
                if len(cells) >= 2:
                    if cells[0] == '':
                        cells = cells[1:]
                    if len(cells) >= 1 and cells[-1] == '':
                        cells = cells[:-1]
                    
                    # Skip separator line like | :--- | :--- |
                    is_sep = all(re.match(r'^[\s:-]*$', c) for c in cells)
                    if not is_sep:
                        rows_data.append(cells)
            
            if rows_data:
                num_rows = len(rows_data)
                num_cols = max(len(r) for r in rows_data)
                
                tbl = doc.add_table(rows=num_rows, cols=num_cols)
                tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
                
                for r_idx, row_cells in enumerate(rows_data):
                    row = tbl.rows[r_idx]
                    is_header = (r_idx == 0)
                    
                    for c_idx in range(num_cols):
                        cell_val = row_cells[c_idx] if c_idx < len(row_cells) else ""
                        cell = row.cells[c_idx]
                        
                        set_cell_borders(cell, color="CCCCCC", sz="4")
                        set_cell_margins(cell, top=120, bottom=120, left=160, right=160)
                        
                        if is_header:
                            set_cell_shading(cell, "ECECEC")
                            
                        p = cell.paragraphs[0]
                        p.paragraph_format.space_before = Pt(4)
                        p.paragraph_format.space_after = Pt(4)
                        
                        if is_header:
                            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        else:
                            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                            
                        add_runs(p, cell_val)
                        
                        for run in p.runs:
                            run.font.name = 'Times New Roman'
                            run.font.size = Pt(11)
                            if is_header:
                                run.bold = True
                                
                # Spacer after table
                p_after = doc.add_paragraph()
                p_after.paragraph_format.space_before = Pt(0)
                p_after.paragraph_format.space_after = Pt(6)
                
            continue

        # Headings (# Level 1, ## Level 2, ### Level 3, #### Level 4)
        if stripped.startswith('#'):
            level = 0
            while level < len(stripped) and stripped[level] == '#':
                level += 1
                
            heading_text = stripped[level:].strip()
            heading_text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', heading_text) # clean links
            heading_text = clean_latex(heading_text)
            
            h = doc.add_heading(level=level)
            h.paragraph_format.keep_with_next = True
            
            run = h.add_run(heading_text)
            run.font.name = 'Times New Roman'
            run.font.color.rgb = RGBColor(0, 0, 0)
            
            if level == 1:
                # Heading 1: Center, Uppercase
                h.alignment = WD_ALIGN_PARAGRAPH.CENTER
                run.text = heading_text.upper()
                run.bold = True
                run.font.size = Pt(14)
                h.paragraph_format.space_before = Pt(18)
                h.paragraph_format.space_after = Pt(12)
            elif level == 2:
                h.alignment = WD_ALIGN_PARAGRAPH.LEFT
                run.bold = True
                run.font.size = Pt(13)
                h.paragraph_format.space_before = Pt(12)
                h.paragraph_format.space_after = Pt(6)
            elif level == 3:
                h.alignment = WD_ALIGN_PARAGRAPH.LEFT
                run.bold = True
                run.italic = True
                run.font.size = Pt(13)
                h.paragraph_format.space_before = Pt(6)
                h.paragraph_format.space_after = Pt(6)
            else:
                h.alignment = WD_ALIGN_PARAGRAPH.LEFT
                run.italic = True
                run.font.size = Pt(13)
                h.paragraph_format.space_before = Pt(6)
                h.paragraph_format.space_after = Pt(6)
                
            i += 1
            continue

        # Lists (Bullets and Numbers)
        match_bullet = re.match(r'^(\s*)([\*\-])\s+(.*)', line)
        match_num = re.match(r'^(\s*)(\d+)\.\s+(.*)', line)
        
        if match_bullet or match_num:
            if match_bullet:
                indent_spaces, _, content_text = match_bullet.groups()
                style_name = 'List Bullet'
            else:
                indent_spaces, num_str, content_text = match_num.groups()
                style_name = 'List Number'
                
            level = len(indent_spaces) // 4
            
            p = doc.add_paragraph(style=style_name)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.left_indent = Pt(18) * (level + 1)
            
            add_runs(p, content_text)
            
            for r in p.runs:
                r.font.name = 'Times New Roman'
                r.font.size = Pt(13)
                
            i += 1
            continue

        # Captions (*Hình X: ...* or *Bảng X: ...*)
        caption_match = re.match(r'^\*?(Hình|Bảng|Sơ đồ)\s+\d+[-.]\d+:\s*(.*)\*?$', stripped)
        is_caption = caption_match is not None or stripped.startswith("*Sơ đồ ERD")
        
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(6)
        
        if is_caption:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cleaned_caption = stripped.strip('*')
            add_runs(p, cleaned_caption)
            for r in p.runs:
                r.font.name = 'Times New Roman'
                r.font.size = Pt(12)
                r.italic = True
        else:
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.first_line_indent = Inches(1.0 / 2.54) # 1.0 cm indent
            p.paragraph_format.line_spacing = 1.5
            add_runs(p, stripped)
            for r in p.runs:
                r.font.name = 'Times New Roman'
                r.font.size = Pt(13)
                
        i += 1

def convert_md_to_docx(md_path, docx_path):
    print(f"Reading {md_path}...")
    with open(md_path, 'r', encoding='utf-8', errors='replace') as f:
        full_text = f.read()

    # Split into Section 1 (Front Matter), Section 2 (Main Body), Section 3 (Back Matter)
    # Section 2 starts with "# ĐẶT VẤN ĐỀ/MỞ ĐẦU"
    # Section 3 starts with "# TÀI LIỆU THAM KHẢO"
    
    parts_body = full_text.split('# ĐẶT VẤN ĐỀ/MỞ ĐẦU')
    front_text = parts_body[0]
    
    if len(parts_body) > 1:
        rest_text = '# ĐẶT VẤN ĐỀ/MỞ ĐẦU\n' + parts_body[1]
    else:
        rest_text = ""
        
    parts_back = rest_text.split('# TÀI LIỆU THAM KHẢO')
    body_text = parts_back[0]
    
    if len(parts_back) > 1:
        back_text = '# TÀI LIỆU THAM KHẢO\n' + parts_back[1]
    else:
        back_text = ""

    doc = docx.Document()
    
    # Configure Normal Style
    normal_style = doc.styles['Normal']
    normal_font = normal_style.font
    normal_font.name = 'Times New Roman'
    normal_font.size = Pt(13)
    normal_font.color.rgb = RGBColor(0, 0, 0)
    
    # Configure Headings Styles
    for h_name, size, bold, italic in [
        ('Heading 1', 14, True, False),
        ('Heading 2', 13, True, False),
        ('Heading 3', 13, True, True),
        ('Heading 4', 13, False, True)
    ]:
        style = doc.styles[h_name]
        font = style.font
        font.name = 'Times New Roman'
        font.size = Pt(size)
        font.bold = bold
        font.italic = italic
        font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.space_before = Pt(12)
        style.paragraph_format.space_after = Pt(6)
        style.paragraph_format.keep_with_next = True

    # --- SECTION 1: FRONT MATTER (COVER, TOC, LISTS) ---
    print("Building Section 1 (Front Matter)...")
    front_section = doc.sections[0]
    set_margins(front_section, top=3.5, bottom=3.0, left=3.5, right=2.0)
    
    # Process Cover page and Front matter
    front_parts = front_text.split('\\pagebreak')
    cover_text = front_parts[0]
    rest_front_text = '\\pagebreak'.join(front_parts[1:])

    # Add university header (centered, no page number)
    p_uni = doc.add_paragraph()
    p_uni.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_uni.paragraph_format.space_before = Pt(0)
    p_uni.paragraph_format.space_after = Pt(2)
    r = p_uni.add_run("BỘ GIÁO DỤC VÀ ĐÀO TẠ\n")
    r.bold = True
    r.font.size = Pt(12)
    r2 = p_uni.add_run("TRƯỜNG ĐẠI HỌC QUỐC TẾ HỒNG BÀNG\n")
    r2.bold = True
    r2.font.size = Pt(12)
    r3 = p_uni.add_run("KHOA CÔNG NGHỆ THÔNG TIN")
    r3.bold = True
    r3.font.size = Pt(12)

    # Separator Line
    p_line = doc.add_paragraph()
    p_line.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_line.paragraph_format.space_before = Pt(6)
    p_line.paragraph_format.space_after = Pt(48)
    r_line = p_line.add_run("———————————————")
    r_line.bold = True

    # Document type title
    p_doc_type = doc.add_paragraph()
    p_doc_type.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_doc_type.paragraph_format.space_before = Pt(48)
    p_doc_type.paragraph_format.space_after = Pt(12)
    r_doc = p_doc_type.add_run("DỰ THẢO ĐỀ CƯƠNG NGHIÊN CỨU KHÓA LUẬN TỐT NGHIỆP\n\n")
    r_doc.bold = True
    r_doc.font.size = Pt(14)
    r_detai = p_doc_type.add_run("ĐỀ TÀI:")
    r_detai.bold = True
    r_detai.font.size = Pt(14)

    # Thesis Title
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(12)
    p_title.paragraph_format.space_after = Pt(72)
    r_title = p_title.add_run("XÂY DỰNG ỨNG DỤNG HỖ TRỢ CHUYỂN VĂN BẢN THÀNH GIỌNG NÓI TIẾNG VIỆT CÓ CẢM XÚC CHO SÁCH NÓI")
    r_title.bold = True
    r_title.font.size = Pt(16)

    # Parse cover_text for student info block
    student_info = {
        "Sinh viên thực hiện": "Nguyễn Tấn Đức",
        "Mã số sinh viên": "2311110116",
        "Lớp": "KC23QĐV-CT2",
        "Ngành": "Công nghệ thông tin",
        "Giảng viên hướng dẫn": "[Tên Giảng Viên Hướng Dẫn]"
    }
    
    for line in cover_text.split('\n'):
        m = re.match(r'^\*\*(.*?):\*\*\s*(.*)', line.strip())
        if m:
            label, val = m.groups()
            val = val.strip().replace('  ', '').replace('\\', '')
            student_info[label.strip()] = val

    # Create table for student info
    info_table = doc.add_table(rows=len(student_info), cols=2)
    info_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    
    col_widths = [Inches(2.5), Inches(3.5)]
    for idx, (k, v) in enumerate(student_info.items()):
        row = info_table.rows[idx]
        
        cell_lbl = row.cells[0]
        cell_lbl.width = col_widths[0]
        p_lbl = cell_lbl.paragraphs[0]
        p_lbl.paragraph_format.space_after = Pt(4)
        r_lbl = p_lbl.add_run(f"{k}:")
        r_lbl.bold = True
        r_lbl.font.size = Pt(13)
        
        cell_val = row.cells[1]
        cell_val.width = col_widths[1]
        p_val = cell_val.paragraphs[0]
        p_val.paragraph_format.space_after = Pt(4)
        r_val = p_val.add_run(v)
        r_val.font.size = Pt(13)

    # Spacer
    p_space = doc.add_paragraph()
    p_space.paragraph_format.space_before = Pt(72)

    # City & Year
    p_city = doc.add_paragraph()
    p_city.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_city.paragraph_format.space_before = Pt(36)
    p_city.paragraph_format.space_after = Pt(0)
    r_city = p_city.add_run("TP. Hồ Chí Minh, năm 2026")
    r_city.bold = True
    r_city.font.size = Pt(12)
    
    # Process the rest of front matter (TOC, lists)
    if rest_front_text.strip():
        doc.add_page_break()
        process_markdown_content(doc, rest_front_text)

    # --- SECTION 2: MAIN BODY (ĐẶT VẤN ĐỀ -> KẾ HOẠCH THỰC HIỆN) ---
    if body_text.strip():
        print("Building Section 2 (Main Body with page numbers at Top Center)...")
        body_section = doc.add_section()
        body_section.header.is_linked_to_previous = False
        body_section.footer.is_linked_to_previous = False
        set_margins(body_section, top=3.5, bottom=3.0, left=3.5, right=2.0)

        # Configure Header Page Number Centered
        header = body_section.header
        p_head = header.paragraphs[0]
        p_head.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r_head = p_head.add_run()
        r_head.font.name = 'Times New Roman'
        r_head.font.size = Pt(10)
        add_page_number(r_head)
        
        process_markdown_content(doc, body_text)

    # --- SECTION 3: BACK MATTER (REFERENCES & APPENDIX) ---
    if back_text.strip():
        print("Building Section 3 (Back Matter without page numbers)...")
        back_section = doc.add_section()
        back_section.header.is_linked_to_previous = False
        back_section.footer.is_linked_to_previous = False
        set_margins(back_section, top=3.5, bottom=3.0, left=3.5, right=2.0)
        
        process_markdown_content(doc, back_text)

    print(f"Saving to {docx_path}...")
    current_path = docx_path
    counter = 1
    saved = False
    while not saved:
        try:
            doc.save(current_path)
            print(f"Done! Saved to: {current_path}")
            saved = True
        except PermissionError:
            if counter == 1:
                current_path = docx_path.replace(".docx", "_mới.docx")
            else:
                current_path = docx_path.replace(".docx", f"_mới_{counter}.docx")
            print(f"Warning: Permission denied. Trying to save to fallback: {current_path}")
            counter += 1
            if counter > 10:
                print("Error: Could not save file because all target paths are locked. Please close the files in MS Word and try again.")
                break

if __name__ == '__main__':
    md_file = 'Du_thao_De_cuong_KLTN.md'
    docx_file = 'Dự thảo đề cương nghiên cứu_mới_2.docx'
    
    if os.path.exists(md_file):
        convert_md_to_docx(md_file, docx_file)
    else:
        print(f"Error: {md_file} not found!")
