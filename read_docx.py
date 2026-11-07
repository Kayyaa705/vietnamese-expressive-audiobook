import sys
import os
import zipfile
import xml.etree.ElementTree as ET

def extract_docx_fallback(docx_path):
    """Fallback XML parsing for docx if python-docx is not installed."""
    try:
        with zipfile.ZipFile(docx_path) as z:
            xml_content = z.read('word/document.xml')
            root = ET.fromstring(xml_content)
            
            # Namespace map for Word XML
            namespaces = {
                'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
            }
            
            paragraphs = []
            for p in root.iter('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p'):
                p_text = []
                for r in p.iter('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t'):
                    if r.text:
                        p_text.append(r.text)
                paragraphs.append("".join(p_text))
            
            return "\n".join(paragraphs)
    except Exception as e:
        return f"Error extracting with XML fallback: {e}"

def extract_docx(docx_path):
    try:
        import docx
        doc = docx.Document(docx_path)
        fullText = []
        for para in doc.paragraphs:
            fullText.append(para.text)
        # Check tables too!
        for table in doc.tables:
            for row in table.rows:
                row_text = [cell.text.strip().replace('\n', ' ') for cell in row.cells]
                fullText.append(" | ".join(row_text))
        return '\n'.join(fullText)
    except ImportError:
        return extract_docx_fallback(docx_path)
    except Exception as e:
        return f"Error: {e}"

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python read_docx.py <path_to_docx>")
        sys.exit(1)
        
    path = sys.argv[1]
    if not os.path.exists(path):
        print(f"File not found: {path}")
        sys.exit(1)
        
    text = extract_docx(path)
    print(text[:100000]) # print first 100k chars
