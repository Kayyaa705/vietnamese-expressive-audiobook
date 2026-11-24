import re
from pathlib import Path

# 1. Sanitize AB/03_synthesize_benchmark.py
py_file = Path(r"E:\KLTN\AB\03_synthesize_benchmark.py")
if py_file.exists():
    content = py_file.read_text(encoding="utf-8")
    content = re.sub(r'os\.environ\["HF_TOKEN"\]\s*=\s*"hf_[^"]+"', 'os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", "")', content)
    py_file.write_text(content, encoding="utf-8")
    print("[OK] Đã khử token trong 03_synthesize_benchmark.py")

# 2. Sanitize AB/notebook_local.ipynb
nb_file = Path(r"E:\KLTN\AB\notebook_local.ipynb")
if nb_file.exists():
    content = nb_file.read_text(encoding="utf-8")
    content = re.sub(r'hf_[A-Za-z0-9]{30,}', 'YOUR_HF_TOKEN_HERE', content)
    nb_file.write_text(content, encoding="utf-8")
    print("[OK] Đã khử token trong notebook_local.ipynb")

# 3. Check any other .py files in AB
for f in Path(r"E:\KLTN\AB").glob("*.py"):
    try:
        txt = f.read_text(encoding="utf-8")
        if "hf_" in txt:
            new_txt = re.sub(r'hf_[A-Za-z0-9]{30,}', 'YOUR_HF_TOKEN_HERE', txt)
            if new_txt != txt:
                f.write_text(new_txt, encoding="utf-8")
                print(f"[OK] Đã khử token trong {f.name}")
    except:
        pass

