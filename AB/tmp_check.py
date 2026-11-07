import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

nb_path = r'e:\KLTN\AB\run_unified_audiobook_pipeline.ipynb'
with open(nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code':
        for out in cell.get('outputs', []):
            if out.get('output_type') == 'stream' and out.get('name') == 'stdout':
                text = ''.join(out.get('text', []))
                if 'Gain' in text or '/5]' in text or 'Cảm xúc' in text:
                    print(f"=== Cell {i} ===")
                    print(text[:800])
                    print()

