"""Fix local WAV playback without regenerating audio or clearing saved outputs."""
from __future__ import annotations

import ast
import json
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

import nbformat


def fix_gallery_source(source: str) -> str:
    old = '    frame=df_generated if frame is None else frame\n'
    new = '''    # IPython requires a URL for embed=False; local WAVs need embedding.
    # Also handles an existing kernel that still has EMBED_AUDIO_IN_NOTEBOOK=False.
    if not embed:
        print("WAV local được nhúng để phát trong Jupyter/VS Code; notebook lưu sẽ lớn hơn.")
        embed = True
    frame=df_generated if frame is None else frame
'''
    if new in source:
        return source
    if source.count(old) != 1:
        raise ValueError("Cannot uniquely locate the Cell 19 gallery body")
    return source.replace(old, new, 1)


def main():
    target = Path(__file__).resolve().parent.parent / "run_local.ipynb"
    original = target.read_bytes()
    notebook = json.loads(original)
    configs = [c for c in notebook['cells'] if c['cell_type'] == 'code'
               and 'EMBED_AUDIO_IN_NOTEBOOK =' in ''.join(c['source'])]
    galleries = [c for c in notebook['cells'] if c['cell_type'] == 'code'
                 and 'def show_all_168_audio(' in ''.join(c['source'])]
    if len(configs) != 1 or len(galleries) != 1:
        raise ValueError("Expected exactly one config and gallery cell")
    config = ''.join(configs[0]['source'])
    config = config.replace('EMBED_AUDIO_IN_NOTEBOOK = False',
                            'EMBED_AUDIO_IN_NOTEBOOK = True')
    gallery = fix_gallery_source(''.join(galleries[0]['source']))
    configs[0]['source'] = config.splitlines(keepends=True)
    galleries[0]['source'] = gallery.splitlines(keepends=True)
    for c in notebook['cells']:
        if c['cell_type'] == 'code':
            ast.parse(''.join(c['source']))
    nbformat.validate(nbformat.from_dict(notebook))
    if target.read_bytes() != original:
        raise RuntimeError("Notebook changed during patch; retry after saving")
    backup = target.with_name('run_local.before_cell19_audio_' +
                              datetime.now().strftime('%Y%m%d_%H%M%S') + '.ipynb')
    shutil.copy2(target, backup)
    fd, temporary = tempfile.mkstemp(prefix='.cell19_audio_', suffix='.ipynb', dir=target.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as stream:
            json.dump(notebook, stream, ensure_ascii=False, indent=1)
            stream.write('\n')
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    print(f"Patched Cell 01/19; saved outputs preserved. Backup: {backup}")


if __name__ == '__main__':
    main()
