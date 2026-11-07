"""Patch cached emotion inference provenance without changing weights or saved outputs."""
from __future__ import annotations

import ast
import json
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

import nbformat

from conditioning_provenance import sha256_file


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f'Expected exactly one patch location: {before[:90]!r}')
    return source.replace(before, after, 1)


def patch_conditioner_provenance(notebook):
    found = set()
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        src = ''.join(cell['source'])
        if 'if RUN_CONDITIONER_PILOT:' in src:
            found.add('17')
            if 'weights_sha256' not in src:
                src = replace_once(src, 'conditioner_state = torch.load(',
                                   'from conditioning_provenance import sha256_file\nconditioner_state = torch.load(')
                src = replace_once(src, '"path": str(CONDITIONER_BEST), "key": conditioner_state["key"],',
                                   '"path": str(CONDITIONER_BEST), "key": conditioner_state["key"],\n'
                                   '    "weights_sha256": sha256_file(CONDITIONER_BEST),')
                src += '''
coverage_path = OUTPUT_DIR / "conditioner_pilot" / "dataset_coverage.json"
if coverage_path.is_file():
    print("Dữ liệu thực tế sau lọc độ dài:", json.loads(coverage_path.read_text(encoding="utf-8")))
print("Cell 17 dùng tổng số bước mục tiêu. Checkpoint đã đủ bước thì không học thêm khi chạy lại.")
print("PILOT_ACCEPTED chỉ là xác nhận nghe; không huấn luyện hoặc tự cải thiện cảm xúc.")
'''
        if 'def load_conditioner():' in src:
            found.add('18')
            if '_conditioner_weights_sha256' not in src:
                src = replace_once(src, '_conditioner = None',
                                   '_conditioner = None\n_conditioner_weights_sha256 = None\n'
                                   'from conditioning_provenance import verified_checkpoint_identity, sha256_file, array_sha256')
                src = replace_once(src, '    global _conditioner\n    if _conditioner is None:',
                                   '    global _conditioner, _conditioner_weights_sha256\n'
                                   '    identity = verified_checkpoint_identity(CHECKPOINTS["emotion_conditioner"])\n'
                                   '    expected_sha256 = identity["weights_sha256"]\n'
                                   '    if _conditioner is None or _conditioner_weights_sha256 != expected_sha256:')
                src = replace_once(src, '        freeze(_conditioner)\n    return _conditioner',
                                   '        freeze(_conditioner)\n'
                                   '        _conditioner_weights_sha256 = expected_sha256\n'
                                   '    return _conditioner')
        if 'def show_all_168_audio' in src:
            found.add('19')
            if 'conditioning_cache_version' not in src:
                src = replace_once(src, 'BENCH_KEY = digest({',
                                   'from conditioning_provenance import verified_checkpoint_identity, sha256_file, array_sha256\n\n'
                                   'BENCH_KEY = digest({\n'
                                   '    "conditioning_cache_version": 2,\n'
                                   '    "conditioner_code_sha256": sha256_file(UNIFIED_DIR / "emotion_conditioner.py"),\n'
                                   '    "prompt_latents_sha256": array_sha256(latent_prompt_features),')
                src = replace_once(src,
                                   '"checkpoints": {v: CHECKPOINTS[v]["key"] for v in BENCH_VARIANTS if v != "baseline"},',
                                   '"checkpoints": {v: verified_checkpoint_identity(CHECKPOINTS[v]) for v in BENCH_VARIANTS if v != "baseline"},')
        ast.parse(src)
        cell['source'] = src.splitlines(keepends=True)
    if found != {'17', '18', '19'}:
        raise ValueError(f'Missing target cells: {found}')
    notebook['metadata']['emovoice_conditioning_cache_version'] = 2
    return notebook


def main():
    target = Path(__file__).resolve().parent.parent / 'run_local.ipynb'
    original_hash = sha256_file(target)
    notebook = json.loads(target.read_text(encoding='utf-8'))
    patch_conditioner_provenance(notebook)
    nbformat.validate(nbformat.from_dict(notebook))
    if sha256_file(target) != original_hash:
        raise RuntimeError('Notebook changed during patch; save and retry.')
    backup = target.with_name('run_local.before_conditioning_cache_' +
                              datetime.now().strftime('%Y%m%d_%H%M%S') + '.ipynb')
    shutil.copy2(target, backup)
    handle, temp = tempfile.mkstemp(prefix='.conditioning_cache_', suffix='.ipynb', dir=target.parent)
    try:
        with os.fdopen(handle, 'w', encoding='utf-8', newline='\n') as stream:
            json.dump(notebook, stream, ensure_ascii=False, indent=1)
            stream.write('\n')
        if sha256_file(target) != original_hash:
            raise RuntimeError('Notebook changed during write; original retained.')
        os.replace(temp, target)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)
    print(f'Patched Cells 17/18/19, preserving outputs/settings. Backup: {backup}')


if __name__ == '__main__':
    main()
