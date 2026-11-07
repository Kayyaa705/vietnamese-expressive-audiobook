"""Remove notebook resource quotas in place, retaining saved work and pilot gates."""
from __future__ import annotations

import ast
import json
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

import nbformat


RESOURCE_CONFIG = '''# Dùng toàn bộ CPU khả dụng; không áp ngưỡng RAM/VRAM của notebook.
import sys
UNIFIED_DIR = BASE_DIR / "Unified_Dataset_v1"
if str(UNIFIED_DIR) not in sys.path:
    sys.path.insert(0, str(UNIFIED_DIR))
from runtime_resources import configure_environment
CPU_THREADS = configure_environment()
'''

RESOURCE_SETUP = '''# Resource policy: unrestricted (GPU ưu tiên; telemetry không chặn cell).
import psutil
from runtime_resources import configure_torch, resource_snapshot
RESOURCE_STATUS = configure_torch(torch)
print("Tài nguyên (không chặn theo ngưỡng):", RESOURCE_STATUS)

def resource_preflight(min_ram_gb=None, min_vram_gb=None):
    # Hai tham số cũ vẫn được nhận để cell/kernel cũ gọi được; chỉ báo thông tin.
    status = resource_snapshot(torch)
    print("Tài nguyên hiện tại:", status)
    return status

'''

CLAP_HEAD = '''# CLAP dùng CPU cho cache/prompt; không chặn theo lượng RAM còn trống.
resource_preflight()
'''


def patch_notebook_resources(notebook):
    """Transform both the live notebook and any future builder output."""
    from notebook_v3_sources import CELL16

    for cell in notebook['cells']:
        if cell['cell_type'] == 'markdown':
            src = ''.join(cell['source'])
            src = src.replace('Chạy Cell 01–18 theo thứ tự khi RAM/VRAM đủ.',
                              'Chạy Cell 01–18 theo thứ tự. GPU được ưu tiên; không áp ngưỡng RAM/VRAM để chặn cell. CPU dùng toàn bộ luồng hệ điều hành cho phép. Mở lại notebook và Restart Kernel sau khi cập nhật.')
            src = src.replace('7. **Giới hạn tài nguyên máy.** Xử lý Arrow lần lượt từng shard, tối đa khoảng 2–4 CPU workers và cache RAM giới hạn;',
                              '7. **Đọc dữ liệu theo luồng.** Xử lý Arrow lần lượt từng shard; thư viện tính toán dùng toàn bộ luồng CPU khả dụng, không áp quota RAM/VRAM;')
            cell['source'] = src.splitlines(keepends=True)
            continue
        if cell['cell_type'] != 'code':
            continue
        src = ''.join(cell['source'])
        if 'DEVICE_REQUEST = ' in src:
            if RESOURCE_CONFIG not in src:
                marker = 'DATASET_DIR = BASE_DIR / "DATASETS"'
                if src.count(marker) != 1:
                    raise ValueError('Config no longer matches expected BASE_DIR section')
                src = src.replace(marker, RESOURCE_CONFIG + '\n' + marker, 1)
            src = src.replace('ALLOW_CPU_FULL_TRAIN = False', 'ALLOW_CPU_FULL_TRAIN = True')
            src = src.replace('NUM_WORKERS = 0\n',
                              'NUM_WORKERS = 0  # Windows/Jupyter: tránh lỗi spawn; không giới hạn luồng tính toán CPU.\n')
        if 'def resource_preflight(' in src:
            if RESOURCE_SETUP not in src:
                start = src.index('# Nhường CPU cho các ứng dụng khác trước khi nạp model.')
                end = src.index('DEVICE = torch.device(', start)
                src = src[:start] + RESOURCE_SETUP + src[end:]
            marker = 'def seed_everything(seed):'
            if 'TTS_KWARGS["device"] = str(DEVICE)' not in src:
                src = src.replace(marker, 'TTS_KWARGS["device"] = str(DEVICE)\n\n' + marker, 1)
        if 'class FrozenCLAP:' in src:
            if not src.startswith(CLAP_HEAD):
                src = CLAP_HEAD + src[src.index('from transformers import AutoProcessor, ClapModel'):]
        src = src.replace('resource_preflight(min_ram_gb=5.0, min_vram_gb=1.0)',
                          'resource_preflight()')
        if 'if RUN_CODEC_PILOT_PREP and not PILOT_CODEC_REPORT_PATH.is_file():' in src:
            src = CELL16
        if 'if RUN_CONDITIONER_PILOT:' in src:
            src = src.replace('"--steps", str(CONDITIONER_PILOT_STEPS)], check=True)',
                              '"--steps", str(CONDITIONER_PILOT_STEPS), "--device", str(DEVICE)], check=True)')
        if 'def get_tts():' in src:
            src = src.replace('''        if DEVICE.type != "cuda":
            raise RuntimeError("Inference conditioner cần backend PyTorch CUDA; không âm thầm chuyển ONNX không điều kiện.")
''', '')
            src = src.replace('        _tts = Vieneu(**TTS_KWARGS)',
                              '        runtime_tts_kwargs = {**TTS_KWARGS, "backend": "pytorch", "device": str(DEVICE)}\n'
                              '        _tts = Vieneu(**runtime_tts_kwargs)')
            src = src.replace('"version": VERSIONS["vieneu"], "kwargs": TTS_KWARGS,',
                              '"version": VERSIONS["vieneu"], "kwargs": runtime_tts_kwargs,')
        ast.parse(src)
        cell['source'] = src.splitlines(keepends=True)
    notebook['metadata']['emovoice_resource_policy'] = {
        'mode': 'unrestricted', 'memory_thresholds_block_execution': False,
        'cpu_threads': 'all OS-available logical CPUs', 'cuda_memory_fraction': 1.0,
        'process_priority': 'normal', 'preferred_device': 'cuda',
        'cpu_fallback_without_cuda': True,
    }
    return notebook


def main():
    target = Path(__file__).resolve().parent.parent / 'run_local.ipynb'
    original = target.read_bytes()
    notebook = patch_notebook_resources(json.loads(original))
    nbformat.validate(nbformat.from_dict(notebook))
    if target.read_bytes() != original:
        raise RuntimeError('Notebook changed during patch; retry after saving')
    backup = target.with_name('run_local.before_resource_limits_' +
                              datetime.now().strftime('%Y%m%d_%H%M%S') + '.ipynb')
    shutil.copy2(target, backup)
    fd, tmp = tempfile.mkstemp(prefix='.resource_policy_', suffix='.ipynb', dir=target.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as stream:
            json.dump(notebook, stream, ensure_ascii=False, indent=1)
            stream.write('\n')
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    print(f'Patched resource policy; outputs preserved. Backup: {backup}')


if __name__ == '__main__':
    main()
