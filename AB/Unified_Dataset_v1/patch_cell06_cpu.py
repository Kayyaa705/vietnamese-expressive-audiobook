"""Patch only Cell 06 in the live notebook, preserving all saved outputs."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path


AB = Path(__file__).resolve().parent.parent
TARGET = AB / "run_local.ipynb"
BACKUP = AB / "run_local.before_cell06_cpu_20260926.ipynb"


def main() -> None:
    with TARGET.open("r", encoding="utf-8") as stream:
        notebook = json.load(stream)
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    cell = code_cells[5]
    source = "".join(cell["source"])
    before = "resource_preflight(min_ram_gb=5.0, min_vram_gb=1.5)\nrequire_training_device()\nfrom transformers"
    after = '''# CLAP chỉ đọc cache audio và mã hóa 7 prompt; dùng CPU để nhường VRAM cho kernel/ứng dụng khác.
if psutil is not None and psutil.virtual_memory().available < 4 * 2**30:
    raise RuntimeError("Cell 06 cần tối thiểu 4 GiB RAM trống để nạp CLAP trên CPU.")
from transformers'''
    if source.count(before) != 1 or source.count("clap = FrozenCLAP(CLAP_SOURCE, DEVICE)") != 1:
        raise RuntimeError("Cell 06 differs from expected; refusing to alter the open notebook")
    source = source.replace(before, after, 1)
    source = source.replace("clap = FrozenCLAP(CLAP_SOURCE, DEVICE)",
                            'clap = FrozenCLAP(CLAP_SOURCE, torch.device("cpu"))', 1)
    cell["source"] = source.splitlines(keepends=True)
    if not BACKUP.exists():
        shutil.copy2(TARGET, BACKUP)
    handle, temporary = tempfile.mkstemp(prefix=".run_local.cell06.", suffix=".ipynb", dir=AB)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(notebook, stream, ensure_ascii=False, indent=1)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, TARGET)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    print(f"Patched Cell 06 on CPU; preserved {len(cell['outputs'])} existing output(s). Backup: {BACKUP}")


if __name__ == "__main__":
    main()
