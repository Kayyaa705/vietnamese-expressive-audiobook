"""Patch only Cell 07 in the current notebook, preserving saved outputs."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

from update_notebook_v3 import add_bulk_clap_cache


AB = Path(__file__).resolve().parent.parent
TARGET = AB / "run_local.ipynb"
BACKUP = AB / "run_local.before_cell07_fastcache_20260926.ipynb"


def main() -> None:
    notebook = json.loads(TARGET.read_text(encoding="utf-8"))
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    cell = code_cells[6]
    source = "".join(cell["source"])
    if "bulk_cache_loaded" in source:
        raise RuntimeError("Cell 07 already has bulk cache logic; no edit made")
    patched = add_bulk_clap_cache(source)
    compile(patched, "Cell 07", "exec")
    cell["source"] = patched.splitlines(keepends=True)
    if not BACKUP.exists():
        shutil.copy2(TARGET, BACKUP)
    handle, temporary = tempfile.mkstemp(prefix=".run_local.cell07.", suffix=".ipynb", dir=AB)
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
    print(f"Patched Cell 07 bulk cache; saved outputs retained. Backup: {BACKUP}")


if __name__ == "__main__":
    main()
