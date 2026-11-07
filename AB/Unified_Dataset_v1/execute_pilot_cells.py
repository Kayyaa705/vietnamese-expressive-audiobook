"""Execute the updated notebook through Cell 18 and save a reviewable copy."""
from pathlib import Path
import json
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "run_local.ipynb"
TARGET = ROOT / "run_local.pilot_executed.ipynb"

with SOURCE.open("r", encoding="utf-8") as stream:
    notebook = nbformat.read(stream, as_version=4)

# Cell 18 is notebook code-cell number 19 (physical index 39).  Stop here so
# Cell 19's PILOT_ACCEPTED gate remains intact and no 168-file benchmark starts.
notebook.cells = notebook.cells[:40]
# The independent English SER pass is a 29k-item diagnostic and is not needed
# to validate this frozen-conditioner listening pilot. Keep its definitions out
# of the run while retaining all state required by Cell 18.
for cell in notebook.cells:
    if cell.cell_type == "code" and "Bộ phân loại độc lập với CLAP/VIB" in cell.source:
        cell.source = "print('SER diagnostic deferred during conditioner listening pilot.')"

client = NotebookClient(
    notebook,
    timeout=3600,
    kernel_name="python3",
    resources={"metadata": {"path": str(ROOT)}},
    allow_errors=False,
)
client.execute()
with TARGET.open("w", encoding="utf-8") as stream:
    nbformat.write(notebook, stream)
print(f"Saved {TARGET} ({len(notebook.cells)} cells)")
