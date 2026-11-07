from pathlib import Path
import nbformat

notebook = Path(r"E:\KLTN\AB\run_unified_audiobook_pipeline.ipynb")
nb = nbformat.read(notebook, as_version=4)
nb.cells[-1].source = "\n".join(
    [
        "print('Audiobook demo pipeline completed: all 9 code cells ran.')",
        "print('Notebook path: {}'.format(Path.cwd() / 'run_unified_audiobook_pipeline.ipynb'))",
        "print('Audio path: {}'.format(result['wav_path']))",
        "print('RTF for this run (T_gen / T_audio): {:.2f}'.format(result['rtf']))",
        "print('The Web Studio is not started by this notebook; launch app_audiobook_studio.py separately if needed.')",
    ]
)
nbformat.write(nb, notebook)
print(f"Updated status cell in {notebook}")
