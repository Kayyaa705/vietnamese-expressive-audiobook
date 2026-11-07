from pathlib import Path
import os
import sys
import nbformat

workspace_runtime = Path(r"E:\KLTN\AB\scratch\jupyter_runtime")
workspace_ipython = Path(r"E:\KLTN\AB\scratch\ipython_profile")
workspace_runtime.mkdir(parents=True, exist_ok=True)
workspace_ipython.mkdir(parents=True, exist_ok=True)
os.environ["JUPYTER_RUNTIME_DIR"] = str(workspace_runtime)
os.environ["IPYTHONDIR"] = str(workspace_ipython)

from nbconvert.preprocessors import ExecutePreprocessor
from jupyter_client.manager import AsyncKernelManager
from jupyter_client.kernelspec import KernelSpec, KernelSpecManager


class AnacondaKernelSpecManager(KernelSpecManager):
    def get_kernel_spec(self, kernel_name):
        if kernel_name == "python3":
            return KernelSpec(
                argv=[sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                display_name="Project Anaconda Python",
                language="python",
                metadata={},
            )
        return super().get_kernel_spec(kernel_name)


class AnacondaKernelManager(AsyncKernelManager):
    def __init__(self, *args, **kwargs):
        kwargs["kernel_spec_manager"] = AnacondaKernelSpecManager()
        super().__init__(*args, **kwargs)

notebook = Path(r"E:\KLTN\AB\run_unified_audiobook_pipeline.ipynb")
nb = nbformat.read(notebook, as_version=4)
executor = ExecutePreprocessor(timeout=900, kernel_name="python3", allow_errors=False)
executor.kernel_manager_class = AnacondaKernelManager
executor.preprocess(nb, {"metadata": {"path": str(notebook.parent)}})
nbformat.write(nb, notebook)
print(f"Executed and saved {notebook}")
