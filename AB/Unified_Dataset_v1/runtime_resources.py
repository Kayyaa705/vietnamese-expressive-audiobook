"""Use OS-available CPUs and GPU memory without project-imposed quotas.

Resource readings are diagnostic only. Real allocation failures still propagate;
system shared GPU memory is not treated as extra CUDA VRAM.
"""
from __future__ import annotations

import os
import warnings

import psutil


def cpu_thread_count() -> int:
    try:
        return max(1, len(psutil.Process().cpu_affinity()))
    except (AttributeError, psutil.Error):
        return max(1, os.cpu_count() or 1)


def configure_environment() -> int:
    """Call before numerical imports, including in child processes."""
    threads = cpu_thread_count()
    # Replace inherited limits from earlier notebook runs, rather than setdefault.
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                 'NUMEXPR_NUM_THREADS', 'OMP_THREAD_LIMIT'):
        os.environ[name] = str(threads)
    if os.name == 'nt':
        try:
            psutil.Process().nice(psutil.NORMAL_PRIORITY_CLASS)
        except psutil.Error as error:
            warnings.warn(f'Could not restore normal process priority: {error}')
    return threads


def configure_torch(torch_module) -> dict:
    threads = configure_environment()
    torch_module.set_num_threads(threads)
    if torch_module.get_num_interop_threads() != threads:
        try:
            torch_module.set_num_interop_threads(threads)
        except RuntimeError:
            warnings.warn('Restart Kernel to reset the old inter-op thread setting.')
    # Update libraries already imported in a live kernel as well as env variables.
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=threads, user_api='blas')
    except ImportError:
        pass
    if torch_module.cuda.is_available():
        # Explicitly undo an earlier 0.8 cap in the same kernel.
        for device_index in range(torch_module.cuda.device_count()):
            torch_module.cuda.set_per_process_memory_fraction(1.0, device_index)
    return resource_snapshot(torch_module)


def resource_snapshot(torch_module=None) -> dict:
    result = {
        'policy': 'unrestricted',
        'ram_free_gb': round(psutil.virtual_memory().available / 2**30, 2),
        'cpu_threads_available': cpu_thread_count(),
        'gpu_free_gb': None,
        'gpu_total_gb': None,
    }
    if torch_module is not None:
        result['torch_threads'] = torch_module.get_num_threads()
        result['torch_interop_threads'] = torch_module.get_num_interop_threads()
        if torch_module.cuda.is_available():
            free, total = torch_module.cuda.mem_get_info()
            result.update(gpu_free_gb=round(free / 2**30, 2),
                          gpu_total_gb=round(total / 2**30, 2))
    return result
