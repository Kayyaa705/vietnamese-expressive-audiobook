"""Content identities for learned emotion weights and default inference latents."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def array_sha256(array):
    value = np.ascontiguousarray(array)
    if value.dtype.hasobject:
        raise TypeError('Only numerical arrays have a reproducible conditioning identity')
    digest = hashlib.sha256(f'{value.dtype.str}:{value.shape}'.encode())
    digest.update(value.tobytes())
    return digest.hexdigest()


def verified_checkpoint_identity(record):
    expected = record.get('weights_sha256')
    if not expected:
        raise RuntimeError('Checkpoint thiếu hash trọng số; chạy lại Cell 17 trước Cell 18/19.')
    if sha256_file(record['path']) != expected:
        raise RuntimeError('Trọng số checkpoint đã thay đổi; chạy lại Cell 17 trước Cell 18/19.')
    return {'training_key': record['key'], 'weights_sha256': expected}
