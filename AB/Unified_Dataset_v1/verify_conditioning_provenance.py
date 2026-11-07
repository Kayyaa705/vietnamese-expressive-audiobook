"""Exercise checkpoint/cache updates without loading VieNeu or running training."""
from __future__ import annotations

import ast
import copy
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import nbformat
import numpy as np
import torch

from conditioning_provenance import array_sha256, sha256_file, verified_checkpoint_identity
from patch_conditioner_provenance import patch_conditioner_provenance
from train_conditioner_pilot import dataset_coverage, step_plan


def main():
    ab = Path(__file__).resolve().parent.parent
    notebook = json.loads((ab / 'run_local.ipynb').read_text(encoding='utf-8'))
    nbformat.validate(nbformat.from_dict(notebook))
    assert patch_conditioner_provenance(copy.deepcopy(notebook)) == notebook
    definition = next(node for cell in notebook['cells'] if cell['cell_type'] == 'code'
                      for node in ast.parse(''.join(cell['source'])).body
                      if isinstance(node, ast.FunctionDef) and node.name == 'load_conditioner')

    class FakeConditioner:
        def __init__(self, *args):
            pass

        def to(self, device):
            return self

        def load_state_dict(self, state):
            self.value = state['value']

    with tempfile.TemporaryDirectory(prefix='emotion_cache_test_') as folder:
        path = Path(folder) / 'best.pt'
        state = {'key': 'unchanged_training_configuration', 'hidden_size': 16,
                 'latent_dim': 4, 'conditioner': {'value': 1}}
        torch.save(state, path)
        record = {'path': str(path), 'key': state['key'], 'weights_sha256': sha256_file(path)}
        first_identity = verified_checkpoint_identity(record)
        scope = {'_conditioner': None, '_conditioner_weights_sha256': None,
                 'verified_checkpoint_identity': verified_checkpoint_identity,
                 'CHECKPOINTS': {'emotion_conditioner': record}, 'torch': torch,
                 'CONDITIONER_BEST': path, 'LATENT_DIM': 4, 'DEVICE': torch.device('cpu'),
                 'EmotionConditioner': FakeConditioner, 'freeze': lambda model: model,
                 'get_tts': lambda: SimpleNamespace(engine=SimpleNamespace(
                     model=SimpleNamespace(config=SimpleNamespace(hidden_size=16))))}
        exec(compile(ast.Module(body=[definition], type_ignores=[]), '<load_conditioner>', 'exec'), scope)
        first = scope['load_conditioner']()
        assert first.value == 1 and scope['load_conditioner']() is first
        state['conditioner']['value'] = 2
        torch.save(state, path)
        try:
            scope['load_conditioner']()
        except RuntimeError as error:
            assert 'Cell 17' in str(error)
        else:
            raise AssertionError('Stale checkpoint identity should be rejected')
        record['weights_sha256'] = sha256_file(path)
        assert verified_checkpoint_identity(record) != first_identity
        second = scope['load_conditioner']()
        assert second is not first and second.value == 2

    original = np.zeros((7, 32), dtype=np.float32)
    changed = original.copy()
    changed[1, 2] = 1
    assert array_sha256(original) != array_sha256(changed)
    assert step_plan(10, 10)['new_steps_requested'] == 0
    assert step_plan(10, 30)['new_steps_requested'] == 20
    class FakeDataset:
        rows = [({'language': 'en', 'emotion': 'happy'}, None),
                ({'language': 'vi', 'emotion': 'unknown'}, None)]
        skipped = {'bad': 0, 'too_long': 5}
        def __len__(self):
            return len(self.rows)
    coverage = dataset_coverage(FakeDataset(), 7)
    assert coverage['usable_after_filter'] == 2
    assert coverage['rows_with_active_conditioner'] == 1
    assert coverage['skipped']['too_long'] == 5
    print('PASS: weight changes invalidate identity; stale in-memory models reload; prompt changes invalidate identity; '
          'step and filtered-coverage reports; valid notebook; idempotent patch. No training or synthesis.')


if __name__ == '__main__':
    main()
