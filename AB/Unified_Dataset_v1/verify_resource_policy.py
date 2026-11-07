"""Bounded resource/device regression checks; no real model or training data."""
from __future__ import annotations

import ast
import copy
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import nbformat
import torch

import runtime_resources as resources
import train_conditioner_pilot as trainer
from emotion_conditioner import EmotionConditioner, frozen_teacher_forced_loss
from patch_resource_limits import patch_notebook_resources
from verify_v3_contracts import ToyVieNeu


def check_device(device):
    model = ToyVieNeu().to(device)
    for param in model.parameters():
        param.requires_grad_(False)
    conditioner = EmotionConditioner(4, 16).to(device)
    batch = {
        'input_ids': torch.tensor([[[1, 9, 9], [3, 1, 2], [3, 2, 3], [2, 9, 9]]]),
        'attention_mask': torch.ones(1, 4, dtype=torch.bool),
        'prompt_len': torch.tensor([1]), 'speaker_emb': torch.zeros(1, 192),
        'latent': torch.randn(1, 4), 'emotion_id': torch.tensor([1]),
        'strength': torch.tensor([0.5]),
    }

    class Dataset:
        def __len__(self):
            return 1

        def __getitem__(self, index):
            return batch

        @staticmethod
        def collate(rows):
            return rows[0]

    # Real trainer evaluation must transfer CPU data to the selected device.
    score = trainer.evaluate(model, conditioner, Dataset())
    assert math.isfinite(score) and score > 0
    moved = {k: v.to(device) for k, v in batch.items()}
    optimizer = torch.optim.AdamW(conditioner.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
        loss, _ = frozen_teacher_forced_loss(model, conditioner, moved)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    assert conditioner.network[-1].weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.parameters())
    scaler.step(optimizer)
    scaler.update()
    return {'device': str(device), 'toy_loss': score, 'gradient_and_evaluation': 'pass'}


def main():
    notebook = Path(__file__).resolve().parent.parent / 'run_local.ipynb'
    raw = json.loads(notebook.read_text(encoding='utf-8'))
    nbformat.validate(nbformat.from_dict(raw))
    for cell in raw['cells']:
        if cell['cell_type'] == 'code':
            ast.parse(''.join(cell['source']))
    assert patch_notebook_resources(copy.deepcopy(raw)) == raw, 'Patch must be idempotent'

    actual = trainer.preflight()
    count = resources.cpu_thread_count()
    assert torch.get_num_threads() == torch.get_num_interop_threads() == count
    assert all(os.environ[name] == str(count) for name in
               ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_THREAD_LIMIT'))
    devices = [torch.device('cpu')]
    if torch.cuda.is_available():
        assert torch.cuda.get_per_process_memory_fraction() == 1.0
        actual['cuda_memory_fraction'] = torch.cuda.get_per_process_memory_fraction()
        devices.append(torch.device('cuda'))
    device_checks = [check_device(device) for device in devices]

    # RAM/VRAM values below every old gate must stay diagnostic, including legacy args.
    definition = next(node for cell in raw['cells'] if cell['cell_type'] == 'code'
                      for node in ast.parse(''.join(cell['source'])).body
                      if isinstance(node, ast.FunctionDef) and node.name == 'resource_preflight')
    fake_torch = Mock()
    fake_torch.get_num_threads.return_value = count
    fake_torch.get_num_interop_threads.return_value = count
    fake_torch.cuda.is_available.return_value = True
    fake_torch.cuda.device_count.return_value = 1
    fake_torch.cuda.mem_get_info.return_value = (128 * 2**20, 4 * 2**30)
    scope = {'torch': fake_torch, 'resource_snapshot': resources.resource_snapshot}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), '<resource_preflight>', 'exec'), scope)
    with patch.object(resources.psutil, 'virtual_memory', return_value=SimpleNamespace(available=512 * 2**20)):
        info = scope['resource_preflight'](min_ram_gb=999, min_vram_gb=999)
        assert info['ram_free_gb'] == 0.5 and info['gpu_free_gb'] == 0.12
        with patch.object(trainer, 'torch', fake_torch):
            trainer.preflight()
            fake_torch.cuda.is_available.return_value = False
            assert trainer.preflight()['gpu_free_gb'] is None
    print(json.dumps({'runtime': actual, 'device_checks': device_checks,
                      'low_memory_and_no_cuda_gates': 'pass',
                      'notebook_valid_and_patch_idempotent': True}, indent=2))


if __name__ == '__main__':
    main()
