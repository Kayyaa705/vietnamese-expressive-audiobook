"""Train a short frozen-VieNeu conditioner pilot; never starts full training.

Requires prepared codec JSONs and VIB latents exported by notebook Cell 09.
The official v3 Turbo checkpoint is loaded without the MOSS decoder, keeping
this teacher-forcing stage smaller. A listening pilot remains mandatory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from runtime_resources import configure_environment, configure_torch
configure_environment()

import numpy as np
import torch
from torch.utils.data import DataLoader

from emotion_conditioner import CodecPilotDataset, EmotionConditioner, frozen_teacher_forced_loss


AB = Path(__file__).resolve().parent.parent
CODEC_DIR = AB / "Unified_Dataset_v1" / "codec_pilot"
LATENTS = AB / "Output_research_v3" / "vib_latents_for_codec.npz"
OUT = AB / "Output_research_v3" / "conditioner_pilot"
MODEL = "pnnbao-ump/VieNeu-TTS-v3-Turbo"


def atomic_save(state, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temp)
    os.replace(temp, path)


def load_latents(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Export Cell 09 VIB latents first: {path}")
    with np.load(path, allow_pickle=False) as data:
        ids = data["sample_ids"].astype(str)
        z = data["latents"].astype(np.float32)
    if len(ids) != len(z) or len(set(ids)) != len(ids) or z.ndim != 2:
        raise ValueError("Invalid VIB latent table")
    return dict(zip(ids, z)), z.shape[1]


def preflight() -> dict:
    # Readings no longer block execution at arbitrary RAM/VRAM thresholds.
    return configure_torch(torch)


def dataset_coverage(dataset, selected_count):
    rows = [row for row, prompt in dataset.rows]
    active = sum(row['emotion'] not in ('neutral', 'unknown') for row in rows)
    return {
        'selected_before_length_filter': selected_count,
        'usable_after_filter': len(dataset), 'skipped': dict(dataset.skipped),
        'language': dict(Counter(row['language'] for row in rows)),
        'emotion': dict(Counter(row['emotion'] for row in rows)),
        'rows_with_active_conditioner': active,
        'neutral_or_unknown_bypass_rows': len(rows) - active,
    }


def step_plan(completed, target):
    return {'completed_before_run': int(completed), 'target_total_steps': int(target),
            'new_steps_requested': max(0, int(target) - int(completed))}


def load_backbone(repo: str, device):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from vieneu._v3_turbo_engine.hub_load_v3_turbo import load_v3_turbo_checkpoint

    path = Path(repo)
    snapshot = str(path) if path.is_dir() else snapshot_download(repo_id=repo, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, subfolder="update",
                                              trust_remote_code=True, local_files_only=True)
    model = load_v3_turbo_checkpoint(snapshot, device=device,
                                     dtype=torch.float16 if device.type == 'cuda' else torch.float32,
                                     subfolder="update").eval()
    for param in model.parameters():
        param.requires_grad_(False)
    if hasattr(model.semantic_backbone, "gradient_checkpointing_enable"):
        model.semantic_backbone.gradient_checkpointing_enable()
    return model, tokenizer


def evaluate(model, conditioner, dataset) -> float:
    device = next(conditioner.parameters()).device
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=dataset.collate)
    conditioner.eval()
    losses = []
    with torch.no_grad():
        for batch in loader:
            moved = {key: value.to(device) if isinstance(value, torch.Tensor) else value
                     for key, value in batch.items()}
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
                loss, _ = frozen_teacher_forced_loss(model, conditioner, moved)
            losses.append(float(loss))
    conditioner.train()
    return float(np.mean(losses)) if losses else float("inf")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--device", choices=('auto', 'cuda', 'cpu'), default='auto')
    args = parser.parse_args()
    if not 1 <= args.steps <= 100:
        raise ValueError("Pilot steps must be 1..100; full training is a separate stage")
    if args.grad_accum < 1:
        raise ValueError("grad-accum must be positive")
    report = json.loads((CODEC_DIR / "report.json").read_text(encoding="utf-8"))
    if report["failed"] or report["pad_frame_warning"]:
        raise RuntimeError("Codec pilot report has failures; fix before training")
    latents, latent_dim = load_latents(LATENTS)
    resources = preflight()
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu')
                          if args.device == 'auto' else args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was explicitly selected but is unavailable; use --device auto or cpu')
    resources['device'] = str(device)
    print({'resources': resources}, flush=True)
    paths = sorted(CODEC_DIR.glob("*.json"))
    paths = [p for p in paths if p.name != "report.json"]
    if not paths:
        raise FileNotFoundError("No codec pilot rows; run prepare_codec_pilot.py")
    # The official default format has no reference clip in train. Inference must
    # also use use_ref_codes=False while holding the preset speaker embedding.
    try:
        model, tokenizer = load_backbone(args.model, device)
        train_paths, val_paths = [], []
        for path in paths:
            split = json.loads(path.read_text(encoding="utf-8"))["split"]
            if split == "train":
                train_paths.append(path)
            elif split == "val":
                val_paths.append(path)
        train = CodecPilotDataset(train_paths, tokenizer, model.config, latents, args.max_length)
        val = CodecPilotDataset(val_paths, tokenizer, model.config, latents, args.max_length)
        coverage = {'train': dataset_coverage(train, len(train_paths)),
                    'val': dataset_coverage(val, len(val_paths)),
                    'max_length': args.max_length,
                    'note': 'Neutral/unknown rows bypass the conditioner; with a frozen base they do not train it.'}
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / 'dataset_coverage.json').write_text(json.dumps(coverage, indent=2), encoding='utf-8')
        print({'dataset_coverage': coverage}, flush=True)
        conditioner = EmotionConditioner(latent_dim, int(model.config.hidden_size)).to(device)
        optimizer = torch.optim.AdamW(conditioner.parameters(), lr=1e-4, weight_decay=1e-4)
        scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
        loader = DataLoader(train, batch_size=1, shuffle=True, num_workers=0, collate_fn=train.collate,
                            generator=torch.Generator().manual_seed(42))
        key = hashlib.sha256((str(sorted(p.name for p in paths)) + str(args.max_length)
                              + args.model + str(latent_dim)).encode()).hexdigest()[:20]
        OUT.mkdir(parents=True, exist_ok=True)
        last = OUT / "last.pt"
        best_path = OUT / "best.pt"
        step, best = 0, float("inf")
        if last.is_file():
            state = torch.load(last, map_location="cpu", weights_only=True)
            if state["key"] != key:
                raise RuntimeError("Existing pilot checkpoint fingerprint differs")
            conditioner.load_state_dict(state["conditioner"])
            optimizer.load_state_dict(state["optimizer"])
            for opt_state in optimizer.state.values():
                for name, value in opt_state.items():
                    if isinstance(value, torch.Tensor):
                        opt_state[name] = value.to(device)
            step, best = int(state["step"]), float(state["best_val"])
        plan = step_plan(step, args.steps)
        print({'step_plan': plan}, flush=True)
        if not plan['new_steps_requested']:
            print('NO NEW TRAINING: checkpoint already reached the requested total steps. '
                  'Re-running the cell does not improve the model. Audio emotion still requires listening validation.',
                  flush=True)
        while step < args.steps:
            conditioner.train()
            optimizer.zero_grad(set_to_none=True)
            for micro, batch in enumerate(loader):
                moved = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                         for k, v in batch.items()}
                with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
                    loss, metrics = frozen_teacher_forced_loss(model, conditioner, moved)
                    loss = loss / args.grad_accum
                scaler.scale(loss).backward()
                if (micro + 1) % args.grad_accum and (micro + 1) < len(loader):
                    continue
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(conditioner.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                val_loss = evaluate(model, conditioner, val)
                peak = round(torch.cuda.max_memory_allocated() / 2**30, 3) if device.type == 'cuda' else None
                print({"step": step, "train": metrics, "val_loss": val_loss, "gpu_peak_gb": peak}, flush=True)
                state = {"key": key, "step": step, "best_val": min(best, val_loss),
                         "conditioner": conditioner.state_dict(), "optimizer": optimizer.state_dict(),
                         "latent_dim": latent_dim, "hidden_size": int(model.config.hidden_size),
                         "resources_at_start": resources, "max_length": args.max_length}
                atomic_save(state, last)
                if val_loss < best:
                    best = val_loss
                    atomic_save(state, best_path)
                if step >= args.steps:
                    break
            else:
                continue
    except torch.cuda.OutOfMemoryError as error:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "oom.json").write_text(json.dumps({"error": str(error), "resources": resources,
                                                    "steps_requested": args.steps}, indent=2), encoding="utf-8")
        raise RuntimeError("Actual allocation failed with resource caps disabled; see oom.json. "
                           "Restart on --device cpu to resume from the last saved checkpoint.") from error


if __name__ == "__main__":
    main()
