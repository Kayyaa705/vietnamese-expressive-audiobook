"""Shared reproducible CUDA-only model stages; CPU is used for I/O, never inference."""
from __future__ import annotations
import contextlib, gc, hashlib, json, os, random, subprocess, sys, time
from pathlib import Path
_project_cache = Path(__file__).resolve().parent.parent/'_runtime_cache'
os.environ.setdefault('HF_MODULES_CACHE', str(_project_cache/'hf_modules_v4'))
os.environ.setdefault('NUMBA_CACHE_DIR', str(_project_cache/'numba'))
import numpy as np
import torch

VERSION = 'emovoice-v4.3-temporal-prosody-20260930'
EMOTIONS = ('neutral', 'happy', 'sad', 'angry', 'fear', 'disgust', 'surprise')
PROMPTS = {
    'neutral': ['A person speaking in a neutral, calm tone.', 'An even and unemotional spoken delivery.'],
    'happy': ['A person speaking happily with excitement and joy.', 'A cheerful, delighted spoken delivery.'],
    'sad': ['A person speaking sadly with sorrow.', 'A sorrowful and downhearted spoken delivery.'],
    'angry': ['A person speaking angrily with frustration.', 'A furious and irritated spoken delivery.'],
    'fear': ['A person speaking fearfully with anxiety.', 'A frightened and anxious spoken delivery.'],
    'disgust': ['A person speaking with disgust and revulsion.', 'A repulsed and disapproving spoken delivery.'],
    'surprise': ['A person speaking with surprise and astonishment.', 'An astonished and startled spoken delivery.'],
}

def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    os.replace(tmp, path)

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''): h.update(block)
    return h.hexdigest()

def key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:24]

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def require_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA chưa hoạt động trong kernel này. V4 không chuyển model sang CPU.')
    return torch.device('cuda')

def device_proof(model, name):
    require_cuda()
    wrong = [(n, str(p.device)) for n, p in model.named_parameters() if p.device.type != 'cuda']
    wrong += [(n, str(p.device)) for n, p in model.named_buffers() if p.device.type != 'cuda']
    if wrong: raise RuntimeError(f'{name}: model không ở CUDA: {wrong[:4]}')
    return {'model': name, 'device': 'cuda', 'dtypes': sorted({str(p.dtype) for p in model.parameters()}),
            'parameters': sum(p.numel() for p in model.parameters())}

def free_cuda():
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

def read_config(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def local_snapshot(repo, required, allow_download=True):
    from huggingface_hub import snapshot_download
    root = Path.home()/'.cache/huggingface/hub'/('models--' + repo.replace('/', '--'))/'snapshots'
    options = [p for p in root.glob('*') if all((p/f).is_file() for f in required)]
    if options: return max(options, key=lambda p: p.stat().st_mtime)
    return Path(snapshot_download(repo, local_files_only=not allow_download))

def model_sources(cfg):
    base = Path(cfg['tts_source'])
    moss = Path(cfg['moss_source'])
    if not base.exists(): base = local_snapshot(str(base), ['update/model.safetensors'], cfg['allow_downloads'])
    if not moss.exists(): moss = local_snapshot(str(moss), ['model.safetensors.index.json'], cfg['allow_downloads'])
    return base, moss

def load_backbone(cfg):
    """Initialize/deserialize on RAM, cast BEFORE CUDA to avoid an FP32 GPU copy.

    The SDK 3.6.4 loader ignores float16; no model forward is performed on CPU.
    """
    from vieneu._v3_turbo_engine.hub_load_v3_turbo import load_v3_turbo_checkpoint
    from transformers import AutoTokenizer
    require_cuda(); base, _ = model_sources(cfg)
    folder = base/'update' if (base/'update/model.safetensors').exists() else base
    model = load_v3_turbo_checkpoint(str(folder), device=torch.device('cpu'), dtype=torch.float32)
    model.requires_grad_(False).eval().half().to('cuda')
    if next(model.parameters()).dtype != torch.float16: raise RuntimeError('Backbone FP16 chưa được áp dụng')
    proof = device_proof(model, 'VieNeu frozen FP16')
    tokenizer = AutoTokenizer.from_pretrained(str(folder), trust_remote_code=True)
    return model, tokenizer, proof

def load_moss(cfg):
    from transformers import AutoModel
    require_cuda(); _, moss = model_sources(cfg)
    # Keep codec FP32 for reconstruction quality; stage separately from training.
    model = AutoModel.from_pretrained(str(moss), trust_remote_code=True).eval().requires_grad_(False).to('cuda')
    device_proof(model, 'MOSS codec')
    return model

def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all()}

def restore_rng(state):
    random.setstate(state['python']); np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch']); torch.cuda.set_rng_state_all(state['cuda'])

def atomic_torch(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp'); torch.save(value, tmp); os.replace(tmp, path)

def run_stage(config_path, stage, *args):
    """A child process frees its CUDA context on exit; stream progress to Jupyter."""
    command = [sys.executable, '-X', 'utf8', '-u', str(Path(__file__).with_name('v4_stage.py')),
               '--config', str(config_path), stage, *map(str, args)]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding='utf-8', errors='replace') as proc:
        try:
            for line in proc.stdout: print(line, end='', flush=True)
            code = proc.wait()
        except BaseException:
            proc.terminate(); proc.wait(); raise
    if code: raise RuntimeError(f'Stage {stage} lỗi ({code}). Xem thông báo trên; không có CPU fallback.')

def fingerprint(cfg):
    base, moss = model_sources(cfg)
    folder = base/'update' if (base/'update/model.safetensors').exists() else base
    weights = moss/'model.safetensors'
    if not weights.exists():
        index = json.loads((moss/'model.safetensors.index.json').read_text(encoding='utf-8'))
        shards = sorted(set(index['weight_map'].values()))
        codec_hash = key({s:digest(moss/s) for s in shards})
    else: codec_hash = digest(weights)
    files = {'base': folder/'model.safetensors', 'config': folder/'config.json',
             'codec_config': moss/'config.json',
             'manifest': Path(cfg['manifest'])}
    for name in ('tokenizer.json', 'tokenizer_config.json', 'speaker_encoder.onnx'):
        p = folder/name if (folder/name).exists() else base/name
        if p.exists(): files[name] = p
    clap=Path(cfg['clap_source'])
    for name in ('model.safetensors','pytorch_model.bin','config.json','preprocessor_config.json','tokenizer.json'):
        p=clap/name
        if p.exists(): files['clap_'+name]=p
    files.update({p.name: p for p in Path(__file__).parent.glob('v4_*.py')})
    return {'codec': codec_hash, **{name: digest(path) for name, path in files.items()}}

def load_pcm(row, target_sr=48000):
    """Preserve energy; prevent resampling overshoot by linear scaling, not clipping."""
    import io, soundfile as sf, soxr
    source = row['audio_path']
    if row['storage_kind'] == 'arrow':
        from audio_loader import _read_arrow_bytes
        source = io.BytesIO(_read_arrow_bytes(row['arrow_shard'], int(row['arrow_row'])))
    wav, sr = sf.read(source, dtype='float32', always_2d=True)
    wav = wav.mean(axis=1)
    if not len(wav) or not np.isfinite(wav).all(): raise ValueError('Invalid waveform')
    if sr != target_sr: wav = soxr.resample(wav, sr, target_sr).astype(np.float32)
    peak = float(np.abs(wav).max())
    scale = min(1., .999/peak) if peak else 1.
    return wav * scale, target_sr, scale
