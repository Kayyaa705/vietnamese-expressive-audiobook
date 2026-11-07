import ast
import gc
import hashlib
import inspect
import json
import math
import random
import re
import time
import unicodedata
import warnings
import platform
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import version, PackageNotFoundError
from functools import lru_cache

import numpy as np
import pandas as pd
import soundfile as sf
import librosa
import scipy.signal as ss
import scipy.stats as stats
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm
from IPython.display import display, Audio
import matplotlib.pyplot as plt

DEVICE = torch.device("cuda" if DEVICE_REQUEST == "auto" and torch.cuda.is_available()
                      else "cpu" if DEVICE_REQUEST == "auto" else DEVICE_REQUEST)
if DEVICE.type == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("Đã chọn CUDA nhưng kernel không thấy GPU CUDA.")
def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
seed_everything(SEED)
for folder in [OUTPUT_DIR, OUTPUT_DIR / "cache", OUTPUT_DIR / "checkpoints", OUTPUT_DIR / "metrics"]:
    folder.mkdir(parents=True, exist_ok=True)

def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()[:20]

def atomic_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    def clean(value):
        if isinstance(value,dict): return {str(k):clean(v) for k,v in value.items()}
        if isinstance(value,(list,tuple)): return [clean(v) for v in value]
        if isinstance(value,(float,np.floating)): return float(value) if np.isfinite(value) else None
        if isinstance(value,np.integer): return int(value)
        return value
    tmp.write_text(json.dumps(clean(obj),ensure_ascii=False,indent=2,default=str,allow_nan=False),encoding="utf-8")
    os.replace(tmp, path)

def file_signature(path):
    p = Path(path).resolve(); s = p.stat()
    return {"path": str(p), "bytes": s.st_size, "mtime_ns": s.st_mtime_ns}

def normalize_text(text):
    text = unicodedata.normalize("NFC", str(text)).lower()
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())

def log_error(stage, key, error):
    record = {"stage": stage, "key": str(key), "error": type(error).__name__, "message": str(error)[:500]}
    with (OUTPUT_DIR / "errors.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

def clear_device():
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

def freeze(model):
    model.eval()
    for p in model.parameters(): p.requires_grad_(False)
    return model

def audio_mono(path, target_sr=None, max_seconds=None):
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if max_seconds: y = y[:int(sr * max_seconds)]
    if len(y) < 128 or not np.isfinite(y).all() or float(np.max(np.abs(y))) < 1e-6:
        raise ValueError("Audio quá ngắn, rỗng hoặc chứa giá trị không hợp lệ: " + str(path))
    if target_sr and sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
        sr = target_sr
    return np.ascontiguousarray(y, dtype=np.float32), int(sr)

VERSIONS = {}
for name in ["torch", "torchaudio", "vieneu", "transformers", "librosa", "speechbrain"]:
    try: VERSIONS[name] = version(name)
    except PackageNotFoundError: VERSIONS[name] = None
MACHINE_INFO={"platform":platform.platform(),"processor":platform.processor(),"device":str(DEVICE),
              "gpu":torch.cuda.get_device_name(DEVICE) if DEVICE.type=="cuda" else None,
              "cpu_count":os.cpu_count(),"torch_threads":torch.get_num_threads()}
MACHINE_KEY=digest(MACHINE_INFO)
atomic_json(OUTPUT_DIR / "environment.json", {"versions": VERSIONS, "device": str(DEVICE), "profile": PROFILE,
           "study_version": STUDY_VERSION, "seed": SEED, "python": sys.version,"machine":MACHINE_INFO})
print("Device:", DEVICE, "|", VERSIONS)
