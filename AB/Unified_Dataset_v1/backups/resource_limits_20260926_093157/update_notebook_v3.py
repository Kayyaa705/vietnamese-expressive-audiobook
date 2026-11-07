"""Rebuild run_local.ipynb as a QC-first v3 pilot, preserving the V2 backup."""

from __future__ import annotations

import ast
import json
import os
import tempfile
import textwrap
from pathlib import Path

import nbformat
from patch_cell19_audio import fix_gallery_source

from notebook_v3_sources import (CELL05, CELL13, CELL13A, CELL14, CELL15,
                                 CELL16, CELL17, CELL18_HEAD, CELL18_TAIL,
                                 CELL23, CELL26)


AB = Path(__file__).resolve().parent.parent
BACKUP = AB / "run_local.before_v3_20260926.ipynb"
TARGET = AB / "run_local.ipynb"


def source(cell):
    return "".join(cell["source"])


def put(cell, value):
    cell["source"] = value.splitlines(keepends=True)


def replace_once(value, old, new):
    if value.count(old) != 1:
        raise ValueError(f"Expected exactly one occurrence of {old!r}: {value.count(old)}")
    return value.replace(old, new, 1)


def add_bulk_clap_cache(value: str) -> str:
    """Reuse the validated aligned V2 bundle without opening 29k tiny NPYs."""
    start = value.index('for row in tqdm(df_selected.to_dict("records"), desc="CLAP + cache theo sample_id"):')
    end = value.index('if not feature_vectors:', start)
    loop = value[start:end]
    bulk = '''legacy_bundle = LEGACY_OUTPUT_DIR / "features_aligned.npz"
legacy_metadata = LEGACY_OUTPUT_DIR / "metadata_selected.csv"
bulk_cache_loaded = False
if legacy_bundle.is_file() and legacy_metadata.is_file() and LEGACY_FEATURE_DIR.is_dir():
    old_signatures = pd.read_csv(legacy_metadata, usecols=["sample_id", "bytes", "mtime_ns"], dtype=str)
    old_signatures = old_signatures[["sample_id", "bytes", "mtime_ns"]]
    old_signatures = old_signatures.sort_values("sample_id").reset_index(drop=True)
    now_signatures = df_selected[["sample_id", "bytes", "mtime_ns"]].astype(str).reset_index(drop=True)
    if old_signatures.equals(now_signatures):
        with np.load(legacy_bundle, allow_pickle=False) as aligned:
            ids = aligned["sample_ids"].astype(str)
            matrix = aligned["X"].astype(np.float32)
        if (matrix.shape == (len(df_selected), CLAP_DIM)
                and np.array_equal(ids, df_selected.sample_id.to_numpy(dtype=str))
                and np.isfinite(matrix).all()):
            feature_rows = df_selected.to_dict("records")
            feature_vectors = list(matrix)
            bulk_cache_loaded = True
            print(f"Đã đọc một lần gói CLAP v2: {len(matrix):,} embedding; chữ ký audio khớp.")
if not bulk_cache_loaded:
'''
    return value[:start] + bulk + textwrap.indent(loop, "    ") + value[end:]


def main():
    notebook = json.loads(BACKUP.read_text(encoding="utf-8"))
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert len(code_cells) == 26

    config = source(code_cells[0])
    replacements = [
        ('OUTPUT_DIR = BASE_DIR / "Output_full_30k_v1"', 'OUTPUT_DIR = BASE_DIR / "Output_research_v3"'),
        ('PROFILE = "full"', 'PROFILE = "pilot"'),
        ('INSTALL_MISSING = True', 'INSTALL_MISSING = False'),
        ('REP_EPOCHS = 40', 'REP_EPOCHS = 4'),
        ('MAX_DATASET_FILES = 30000', 'MAX_DATASET_FILES = None'),
        ('ALLOW_CPU_FULL_TRAIN = True', 'ALLOW_CPU_FULL_TRAIN = False'),
        ('STUDY_VERSION = "emovoice-native-segment-ordinal-v2"', 'STUDY_VERSION = "emovoice-frozen-conditioner-v3"'),
        ('OUTPUT_DIR = BASE_DIR / "Output_research_v2"', 'OUTPUT_DIR = BASE_DIR / "Output_research_v3"'),
        ('VARIANTS = WAVE_VARIANTS + ["native_adapter", "native_plus_dual"]',
         'VARIANTS = ["baseline", "emotion_conditioner"]'),
        ('DISPLAY_AUDIO_VARIANT = "native_plus_dual"', 'DISPLAY_AUDIO_VARIANT = "emotion_conditioner"'),
        ('BENCHMARK_VERSION = "legacy-and-controlled-168-v2"',
         'BENCHMARK_VERSION = "legacy-and-controlled-168-v3-pilot"'),
        ('ENABLE_LLM = True\nLLM_DEVICE', 'ENABLE_LLM = False  # Bật sau khi train/benchmark; tránh chiếm RAM.\nLLM_DEVICE'),
        ('ENABLE_EMOTION2VEC = True', 'ENABLE_EMOTION2VEC = False  # Proxy sau pilot; không dùng làm nhãn Việt.'),
        ('ENABLE_ECAPA = True', 'ENABLE_ECAPA = False  # Bật cho đánh giá khi có audio tham chiếu thật.'),
        ('TTS_REPO = "pnnbao-ump/VieNeu-TTS-v3-Turbo"', '''TTS_HF_REPO = "pnnbao-ump/VieNeu-TTS-v3-Turbo"
def _resolve_local_vieneu_snapshot():
    cache = Path.home() / ".cache" / "huggingface" / "hub" / "models--pnnbao-ump--VieNeu-TTS-v3-Turbo" / "snapshots"
    candidates = []
    if cache.is_dir():
        for snapshot in cache.iterdir():
            if ((snapshot / "update" / "model.safetensors").is_file()
                    and (snapshot / "update" / "config.json").is_file()):
                candidates.append(snapshot)
    return str(max(candidates, key=lambda p: p.stat().st_mtime)) if candidates else TTS_HF_REPO
TTS_REPO = _resolve_local_vieneu_snapshot()
def _resolve_local_moss_snapshot():
    cache = Path.home() / ".cache" / "huggingface" / "hub" / "models--OpenMOSS-Team--MOSS-Audio-Tokenizer-Nano" / "snapshots"
    candidates = []
    if cache.is_dir():
        for snapshot in cache.iterdir():
            if (snapshot / "model.safetensors").is_file() and (snapshot / "config.json").is_file():
                candidates.append(snapshot)
    return str(max(candidates, key=lambda p: p.stat().st_mtime)) if candidates else "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano"
MOSS_TOKENIZER = _resolve_local_moss_snapshot()'''),
        ('TTS_KWARGS = {"mode": "v3turbo", "backbone_repo": TTS_REPO, "max_batch_size": 1}',
         'TTS_KWARGS = {"mode": "v3turbo", "backend": "pytorch", "device": "cuda", "backbone_repo": TTS_REPO, "moss_tokenizer": MOSS_TOKENIZER, "max_batch_size": 1}'),
    ]
    for old, new in replacements:
        config = replace_once(config, old, new)
    # First legacy declarations remain for historical compatibility, but the
    # final v3 declarations above are the only values used by subsequent cells.
    config = config[:config.index('print("RESEARCH V2:')]
    config += '''PREPARED_MANIFEST = BASE_DIR / "Unified_Dataset_v1" / "manifest_prepared.csv"
PREPROCESS_REPORT_PATH = BASE_DIR / "Unified_Dataset_v1" / "preprocess_report.json"
LEGACY_OUTPUT_DIR = BASE_DIR / "Output_research_v2"
CLAP_CACHE_STUDY = "emovoice-native-segment-ordinal-v2"
RUN_CODEC_PILOT_PREP = True
RUN_CONDITIONER_PILOT = True
CONDITIONER_PILOT_STEPS = 10
RUN_LISTENING_PILOT = True
PILOT_ACCEPTED = False  # Chỉ đổi thành True sau khi nghe neutral/happy/sad cùng giọng.
print("RESEARCH V3 pilot:", OUTPUT_DIR)
print("Dữ liệu từ manifest_prepared.csv; không huấn luyện full hoặc đối kháng tự động.")
'''
    put(code_cells[0], config)

    setup = 'import sys\n' + source(code_cells[2])
    setup = replace_once(setup, 'DEVICE = torch.device(', '''# Nhường CPU cho các ứng dụng khác trước khi nạp model.
try:
    import psutil
    if os.name == "nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
except ImportError:
    psutil = None
torch.set_num_threads(2)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass
if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(0.8)

def resource_preflight(min_ram_gb=8.0, min_vram_gb=3.0):
    if psutil is not None:
        free_ram = psutil.virtual_memory().available / 2**30
        if free_ram < min_ram_gb:
            raise RuntimeError(f"RAM rảnh {free_ram:.2f} GB < {min_ram_gb} GB; đóng bớt ứng dụng trước khi tải model/train.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA chưa hoạt động; pilot/full không tự chạy bằng CPU.")
    free_gpu, _ = torch.cuda.mem_get_info()
    if free_gpu / 2**30 < min_vram_gb:
        raise RuntimeError(f"VRAM rảnh {free_gpu/2**30:.2f} GB < {min_vram_gb} GB; giải phóng GPU trước pilot.")

DEVICE = torch.device(''')
    put(code_cells[2], setup)

    put(code_cells[4], CELL05)

    clap = source(code_cells[5])
    clap = replace_once(clap, 'require_training_device()\nfrom transformers',
                        '''# CLAP chỉ đọc cache audio và mã hóa 7 prompt; dùng CPU để nhường VRAM cho kernel/ứng dụng khác.
if psutil is not None and psutil.virtual_memory().available < 4 * 2**30:
    raise RuntimeError("Cell 06 cần tối thiểu 4 GiB RAM trống để nạp CLAP trên CPU.")
from transformers''')
    clap = replace_once(clap, 'clap = FrozenCLAP(CLAP_SOURCE, DEVICE)',
                        'clap = FrozenCLAP(CLAP_SOURCE, torch.device("cpu"))')
    clap = replace_once(clap, '"study":STUDY_VERSION})', '"study":CLAP_CACHE_STUDY})')
    clap = replace_once(clap, 'FEATURE_DIR.mkdir(parents=True, exist_ok=True)',
                        'FEATURE_DIR.mkdir(parents=True, exist_ok=True)\n'
                        'LEGACY_FEATURE_DIR = LEGACY_OUTPUT_DIR / "cache" / ("clap_" + CLAP_KEY)')
    put(code_cells[5], clap)

    extract = source(code_cells[6])
    extract = replace_once(extract,
        '''        if cache.exists():
            vector = np.load(cache, allow_pickle=False)
        else:
            vector = clap.audio([row["path"]])[0].numpy()
            np.save(cache, vector, allow_pickle=False)''',
        '''        source_cache = cache if cache.exists() else LEGACY_FEATURE_DIR / (key + ".npy")
        if source_cache.exists():
            vector = np.load(source_cache, allow_pickle=False)
        else:
            vector = clap.audio([row["path"]])[0].numpy()
            np.save(cache, vector, allow_pickle=False)''')
    extract = add_bulk_clap_cache(extract)
    put(code_cells[6], extract)

    vib = source(code_cells[8])
    vib = replace_once(vib, 'require_training_device()\ndef representation_validation',
                       'resource_preflight(min_ram_gb=5.0, min_vram_gb=1.0)\nrequire_training_device()\ndef representation_validation')
    vib = replace_once(vib, 'latent_prompt_features=encode_latents(prompt_features)',
                       '''latent_prompt_features=encode_latents(prompt_features)
np.savez_compressed(OUTPUT_DIR / "vib_latents_for_codec.npz",
                    sample_ids=df_features.sample_id.to_numpy(dtype=str),
                    latents=latent_features.astype(np.float32),
                    prompt_latents=latent_prompt_features.astype(np.float32))''')
    put(code_cells[8], vib)

    put(code_cells[12], CELL13)
    put(code_cells[13], CELL14)
    put(code_cells[14], CELL15)
    put(code_cells[15], CELL16)
    put(code_cells[16], CELL17)

    old_inference = source(code_cells[17])
    start = old_inference.index('def load_intensity_calibration():')
    end = old_inference.index('def synthesize_emotional(')
    put(code_cells[17], CELL18_HEAD + old_inference[start:end] + CELL18_TAIL)

    benchmark = source(code_cells[18])
    benchmark = replace_once(benchmark,
        '# Nạp và khởi động model trước khi đo benchmark.',
        '''# Chỉ mở đủ 168 sau khi người nghe đã xác nhận pilot đạt G3.
if not PILOT_ACCEPTED:
    raise RuntimeError("Pilot chưa được xác nhận. Nghe 3 WAV ở Cell 18, rồi đặt PILOT_ACCEPTED=True trong Cell 01 và chạy lại Cell 01/19.")

# Nạp và khởi động model trước khi đo benchmark.''')
    benchmark = benchmark.replace("show_all_168_audio('baseline') hoặc show_all_168_audio('vib')",
                                  "show_all_168_audio('baseline') hoặc show_all_168_audio('emotion_conditioner')")
    put(code_cells[18], fix_gallery_source(benchmark))
    put(code_cells[22], CELL23)
    put(code_cells[25], CELL26)

    # Add one bounded Arrow loader check immediately after Cell 13.
    index_13 = notebook["cells"].index(code_cells[12])
    notebook["cells"][index_13+1:index_13+1] = [
        {"cell_type": "markdown", "id": "v3-vietnamese-anchor-heading", "metadata": {},
         "source": ["## Cell 13A — Kiểm tra dữ liệu tiếng Việt theo shard\n"]},
        {"cell_type": "code", "execution_count": None, "id": "v3-vietnamese-anchor-code",
         "metadata": {}, "outputs": [], "source": CELL13A.splitlines(keepends=True)},
    ]
    headings = {
        4: "## Cell 04 — Parser nhãn gốc để đối chiếu (không quét lại khi chạy v3)\n",
        5: "## Cell 05 — Đọc manifest sau QC và tách English emotion / Vietnamese anchor\n",
        13: "## Cell 13 — Chuẩn bị codec text/audio cho pilot\n",
        14: "## Cell 14 — Emotion Conditioner tại semantic embeddings\n",
        15: "## Cell 15 — Speaker metric phụ, không dùng waveform loss\n",
        16: "## Cell 16 — Codec pilot và kiểm tra pad-frame\n",
        17: "## Cell 17 — Pilot 10 bước frozen-base conditioner\n",
        18: "## Cell 18 — Suy luận conditioner và nghe neutral/happy/sad\n",
        19: "## Cell 19 — Sinh và hiện 168 mẫu sau khi pilot được xác nhận\n",
        23: "## Cell 23 — Gói nghe mù cân bằng cho 20 người\n",
        26: "## Cell 26 — Báo cáo trạng thái v3 và giới hạn\n",
    }
    for number, heading in headings.items():
        marker = f"## Cell {number:02d}"
        matches = [c for c in notebook["cells"] if c["cell_type"] == "markdown"
                   and source(c).startswith(marker + " ")]
        if len(matches) != 1:
            raise ValueError(f"Cannot locate heading {marker}: {len(matches)}")
        put(matches[0], heading)
    title = notebook["cells"][0]
    put(title, '''# EmoVoice v3 — dữ liệu QC, frozen VieNeu và Emotion Conditioner

Chạy Cell 01–18 theo thứ tự khi RAM/VRAM đủ. Cell 17 chỉ chạy pilot 10 bước; Cell 18 phát ba mẫu cùng câu/cùng giọng để nghe. Cell 19 chỉ sinh 168 sau khi pilot đạt và `PILOT_ACCEPTED=True`. VieNeu tiếng Việt không có nhãn cảm xúc thật. Các output v2 cũ nằm trong `run_local.before_v3_20260926.ipynb`.
''')

    # Every old output belongs to v2 code or data, and must not appear as v3 evidence.
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
            ast.parse(source(cell))
    nbformat.validate(nbformat.from_dict(notebook))
    assert len([c for c in notebook["cells"] if c["cell_type"] == "code"]) == 27
    payload = (json.dumps(notebook, ensure_ascii=False, indent=1) + "\n").encode("utf-8")
    handle, temp = tempfile.mkstemp(prefix=".run_local_v3_", suffix=".ipynb", dir=AB)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, TARGET)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)
    print(f"Updated {TARGET} ({len(notebook['cells'])} cells; {len(payload):,} bytes)")


if __name__ == "__main__":
    main()
