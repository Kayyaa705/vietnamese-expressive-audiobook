import importlib.util
import subprocess
import sys
import tempfile
from importlib.metadata import version as installed_version, PackageNotFoundError
from packaging.requirements import Requirement
from packaging.version import Version

if "INSTALL_MISSING" not in globals():
    raise RuntimeError("Chạy cell 1 (cấu hình) trước rồi chạy lại cell 2.")
print("Kernel:", sys.executable)
print("Python:", sys.version.split()[0])

# Kiểm tra cả phiên bản với cấu hình mềm dẻo hơn (transformers>=4.40.0)
REQUIRED = {
    "numpy": "numpy", "pandas": "pandas", "scipy": "scipy",
    "sklearn": "scikit-learn", "matplotlib": "matplotlib", "soundfile": "soundfile",
    "librosa": "librosa>=0.10.2", "tqdm": "tqdm", "transformers": "transformers>=4.40.0",
    "jiwer": "jiwer", "ipywidgets": "ipywidgets",
}
if ENABLE_ECAPA:
    REQUIRED["speechbrain"] = "speechbrain>=1.0"
    if importlib.util.find_spec("torchaudio") is None:
        REQUIRED["torchaudio"] = "torchaudio"
if ENABLE_ASR:
    REQUIRED["faster_whisper"] = "faster-whisper"
if ENABLE_MCD:
    REQUIRED.update({"pysptk": "pysptk", "pyworld": "pyworld"})

if importlib.util.find_spec("torch") is None:
    raise RuntimeError(
        "Kernel chưa có PyTorch. Cài torch theo pytorch.org/get-started/locally/, "
        "chọn CPU/CUDA theo máy, rồi Restart Kernel."
    )
import torch
torch_pin = "torch==" + installed_version("torch")
torch_release = Version(installed_version("torch")).base_version
audio_release = {"2.0.0": "2.0.1", "2.0.1": "2.0.2"}.get(torch_release, torch_release)

print("PyTorch:", torch.__version__, "| CUDA build:", torch.version.cuda)

def dependency_problems():
    problems = {}
    for module, spec in REQUIRED.items():
        requirement = Requirement(spec)
        try:
            current = installed_version(requirement.name)
        except PackageNotFoundError:
            current = None
        if importlib.util.find_spec(module) is None or current is None:
            problems[module] = (spec, "chưa cài")
        elif not requirement.specifier.contains(current, prereleases=True):
            problems[module] = (spec, "đang có " + current)
    return problems

problems = dependency_problems()
if problems:
    print("Cần cài/điều chỉnh:")
    for spec, reason in problems.values():
        print(" -", spec, "(" + reason + ")")
    if not INSTALL_MISSING:
        print("LƯU Ý: Đổi INSTALL_MISSING=True nếu muốn tự động cài các gói còn thiếu.")
    else:
        # Khóa PyTorch đang hoạt động trong mọi lệnh pip để tránh ghi đè CUDA build.
        with tempfile.TemporaryDirectory(prefix="emovoice-deps-") as temporary_dir:
            constraints = Path(temporary_dir) / "constraints.txt"
            pins = [torch_pin]
            if importlib.util.find_spec("torchaudio") is not None and "torchaudio" not in problems:
                pins.append("torchaudio==" + installed_version("torchaudio"))
            constraints.write_text("\n".join(pins) + "\n", encoding="utf-8")
            pip_command = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                           "--constraint", str(constraints)]
            if "torchaudio" in problems:
                build = "cu" + torch.version.cuda.replace(".", "") if torch.version.cuda else "cpu"
                audio_pkg = "torchaudio==" + audio_release
                audio_command = pip_command + [audio_pkg]
                if sys.platform != "darwin":
                    audio_command += ["--index-url", "https://download.pytorch.org/whl/" + build]
                print("Cài TorchAudio cho build", build, flush=True)
                try:
                    subprocess.check_call(audio_command)
                except Exception as e:
                    print("Cài đặt torchaudio với index URL thất bại, thử cài từ PyPI chuẩn...", e)
                    subprocess.check_call(pip_command + ["torchaudio"])
                importlib.invalidate_caches()
            remaining = [spec for module, (spec, _) in problems.items() if module != "torchaudio"]
            if remaining:
                subprocess.check_call(pip_command + remaining)
        importlib.invalidate_caches()

# Kiểm tra khả năng import thư viện
checks = ["import " + module for module in REQUIRED if module not in ("torchaudio",)]
if importlib.util.find_spec("torchaudio") is not None:
    checks.append("import torchaudio")
checks += ["from transformers import ClapModel, AutoProcessor"]
if importlib.util.find_spec("vieneu") is not None:
    checks.append("from vieneu import Vieneu")
else:
    print("CHÚ Ý: Chưa tìm thấy 'vieneu' trong kernel. Nếu dùng VieNeu local, hãy thêm đường dẫn trước Cell 18.")
if ENABLE_ECAPA and importlib.util.find_spec("speechbrain") is not None:
    checks.append("from speechbrain.inference.speaker import EncoderClassifier")

print("Kiểm tra import thư viện cơ bản...", flush=True)
try:
    subprocess.check_call([sys.executable, "-c", "; ".join(checks)])
    print("Thư viện cơ bản hợp lệ. Có thể tiếp tục chạy Cell 03.")
except Exception as err:
    print("Cảnh báo kiểm tra import:", err)
