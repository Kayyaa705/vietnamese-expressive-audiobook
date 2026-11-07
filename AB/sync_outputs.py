import os
import shutil
from pathlib import Path

src = Path("E:/KLTN/Output")
dst = Path("E:/KLTN/AB/Output")

print("dst is dir:", dst.is_dir())
for item in src.iterdir():
    if item.is_file():
        target = dst / item.name
        shutil.copy2(str(item), str(target))
        print(f"Copied: {item.name}")
    elif item.is_dir() and item.name == "checkpoints":
        (dst / "checkpoints").mkdir(parents=True, exist_ok=True)
        for ckpt in item.iterdir():
            if ckpt.is_file():
                shutil.copy2(str(ckpt), str(dst / "checkpoints" / ckpt.name))
                print(f"Copied ckpt: {ckpt.name}")

print("Sync done!")
