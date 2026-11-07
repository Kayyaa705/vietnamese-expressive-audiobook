import os
import shutil

p = r"E:\KLTN\AB\Output"
print("Exists:", os.path.exists(p))
print("Is file:", os.path.isfile(p))
print("Is dir:", os.path.isdir(p))

if os.path.isfile(p):
    os.remove(p)
    print("Removed file E:/KLTN/AB/Output")

os.makedirs(p, exist_ok=True)
os.makedirs(os.path.join(p, "checkpoints"), exist_ok=True)
os.makedirs(os.path.join(p, "audio_outputs_168"), exist_ok=True)
print("Created directory structure for E:/KLTN/AB/Output")

# Copy all files from E:/KLTN/Output to E:/KLTN/AB/Output
src = r"E:\KLTN\Output"
for root, dirs, files in os.walk(src):
    rel = os.path.relpath(root, src)
    target_dir = os.path.join(p, rel)
    os.makedirs(target_dir, exist_ok=True)
    for f in files:
        src_file = os.path.join(root, f)
        target_file = os.path.join(target_dir, f)
        shutil.copy2(src_file, target_file)

print("Synchronized all items:")
for root, dirs, files in os.walk(p):
    print(root, len(files), "files")
