import glob
import os
import shutil

KEEP = ["rounds.csv", "clients.csv", "final.json"]
for d in sorted(glob.glob("runs/*")):
    if d.endswith("_debug"):
        continue
    dst = f"results/runs_light/{os.path.basename(d)}"
    os.makedirs(dst, exist_ok=True)
    for f in KEEP:
        if os.path.exists(f"{d}/{f}"):
            shutil.copy(f"{d}/{f}", dst)
print("готово")