import subprocess
import sys

queue = sys.argv[1]
for line in open(queue, encoding="utf-8"):
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    print(">>", line, flush=True)
    r = subprocess.run([sys.executable, "-m"] + line.split())
    if r.returncode != 0:
        print("!! запуск завершился с ошибкой:", line, flush=True)