import glob
import json
import os
import re

import numpy as np
import pandas as pd

pat = re.compile(r"^(?P<method>.+?)_(?P<scenario>S\d)_k(?P<k>\d+)_s(?P<seed>\d+)(?P<tag>.*)$")
pat_c = re.compile(r"^central_\w+?_s(?P<seed>\d+)$")

# 5 самых редких меток по частоте в train
share = pd.read_csv("results/tables/label_freq.csv")["share"].values
rare_idx = np.argsort(share)[:5]

rows = []
for d in sorted(glob.glob("runs/*")):
    name = os.path.basename(d)
    if name.endswith("_debug") or not os.path.exists(f"{d}/final.json"):
        continue
    mt = pat.match(name)
    mc = pat_c.match(name)
    if mt:
        info = mt.groupdict()
    elif mc:
        info = {"method": "central", "scenario": "-", "k": 1, "seed": mc["seed"], "tag": ""}
    else:
        continue
    f = json.load(open(f"{d}/final.json"))
    per = f.get("test_auc_per_label")
    rare = float(np.nanmean([per[i] for i in rare_idx])) if per else None
    rows.append({"run": name, **info,
                 "val_auc": f.get("val_auc"), "test_auc": f.get("test_auc"),
                 "rare_auc": rare, "test_ap": f.get("test_ap"),
                 "best_round": f.get("best_round", f.get("best_epoch")),
                 "rounds_run": f.get("rounds_run"),
                 "time_min": round(f.get("total_time_sec", 0) / 60, 1)})

df = pd.DataFrame(rows).sort_values(["scenario", "k", "method", "seed"])
os.makedirs("results/tables", exist_ok=True)
df.to_csv("results/tables/all_runs.csv", index=False)
print(df.round(4).to_string(index=False))