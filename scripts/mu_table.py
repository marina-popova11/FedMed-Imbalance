import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--scenario", required=True)
p.add_argument("--k", type=int, required=True)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

share = pd.read_csv("results/tables/label_freq.csv")["share"].values
rare_idx = np.argsort(share)[:5]

rows = []
for d in sorted(glob.glob(f"runs/*_{a.scenario}_k{a.k}_s{a.seed}")):
    name = os.path.basename(d).split("_")[0]
    if not (os.path.exists(f"{d}/final.json") and os.path.exists(f"{d}/rounds.csv")):
        continue
    f = json.load(open(f"{d}/final.json"))
    r = pd.read_csv(f"{d}/rounds.csv")
    per = f["test_auc_per_label"]
    rows.append({"method": name, "val_auc": f["val_auc"], "test_auc": f["test_auc"],
                 "rare_auc": float(np.nanmean([per[i] for i in rare_idx])),
                 "best_round": f["best_round"], "mean_drift": float(r.mean_drift.mean())})
print(pd.DataFrame(rows).round(4).to_string(index=False))