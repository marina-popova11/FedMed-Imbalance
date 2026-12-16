import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.partition import LABEL_NAMES

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 11
RUNS = {
    "√n-веса": f"fedavg_S3_k5_s{seed}_aggp0_5",
    "size": f"adaptive_S3_k5_s{seed}_size_mu0_0001",
    "комбинация": f"adaptive_S3_k5_s{seed}_size_mu0_0001_aggp0_5",
}


def path(run, name):
    for b in ("runs", "results/runs_light"):
        p = f"{b}/{run}/{name}"
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"{run}/{name}")


st = pd.read_csv(f"results/tables/partition_stats/S3_k5_s{seed}.csv")
n = st.n.values.astype(float)
w_n, w_s = n / n.sum(), np.sqrt(n) / np.sqrt(n).sum()
pos = np.stack([st[l].values * n for l in LABEL_NAMES], axis=1)     # клиенты x метки
share = pos / pos.sum(axis=0)                                        # доля положительных у клиента
holder = share.argmax(axis=0)

auc = {m: np.array(json.load(open(path(r, "final.json")))["test_auc_per_label"]) for m, r in RUNS.items()}
tab = pd.DataFrame({
    "метка": LABEL_NAMES, "√n": auc["√n-веса"], "size": auc["size"], "комбинация": auc["комбинация"],
    "комб−√n": auc["комбинация"] - auc["√n-веса"], "держатель": holder,
    "доля у держателя": share.max(axis=0), "вес (n)": w_n[holder], "вес (√n)": w_s[holder]})
print(f"=== seed {seed}: клиенты ===")
print(st[["client", "n", "no_finding", "jsd"]].round(3).to_string(index=False))
print("\n=== AUC по меткам ===")
print(tab.round(3).to_string(index=False))
print("\nсредний Δ комбинация − √n по 14 меткам:", tab["комб−√n"].mean().round(4))

fig, ax = plt.subplots(figsize=(5.5, 3.6))
for m, r in RUNS.items():
    d = pd.read_csv(path(r, "rounds.csv"))
    ax.plot(d["round"], d["val_auc"], "o-", ms=3, label=m)
ax.set_xlabel("раунд")
ax.set_ylabel("val AUC")
ax.set_title(f"S3, k=5, seed {seed}")
ax.legend()
plt.tight_layout()
plt.savefig(f"results/figures/diagnose_seed{seed}.png", dpi=150)