# fedavg

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.partition import LABEL_NAMES

def load(*runs):
    return np.mean([json.load(open(f"runs/{r}/final.json"))["test_auc_per_label"]
                    for r in runs], axis=0)


central = load("baseline_S0_k0_s0", "baseline_S0_k0_s1", "baseline_S0_k0_s2")
cols = {
    "S0 (5 раундов)": load("fedavg_S0_k5_s0m0"),
    "S2 k5": load("fedavg_S2_k5_s0tag_lrA", "fedavg_S2_k5_s0ts1_ts1", "fedavg_S2_k5_s0ts2_ts2"),
    "S2 k10": load("fedavg_S2_k10_s0"),
    "S3 k5": load("fedavg_S3_k5_s0"),
}
tab = pd.DataFrame({"central": central, **cols}, index=LABEL_NAMES)
delta = tab[list(cols)].sub(tab["central"], axis=0)
print(tab.round(3).to_string())
print()
print(delta.round(3).to_string())
tab.to_csv("results/tables/per_label_auc.csv")
delta.to_csv("results/tables/per_label_delta.csv")

delta.plot.bar(figsize=(12, 4))
plt.axhline(0, color="k", lw=0.5)
plt.ylabel("ΔAUC относительно центрального")
plt.tight_layout()
plt.savefig("results/figures/per_label_delta.png", dpi=150)