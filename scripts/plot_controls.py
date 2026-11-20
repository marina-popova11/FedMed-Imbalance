import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

os.makedirs("results/figures", exist_ok=True)
BASES = ("runs", "results/runs_light")
SEEDS = [0, 1, 3, 4]
METHODS = {
    "FedAvg": "fedavg_S3_k5_s{s}",
    "anti": "adaptive_S3_k5_s{s}_anti_mu0_0001",
    "FedProx 1e-4": "fedprox_S3_k5_s{s}_m0_0001",
    "matched": "adaptive_S3_k5_s{s}_matched_mu0_0001",
    "size": "adaptive_S3_k5_s{s}_size_mu0_0001",
}


def find(run, name):
    for b in BASES:
        p = f"{b}/{run}/{name}"
        if os.path.exists(p):
            return p
    return None


rows = []
for m, t in METHODS.items():
    for s in SEEDS:
        run = t.format(s=s)
        fj, fc = find(run, "final.json"), find(run, "clients.csv")
        if not fj or not fc:
            print("нет данных:", run)
            continue
        c = pd.read_csv(fc)
        sizes = c.groupby("client").n.first()
        dom = sizes.idxmax()
        rows.append({"method": m, "seed": s,
                     "test_auc": json.load(open(fj))["test_auc"],
                     "mu_dom": c.loc[c.client == dom, "mu"].mean(),
                     "share_dom": sizes.max() / sizes.sum()})
df = pd.DataFrame(rows)
order = list(METHODS)
print(df.groupby("method").agg(test_auc=("test_auc", "mean"), mu_dom=("mu_dom", "mean"),
                               share_dom=("share_dom", "mean")).loc[order].round(6))

colors = ["tab:gray", "tab:orange", "tab:blue", "tab:green", "tab:red"]
fig, ax = plt.subplots(figsize=(6.5, 3.6))
for i, m in enumerate(order):
    g = df[df.method == m]
    ax.bar(i, g.test_auc.mean(), color=colors[i], alpha=0.6)
    ax.scatter([i] * len(g), g.test_auc, color="k", s=14, zorder=3)
ax.set_xticks(range(len(order)))
ax.set_xticklabels(order, rotation=15)
ax.set_ylim(df.test_auc.min() - 0.01, df.test_auc.max() + 0.005)
ax.set_ylabel("test AUC")
ax.set_title("S3, k=5: разбиения seed 0, 1, 3, 4")
plt.tight_layout()
plt.savefig("results/figures/controls_bars.png", dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(6.5, 3.6))
for s in SEEDS:
    g = df[df.seed == s].sort_values("mu_dom")
    ax.plot(g.mu_dom, g.test_auc, color="gray", alpha=0.4, lw=1)
mean = df.groupby("method").agg(auc=("test_auc", "mean"), mu=("mu_dom", "mean")).sort_values("mu")
ax.plot(mean.mu, mean.auc, "o-", color="tab:red")
for m, r in mean.iterrows():
    ax.annotate(m, (r.mu, r.auc), textcoords="offset points", xytext=(4, 5), fontsize=8)
ax.set_xscale("symlog", linthresh=1e-5)
ax.set_xlabel("μ на самом крупном клиенте")
ax.set_ylabel("test AUC")
plt.tight_layout()
plt.savefig("results/figures/dose_response.png", dpi=150)
plt.close()
print("готово")