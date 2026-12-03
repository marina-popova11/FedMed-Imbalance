import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df = pd.read_csv("results/tables/all_runs.csv")
df["tag"] = df["tag"].fillna("")
SEEDS = [0, 1, 3, 4, 5, 6, 7, 8]
TAGS = {"fedprox": ("fedprox", "_m0_0001"),
        "matched": ("adaptive", "_matched_mu0_0001"),
        "size": ("adaptive", "_size_mu0_0001"),
        "size_aggp": ("adaptive", "_size_mu0_0001_aggp0_5"),
        "aggp": ("fedavg", "_aggp0_5")}

def val(kind, s, col="test_auc"):
    m, t = TAGS[kind]
    q = df[(df.method == m) & (df.tag == t) & (df.scenario == "S3") & (df.k == 5) & (df.seed == s)]
    return q[col].iloc[0]

pairs = [("size", "fedprox"), ("aggp", "fedprox"), ("size", "aggp"), ("aggp", "size_aggp"), ("size_aggp", "size"), ("size_aggp", "fedprox")]
fig, ax = plt.subplots(figsize=(5.5, 3.6))
for j, (a, b) in enumerate(pairs):
    d = np.array([val(a, s) - val(b, s) for s in SEEDS])
    ax.scatter([j] * len(d), d, color="k", s=14, zorder=3)
    ci = 2.365 * d.std(ddof=1) / np.sqrt(len(d))        # t(0.975), 7 степеней свободы
    ax.errorbar(j, d.mean(), yerr=ci, color="tab:red", capsize=6, lw=2)
ax.axhline(0, color="gray", lw=0.8)
ax.set_xticks(range(6))
ax.set_xticklabels(["size − FedProx", "aggp − Fedprox", "size − aggp", "aggp - size_aggp", "size_aggp - size", "size_aggp - fedprox"], rotation=10)
ax.set_ylabel("Δ test AUC (по разбиениям)")
ax.set_title("S3, k=5: 8 разбиений, среднее и 95% ДИ")
plt.tight_layout()
plt.savefig("results/figures/paired_differences.png", dpi=150)