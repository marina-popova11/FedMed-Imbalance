import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df = pd.read_csv("results/tables/all_runs.csv")
df["tag"] = df["tag"].fillna("")
M = {"size": ("adaptive", "_size_mu0_0001"), "√n-веса": ("fedavg", "_aggp0_5"),
     "комбинация": ("adaptive", "_size_mu0_0001_aggp0_5")}
COL = {"size": "tab:red", "√n-веса": "tab:green", "комбинация": "tab:blue"}
DESIGN, FRESH = [0, 1, 3, 4, 5, 6, 7, 8], [9, 10, 11, 12]


def val(m, s):
    meth, tag = M[m]
    q = df[(df.method == meth) & (df.tag == tag) & (df.scenario == "S3") & (df.k == 5) & (df.seed == s)]
    return q.test_auc.iloc[0] if len(q) else np.nan


# рисунок 1: качество каждого метода на каждом разбиении
order = sorted(DESIGN + FRESH, key=lambda s: val("size", s))
fig, ax = plt.subplots(figsize=(8, 3.8))
for m in M:
    ax.plot(range(len(order)), [val(m, s) for s in order], "o-", color=COL[m], label=m)
ax.set_xticks(range(len(order)))
ax.set_xticklabels([f"{s}*" if s in FRESH else str(s) for s in order])
ax.set_xlabel("разбиение (seed; * — новые, не участвовавшие в разработке)")
ax.set_ylabel("test AUC")
ax.legend()
plt.tight_layout()
plt.savefig("results/figures/final_per_partition.png", dpi=150)
plt.close()

# рисунок 2: парные разности, старые и новые разбиения отдельно
pairs = [("комбинация", "size"), ("комбинация", "√n-веса"), ("size", "√n-веса")]
fig, ax = plt.subplots(figsize=(7, 3.8))
for j, (a, b) in enumerate(pairs):
    for grp, col, dx in [(DESIGN, "gray", -0.12), (FRESH, "tab:red", 0.12)]:
        d = np.array([val(a, s) - val(b, s) for s in grp])
        d = d[~np.isnan(d)]
        ax.scatter([j + dx] * len(d), d, color=col, s=16)
        ax.hlines(d.mean(), j + dx - 0.1, j + dx + 0.1, color=col, lw=2)
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(range(len(pairs)))
ax.set_xticklabels([f"{a}\n− {b}" for a, b in pairs])
ax.set_ylabel("Δ test AUC")
ax.scatter([], [], color="gray", label="разбиения 0-8 (разработка)")
ax.scatter([], [], color="tab:red", label="разбиения 9-12 (новые)")
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig("results/figures/final_paired_fresh_vs_design.png", dpi=150)
plt.close()