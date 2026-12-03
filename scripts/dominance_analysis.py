import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.partition import load_partition

df = pd.read_csv("results/tables/all_runs.csv")
df["tag"] = df["tag"].fillna("")


def pick(sc, k, s, kind):
    q = df[(df.scenario == sc) & (df.k == k) & (df.seed == s)]
    if kind == "fedavg":
        q = q[(q.method == "fedavg") & (q.tag == "")]
    elif kind == "fedavg_agg":
        q = q[(q.method == "fedavg") & (q.tag.str.startswith("_aggp"))]
    elif kind == "fedprox":
        q = q[(q.method == "fedprox") & (q.tag == "_m0_0001")]
    else:
        q = q[(q.method == "adaptive") & (q.tag == "_size_mu0_0001")]
    return q.test_auc.iloc[0] if len(q) else np.nan

rows = []
for sc, k in [("S3", 5)]: # , ("S2", 10)
    for s in [0, 1, 2, 3, 4, 5, 6, 7, 8]:
        sizes = [len(c) for c in load_partition(f"data/partitions/{sc}_k{k}_s{s}.npz")]
        fa, fp, sz = (pick(sc, k, s, x) for x in ("fedavg_agg", "fedprox", "size"))
        rows.append({"arena": f"{sc} k{k}", "seed": s, "share": max(sizes) / sum(sizes),
                     "fedavg_agg": fa, "fedprox": fp, "size": sz,
                     "fedprox-fedavg_agg": fp - fa, "size-fedprox": sz - fp, "size-fedavg_agg": sz - fa})
t = pd.DataFrame(rows)
print(t.round(4).to_string(index=False))

# S3 seed 2 участвовал в подборе, поэтому из корреляций исключаем
ok = t[~((t.arena == "S3 k5") & (t.seed == 2))].dropna(subset=["size-fedprox"])
for col in ["fedprox-fedavg_agg", "size-fedprox", "size-fedavg_agg"]:
    print(f"корреляция доли крупнейшего клиента и {col}: {np.corrcoef(ok.share, ok[col])[0, 1]:.2f}")

fig, ax = plt.subplots(figsize=(6, 3.6))
ax.scatter(ok.share, ok["size-fedprox"], label="size − FedProx")
ax.scatter(ok.share, ok["size-fedavg_agg"], label="size − FedAvg_agg", marker="s")
ax.axhline(0, color="k", lw=0.5)
ax.set_xlabel("доля самого крупного клиента")
ax.set_ylabel("Δ test AUC")
ax.legend()
plt.tight_layout()
plt.savefig("results/figures/dominance_effect.png", dpi=150)