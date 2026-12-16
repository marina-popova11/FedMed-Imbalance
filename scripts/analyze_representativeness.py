import numpy as np
import pandas as pd
from scipy import stats

runs = pd.read_csv("results/tables/all_runs.csv")
runs["tag"] = runs["tag"].fillna("")


def auc(method, tag, s):
    q = runs[(runs.method == method) & (runs.tag == tag) & (runs.scenario == "S3")
             & (runs.k == 5) & (runs.seed == s)]
    return q.test_auc.iloc[0] if len(q) else np.nan


rows = []
for s in range(13):
    st = pd.read_csv(f"results/tables/partition_stats/S3_k5_s{s}.csv")
    n = st.n.values.astype(float)
    path = n * (1 - st.no_finding.values)          # число снимков с патологиями у клиента
    dom = n.argmax()
    rows.append({
        "seed": s,
        "share_data": n[dom] / n.sum(),
        "share_path": path[dom] / path.sum(),
        "R": (path[dom] / path.sum()) / (n[dom] / n.sum()),
        "fedavg": auc("fedavg", "", s), "fedprox": auc("fedprox", "_m0_0001", s),
        "aggp": auc("fedavg", "_aggp0_5", s), "size": auc("adaptive", "_size_mu0_0001", s),
        "combo": auc("adaptive", "_size_mu0_0001_aggp0_5", s)})
t = pd.DataFrame(rows)
t["combo-aggp"] = t.combo - t.aggp
t["combo-size"] = t.combo - t["size"]
t["size-fedavg"] = t["size"] - t.fedavg
t["aggp-fedavg"] = t.aggp - t.fedavg
t["size-aggp"] = t["size"] - t.aggp
print(t.round(3).to_string(index=False))

print()
for col in ["fedavg", "aggp", "size", "combo", "combo-aggp", "size-aggp", "size-fedavg", "aggp-fedavg"]:
    d = t.dropna(subset=[col])
    r, p = stats.pearsonr(d.R, d[col])
    rs, ps = stats.spearmanr(d.R, d[col])
    print(f"R vs {col:12s}: r={r:+.2f} (p={p:.3f}), Спирмен {rs:+.2f} (p={ps:.3f}), n={len(d)}")