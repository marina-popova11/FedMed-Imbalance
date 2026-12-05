import numpy as np
import pandas as pd

runs = pd.read_csv("results/tables/all_runs.csv")
runs["tag"] = runs["tag"].fillna("")

def get(method, tag, s):
    q = runs[(runs.method == method) & (runs.tag == tag) & (runs.scenario == "S3")
             & (runs.k == 5) & (runs.seed == s)]
    return q.test_auc.iloc[0] if len(q) else np.nan

rows = []
for s in range(13):
    st = pd.read_csv(f"results/tables/partition_stats/S3_k5_s{s}.csv")
    n = st.n.values.astype(float)
    w, ws = n / n.sum(), np.sqrt(n) / np.sqrt(n).sum()
    small = n.argmin()
    rows.append({"seed": s, "share_dom": w.max(), "share_dom_sqrt": ws.max(),
                 "n_min": n.min(), "w_sqrt_small": ws[n < 2000].sum(),
                 "mean_jsd": st.jsd.mean(), "jsd_small": st.jsd.iloc[small],
                 "nofind_small": st.no_finding.iloc[small],
                 "aggp": get("fedavg", "_aggp0_5", s), "size": get("adaptive", "_size_mu0_0001", s),
                 "combo": get("adaptive", "_size_mu0_0001_aggp0_5", s)})
t = pd.DataFrame(rows)
t["combo-aggp"] = t.combo - t.aggp
print(t.round(4).to_string(index=False))

for col in ["share_dom", "share_dom_sqrt", "n_min", "w_sqrt_small", "mean_jsd", "jsd_small", "nofind_small"]:
    a = t.dropna(subset=["aggp"])
    b = t.dropna(subset=["combo-aggp"])
    print(f"{col:15s} vs качество √n: {np.corrcoef(a[col], a.aggp)[0, 1]:+.2f}   "
          f"vs combo−aggp: {np.corrcoef(b[col], b['combo-aggp'])[0, 1]:+.2f}")