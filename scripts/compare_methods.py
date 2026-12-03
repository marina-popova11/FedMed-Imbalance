import numpy as np
import pandas as pd

try:
    from scipy import stats
except ImportError:
    stats = None

df = pd.read_csv("results/tables/all_runs.csv")
df["tag"] = df["tag"].fillna("")


def make_label(r):
    try:
        if r.method == "fedavg" and r.tag == "":
            return "fedavg"
        if r.method == "fedavg" and r.tag.startswith("_aggp"):
            return "fedavg_agg" + r.tag
        if r.method == "fedprox":                       # _m0_0001 -> μ = 0.0001
            mu = float(r.tag.replace("_m", "", 1).replace("_", "."))
            return f"fedprox({mu:g})"
        if r.method.startswith("adaptive"):
            return r.method + r.tag                     # adaptive_size_mu0_0001
    except (ValueError, AttributeError):
        pass
    return None


df["label"] = df.apply(make_label, axis=1)
df = df[df.label.notna()].copy()

# >>> оставляем только fedavg, fedprox(0.0001) и adaptive* <<<
KEEP = ("fedavg", "fedprox(0.0001)")
df = df[df.label.isin(KEEP)
    | df.label.str.startswith("fedavg_agg")
    | df.label.str.startswith("adaptive")
]

# --- предупреждение о дубликатах ---
dup = df.groupby(["label", "scenario", "k", "seed"]).size()
dup = dup[dup > 1]
if len(dup):
    print("ВНИМАНИЕ: дубликаты (метка, сценарий, k, seed):")
    print(dup.to_string())

# --- три вида ---
VIEWS = {
    # 1) базовые методы на всех seed
    "все seed (базовые)": (
        {("S3", 5): [0, 1, 2, 3, 4, 5, 6, 7, 8], ("S2", 10): [0, 1, 2, 3, 4]}, "base"),

    # 2) held-out для adaptive: S3 без seed подбора (2), S2 — все seed
    "held-out (adaptive без S3 seed 2)": (
        {("S3", 5): [0, 1, 3, 4, 5, 6, 7, 8], ("S2", 10): [0, 1, 2, 3, 4]}, "adaptive"),

    # 3) held-out только на S3 seed 2 (seed подбора, для диагностики)
    "held-out только S3 seed 2 (диагностика)": (
        {("S3", 5): [2]}, "adaptive"),
}

REFS = ["fedavg", "fedprox(0.0001)"]
METRICS = ["val_auc", "test_auc", "rare_auc"]

for view, (arenas, mode) in VIEWS.items():
    for (sc, k), seeds in arenas.items():
        g = df[(df.scenario == sc) & (df.k == k) & df.seed.isin(seeds)]
        if mode == "base":
            g = g[~g.label.str.startswith("adaptive")]
        elif mode == "adaptive":
            pass  # adaptive + эталоны
        if g.empty:
            print(f"\n[{view}] {sc} k={k}: нет данных")
            continue

        for metric in METRICS:
            if metric not in g.columns:
                continue

            t_raw = g.pivot_table(index="label", columns="seed",
                                  values=metric, aggfunc="first")
            t_raw = t_raw.reindex(columns=seeds)     # все нужные seed, пропуски = NaN

            # seeds, на которых есть ВСЕ методы текущего view
            common = [s for s in seeds
                      if s in t_raw.columns and t_raw[s].notna().all()]
            if not common:
                print(f"\n[{view}] {sc} k={k}, {metric}: "
                      f"нет общих seeds для всех методов")
                continue

            t = t_raw.reindex(columns=common).dropna(axis=0, how="any")
            dropped = sorted(set(t_raw.index) - set(t.index))
            if dropped:
                print(f"\n[{view}] {sc} k={k}, {metric}: "
                      f"отброшены (не на всех seed {common}): {dropped}")

            n = t.shape[1]

            for ref in REFS:
                if ref not in t.index:
                    print(f"\n[{view}] {sc} k={k}, {metric}: "
                          f"эталон {ref} отсутствует, пропуск")
                    continue

                d = t.sub(t.loc[ref])

                if n >= 2:
                    tstat = d.mean(axis=1) / (d.std(axis=1) / np.sqrt(n))
                else:
                    tstat = pd.Series(np.nan, index=t.index)

                out = pd.DataFrame({
                    "mean":        t.mean(axis=1),
                    "sd":          t.std(axis=1) if n >= 2 else np.nan,
                    f"Δ к {ref}":  d.mean(axis=1),
                    "sd Δ":        d.std(axis=1) if n >= 2 else np.nan,
                    "t":           tstat,
                    "побед":       (d > 0).sum(axis=1),
                })
                if stats is not None and n >= 2:
                    out["p"] = 2 * stats.t.sf(out["t"].abs(), df=n - 1)

                # у эталона Δ/sd Δ/t/p/побед не имеют смысла
                out.loc[ref, [c for c in out.columns
                              if c not in ("mean", "sd")]] = np.nan

                print(f"\n[{view}] {sc} k={k}, seed {common}: {metric}, "
                      f"эталон {ref}")
                print(pd.concat([t, out], axis=1).round(4).to_string())