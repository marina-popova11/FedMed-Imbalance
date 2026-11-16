# # # import os
# # # import matplotlib.pyplot as plt
# # # import pandas as pd
# # #
# # # df = pd.read_csv("results/tables/all_runs.csv")
# # # df["tag"] = df["tag"].fillna("")
# # #
# # # # убираем lr/ts-эксперименты (tag_lrA, tag_lrB, ts1_ts1, ts2_ts2), оставляем всё остальное
# # # df = df[~df.tag.str.startswith(("tag_", "ts"))]
# # # # только федеративные методы (baseline/local отбрасываем)
# # # df = df[df.method.str.startswith("fed")].copy()
# # #
# # # # μ для fedprox: в файле метод="fedprox", а μ закодирована в tag
# # # MU_MAP = {"_m0_0001": 1e-4, "_m0_001": 1e-3, "_m0_01": 1e-2, "_m0_1": 1e-1}
# # # df["mu"] = df["tag"].map(MU_MAP)
# # #
# # # ARENAS = [("S3", 5), ("S2", 10)]
# # # METRICS = ["val_auc", "test_auc", "rare_auc"]
# # #
# # # # ---------- таблицы ----------
# # # for sc, k in ARENAS:
# # #     g = df[(df.scenario == sc) & (df.k == k)]
# # #     if g.empty:
# # #         print(f"\n{sc} k={k}: нет данных")
# # #         continue
# # #     for metric in METRICS:
# # #         if metric not in g.columns:
# # #             continue
# # #         t = g.pivot_table(index="method", columns="seed", values=metric)
# # #         t["mean"] = t.mean(axis=1)
# # #         print(f"\n{sc} k={k}: {metric}")
# # #         print(t.round(4).to_string())
# # #         if "fedavg" in t.index:
# # #             print("разность с FedAvg:")
# # #             print(t.sub(t.loc["fedavg"]).round(4).to_string())
# # #
# # # os.makedirs("results/figures", exist_ok=True)
# # #
# # # fig, axes = plt.subplots(1, 2, figsize=(10, 4))
# # # for ax, (sc, k) in zip(axes, ARENAS):
# # #     g = df[(df.scenario == sc) & (df.k == k) & (df.seed == 0)]
# # #     prox = g[g.method.str.startswith("fedprox") & g.mu.notna()].copy()
# # #     prox = prox.sort_values("mu")
# # #
# # #     if not prox.empty:
# # #         ax.plot(prox.mu, prox.val_auc, "o-", label="FedProx, val AUC")
# # #         ax.plot(prox.mu, prox.test_auc, "s--", label="FedProx, test AUC")
# # #
# # #     fa = g[g.method == "fedavg"]
# # #     if len(fa):
# # #         ax.axhline(fa.val_auc.iloc[0], color="gray", ls=":",
# # #                    label="FedAvg, val AUC")
# # #
# # #     ax.set_xscale("log")
# # #     ax.set_title(f"{sc}, k={k}, seed 0")
# # #     ax.set_xlabel("μ")
# # #     ax.set_ylabel("AUC")
# # #
# # # axes[0].legend(fontsize=7)
# # # plt.tight_layout()
# # # plt.savefig("results/figures/mu_curve.png", dpi=150)
# # # plt.close()
# # # print("\nsaved: results/figures/mu_curve.png")
# #
# # # новый код
# # import numpy as np
# # import pandas as pd
# #
# # df = pd.read_csv("results/tables/all_runs.csv")
# # df["tag"] = df["tag"].fillna("")
# #
# # def make_label(r):
# #     try:
# #         if r.method == "fedavg" and r.tag == "":
# #             return "fedavg"
# #         if r.method == "fedprox":                       # _m0_0001 -> μ = 0.0001
# #             mu = float(r.tag.replace("_m", "", 1).replace("_", "."))
# #             return f"fedprox({mu:g})"
# #         if r.method.startswith("adaptive"):
# #             return r.method + r.tag
# #     except (ValueError, AttributeError):
# #         pass
# #     return None
# #
# # df["label"] = df.apply(make_label, axis=1)
# # df = df[df.label.notna()].copy()
# #
# # # >>> оставляем только fedavg и fedprox(0.0001) <<<
# # df = df[(df.label == "fedavg") | (df.label == "fedprox(0.0001)")]
# #
# # EVAL = {("S3", 5): [0, 1, 2, 3, 4], ("S2", 10): [0, 1, 2, 3, 4]}
# #
# # for (sc, k), seeds in EVAL.items():
# #     g = df[(df.scenario == sc) & (df.k == k) & df.seed.isin(seeds)]
# #     if g.empty:
# #         print(f"\n{sc} k={k}: нет данных")
# #         continue
# #
# #     for metric in ["val_auc", "test_auc", "rare_auc"]:
# #         if metric not in g.columns:
# #             continue
# #
# #         t = g.pivot_table(index="label", columns="seed", values=metric,
# #                           aggfunc="first")
# #         # выравниваем по seeds, которые реально есть в данных
# #         t = t.reindex(columns=sorted(set(t.columns) & set(seeds)))
# #         # dropna(how="any") теперь безопасен: оба метода должны быть на всех seed
# #         t = t.dropna(axis=0, how="any")
# #
# #         if "fedavg" not in t.index or "fedprox(0.0001)" not in t.index:
# #             print(f"\n{sc} k={k}: {metric} — не хватает fedavg или fedprox(0.0001) "
# #                   f"на общих seed, пропуск")
# #             continue
# #
# #         d = t.sub(t.loc["fedavg"])
# #         out = pd.DataFrame({
# #             "mean":     t.mean(axis=1),
# #             "sd":       t.std(axis=1),
# #             "Δ к FedAvg": d.mean(axis=1),
# #             "sd Δ":     d.std(axis=1),
# #             "побед":    (d > 0).sum(axis=1),
# #         })
# #
# #         print(f"\n{sc} k={k}, seed {sorted(t.columns)}: {metric}")
# #         print(pd.concat([t, out], axis=1).round(4).to_string())
# import numpy as np
# import pandas as pd
#
# try:
#     from scipy import stats
# except ImportError:
#     stats = None
#
# df = pd.read_csv("results/tables/all_runs.csv")
# df["tag"] = df["tag"].fillna("")
#
#
# def make_label(r):
#     try:
#         if r.method == "fedavg" and r.tag == "":
#             return "fedavg"
#         if r.method == "fedprox":                       # _m0_0001 -> μ = 0.0001
#             mu = float(r.tag.replace("_m", "", 1).replace("_", "."))
#             return f"fedprox({mu:g})"
#         if r.method.startswith("adaptive"):
#             return r.method + r.tag                     # adaptive_size_mu0_0001
#     except (ValueError, AttributeError):
#         pass
#     return None
#
#
# df["label"] = df.apply(make_label, axis=1)
# df = df[df.label.notna()].copy()
#
# # >>> оставляем только fedavg, fedprox(0.0001) и adaptive* <<<
# KEEP = ("fedavg", "fedprox(0.0001)")
# df = df[df.label.isin(KEEP) | df.label.str.startswith("adaptive")]
#
# # --- предупреждение о дубликатах ---
# dup = df.groupby(["label", "scenario", "k", "seed"]).size()
# dup = dup[dup > 1]
# if len(dup):
#     print("ВНИМАНИЕ: дубликаты (метка, сценарий, k, seed):")
#     print(dup.to_string())
#
# # --- два вида ---
# # базовые методы: все seed
# # adaptive: held-out без seed подбора (S3 seed 2); для S2 подбора не было — все seed
# VIEWS = {
#     "все seed (базовые)": (
#         {("S3", 5): [0, 1, 2, 3, 4], ("S2", 10): [0, 1, 2, 3, 4]}, False),
#     "held-out (adaptive без seed подбора)": (
#         {("S3", 5): [0, 1, 3, 4], ("S2", 10): [0, 1, 2, 3, 4]}, True),
# }
# REFS = ["fedavg", "fedprox(0.0001)"]
# METRICS = ["test_auc", "rare_auc"]
#
# for view, (arenas, with_adaptive) in VIEWS.items():
#     for (sc, k), seeds in arenas.items():
#         g = df[(df.scenario == sc) & (df.k == k) & df.seed.isin(seeds)]
#         if not with_adaptive:
#             g = g[~g.label.str.startswith("adaptive")]
#         if g.empty:
#             print(f"\n[{view}] {sc} k={k}: нет данных")
#             continue
#
#         for metric in METRICS:
#             if metric not in g.columns:
#                 continue
#
#             t_raw = g.pivot_table(index="label", columns="seed",
#                                   values=metric, aggfunc="first")
#             t_raw = t_raw.reindex(columns=seeds)     # все нужные seed, пропуски = NaN
#
#             # seeds, на которых есть ВСЕ методы текущего view
#             common = [s for s in seeds
#                       if s in t_raw.columns and t_raw[s].notna().all()]
#             if not common:
#                 print(f"\n[{view}] {sc} k={k}, {metric}: "
#                       f"нет общих seeds для всех методов")
#                 continue
#
#             t = t_raw.reindex(columns=common).dropna(axis=0, how="any")
#             dropped = sorted(set(t_raw.index) - set(t.index))
#             if dropped:
#                 print(f"\n[{view}] {sc} k={k}, {metric}: "
#                       f"отброшены (не на всех seed {common}): {dropped}")
#
#             n = t.shape[1]
#
#             for ref in REFS:
#                 if ref not in t.index:
#                     print(f"\n[{view}] {sc} k={k}, {metric}: "
#                           f"эталон {ref} отсутствует, пропуск")
#                     continue
#
#                 d = t.sub(t.loc[ref])
#
#                 if n >= 2:
#                     tstat = d.mean(axis=1) / (d.std(axis=1) / np.sqrt(n))
#                 else:
#                     tstat = pd.Series(np.nan, index=t.index)
#
#                 out = pd.DataFrame({
#                     "mean":        t.mean(axis=1),
#                     "sd":          t.std(axis=1) if n >= 2 else np.nan,
#                     f"Δ к {ref}":  d.mean(axis=1),
#                     "sd Δ":        d.std(axis=1) if n >= 2 else np.nan,
#                     "t":           tstat,
#                     "побед":       (d > 0).sum(axis=1),
#                 })
#                 if stats is not None and n >= 2:
#                     out["p"] = 2 * stats.t.sf(out["t"].abs(), df=n - 1)
#
#                 # у эталона Δ/sd Δ/t/p/побед не имеют смысла
#                 out.loc[ref, [c for c in out.columns
#                               if c not in ("mean", "sd")]] = np.nan
#
#                 print(f"\n[{view}] {sc} k={k}, seed {common}: {metric}, "
#                       f"эталон {ref}")
#                 print(pd.concat([t, out], axis=1).round(4).to_string())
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
df = df[df.label.isin(KEEP) | df.label.str.startswith("adaptive")]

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
        {("S3", 5): [0, 1, 2, 3, 4], ("S2", 10): [0, 1, 2, 3, 4]}, "base"),

    # 2) held-out для adaptive: S3 без seed подбора (2), S2 — все seed
    "held-out (adaptive без S3 seed 2)": (
        {("S3", 5): [0, 1, 3, 4], ("S2", 10): [0, 1, 2, 3, 4]}, "adaptive"),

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