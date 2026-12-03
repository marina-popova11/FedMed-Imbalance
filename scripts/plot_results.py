import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.partition import LABEL_NAMES

os.makedirs("results/figures", exist_ok=True)
BASES = ("runs", "results/runs_light")
TEMPL = {
    "FedAvg": "fedavg_{sc}_k{k}_s{s}",
    "FedAvg √n": "fedavg_{sc}_k{k}_s{s}_aggp0_5",
    # "FedProx 1e-4": "fedprox_{sc}_k{k}_s{s}_m0_0001",
    "Adaptive (size)": "adaptive_{sc}_k{k}_s{s}_size_mu0_0001",
    "Adaptive (size_aggp)": "adaptive_{sc}_k{k}_s{s}_size_mu0_0001_aggp0_5",
}
COLORS = {"FedAvg": "tab:gray", "FedAvg √n": "tab:green", "Adaptive (size_aggp)": "tab:blue", "Adaptive (size)": "tab:red"} #"FedProx 1e-4": "tab:blue"


def path(run, name):
    for b in BASES:
        p = f"{b}/{run}/{name}"
        if os.path.exists(p):
            return p
    return None


def read_csv(run, name):
    p = path(run, name)
    return pd.read_csv(p) if p else None


def read_json(run):
    p = path(run, "final.json")
    return json.load(open(p)) if p else None


def curves(sc, k, seeds):
    """Кривые val AUC по раундам: по одному графику на разбиение."""
    fig, axes = plt.subplots(1, len(seeds), figsize=(3.2 * len(seeds), 3.2), sharey=True)
    for ax, s in zip(np.atleast_1d(axes), seeds):
        for name, t in TEMPL.items():
            d = read_csv(t.format(sc=sc, k=k, s=s), "rounds.csv")
            if d is not None:
                ax.plot(d["round"], d["val_auc"], "o-", ms=3, label=name, color=COLORS[name])
        ax.set_title(f"{sc} k={k}, seed {s}")
        ax.set_xlabel("раунд")
    np.atleast_1d(axes)[0].set_ylabel("val AUC")
    np.atleast_1d(axes)[0].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(f"results/figures/curves_{sc}_k{k}.png", dpi=150)
    plt.close()


def bars(sc, k, seeds):
    """Test AUC по разбиениям: три метода рядом."""
    fig, ax = plt.subplots(figsize=(7, 3.5))
    w, allv = 0.27, []
    for j, (name, t) in enumerate(TEMPL.items()):
        vals = []
        for s in seeds:
            f = read_json(t.format(sc=sc, k=k, s=s))
            vals.append(f["test_auc"] if f else np.nan)
        allv += vals
        ax.bar(np.arange(len(seeds)) + (j - 1) * w, vals, w, label=name, color=COLORS[name])
    ax.set_xticks(range(len(seeds)))
    ax.set_xticklabels([f"seed {s}" for s in seeds])
    ax.set_ylabel("test AUC")
    ax.set_ylim(np.nanmin(allv) - 0.01, np.nanmax(allv) + 0.005)
    ax.set_title(f"{sc}, k={k}")
    ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(f"results/figures/bars_{sc}_k{k}.png", dpi=150)
    plt.close()


def clients_plot(run):
    """μ и drift каждого клиента по раундам для одного запуска."""
    d = read_csv(run, "clients.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for c, g in d.groupby("client"):
        lab = f"клиент {c} (n={int(g.n.iloc[0])})"
        axes[0].plot(g["round"], g["mu"], "o-", ms=3, label=lab)
        axes[1].plot(g["round"], g["drift"], "o-", ms=3, label=lab)
    axes[0].set_yscale("log")
    axes[0].set_title("μ клиентов")
    axes[1].set_title("drift клиентов")
    for ax in axes:
        ax.set_xlabel("раунд")
    axes[0].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig("results/figures/clients_mu_drift.png", dpi=150)
    plt.close()


def drift_table(sc, k, s):
    """Средний drift каждого клиента у трёх методов (проверка, что size придерживает крупного клиента)."""
    rows = {}
    for name, t in TEMPL.items():
        d = read_csv(t.format(sc=sc, k=k, s=s), "clients.csv")
        if d is None:
            continue
        g = d.groupby("client")
        rows[f"drift {name}"] = g["drift"].mean()
        if name.startswith("Adaptive"):
            rows["μ adaptive"] = g["mu"].mean()
            rows["n"] = g["n"].first()
    print(pd.DataFrame(rows).round(6).to_string())


def per_label(sc, k, seeds):
    """Разность test AUC по меткам относительно FedAvg (среднее по указанным разбиениям)."""
    out = {}
    for name, t in TEMPL.items():
        arr = [read_json(t.format(sc=sc, k=k, s=s)) for s in seeds]
        arr = [f["test_auc_per_label"] for f in arr if f]
        if arr:
            out[name] = np.mean(arr, axis=0)
    tab = pd.DataFrame(out, index=LABEL_NAMES)
    d = tab.sub(tab["FedAvg"], axis=0).drop(columns="FedAvg")
    print(d.round(3).to_string())
    d.to_csv(f"results/tables/per_label_delta_{sc}_k{k}_methods.csv")
    d.plot.bar(figsize=(12, 4), color=[COLORS[c] for c in d.columns])
    plt.axhline(0, color="k", lw=0.5)
    plt.ylabel("ΔAUC относительно FedAvg")
    plt.tight_layout()
    plt.savefig(f"results/figures/per_label_{sc}_k{k}_methods.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    curves("S3", 5, [0, 1, 2, 3, 4, 5, 6, 7, 8])
    curves("S2", 10, [0, 1, 2, 3, 4])
    bars("S3", 5, [0, 1, 2, 3, 4, 5, 6, 7, 8])
    bars("S2", 10, [0, 1, 2, 3, 4])
    clients_plot("adaptive_S3_k5_s1_size_mu0_0001")
    drift_table("S3", 5, 1)
    per_label("S3", 5, [0, 1, 3, 4])
    print("готово, картинки в results/figures/")