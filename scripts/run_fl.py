import argparse
import json
import os

import numpy as np
import torch
import yaml
from torch.utils.data import Subset

from src.data.chestmnist import load_splits
from src.data.partition import load_partition
from src.fl.adaptive_mu import FixedMu, SizeMu, DriftMu, LabelMu, MatchedMu, AntiSizeMu, ExcessMu
from src.data.partition import primary_labels, jsd
from src.fl.server import run_federated
from src.models.res_net_gn import build_model
from src.utils.seed import set_seed

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["fedavg", "fedprox", "adaptive"], required=True)  # было два значения
    p.add_argument("--mu", type=float, default=0.0)
    p.add_argument("--scenario", default="S2")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rounds", type=int)
    p.add_argument("--local_epochs", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--patience", type=int)
    p.add_argument("--tag", default="")
    p.add_argument("--debug", action="store_true")
    p.add_argument("--train_seed", type=int)
    p.add_argument("--strategy", choices=["size", "drift", "label", "matched", "anti", "excess"])
    p.add_argument("--mu0", type=float, default=1e-3)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--agg_power", type=float, default=1.0)
    args = p.parse_args()

    base = yaml.safe_load(open("config/base.yaml"))
    cfg = {
        "rounds": args.rounds or base["fl"]["rounds"],
        "local_epochs": args.local_epochs or base["fl"]["local_epochs"],
        "patience": args.patience or base["fl"]["patience"],
        "min_delta": base["fl"]["min_delta"],
        "num_workers": base["fl"]["num_workers"],
        "lr": args.lr or base["training"]["lr"],
        "batch_size": base["training"]["batch_size"],
        "strategy": args.strategy,
        "mu0": args.mu0,
        "beta": args.beta,
        "agg_power": args.agg_power,
    }

    mu = 0.0 if args.method == "fedavg" else args.mu
    name = "fedavg" if args.method == "fedavg" else f"fedprox-mu{mu}"

    set_seed(args.train_seed if args.train_seed is not None else args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    splits = load_splits(base["data"]["path"])
    train_ds, val_ds, test_ds = splits["train"], splits["val"], splits["test"]
    clients = load_partition(f"data/partitions/{args.scenario}_k{args.k}_s{args.seed}.npz")

    if args.debug:                       # быстрый тест: мало данных, 2 раунда
        clients = [c[:200] for c in clients]
        val_ds, test_ds = Subset(val_ds, range(1000)), Subset(test_ds, range(1000))
        cfg["rounds"] = 2

    model = build_model(base["model"]["norm"], pretrained=base["model"]["pretrained"],
                        num_classes=base["model"]["num_classes"]).to(device)
    if args.method == "adaptive":
        mu, name = args.mu0, f"adaptive-{args.strategy}"
        if args.strategy == "size":
            mu_fn = SizeMu([len(c) for c in clients], args.mu0)
        elif args.strategy == "drift":
            mu_fn = DriftMu(args.mu0)
        elif args.strategy == "matched":
            mu_fn = MatchedMu([len(c) for c in clients], args.mu0)
        elif args.strategy == "anti":
            mu_fn = AntiSizeMu([len(c) for c in clients], args.mu0)
        elif args.strategy == "excess":
            mu_fn = ExcessMu([len(c) for c in clients], args.mu0)  # --mu0 здесь означает μ_max
        else:
            y = train_ds.labels
            prim = primary_labels(y)
            G = y.shape[1] + 1
            glob = np.bincount(prim, minlength=G) / len(prim)
            J = [jsd(np.bincount(prim[c], minlength=G) / len(c), glob) for c in clients]
            mu_fn = LabelMu(J, args.mu0, args.beta)
    else:
        mu_fn = FixedMu(mu)

    out_dir = f"runs/{name}_{args.scenario}_k{args.k}_s{args.seed}{args.tag}"
    if args.train_seed is not None:
        out_dir += f"_ts{args.train_seed}"
    if args.debug:
        out_dir += "_debug"

    if os.path.exists(f"{out_dir}/final.json"):
        print("Уже посчитано:", out_dir)
        raise SystemExit

    os.makedirs(out_dir, exist_ok=True)
    json.dump({**cfg, "mu": mu, "method": args.method, "scenario": args.scenario,
               "k": args.k, "seed": args.seed}, open(f"{out_dir}/config.json", "w"), indent=2)

    run_federated(model, train_ds, val_ds, test_ds, clients, mu_fn, cfg, out_dir, device)

if __name__ == "__main__":
    main()