import json
import os
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.fl.aggregation import weighted_average
from src.fl.client import local_train
from src.training.metrics import evaluate

def to_cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

def run_federated(model, train_ds, val_ds, test_ds, clients, mu_fn, cfg, out_dir, device):
    os.makedirs(out_dir, exist_ok=True)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=cfg["num_workers"])

    sizes = np.array([len(c) for c in clients], dtype=float)
    power = cfg.get("agg_power", 1.0)
    w = sizes ** power
    weights = (w / w.sum()).tolist()

    global_state = to_cpu_state(model)
    best_auc, best_round, best_state, bad = -1.0, 0, None, 0
    rounds_log, clients_log = [], []
    t_start = time.time()

    prev_drift = None
    for t in range(1, cfg["rounds"] + 1):
        t0 = time.time()
        model.load_state_dict(global_state)
        global_params = [p.detach().clone() for p in model.parameters()]

        states, drifts = [], []

        for i, idx in enumerate(clients):
            model.load_state_dict(global_state)
            mu = mu_fn(client=i, round=t, prev_drift=prev_drift)
            info = local_train(model, global_params, train_ds, idx, mu,
                               cfg["local_epochs"], cfg["lr"], cfg["batch_size"],
                               device, cfg["num_workers"])
            states.append(to_cpu_state(model))
            drifts.append(info["drift"])
            clients_log.append({"round": t, "client": i, "n": info["n"], "mu": mu,
                                "loss": info["loss"], "drift": info["drift"]})

        prev_drift = np.array(drifts)
        global_state = weighted_average(states, weights)
        del states
        model.load_state_dict(global_state)
        m = evaluate(model, val_loader, device)

        rounds_log.append({
            "round": t, "val_auc": m["auc_mean"], "val_ap": m["ap_mean"],
            "mean_local_loss": float(np.mean([c["loss"] for c in clients_log if c["round"] == t])),
            "mean_drift": float(np.mean([c["drift"] for c in clients_log if c["round"] == t])),
            "time_sec": time.time() - t0,
        })
        pd.DataFrame(rounds_log).to_csv(f"{out_dir}/rounds.csv", index=False)
        pd.DataFrame(clients_log).to_csv(f"{out_dir}/clients.csv", index=False)
        print(rounds_log[-1])

        if m["auc_mean"] > best_auc + cfg["min_delta"]:
            best_auc, best_round, bad = m["auc_mean"], t, 0
            best_state = {k: v.clone() for k, v in global_state.items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                print(f"Ранняя остановка на раунде {t}")
                break

    # финальная оценка лучшей глобальной модели на тесте (один раз)
    model.load_state_dict(best_state)
    torch.save(best_state, f"{out_dir}/best.pt")
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False, num_workers=cfg["num_workers"])
    tm = evaluate(model, test_loader, device)
    final = {"best_round": best_round, "val_auc": best_auc,
             "test_auc": tm["auc_mean"], "test_ap": tm["ap_mean"],
             "test_auc_per_label": tm["auc_per_label"],
             "rounds_run": len(rounds_log), "total_time_sec": time.time() - t_start}
    json.dump(final, open(f"{out_dir}/final.json", "w"), indent=2)
    print({k: v for k, v in final.items() if k != "test_auc_per_label"})
    return final