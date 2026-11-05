import argparse, json, os
import pandas as pd, torch, yaml
from torch.utils.data import Subset

from src.data.chestmnist import load_splits
from src.data.partition import load_partition
from src.fl.client import local_train
from src.models.res_net_gn import build_model
from src.training.metrics import evaluate
from src.utils.seed import set_seed
from torch.utils.data import DataLoader

p = argparse.ArgumentParser()
p.add_argument("--scenario", default="S2")
p.add_argument("--k", type=int, default=5)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--max_epochs", type=int, default=8)
p.add_argument("--patience", type=int, default=2)
p.add_argument("--debug", action="store_true")
args = p.parse_args()

base = yaml.safe_load(open("configs/base.yaml"))
lr, bs, nw = base["training"]["lr"], base["training"]["batch_size"], base["fl"]["num_workers"]
out_dir = f"runs/local_{args.scenario}_k{args.k}_s{args.seed}" + ("_debug" if args.debug else "")
if os.path.exists(f"{out_dir}/final.json"):
    print("Уже посчитано:", out_dir); raise SystemExit
os.makedirs(out_dir, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
splits = load_splits(base["data"]["path"])
train_ds, val_ds, test_ds = splits["train"], splits["val"], splits["test"]
clients = load_partition(f"data/partitions/{args.scenario}_k{args.k}_s{args.seed}.npz")
if args.debug:
    clients = [c[:200] for c in clients]
    val_ds, test_ds = Subset(val_ds, range(1000)), Subset(test_ds, range(1000))
    args.max_epochs = 2
val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=nw)
test_loader = DataLoader(test_ds, batch_size=128, shuffle=False, num_workers=nw)

rows = []
for i, idx in enumerate(clients):
    set_seed(args.seed)
    model = build_model(base["model"]["norm"], pretrained=base["model"]["pretrained"],
                        num_classes=base["model"]["num_classes"]).to(device)
    init = [q.detach().clone() for q in model.parameters()]    # нужен только для расчёта drift
    best_auc, best_ep, best_state, bad = -1.0, 0, None, 0
    for ep in range(1, args.max_epochs + 1):
        local_train(model, init, train_ds, idx, 0.0, 1, lr, bs, device, nw)
        m = evaluate(model, val_loader, device)
        if m["auc_mean"] > best_auc:
            best_auc, best_ep, bad = m["auc_mean"], ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    t = evaluate(model, test_loader, device)
    rows.append({"client": i, "n": len(idx), "best_epoch": best_ep,
                 "val_auc": best_auc, "test_auc": t["auc_mean"], "test_ap": t["ap_mean"]})
    print(rows[-1])
    pd.DataFrame(rows).to_csv(f"{out_dir}/clients.csv", index=False)
    del model, init, best_state
    torch.cuda.empty_cache()

df = pd.DataFrame(rows)
final = {"val_auc": float(df.val_auc.mean()), "test_auc": float(df.test_auc.mean()),
         "test_ap": float(df.test_ap.mean()),
         "test_auc_weighted": float((df.test_auc * df.n).sum() / df.n.sum()),
         "test_auc_best_client": float(df.test_auc.max()),
         "test_auc_worst_client": float(df.test_auc.min())}
json.dump(final, open(f"{out_dir}/final.json", "w"), indent=2)
print(final)