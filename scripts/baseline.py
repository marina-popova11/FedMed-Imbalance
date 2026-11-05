import argparse
import pandas as pd
import torch
import os
import numpy as np
import yaml
import math
import torch.nn as nn
import json
from torch.utils.data import DataLoader, Subset
from torchvision.models import resnet50, ResNet50_Weights
from tqdm import tqdm

from src.utils.seed import set_seed
from src.data.chestmnist import load_splits
from src.data.chestmnist import ChestNPZ
from src.training.metrics import evaluate
from src.models.res_net_gn import build_model

p = argparse.ArgumentParser()
p.add_argument("--norm", default="bn", choices=["bn", "gn", "gnws", "bit"])
p.add_argument("--scratch", action="store_true")
p.add_argument("--epochs", type=int, default=5)
p.add_argument("--batch_size", type=int, default=32)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--debug", action="store_true")   # быстрый тест на маленькой части данных
args = p.parse_args()

base = yaml.safe_load(open("configs/base.yaml"))
lr, bs, nw = base["training"]["lr"], base["training"]["batch_size"], base["fl"]["num_workers"]
out_dir = f"runs/baseline"
# out_dir = f"runs/central_{base['model']['norm']}_s{args.seed}" + ("_debug" if args.debug else "")

set_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
splits = load_splits(base["data"]["path"])
train_ds, val_ds, test_ds = splits["train"], splits["val"], splits["test"]
if args.debug:
    train_ds = Subset(train_ds, range(2000))
    val_ds, test_ds = Subset(val_ds, range(1000)), Subset(test_ds, range(1000))
    args.epochs = 2
train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=2)
test_loader = DataLoader(test_ds, batch_size=128, shuffle=False, num_workers=2)

model = build_model(base["model"]["norm"], pretrained=base["model"]["pretrained"],
                    num_classes=base["model"]["num_classes"]).to(device)

EPOCHS = 15
LR = 0.0003

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

# --- разогрев на полэпохи, затем cosine-спад lr до нуля ---
steps_per_epoch = len(train_loader)
total_steps = EPOCHS * steps_per_epoch
warmup = steps_per_epoch // 2

def lr_lambda(step):
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return 0.5 * (1 + math.cos(math.pi * progress))

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

log, best_auc, best_epoch = [], -1.0, 0
for epoch in range(EPOCHS):
    model.train()
    total = 0.0
    for x, y in tqdm(train_loader, desc=f"epoch {epoch+1}"):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        with torch.autocast(device_type="cuda", enabled=(device == "cuda")):
            loss = criterion(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()                      # lr обновляется на каждом шаге
        total += loss.item()

    m = evaluate(model, val_loader, device)
    row = {"epoch": epoch + 1, "train_loss": total / len(train_loader),
           "val_auc": m["auc_mean"], "val_ap": m["ap_mean"],
           "lr": scheduler.get_last_lr()[0]}
    log.append(row)
    print(row)
    pd.DataFrame(log).to_csv(f"{out_dir}/log.csv", index=False)   # лог после каждой эпохи

    if m["auc_mean"] > best_auc:                                  # лучшая эпоха по val
        best_auc, best_epoch = m["auc_mean"], epoch + 1
        torch.save(model.state_dict(), f"{out_dir}/best.pt")

# --- финал: лучшая по val модель, один раз на test ---
model.load_state_dict(torch.load(f"{out_dir}/best.pt", map_location=device))
tm = evaluate(model, test_loader, device)
final = {"best_epoch": best_epoch, "val_auc": float(best_auc),
         "test_auc": float(tm["auc_mean"]), "test_ap": float(tm["ap_mean"]),
         "test_auc_per_label": [float(v) for v in tm["auc_per_label"]]}
json.dump(final, open(f"{out_dir}/final.json", "w"), indent=2)
print({k: v for k, v in final.items() if k != "test_auc_per_label"})