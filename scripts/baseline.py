import argparse
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision.models import resnet50, ResNet50_Weights
from tqdm import tqdm

from src.utils.seed import set_seed
from src.data.chestmnist import get_dataset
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

set_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
tag = f"{args.norm}_{'scratch' if args.scratch else 'imagenet'}"

train_ds, val_ds = get_dataset("train"), get_dataset("val")
if args.debug:
    train_ds, val_ds = Subset(train_ds, range(2000)), Subset(val_ds, range(1000))

train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=2)

model = build_model(args.norm, pretrained=not args.scratch).to(device)
#
# model.fc = nn.Linear(model.fc.in_features, 14)
# model.to(device)

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

log = []
for epoch in range(args.epochs):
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
        total += loss.item()
    m = evaluate(model, val_loader, device)
    row = {"epoch": epoch + 1, "train_loss": total / len(train_loader),
           "val_auc": m["auc_mean"], "val_ap": m["ap_mean"]}
    log.append(row)
    print(row)

if not args.debug:
    pd.DataFrame(log).to_csv(f"results/tables/central_{tag}_log.csv", index=False)