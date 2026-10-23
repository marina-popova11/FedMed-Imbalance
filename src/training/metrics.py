import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        logits = model(x.to(device))
        ps.append(torch.sigmoid(logits).float().cpu().numpy())
        ys.append(y.numpy())
    y = np.concatenate(ys)
    p = np.concatenate(ps)

    aucs, aps = [], []
    for j in range(y.shape[1]):
        if y[:, j].min() == y[:, j].max():       # в метке только один класс
            aucs.append(np.nan); aps.append(np.nan)
            continue
        aucs.append(roc_auc_score(y[:, j], p[:, j]))
        aps.append(average_precision_score(y[:, j], p[:, j]))
    return {
        "auc_mean": float(np.nanmean(aucs)),
        "ap_mean": float(np.nanmean(aps)),
        "auc_per_label": aucs,
        "ap_per_label": aps,
    }