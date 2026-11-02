import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

def local_train(model, global_params, dataset, indices, mu, epochs, lr,
                batch_size, device, num_workers=2):
    """
    Обучает model на данных клиента (индексы indices из dataset).
    global_params: список тензоров с глобальными весами в начале раунда
                   (в том же порядке, что model.parameters()).
    mu: сила штрафа за отклонение от глобальной модели (0 = обычный FedAvg).
    """
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size,
                        shuffle=True, num_workers=num_workers)
    model.train()
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)   # создаётся заново в каждом раунде
    use_amp = (device == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    params = list(model.parameters())

    total_loss, steps = 0.0, 0
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss = criterion(model(x), y)
            task_loss = loss.item()
            if mu > 0:
                # штраф FedProx: (mu/2) * ||w - w_global||^2
                prox = sum(((p - g) ** 2).sum() for p, g in zip(params, global_params))
                loss = loss + 0.5 * mu * prox
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += task_loss
            steps += 1

    with torch.no_grad():   # насколько клиент ушёл от глобальной модели (пригодится для адаптивного μ)
        drift = torch.sqrt(sum(((p - g) ** 2).sum() for p, g in zip(params, global_params))).item()
    return {"loss": total_loss / steps, "drift": drift, "n": len(indices)}