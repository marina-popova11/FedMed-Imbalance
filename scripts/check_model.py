import torch
from src.models.res_net_gn import build_model

for norm in ["bn", "gn", "gnws", "bit"]:
    m = build_model(norm, pretrained=False)
    n_params = sum(p.numel() for p in m.parameters())
    n_buf = len(list(m.buffers()))
    m.train()
    out = m(torch.randn(2, 3, 128, 128))
    print(f"{norm:5s} параметров: {n_params:,}  буферов: {n_buf}  выход: {tuple(out.shape)}")