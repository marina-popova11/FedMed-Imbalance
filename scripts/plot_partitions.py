import numpy as np
import matplotlib.pyplot as plt
from src.data.partition import primary_labels, load_partition

y = np.load("data/chestmnist_128.npz")["train_labels"]
prim = primary_labels(y)
G = y.shape[1] + 1

fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharey=True)
for ax, sc in zip(axes, ["S0", "S1", "S2", "S3"]):
    clients = load_partition(f"data/partitions/{sc}_k5_s0.npz")
    for i, idx in enumerate(clients):
        share = np.bincount(prim[idx], minlength=G) / len(idx)
        ax.bar(np.arange(G) + i * 0.15, share, width=0.15, label=f"клиент {i}")
    ax.set_title(sc)
    ax.set_xlabel("основная метка (14 = без патологий)")
axes[0].set_ylabel("доля снимков клиента")
axes[0].legend(fontsize=7)
plt.tight_layout()
plt.savefig("results/figures/partitions_k5.png", dpi=150)