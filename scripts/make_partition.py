import os
import numpy as np
import pandas as pd
import yaml

from src.data.partition import make_partition, client_stats, save_partition

DATA = "data/chestmnist_128.npz"
cfg = yaml.safe_load(open("config/partition.yaml"))

y = np.load(DATA)["train_labels"]          # читаем только метки, снимки не нужны
os.makedirs("data/partitions", exist_ok=True)
os.makedirs("results/tables/partition_stats", exist_ok=True)

summary = []
for item in cfg["grid"]:
    k = item["k"]
    for sc in item["scenarios"]:
        a, b = cfg["scenarios"][sc]["alpha"], cfg["scenarios"][sc]["beta"]
        for seed in cfg["seeds"]:
            clients = make_partition(y, k, alpha=a, beta=b, seed=seed,
                                     min_size=cfg["min_size"])
            all_idx = np.concatenate(clients)
            assert len(all_idx) == len(y) and len(np.unique(all_idx)) == len(y), "разбиение потеряло или продублировало снимки"
            name = f"{sc}_k{k}_s{seed}"
            save_partition(clients, f"data/partitions/{name}.npz")
            st = client_stats(y, clients)
            st.to_csv(f"results/tables/partition_stats/{name}.csv", index=False)

            # метки, которых у клиента нет совсем (нет ни одного положительного примера)
            label_cols = st.columns[4:]
            zero_pairs = int((st[label_cols] == 0).sum().sum())
            summary.append({"name": name, "scenario": sc, "k": k, "seed": seed,
                            "n_min": int(st.n.min()), "n_max": int(st.n.max()),
                            "mean_jsd": round(st.jsd.mean(), 4),
                            "max_jsd": round(st.jsd.max(), 4),
                            "zero_label_pairs": zero_pairs})
            print(name, "готово")

pd.DataFrame(summary).to_csv("results/tables/partition_summary.csv", index=False)
print(pd.DataFrame(summary).to_string(index=False))