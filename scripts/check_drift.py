import pandas as pd
d = pd.read_csv("runs/fedavg_S2_k5_s0tag_lrA/clients.csv")
print(d.groupby("client")[["n", "drift", "loss"]].mean().round(3))