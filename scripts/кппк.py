import re

pat = re.compile(r"^(?P<method>.+?)_(?P<scenario>S\d)_k(?P<k>\d+)_s(?P<seed>\d+)(?P<tag>.*)$")

names = [
    "fedavg_S2_k5_s0ts1_ts1",
    "fedavg_S2_k5_s0ts2_ts2",
    "fedavg_S2_k10_s0",
    "fedavg_S2_k5_s0tag_lrA",
]

for n in names:
    m = pat.match(n)
    if m:
        print(f"{n} -> {m.groupdict()}")
    else:
        print(f"{n} -> НЕ СОВПАЛО")

import os
for d in sorted(os.listdir("runs")):
    if "ts1" in d or "ts2" in d:
        print(repr(d), "| final.json exists:", os.path.exists(f"runs/{d}/final.json"))