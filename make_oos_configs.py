"""
RQ3: out-of-sample (unseen basins) test. One spatial split, nothing overwritten.

Run from ~/Hy2DL-Testing:
    python3 make_oos_configs.py
Creates:
    basins_oos_train.txt / basins_oos_test.txt   (80 % / 20 % of basins, fixed random seed 42)
    examples/configs/camels_de_1h_OOS_A_seed{100,200,300}.yml  LSTM 48 h window, trained on train basins only
    examples/configs/camels_de_1h_OOS_C_seed{100,200,300}.yml  LSTM no discharge, same split
Training and validation use only the train basins; testing (2020–2024) uses only the held-out basins.
Basins without discharge in the test period are kept in training, never in the test set.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
CFG = ROOT / "examples" / "configs"
D = ROOT / "camels_data_link" / "CAMELS-DE-1h" / "CAMELS-DE-1h" / "timeseries"
NO_TEST_Q = {"DE110220", "DE110230", "DE111250", "DE112000"}  # 0 % discharge in 2020-2024

basins = np.loadtxt(ROOT / "basins_list.txt", dtype=str).tolist()
candidates = sorted(b for b in basins if b not in NO_TEST_Q)
rng = np.random.default_rng(42)
test = sorted(rng.choice(candidates, size=round(0.2 * len(basins)), replace=False).tolist())
train = sorted(b for b in basins if b not in test)
for name, lst in [("basins_oos_train.txt", train), ("basins_oos_test.txt", test)]:
    p = ROOT / name
    if p.exists():
        old = p.read_text().split()
        if old != lst:
            raise SystemExit(f"{name} exists with a different split; not overwriting.")
    else:
        p.write_text("\n".join(lst) + "\n")
print(f"train basins: {len(train)}, test basins: {len(test)}")

bases = {"A": ("camels_de_1h_lstmF48_Q_seed{}.yml", "_OOS"), "C": ("camels_de_1h_noQ_seed{}.yml", "_OOS")}
for key, (pattern, suffix) in bases.items():
    for s in (100, 200, 300):
        src = CFG / pattern.format(s)
        dst = CFG / f"camels_de_1h_OOS_{key}_seed{s}.yml"
        if dst.exists():
            print("exists, skipped:", dst.name)
            continue
        c = yaml.safe_load(src.read_text())
        c["experiment_name"] = c["experiment_name"] + suffix
        c["path_entities_training"] = str(ROOT / "basins_oos_train.txt")
        c["path_entities_validation"] = str(ROOT / "basins_oos_train.txt")
        c["path_entities_testing"] = str(ROOT / "basins_oos_test.txt")
        dst.write_text(yaml.safe_dump(c, sort_keys=False))
        print("written:", dst.name, "->", c["experiment_name"])
