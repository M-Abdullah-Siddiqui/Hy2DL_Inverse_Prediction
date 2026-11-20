"""
"Without discharge" scenario: same setup as the 12h-lead runs, but the model gets
weather inputs only - no discharge_spec_obs and no discharge_lead_* columns.
(Matches the without_discharge model of Manoj J et al. 2025.)

Output: examples/configs/camels_de_1h_noQ_seed<S>.yml
        experiment_name LSTM_CAMELS_DE_1h_noQ  ->  results/LSTM_CAMELS_DE_1h_noQ_seed_<S>/

Usage (from Hy2DL-Testing/):  python3 generate_noQ_configs.py
"""

import copy
from pathlib import Path

import yaml

BASE_CONFIG = Path("examples/configs/camels_de_1h.yml")
OUTPUT_DIR = Path("examples/configs")
SEEDS = [100, 200, 300]


def main():
    with open(BASE_CONFIG, "r") as f:
        base = yaml.safe_load(f)

    for seed in SEEDS:
        cfg = copy.deepcopy(base)
        cfg["dynamic_input"]["1h"] = [c for c in cfg["dynamic_input"]["1h"] if not c.startswith("discharge")]
        cfg["experiment_name"] = "LSTM_CAMELS_DE_1h_noQ"
        cfg["random_seed"] = seed

        out = OUTPUT_DIR / f"camels_de_1h_noQ_seed{seed}.yml"
        if out.exists():
            print(f"SKIP {out} (already exists - not overwriting)")
            continue
        with open(out, "w") as f:
            yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
        print(f"Wrote {out}  inputs: {cfg['dynamic_input']['1h']}")


if __name__ == "__main__":
    main()
