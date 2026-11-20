"""
Generate one config per (lead time, seed) for the lead-time study.

Each config gets
  - exactly ONE discharge_lead_<L>h column (placed right after discharge_spec_obs)
  - experiment_name = LSTM_CAMELS_DE_1h_lead<L>   (same for all seeds of one lead,
    so Hy2DL writes results/LSTM_CAMELS_DE_1h_lead<L>_seed_<S>/ -> unique per run)
  - random_seed = <S>

Output files: examples/configs/camels_de_1h_lead<L>_seed<S>.yml

Usage (from the project root, e.g. Hy2DL-Testing/):
    python3 generate_lead_configs.py
"""

import copy
from pathlib import Path

import yaml

BASE_CONFIG = Path("examples/configs/camels_de_1h.yml")
OUTPUT_DIR = Path("examples/configs")

LEAD_HOURS = [12, 24, 36, 48]
SEEDS = [100, 200, 300]


def main():
    with open(BASE_CONFIG, "r") as f:
        base = yaml.safe_load(f)

    for lead in LEAD_HOURS:
        for seed in SEEDS:
            cfg = copy.deepcopy(base)

            dyn = [c for c in cfg["dynamic_input"]["1h"] if not c.startswith("discharge_lead_")]
            dyn.insert(dyn.index("discharge_spec_obs") + 1, f"discharge_lead_{lead}h")
            cfg["dynamic_input"]["1h"] = dyn

            cfg["experiment_name"] = f"LSTM_CAMELS_DE_1h_lead{lead}"
            cfg["random_seed"] = seed

            out = OUTPUT_DIR / f"camels_de_1h_lead{lead}_seed{seed}.yml"
            with open(out, "w") as f:
                yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
            print(f"Wrote {out}  ->  results folder: {cfg['experiment_name']}_seed_{seed}")


if __name__ == "__main__":
    main()
