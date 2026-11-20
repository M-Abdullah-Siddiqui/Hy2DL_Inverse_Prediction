"""
Seasonality experiments: hour of year + hour of day as plain numbers (HOYHOD). Every config is copied from an existing run config, so all other settings
(epochs, hidden size, periods, basins, data path) stay identical to the run it is compared with.

Base setups (existing configs, seeds 100/200/300):
  A   LSTM, 48h window          camels_de_1h_lstmF48_Q_seed<S>.yml
  B   LSTM, 12h lead            camels_de_1h_lead12_seed<S>.yml
  C   LSTM, no discharge        camels_de_1h_noQ_seed<S>.yml
  E   BiLSTM, 48h window        camels_de_1h_bilstm_Q_seed<S>.yml
  E2  BiLSTM, 8 epochs          camels_de_1h_bilstmpreview_seed<S>.yml
  F   season only (baseline)    built from C, with the seasonal columns as the ONLY dynamic inputs

Methods:
  DOY  + doy_sin, doy_cos                      (day of year)
  HOY  + hoy_sin, hoy_cos                      (hour of year)
  MF   multi-frequency history: 24 weekly + 193 daily steps, then the hourly window
       (hourly part = 96 h, or 96 h past + 48 h future for the 48h-window setups A, E, E2)

Output files:  examples/configs/camels_de_1h_<SETUP>_<METHOD>_seed<S>.yml   e.g. camels_de_1h_A_DOY_seed100.yml
experiment_name = base experiment_name + _DOY / _HOY / _MF   ->  results/<experiment_name>_seed_<S>/
Existing files are never overwritten.

Usage (from Hy2DL-Testing/):  python3 generate_hoyhod_configs.py
"""

import copy
from pathlib import Path

import yaml

CFG = Path("examples/configs")
SEEDS = [100, 200, 300]
BASES = {
    "A": "camels_de_1h_lstmF48_Q_seed{s}.yml",
    "B": "camels_de_1h_lead12_seed{s}.yml",
    "C": "camels_de_1h_noQ_seed{s}.yml",
    "E": "camels_de_1h_bilstm_Q_seed{s}.yml",
    "E2": "camels_de_1h_bilstmpreview_seed{s}.yml",
}
FEATURES = {"HOYHOD": ["hoy", "hod"]}  # plain numbers: hour of year (0-8783), hour of day (0-23)
MF_WEEKS, MF_DAYS, MF_PAST_HOURS = 24, 193, 96


def load(name):
    with open(CFG / name) as f:
        return yaml.safe_load(f)


def write(cfg, out):
    if out.exists():
        print(f"SKIP {out.name} (already exists)")
        return False
    with open(out, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
    return True


def hourly_inputs(cfg):
    di = cfg["dynamic_input"]
    return list(di["1h"]) if isinstance(di, dict) else list(di)


def with_features(base, method):
    cfg = copy.deepcopy(base)
    cfg["dynamic_input"]["1h"] = hourly_inputs(base) + FEATURES[method]
    cfg["experiment_name"] = f"{base['experiment_name']}_{method}"
    return cfg


def season_only(base_c, method):
    cfg = copy.deepcopy(base_c)
    cfg["dynamic_input"]["1h"] = list(FEATURES[method])
    cfg["experiment_name"] = f"SEASON_CAMELS_DE_1h_{method}only"
    return cfg


def multi_frequency(base):
    cfg = copy.deepcopy(base)
    hourly = hourly_inputs(base)
    coarse = [c for c in hourly if not c.startswith("discharge_lead_")]  # history: no lead columns
    n_hourly = MF_PAST_HOURS + int(base.get("future_shift", 0) or 0)
    cfg["dynamic_input"] = {"1W": list(coarse), "1D": list(coarse), "1h": hourly}  # order: oldest -> newest
    cfg["custom_seq_processing"] = {
        "1W": {"n_steps": MF_WEEKS, "freq_factor": 168},
        "1D": {"n_steps": MF_DAYS, "freq_factor": 24},
        "1h": {"n_steps": n_hourly, "freq_factor": 1},
    }
    cfg["custom_seq_processing_flag"] = True
    cfg["seq_length"] = MF_WEEKS * 168 + MF_DAYS * 24 + n_hourly
    cfg["experiment_name"] = f"{base['experiment_name']}_MF"
    return cfg


def main():
    n = 0
    for s in SEEDS:
        bases = {k: load(v.format(s=s)) for k, v in BASES.items()}
        for k, base in bases.items():
            n += write(with_features(base, "HOYHOD"), CFG / f"camels_de_1h_{k}_HOYHOD_seed{s}.yml")
        n += write(season_only(bases["C"], "HOYHOD"), CFG / f"camels_de_1h_F_HOYHOD_seed{s}.yml")
    print(f"\nWrote {n} new config files.")
    print(f"  HOYHOD: {len(sorted(CFG.glob('camels_de_1h_*_HOYHOD_seed*.yml')))} configs (expected 18)")


if __name__ == "__main__":
    main()
