"""
BiLSTM experiment configs (task 3 + 4 from the professor).

All three scenarios use the SAME input window: 96 h of past + 48 h of future = 144 h
(future_shift: 48). No discharge_lead_* columns - the future comes from the window itself.

  pattern        model     inputs                       experiment_name                  -> results folder
  bilstm_Q       bilstm    discharge + 6 weather vars   BiLSTM_CAMELS_DE_1h_Q_F48        BiLSTM_CAMELS_DE_1h_Q_F48_seed_<S>
  bilstm_noQ     bilstm    6 weather vars only          BiLSTM_CAMELS_DE_1h_noQ_F48      BiLSTM_CAMELS_DE_1h_noQ_F48_seed_<S>
  lstmF48_Q      cudalstm  discharge + 6 weather vars   LSTM_CAMELS_DE_1h_Q_F48          LSTM_CAMELS_DE_1h_Q_F48_seed_<S>
                 (control: normal LSTM that sees exactly the same 144 h window -> isolates the effect of bidirectionality)

Everything else (epochs, hidden_size, periods, basins, learning rate) is copied from camels_de_1h.yml.
Existing config files are never overwritten.

Usage (from Hy2DL-Testing/):  python3 generate_bilstm_configs.py
"""

import copy
from pathlib import Path

import yaml

BASE_CONFIG = Path("examples/configs/camels_de_1h.yml")
OUTPUT_DIR = Path("examples/configs")
SEEDS = [100, 200, 300]

PAST_HOURS = 96
FUTURE_HOURS = 48

SCENARIOS = {
    "bilstm_Q": {"model": "bilstm", "discharge": True, "name": "BiLSTM_CAMELS_DE_1h_Q_F48"},
    "bilstm_noQ": {"model": "bilstm", "discharge": False, "name": "BiLSTM_CAMELS_DE_1h_noQ_F48"},
    "lstmF48_Q": {"model": "cudalstm", "discharge": True, "name": "LSTM_CAMELS_DE_1h_Q_F48"},
}


def make_config(base: dict, model: str, discharge: bool, name: str, seed: int) -> dict:
    cfg = copy.deepcopy(base)

    # inputs: never lead columns; discharge_spec_obs only in the "with discharge" scenarios
    inputs = [c for c in cfg["dynamic_input"]["1h"] if not c.startswith("discharge")]
    if discharge:
        inputs = ["discharge_spec_obs"] + inputs
    cfg["dynamic_input"]["1h"] = inputs

    # window: past + future
    window = PAST_HOURS + FUTURE_HOURS
    cfg["seq_length"] = window
    cfg["custom_seq_processing"]["1h"]["n_steps"] = window
    cfg["future_shift"] = FUTURE_HOURS

    cfg["model"] = model
    cfg["experiment_name"] = name
    cfg["random_seed"] = seed
    return cfg


def main():
    with open(BASE_CONFIG, "r") as f:
        base = yaml.safe_load(f)

    for pattern, s in SCENARIOS.items():
        for seed in SEEDS:
            out = OUTPUT_DIR / f"camels_de_1h_{pattern}_seed{seed}.yml"
            if out.exists():
                print(f"SKIP {out} (already exists - not overwriting)")
                continue
            cfg = make_config(base, s["model"], s["discharge"], s["name"], seed)
            with open(out, "w") as f:
                yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
            print(f"Wrote {out}  model={cfg['model']}  inputs={len(cfg['dynamic_input']['1h'])}  "
                  f"window={cfg['seq_length']}h (future {cfg['future_shift']}h)")


if __name__ == "__main__":
    main()
