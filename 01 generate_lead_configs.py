import copy
from pathlib import Path

import yaml

base_config_path = Path("examples/configs/camels_de_1h.yml")
output_dir = Path("examples/configs")

lead_hours = [12, 24, 36, 48]

with open(base_config_path, "r") as f:
    base_config = yaml.safe_load(f)

for lead in lead_hours:
    cfg = copy.deepcopy(base_config)

    dynamic_1h = cfg["dynamic_input"]["1h"]
    keep = [
        col for col in dynamic_1h
        if not col.startswith("discharge_lead_")
    ]
    keep.insert(1, f"discharge_lead_{lead}h")  # place right after discharge_spec_obs
    cfg["dynamic_input"]["1h"] = keep

    cfg["experiment_name"] = f"LSTM_CAMELS_DE_1h_lead{lead}"

    out_path = output_dir / f"camels_de_1h_lead{lead}.yml"
    with open(out_path, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)

    print(f"Wrote {out_path}")
