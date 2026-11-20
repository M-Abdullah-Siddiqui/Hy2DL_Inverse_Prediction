"""
Scan results/ for every completed Hy2DL run and write one CSV per run into
results/summaries/, plus results/summaries/all_runs_combined.csv.

Fix vs. the older version: runs with several lead columns (the "benchmark",
which has 12/24/36/48h together) are now labelled lead_hours="all" instead of
being mislabelled "12", so no duplicate "benchmark_lead12h" files are made.

Usage (from the project root, e.g. Hy2DL-Testing/):
    python3 summarize_results.py
"""

from pathlib import Path

import pandas as pd
import xarray as xr
import yaml

RESULTS_DIR = Path("results")
OUTPUT_DIR = RESULTS_DIR / "summaries"


def load_run_properties(config_path: Path) -> dict:
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    dyn = cfg.get("dynamic_input", {}).get("1h", [])
    leads = [c.replace("discharge_lead_", "").replace("h", "") for c in dyn if c.startswith("discharge_lead_")]
    if len(leads) == 0:
        lead_hours = "none"
    elif len(leads) == 1:
        lead_hours = leads[0]
    else:
        lead_hours = "all"

    return {
        "experiment_name": cfg.get("experiment_name", "unknown"),
        "random_seed": cfg.get("random_seed", "unknown"),
        "lead_hours": lead_hours,
        "n_lead_cols": len(leads),
        "seq_length": cfg.get("seq_length", "unknown"),
        "hidden_size": cfg.get("hidden_size", "unknown"),
        "epochs": cfg.get("epochs", "unknown"),
    }


def extract_metrics_dataframe(zarr_path: Path) -> pd.DataFrame:
    ds = xr.open_zarr(zarr_path)
    var_names = list(ds.data_vars)
    if not var_names:
        raise ValueError(f"No data variables found in {zarr_path}")
    df = ds[var_names[0]].to_dataframe().reset_index()
    return df.rename(columns={var_names[0]: "value"})


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_runs = []

    for run_folder in sorted(p for p in RESULTS_DIR.iterdir() if p.is_dir() and p.name != "summaries"):
        config_path = run_folder / "config.yml"
        metrics_path = run_folder / "testing_metrics.zarr"
        if not config_path.exists() or not metrics_path.exists():
            print(f"Skipping {run_folder.name} (missing config.yml or testing_metrics.zarr)")
            continue
        try:
            props = load_run_properties(config_path)
            df = extract_metrics_dataframe(metrics_path)
        except Exception as e:
            print(f"Failed to process {run_folder.name}: {e}")
            continue

        for k, v in props.items():
            df[k] = v
        run_name = run_folder.name                     # unique by construction: <experiment>_seed_<S>
        df["run_name"] = run_name
        out = OUTPUT_DIR / f"{run_name}.csv"
        df.to_csv(out, index=False)
        print(f"Wrote {out}  ({len(df)} rows)")
        all_runs.append(df)

    if all_runs:
        combined = pd.concat(all_runs, ignore_index=True)
        combined.to_csv(OUTPUT_DIR / "all_runs_combined.csv", index=False)
        print(f"\nWrote combined file ({len(combined)} rows, {combined.run_name.nunique()} runs)")


if __name__ == "__main__":
    main()
