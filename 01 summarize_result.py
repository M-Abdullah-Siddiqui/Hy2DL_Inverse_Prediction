"""
Scan the `results/` folder for every completed Hy2DL run, pull the testing
metrics out of each run's `testing_metrics.zarr`, and write one summary CSV
per run into `results/summaries/`. Each output file is named after the run's
own experiment_name (already descriptive, e.g. LSTM_CAMELS_DE_1h_lead12_seed_100),
plus its key config properties in the filename for quick identification.

Also writes one combined CSV (`results/summaries/all_runs_combined.csv`)
stacking every run together with a `run_name` column, ready for plotting.

Usage (run from the project root, e.g. Hy2DL-Testing/):
    python3 summarize_results.py
"""

from pathlib import Path

import pandas as pd
import xarray as xr
import yaml

RESULTS_DIR = Path("results")
OUTPUT_DIR = RESULTS_DIR / "summaries"


def load_run_properties(config_path: Path) -> dict:
    """Pull a few identifying fields out of a run's config.yml."""
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    # Try to detect which discharge_lead_Xh column (if any) was used
    lead_hours = None
    dynamic_1h = cfg.get("dynamic_input", {}).get("1h", [])
    for col in dynamic_1h:
        if col.startswith("discharge_lead_"):
            lead_hours = col.replace("discharge_lead_", "").replace("h", "")
            break

    return {
        "experiment_name": cfg.get("experiment_name", "unknown"),
        "random_seed": cfg.get("random_seed", "unknown"),
        "lead_hours": lead_hours,
        "hidden_size": cfg.get("hidden_size", "unknown"),
        "epochs": cfg.get("epochs", "unknown"),
    }


def extract_metrics_dataframe(zarr_path: Path) -> pd.DataFrame:
    """
    Open testing_metrics.zarr and return a tidy dataframe with one row per
    (gauge_id, metric) pair. Handles the standard Hy2DL layout where metrics
    are stored as a DataArray with a 'metric' coordinate.
    """
    ds = xr.open_zarr(zarr_path)

    # Find the main data variable (usually the only one)
    var_names = list(ds.data_vars)
    if not var_names:
        raise ValueError(f"No data variables found in {zarr_path}")
    var_name = var_names[0]

    df = ds[var_name].to_dataframe().reset_index()

    # Rename the value column to something readable
    df = df.rename(columns={var_name: "value"})

    return df


def describe_run_folder_name(run_folder: Path, props: dict) -> str:
    """Build a descriptive filename from run properties."""
    parts = [props["experiment_name"]]
    if props["lead_hours"] is not None:
        parts.append(f"lead{props['lead_hours']}h")
    if props["random_seed"] != "unknown":
        parts.append(f"seed{props['random_seed']}")
    return "_".join(str(p) for p in parts)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_runs = []
    run_folders = sorted([p for p in RESULTS_DIR.iterdir() if p.is_dir() and p.name != "summaries"])

    if not run_folders:
        print(f"No run folders found under {RESULTS_DIR}/")
        return

    for run_folder in run_folders:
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

        # Attach run properties as columns
        for key, val in props.items():
            df[key] = val

        run_label = describe_run_folder_name(run_folder, props)
        out_path = OUTPUT_DIR / f"{run_label}.csv"
        df.to_csv(out_path, index=False)
        print(f"Wrote {out_path}  ({len(df)} rows)")

        df["run_name"] = run_label
        all_runs.append(df)

    if all_runs:
        combined = pd.concat(all_runs, ignore_index=True)
        combined_path = OUTPUT_DIR / "all_runs_combined.csv"
        combined.to_csv(combined_path, index=False)
        print(f"\nWrote combined file: {combined_path}  ({len(combined)} rows total)")


if __name__ == "__main__":
    main()