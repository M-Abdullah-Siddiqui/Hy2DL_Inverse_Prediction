import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import xarray as xr
import yaml
from matplotlib.backends.backend_pdf import PdfPages

RESULTS_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = RESULTS_DIR / "summaries"
SKIP_DIRS = {"summaries", ".ipynb_checkpoints"}


def load_run_properties(config_path: Path) -> dict:
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    dynamic_1h = cfg.get("dynamic_input", {}).get("1h", [])
    lead_cols = [c for c in dynamic_1h if c.startswith("discharge_lead_")]

    lead_hours = None
    if len(lead_cols) == 1:
        match = re.search(r"discharge_lead_(\d+)h", lead_cols[0])
        if match:
            lead_hours = int(match.group(1))

    return {
        "experiment_name": cfg.get("experiment_name", "unknown"),
        "random_seed": cfg.get("random_seed", "unknown"),
        "lead_hours": lead_hours,
        "n_lead_cols": len(lead_cols),
        "hidden_size": cfg.get("hidden_size", "unknown"),
        "epochs": cfg.get("epochs", "unknown"),
    }


def extract_metrics_dataframe(zarr_path: Path) -> pd.DataFrame:
    ds = xr.open_zarr(zarr_path)
    var_names = list(ds.data_vars)
    if not var_names:
        raise ValueError(f"No data variables found in {zarr_path}")
    var_name = var_names[0]
    df = ds[var_name].to_dataframe().reset_index()
    df = df.rename(columns={var_name: "value"})
    return df


def describe_run_folder_name(props: dict) -> str:
    parts = [props["experiment_name"]]
    if props["lead_hours"] is not None:
        parts.append(f"lead{props['lead_hours']}h")
    if props["random_seed"] != "unknown":
        parts.append(f"seed{props['random_seed']}")
    return "_".join(str(p) for p in parts)


def extract_all_runs() -> pd.DataFrame:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_runs = []
    run_folders = sorted(
        p for p in RESULTS_DIR.iterdir()
        if p.is_dir() and p.name not in SKIP_DIRS
    )

    if not run_folders:
        print(f"No run folders found under {RESULTS_DIR}/")
        return pd.DataFrame()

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

        for key, val in props.items():
            df[key] = val

        run_label = describe_run_folder_name(props)
        df["run_name"] = run_label

        out_path = OUTPUT_DIR / f"{run_label}.csv"
        df.to_csv(out_path, index=False)
        print(f"Wrote {out_path}  ({len(df)} rows)")

        all_runs.append(df)

    if not all_runs:
        return pd.DataFrame()

    combined = pd.concat(all_runs, ignore_index=True)
    combined_path = OUTPUT_DIR / "all_runs_combined.csv"
    combined.to_csv(combined_path, index=False)
    print(f"\nWrote combined file: {combined_path}  ({len(combined)} rows total)")
    return combined


def build_comparison_pdf(combined: pd.DataFrame):
    if combined.empty:
        print("No data to plot — skipping PDF.")
        return

    out_pdf = OUTPUT_DIR / "results_comparison.pdf"

    with PdfPages(out_pdf) as pdf:
        nse = combined[combined["metric"] == "nse"]
        if not nse.empty:
            summary = nse.groupby("run_name")["value"].mean().sort_values()
            fig, ax = plt.subplots(figsize=(9, 5))
            ax.bar(summary.index, summary.values, color="tab:blue")
            ax.set_ylabel("Mean NSE (all features, all basins)")
            ax.set_title("Mean NSE by run")
            ax.set_xticklabels(summary.index, rotation=45, ha="right")
            ax.grid(alpha=0.3, axis="y")
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

        lead_df = nse[nse["lead_hours"].notna()]
        if not lead_df.empty:
            fig, ax = plt.subplots(figsize=(8, 5))
            for feature, sub in lead_df.groupby("feature"):
                by_lead = sub.groupby("lead_hours")["value"].mean().sort_index()
                ax.plot(by_lead.index, by_lead.values, marker="o", label=feature)
            ax.set_xlabel("Discharge lead time (hours)")
            ax.set_ylabel("Mean NSE")
            ax.set_title("Model skill vs. discharge lead time")
            ax.legend()
            ax.grid(alpha=0.3)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
        else:
            print("No single-lead-time runs found — skipping lead-time page.")

        if not nse.empty:
            run_order = nse.groupby("run_name")["value"].mean().sort_values().index
            box_data = [nse[nse["run_name"] == r]["value"].dropna().values for r in run_order]
            fig, ax = plt.subplots(figsize=(9, 5))
            ax.boxplot(box_data, labels=run_order, showfliers=False)
            ax.set_ylabel("NSE")
            ax.set_title("Per-basin NSE distribution by run")
            ax.set_xticklabels(run_order, rotation=45, ha="right")
            ax.grid(alpha=0.3, axis="y")
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

        rmse = combined[combined["metric"] == "rmse"]
        if not rmse.empty:
            summary = rmse.groupby("run_name")["value"].mean().sort_values()
            fig, ax = plt.subplots(figsize=(9, 5))
            ax.bar(summary.index, summary.values, color="tab:orange")
            ax.set_ylabel("Mean RMSE (all features, all basins)")
            ax.set_title("Mean RMSE by run")
            ax.set_xticklabels(summary.index, rotation=45, ha="right")
            ax.grid(alpha=0.3, axis="y")
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

    print(f"Wrote {out_pdf}")


def main():
    combined = extract_all_runs()
    build_comparison_pdf(combined)


if __name__ == "__main__":
    main()
