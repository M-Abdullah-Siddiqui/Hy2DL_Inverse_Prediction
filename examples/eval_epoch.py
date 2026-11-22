"""
Evaluate saved checkpoints (model_epoch_N) of existing runs on the TEST period.

Nothing existing is changed:
  - reads   <run>/config.yml, <run>/scaler.yml, <run>/model/model_epoch_N
  - writes  <run>/epoch_eval/testing_results_epoch{N}.zarr   (predictions)
            <run>/epoch_eval/testing_metrics_epoch{N}.csv    (NSE/RMSE per basin)
  - run.log and testing_metrics.zarr are not touched (summarize_results.py unaffected)

If testing_results_epoch{N}.zarr already exists, the GPU step is skipped and only the
metrics are computed from it, so --metrics-only works on the login node without a GPU.

Usage (from ~/Hy2DL-Testing/examples):
  python3 eval_epoch.py --runs LSTM_CAMELS_DE_1h_Q_F48_seed_100 --epochs 8
  python3 eval_epoch.py --runs RUN_A RUN_B --epochs 4 8 --metrics-only
"""
import argparse
import logging
import os
import sys
import time
from pathlib import Path

import xarray as xr


def summarize(df, run, ep):
    nse = df[df["metric"] == "nse"]
    out = nse.groupby("feature")["value"].agg(["mean", "median"]).round(3)
    print(f"=== {run} | epoch {ep} | test NSE over {nse['gauge_id'].nunique()} basins ===")
    print(out.to_string())


def metrics_from_zarr(zarr_path, csv_path, config_metrics, distribution):
    from hy2dl.evaluation import calculate_metrics

    res = xr.open_zarr(zarr_path)
    metrics = calculate_metrics(ds_results=res, metric_name=config_metrics, distribution=distribution)
    df = metrics.to_dataframe(name="value").reset_index()  # calculate_metrics returns an unnamed DataArray
    df.to_csv(csv_path, index=False)
    return df


def main():
    os.chdir(sys.path[0])  # same working directory as lstm_rainfall_runoff.py
    base_dir = Path.cwd().resolve()

    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True, help="run folder names inside ../results")
    parser.add_argument("--epochs", type=int, nargs="+", required=True)
    parser.add_argument("--metrics-only", action="store_true",
                        help="only compute metrics from existing testing_results_epochN.zarr (no GPU needed)")
    args = parser.parse_args()

    from hy2dl.utils.config import Config

    log = logging.getLogger("epoch_eval")
    if not log.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("%(asctime)s - %(message)s", "%H:%M:%S"))
        log.addHandler(h)
        log.setLevel(logging.INFO)

    for run in args.runs:
        run_dir = (base_dir / "../results" / run).resolve()
        if not (run_dir / "config.yml").exists():
            log.info(f"SKIP {run}: no config.yml")
            continue
        out_dir = run_dir / "epoch_eval"
        out_dir.mkdir(exist_ok=True)

        import yaml
        with open(run_dir / "config.yml") as fh:
            cfg_dict = yaml.safe_load(fh)
        if args.metrics_only:
            cfg_dict["device"] = "cpu"  # login node has no GPU; metrics need none
            cfg_dict["num_workers"] = min(int(cfg_dict.get("num_workers", 1) or 1), max((os.cpu_count() or 2) - 1, 1))
        config = Config(cfg_dict, base_dir=base_dir)
        if config.path_save_folder != run_dir:
            log.info(f"SKIP {run}: config points to {config.path_save_folder}")
            continue
        config.logger = log  # console only, run.log stays untouched

        testing_dataset = None
        for ep in args.epochs:
            zarr_path = out_dir / f"testing_results_epoch{ep}.zarr"
            csv_path = out_dir / f"testing_metrics_epoch{ep}.csv"
            if csv_path.exists():
                import pandas as pd
                log.info(f"{run} epoch {ep}: metrics already exist, showing them")
                summarize(pd.read_csv(csv_path), run, ep)
                continue

            if not (zarr_path / ".zmetadata").exists():
                if args.metrics_only:
                    log.info(f"SKIP {run} epoch {ep}: no predictions yet (needs a GPU run)")
                    continue
                ckpt = run_dir / "model" / f"model_epoch_{ep}"
                if not ckpt.exists():
                    log.info(f"SKIP {run} epoch {ep}: {ckpt.name} not found")
                    continue
                import torch
                from hy2dl.datasetzoo import get_dataset
                from hy2dl.evaluation import get_tester
                from hy2dl.modelzoo import get_model

                if testing_dataset is None:
                    testing_dataset = get_dataset(config)(cfg=config, time_period="testing")
                    testing_dataset.setup_dataset(check_nan=False, path_scaler=run_dir / "scaler.yml")
                model = get_model(config).to(config.device)
                model.load_state_dict(torch.load(ckpt, map_location=config.device))
                config.path_save_zarr = str(zarr_path)
                tester = get_tester(config)(cfg=config, evaluation_dataset=testing_dataset)
                t0 = time.time()
                tester.evaluate_model(model=model)
                log.info(f"{run} epoch {ep}: predictions done in {time.time() - t0:.0f} s")

            df = metrics_from_zarr(zarr_path, csv_path, config.testing_metrics, config.distribution)
            summarize(df, run, ep)


# Guard needed: Hy2DL builds datasets with a dask LocalCluster, whose worker
# processes re-import this file. Without the guard they re-run everything and hang.
if __name__ == "__main__":
    main()
