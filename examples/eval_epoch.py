"""
Evaluate a saved checkpoint (model_epoch_N) of an existing run on the TEST period.

Does NOT change anything that already exists in the run folder:
  - reads   <run>/config.yml, <run>/scaler.yml, <run>/model/model_epoch_N
  - writes  <run>/epoch_eval/testing_results_epoch{N}.zarr
            <run>/epoch_eval/testing_metrics_epoch{N}.csv
  - does NOT touch run.log or testing_metrics.zarr (so summarize_results.py is unaffected)

Usage (from ~/Hy2DL-Testing/examples):
  python3 eval_epoch.py --run LSTM_CAMELS_DE_1h_Q_F48_MF_seed_100 --epochs 4 6
"""
import argparse
import logging
import os
import sys
import time
from pathlib import Path

import torch
import xarray as xr

from hy2dl.datasetzoo import get_dataset
from hy2dl.evaluation import calculate_metrics, get_tester
from hy2dl.modelzoo import get_model
from hy2dl.utils.config import Config

def main():
    os.chdir(sys.path[0])  # same working directory as lstm_rainfall_runoff.py
    base_dir = Path.cwd().resolve()

    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="run folder name inside ../results")
    parser.add_argument("--epochs", type=int, nargs="+", required=True)
    args = parser.parse_args()

    run_dir = (base_dir / "../results" / args.run).resolve()
    out_dir = run_dir / "epoch_eval"
    out_dir.mkdir(exist_ok=True)

    config = Config(run_dir / "config.yml", base_dir=base_dir)
    if config.path_save_folder != run_dir:
        sys.exit(f"Config points to {config.path_save_folder}, expected {run_dir}. Stopping.")

    # console-only logger, so the run's own run.log stays untouched
    log = logging.getLogger("epoch_eval")
    if not log.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("%(asctime)s - %(message)s", "%H:%M:%S"))
        log.addHandler(h)
        log.setLevel(logging.INFO)
    config.logger = log

    Dataset = get_dataset(config)
    Tester = get_tester(config)
    testing_dataset = Dataset(cfg=config, time_period="testing")
    testing_dataset.setup_dataset(check_nan=False, path_scaler=run_dir / "scaler.yml")

    for ep in args.epochs:
        ckpt = run_dir / "model" / f"model_epoch_{ep}"
        if not ckpt.exists():
            log.info(f"SKIP epoch {ep}: {ckpt} not found")
            continue
        zarr_path = out_dir / f"testing_results_epoch{ep}.zarr"
        csv_path = out_dir / f"testing_metrics_epoch{ep}.csv"
        if csv_path.exists():
            log.info(f"SKIP epoch {ep}: {csv_path.name} already exists")
            continue

        model = get_model(config).to(config.device)
        model.load_state_dict(torch.load(ckpt, map_location=config.device))

        config.path_save_zarr = str(zarr_path)
        tester = Tester(cfg=config, evaluation_dataset=testing_dataset)
        t0 = time.time()
        tester.evaluate_model(model=model)
        res = xr.open_zarr(tester.path_zarr)
        metrics = calculate_metrics(ds_results=res, metric_name=config.testing_metrics, distribution=config.distribution)
        df = metrics.to_dataframe().reset_index()
        df.to_csv(csv_path, index=False)

        log.info(f"=== {args.run} | epoch {ep} | {time.time() - t0:.0f} s ===")
        num = df.select_dtypes("number")
        group = [c for c in df.columns if c not in num.columns and c not in ("gauge_id", "basin")]
        if group:
            print(df.groupby(group)[list(num.columns)].agg(["mean", "median"]).round(3).to_string())
        else:
            print(num.agg(["mean", "median"]).round(3).to_string())


# Guard needed: Hy2DL builds datasets with a dask LocalCluster, whose worker
# processes re-import this file. Without the guard they re-run everything and hang.
if __name__ == "__main__":
    main()
