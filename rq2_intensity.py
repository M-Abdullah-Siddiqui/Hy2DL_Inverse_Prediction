"""
RQ2: how well are low vs. high precipitation hours reconstructed?

Reads existing test predictions (results/<run>_seed_<s>/testing_results.zarr); no GPU, no training.
Run from ~/Hy2DL-Testing on the login node:
    python3 rq2_intensity.py

Classes by OBSERVED hourly value (mm/h), separately for mean and max precipitation:
    dry < 0.1 · light 0.1–1 · moderate 1–5 · heavy >= 5 · top1 = top 1 % of wet hours per basin
Writes (new files only):
    results/summaries/rq2_intensity_pooled.csv     one row per run, seed, target, class (all basins pooled)
    results/summaries/rq2_intensity_perbasin.csv   same per basin (for attribute analysis)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
RUNS = ["LSTM_CAMELS_DE_1h_noQ", "LSTM_CAMELS_DE_1h_lead12", "LSTM_CAMELS_DE_1h_Q_F48",
        "LSTM_CAMELS_DE_1h_Q_F48_MF8ep", "BiLSTM_CAMELS_DE_1h_Q_F48", "LSTM_CAMELS_DE_1h_noQ_MF8ep"]
SEEDS = [100, 200, 300]
TARGETS = ["precipitation_mean", "precipitation_max"]
EDGES = [("dry", -np.inf, 0.1), ("light", 0.1, 1.0), ("moderate", 1.0, 5.0), ("heavy", 5.0, np.inf)]
WET = 0.1


def stats(o, s):
    n = o.size
    if n == 0:
        return dict(n=0)
    return dict(n=int(n), obs_mean=float(o.mean()), sim_mean=float(s.mean()),
                rel_bias_pct=float(100 * (s.sum() - o.sum()) / o.sum()) if o.sum() > 0 else np.nan,
                rmse=float(np.sqrt(((s - o) ** 2).mean())), mae=float(np.abs(s - o).mean()),
                median_ratio=float(np.median(s / o)) if (o > 0).all() else np.nan,
                share_detected=float((s >= WET).mean()))


def main():
    out_p = RES / "summaries" / "rq2_intensity_pooled.csv"
    out_b = RES / "summaries" / "rq2_intensity_perbasin.csv"
    pooled, perb = [], []
    for run in RUNS:
        for seed in SEEDS:
            p = RES / f"{run}_seed_{seed}" / "testing_results.zarr"
            if not p.exists():
                print("skip (no predictions):", p.name if False else f"{run}_seed_{seed}")
                continue
            ds = xr.open_zarr(p)
            gauges = ds["gauge_id"].values
            for t in TARGETS:
                O = ds["y_obs"].sel(feature=t).values  # (gauge, date)
                S = ds["y_sim"].sel(feature=t).values
                S = np.clip(S, 0, None)  # negative rain is physically zero
                ok = np.isfinite(O) & np.isfinite(S)
                # detection scores over all valid hours
                o_all, s_all = O[ok], S[ok]
                pod = float(((o_all >= WET) & (s_all >= WET)).sum() / max((o_all >= WET).sum(), 1))
                far = float(((o_all < WET) & (s_all >= WET)).sum() / max((s_all >= WET).sum(), 1))
                pooled.append(dict(run=run, seed=seed, target=t, cls="all", pod=pod, far=far, **stats(o_all, s_all)))
                top_mask = np.zeros_like(ok)
                for g in range(O.shape[0]):
                    og = O[g][ok[g]]
                    wet = og[og >= WET]
                    if wet.size:
                        thr = np.quantile(wet, 0.99)
                        top_mask[g] = ok[g] & (O[g] >= thr)
                    for name, lo, hi in EDGES:
                        m = ok[g] & (O[g] >= lo) & (O[g] < hi)
                        perb.append(dict(run=run, seed=seed, target=t, gauge_id=gauges[g], cls=name, **stats(O[g][m], S[g][m])))
                    if wet.size:
                        m = top_mask[g]
                        perb.append(dict(run=run, seed=seed, target=t, gauge_id=gauges[g], cls="top1", **stats(O[g][m], S[g][m])))
                for name, lo, hi in EDGES:
                    m = ok & (O >= lo) & (O < hi)
                    pooled.append(dict(run=run, seed=seed, target=t, cls=name, **stats(O[m], S[m])))
                pooled.append(dict(run=run, seed=seed, target=t, cls="top1", **stats(O[top_mask], S[top_mask])))
            print("done:", run, seed)
    pd.DataFrame(pooled).to_csv(out_p, index=False)
    pd.DataFrame(perb).to_csv(out_b, index=False)
    df = pd.DataFrame(pooled)
    show = df[df.target == "precipitation_mean"].groupby(["run", "cls"])[["n", "obs_mean", "sim_mean", "rel_bias_pct", "rmse"]].mean().round(3)
    print(show.to_string())
    print("Saved:", out_p, out_b)


if __name__ == "__main__":
    main()
