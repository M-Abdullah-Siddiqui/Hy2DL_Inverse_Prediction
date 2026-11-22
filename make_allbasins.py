"""
All-basin figures (all 221 basins together, seed 100 for time series, all seeds for NSE).

Run from ~/Hy2DL-Testing on the login node:
    python3 make_allbasins.py

Output (new files, nothing overwritten):
    results/summaries/figures_22Nov/
        10_regional_timeseries.png   basin-average observed vs. predicted, 3 largest regional events
        11_nse_cdf.png               distribution of per-basin NSE (all basins, all seeds)
        12_obs_vs_pred_density.png   observed vs. predicted, every basin and hour
        all_basins_22Nov.pdf         the three figures in one PDF
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LogNorm

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
OUT = RES / "summaries" / "figures_22Nov"
SEED = 100
TARGETS = ["precipitation_mean", "precipitation_max"]
TLABEL = {"precipitation_mean": "Mean precipitation", "precipitation_max": "Max precipitation"}

KEY = [
    ("LSTM_CAMELS_DE_1h_noQ", "LSTM, no discharge", "#9467bd"),
    ("LSTM_CAMELS_DE_1h_lead12", "LSTM, 12h lead", "#ff7f0e"),
    ("LSTM_CAMELS_DE_1h_Q_F48", "LSTM, 48h window", "#1f77b4"),
    ("LSTM_CAMELS_DE_1h_Q_F48_MF8ep", "LSTM, 48h window + MF", "#d62728"),
    ("BiLSTM_CAMELS_DE_1h_Q_F48", "BiLSTM, 48h window", "#2ca02c"),
]
DENSITY = [KEY[0], KEY[3]]  # no discharge vs. best model


def open_run(exp):
    p = RES / f"{exp}_seed_{SEED}" / "testing_results.zarr"
    return xr.open_zarr(p) if p.exists() else None


def regional_mean(ds, t):
    obs = ds["y_obs"].sel(feature=t)
    sim = ds["y_sim"].sel(feature=t)
    both = obs.notnull() & sim.notnull()
    return (obs.where(both).mean("gauge_id").compute().to_series(),
            sim.where(both).mean("gauge_id").compute().to_series())


def pick_events(obs, n=3, before=48, after=72):
    s = obs.dropna().copy()
    ev = []
    while len(ev) < n and len(s):
        t = s.idxmax()
        ev.append((t - pd.Timedelta(hours=before), t + pd.Timedelta(hours=after)))
        s = s[(s.index < t - pd.Timedelta(days=7)) | (s.index > t + pd.Timedelta(days=7))]
    return sorted(ev)


def fig_regional(pdf):
    series = {}
    for exp, lab, col in KEY:
        ds = open_run(exp)
        if ds is None:
            print(f"  skip {exp}: no testing_results.zarr")
            continue
        series[exp] = {t: regional_mean(ds, t) for t in TARGETS}
        print(f"  regional mean done: {lab}")
    ref = series.get("LSTM_CAMELS_DE_1h_Q_F48_MF8ep") or next(iter(series.values()))
    events = pick_events(ref["precipitation_mean"][0])

    fig, axes = plt.subplots(len(events), 2, figsize=(14, 3.1 * len(events)), squeeze=False)
    for i, (a, b) in enumerate(events):
        for j, t in enumerate(TARGETS):
            ax = axes[i, j]
            obs = ref[t][0].loc[a:b]
            ax.fill_between(obs.index, 0, obs.values, step="mid", color="k", alpha=0.18, label="Observed")
            for exp, lab, col in KEY:
                if exp in series:
                    sim = series[exp][t][1].loc[a:b]
                    ax.plot(sim.index, sim.values, color=col, lw=1.3 if "MF" in exp else 1.0, label=lab)
            ax.set_title(f"{TLABEL[t]} – regional event {i + 1}: {a:%d %b %Y}", fontsize=9)
            ax.set_ylabel("mm/h (average of 221 basins)")
            ax.tick_params(labelsize=7)
            if i == 0:
                ax.legend(fontsize=7, loc="upper right")
    fig.suptitle(f"All basins: hourly precipitation averaged over 221 basins – 3 largest regional events (seed {SEED})",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "10_regional_timeseries.png", dpi=150)
    pdf.savefig(fig)
    plt.close(fig)


def fig_cdf(pdf):
    df = pd.read_csv(RES / "summaries" / "all_runs_combined.csv")
    df = df[(df["metric"].str.lower() == "nse") & df["feature"].isin(TARGETS)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, t in zip(axes, TARGETS):
        for exp, lab, col in KEY:
            # per basin: average over the 3 seeds
            s = df[(df["experiment_name"] == exp) & (df["feature"] == t)]
            if s.empty:
                continue
            v = np.sort(s.groupby("gauge_id")["value"].mean().dropna().values)
            frac = 1 - np.arange(len(v)) / len(v)   # share of basins with NSE >= value
            ax.step(v, frac * 100, where="post", color=col, lw=1.6 if "MF" in exp else 1.2,
                    label=f"{lab} (median {np.median(v):.2f})")
        ax.set_title(TLABEL[t])
        ax.set_xlabel("Test NSE per basin (mean of 3 seeds)")
        ax.set_xlim(-0.2, 0.8)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower left")
    axes[0].set_ylabel("Basins with NSE ≥ x (%)")
    fig.suptitle("All basins: distribution of test NSE over 221 basins", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "11_nse_cdf.png", dpi=150)
    pdf.savefig(fig)
    plt.close(fig)


def fig_density(pdf):
    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    for r, (exp, lab, _) in enumerate(DENSITY):
        ds = open_run(exp)
        if ds is None:
            continue
        for c, t in enumerate(TARGETS):
            ax = axes[r, c]
            obs = ds["y_obs"].sel(feature=t).values.ravel()
            sim = ds["y_sim"].sel(feature=t).values.ravel()
            ok = np.isfinite(obs) & np.isfinite(sim)
            obs, sim = obs[ok], sim[ok]
            lim = float(np.quantile(obs, 0.9999))
            hb = ax.hexbin(obs, sim, gridsize=70, extent=(0, lim, 0, lim), norm=LogNorm(), cmap="viridis", mincnt=1)
            ax.plot([0, lim], [0, lim], "r--", lw=1)
            ax.set_xlim(0, lim)
            ax.set_ylim(0, lim)
            ax.set_xlabel("Observed (mm/h)")
            ax.set_ylabel("Predicted (mm/h)")
            ax.set_title(f"{lab} – {TLABEL[t]}", fontsize=10)
            fig.colorbar(hb, ax=ax, label="Number of basin-hours")
        print(f"  density done: {lab}")
    fig.suptitle(f"All basins and all test hours: observed vs. predicted (seed {SEED}); red line = perfect", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "12_obs_vs_pred_density.png", dpi=150)
    pdf.savefig(fig)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with PdfPages(OUT / "all_basins_22Nov.pdf") as pdf:
        print("Regional time series...")
        fig_regional(pdf)
        print("NSE distribution...")
        fig_cdf(pdf)
        print("Observed vs. predicted density...")
        fig_density(pdf)
    print("Saved to", OUT)


if __name__ == "__main__":
    main()
