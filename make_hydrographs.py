"""
Thesis figures: (1) NSE comparison of all run types (mean + max precipitation only),
(2) hourly time series (observed vs. predicted precipitation) for selected basins and events.

Run from ~/Hy2DL-Testing on the login node (CPU only, reads results, writes nothing else):
    python3 make_hydrographs.py
Optional:
    python3 make_hydrographs.py --basins DE110000 DE111590 --seed 100 --events 3

Output (new folder, nothing overwritten):
    results/summaries/figures_22Nov/
        01_nse_comparison.png
        02_overview_<basin>.png         observed + key models in one plot, per basin
        03_<basin>_<run>.png            one figure per run type and basin
        all_hydrographs_22Nov.pdf       everything in one PDF
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
OUT = RES / "summaries" / "figures_22Nov"
TARGETS = ["precipitation_mean", "precipitation_max"]
TLABEL = {"precipitation_mean": "Mean precipitation", "precipitation_max": "Max precipitation"}

# (experiment_name, short label, group) in presentation order
RUNS = [
    ("SEASON_CAMELS_DE_1h_HOYHODonly", "Season only (HOY+HOD)", "No discharge"),
    ("LSTM_CAMELS_DE_1h_noQ", "LSTM, no discharge", "No discharge"),
    ("LSTM_CAMELS_DE_1h_noQ_HOYHOD", "LSTM, no discharge + HOY/HOD", "No discharge"),
    ("LSTM_CAMELS_DE_1h_noQ_MF8ep", "LSTM, no discharge + MF", "No discharge"),
    ("BiLSTM_CAMELS_DE_1h_noQ_F48", "BiLSTM, no discharge", "No discharge"),
    ("LSTM_CAMELS_DE_1h_lead12", "LSTM, 12h lead", "Lead columns"),
    ("LSTM_CAMELS_DE_1h_lead24", "LSTM, 24h lead", "Lead columns"),
    ("LSTM_CAMELS_DE_1h_lead36", "LSTM, 36h lead", "Lead columns"),
    ("LSTM_CAMELS_DE_1h_lead48", "LSTM, 48h lead", "Lead columns"),
    ("LSTM_CAMELS_DE_1h_benchmark", "LSTM, all 4 leads", "Lead columns"),
    ("LSTM_CAMELS_DE_1h_lead12_HOYHOD", "LSTM, 12h lead + HOY/HOD", "Lead columns"),
    ("LSTM_CAMELS_DE_1h_lead12_MF8ep", "LSTM, 12h lead + MF", "Lead columns"),
    ("LSTM_CAMELS_DE_1h_Q_F48", "LSTM, 48h window", "48h window"),
    ("LSTM_CAMELS_DE_1h_Q_F48_HOYHOD", "LSTM, 48h window + HOY/HOD", "48h window"),
    ("LSTM_CAMELS_DE_1h_Q_F48_MF8ep", "LSTM, 48h window + MF", "48h window"),
    ("BiLSTM_CAMELS_DE_1h_Q_F48", "BiLSTM, 48h window (20 ep)", "48h window"),
    ("BiLSTM_CAMELS_DE_1h_Q_F48_preview8ep", "BiLSTM, 48h window (8 ep)", "48h window"),
    ("BiLSTM_CAMELS_DE_1h_Q_F48_HOYHOD", "BiLSTM, 48h window + HOY/HOD", "48h window"),
    ("BiLSTM_CAMELS_DE_1h_Q_F48_preview8ep_HOYHOD", "BiLSTM 8 ep + HOY/HOD", "48h window"),
    ("BiLSTM_CAMELS_DE_1h_Q_F48_MF8ep", "BiLSTM, 48h window + MF", "48h window"),
]
LABEL = {e: l for e, l, _ in RUNS}

# models shown together on the overview figure
OVERVIEW = [
    ("LSTM_CAMELS_DE_1h_noQ", "#9467bd"),
    ("LSTM_CAMELS_DE_1h_lead12", "#ff7f0e"),
    ("LSTM_CAMELS_DE_1h_Q_F48", "#1f77b4"),
    ("LSTM_CAMELS_DE_1h_Q_F48_MF8ep", "#d62728"),
    ("BiLSTM_CAMELS_DE_1h_Q_F48", "#2ca02c"),
]
BEST = "LSTM_CAMELS_DE_1h_Q_F48_MF8ep"


def load_nse():
    df = pd.read_csv(RES / "summaries" / "all_runs_combined.csv")
    df = df[(df["metric"].str.lower() == "nse") & (df["feature"].isin(TARGETS))]
    return df


def fig_nse(df, pdf):
    per_seed = df.groupby(["experiment_name", "feature", "random_seed"])["value"].mean().reset_index()
    agg = per_seed.groupby(["experiment_name", "feature"])["value"].agg(["mean", "min", "max"]).reset_index()
    runs = [r for r in RUNS if r[0] in set(agg["experiment_name"])]

    fig, ax = plt.subplots(figsize=(10, 0.42 * len(runs) + 1.6))
    y = np.arange(len(runs))
    colors = {"precipitation_mean": "#1f77b4", "precipitation_max": "#ff7f0e"}
    for k, t in enumerate(TARGETS):
        sub = agg[agg["feature"] == t].set_index("experiment_name")
        m = np.array([sub.loc[e, "mean"] for e, _, _ in runs])
        lo = m - np.array([sub.loc[e, "min"] for e, _, _ in runs])
        hi = np.array([sub.loc[e, "max"] for e, _, _ in runs]) - m
        yy = y + (k - 0.5) * 0.38
        ax.barh(yy, m, height=0.36, color=colors[t], label=TLABEL[t], xerr=[lo, hi], capsize=2)
        for yi, v in zip(yy, m):
            ax.text(max(v, 0) + 0.008, yi, f"{v:.3f}", va="center", fontsize=7)
    ax.set_yticks(y)
    ax.set_yticklabels([l for _, l, _ in runs], fontsize=8)
    ax.invert_yaxis()
    prev = None
    for i, (_, _, g) in enumerate(runs):
        if prev is not None and g != prev:
            ax.axhline(i - 0.5, color="k", lw=0.6)
        prev = g
    ax.set_xlabel("Test NSE (mean over basins; bar = mean of 3 seeds, whisker = seed min–max)")
    ax.set_xlim(min(-0.02, agg["mean"].min() - 0.02), 0.62)
    ax.axvline(0, color="k", lw=0.5)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Test NSE of all run types – mean and max precipitation (2020–2024)")
    fig.tight_layout()
    fig.savefig(OUT / "01_nse_comparison.png", dpi=150)
    pdf.savefig(fig)
    plt.close(fig)


def pick_basins(df, seed):
    s = df[(df["experiment_name"] == BEST) & (df["random_seed"] == seed) & (df["feature"] == "precipitation_mean")]
    s = s.dropna(subset=["value"]).sort_values("value")
    med = s.iloc[len(s) // 2]["gauge_id"]
    good = s.iloc[int(len(s) * 0.9)]["gauge_id"]
    return [(good, "good basin (90th percentile)"), (med, "typical basin (median)")]


def open_run(exp, seed):
    p = RES / f"{exp}_seed_{seed}" / "testing_results.zarr"
    if not p.exists():
        return None
    return xr.open_zarr(p)


def series(ds, basin):
    b = ds.sel(gauge_id=basin).load()
    return {t: (b["y_obs"].sel(feature=t).to_series(), b["y_sim"].sel(feature=t).to_series()) for t in TARGETS}


def pick_events(obs, n, before=48, after=72):
    s = obs.dropna().copy()
    events = []
    while len(events) < n and len(s):
        t = s.idxmax()
        events.append((t - pd.Timedelta(hours=before), t + pd.Timedelta(hours=after)))
        s = s[(s.index < t - pd.Timedelta(days=7)) | (s.index > t + pd.Timedelta(days=7))]
    return sorted(events)


def nse_lookup(df, exp, seed, basin):
    s = df[(df["experiment_name"] == exp) & (df["random_seed"] == seed) & (df["gauge_id"] == basin)]
    return {r["feature"]: r["value"] for _, r in s.iterrows()}


def fig_overview(basin, desc, events, data, df, seed, pdf):
    fig, axes = plt.subplots(len(events), 2, figsize=(14, 3.0 * len(events)), squeeze=False)
    for i, (a, b) in enumerate(events):
        for j, t in enumerate(TARGETS):
            ax = axes[i, j]
            first = next(iter(data.values()))
            obs = first[t][0].loc[a:b]
            ax.fill_between(obs.index, 0, obs.values, step="mid", color="k", alpha=0.18, label="Observed")
            for exp, col in OVERVIEW:
                if exp not in data:
                    continue
                sim = data[exp][t][1].loc[a:b]
                nse = nse_lookup(df, exp, seed, basin).get(t, np.nan)
                ax.plot(sim.index, sim.values, color=col, lw=1.1, label=f"{LABEL[exp]} (NSE {nse:.2f})")
            ax.set_title(f"{TLABEL[t]} – event {i + 1}: {a:%d %b %Y}", fontsize=9)
            ax.set_ylabel("mm/h")
            ax.tick_params(labelsize=7)
            if i == 0:
                ax.legend(fontsize=6.5, loc="upper right")
    fig.suptitle(f"Basin {basin} – {desc}: observed vs. key models (seed {seed}; NSE = whole test period)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / f"02_overview_{basin}.png", dpi=150)
    pdf.savefig(fig)
    plt.close(fig)


def fig_run(basin, desc, events, exp, d, df, seed, pdf):
    nse = nse_lookup(df, exp, seed, basin)
    fig, axes = plt.subplots(len(events), 2, figsize=(14, 2.6 * len(events)), squeeze=False)
    for i, (a, b) in enumerate(events):
        for j, t in enumerate(TARGETS):
            ax = axes[i, j]
            obs, sim = d[t][0].loc[a:b], d[t][1].loc[a:b]
            ax.fill_between(obs.index, 0, obs.values, step="mid", color="k", alpha=0.18, label="Observed")
            ax.plot(sim.index, sim.values, color="#d62728", lw=1.2, label="Predicted")
            ax.set_title(f"{TLABEL[t]} – event {i + 1}: {a:%d %b %Y}", fontsize=9)
            ax.set_ylabel("mm/h")
            ax.tick_params(labelsize=7)
            if i == 0 and j == 0:
                ax.legend(fontsize=7)
    fig.suptitle(
        f"{LABEL[exp]} – basin {basin} ({desc}), seed {seed} – test NSE: mean {nse.get(TARGETS[0], np.nan):.2f}, "
        f"max {nse.get(TARGETS[1], np.nan):.2f}",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(OUT / f"03_{basin}_{exp}.png", dpi=120)
    pdf.savefig(fig)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--basins", nargs="*", default=None)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--events", type=int, default=3)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    df = load_nse()
    basins = [(b, "selected basin") for b in args.basins] if args.basins else pick_basins(df, args.seed)
    print("Basins:", basins)

    with PdfPages(OUT / "all_hydrographs_22Nov.pdf") as pdf:
        fig_nse(df, pdf)
        print("NSE comparison done")
        datasets = {}
        for exp, _, _ in RUNS:
            ds = open_run(exp, args.seed)
            if ds is None:
                print(f"  no testing_results.zarr for {exp}_seed_{args.seed} -> skipped")
            else:
                datasets[exp] = ds
        for basin, desc in basins:
            data = {exp: series(ds, basin) for exp, ds in datasets.items()}
            ref = data.get(BEST) or next(iter(data.values()))
            events = pick_events(ref["precipitation_mean"][0], args.events)
            fig_overview(basin, desc, events, data, df, args.seed, pdf)
            for exp, _, _ in RUNS:
                if exp in data:
                    fig_run(basin, desc, events, exp, data[exp], df, args.seed, pdf)
            print(f"Basin {basin}: {len(data)} runs plotted")
    print("Saved to", OUT)


if __name__ == "__main__":
    main()
