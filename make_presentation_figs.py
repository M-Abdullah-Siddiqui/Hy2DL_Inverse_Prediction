"""
Presentation figures in the order the work was done (all 221 basins).

For every step:
  1. section page (what was tested)
  2. bar chart of all runs in the step (mean + max NSE, value on top of each bar)
  3. one page per new run: observed vs. predicted, basin average of 221 basins, 3 largest regional events
  4. comparison pages with bars + time series:
       ranking steps: best vs. 2nd best, best vs. middle, best vs. worst
       feature steps (seasonality, MF): each model without vs. with the feature

Run from ~/Hy2DL-Testing on the login node:
    python3 make_presentation_figs.py

Output (new folder, nothing overwritten):
    results/summaries/figures_presentation/
        <step>_<page>_<name>.png   one PNG per page (for slides)
        presentation_figures.pdf   all pages in order
        regional_means_seed100.csv cache of basin-average time series
"""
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
OUT = RES / "summaries" / "figures_presentation"
SEED = 100
TARGETS = ["precipitation_mean", "precipitation_max"]
TLABEL = {"precipitation_mean": "Mean precipitation", "precipitation_max": "Max precipitation"}
BAR_COL = {"precipitation_mean": "#1f77b4", "precipitation_max": "#ff7f0e"}

E = {  # short keys -> experiment names
    "all4": "LSTM_CAMELS_DE_1h_benchmark",
    "l12": "LSTM_CAMELS_DE_1h_lead12",
    "l24": "LSTM_CAMELS_DE_1h_lead24",
    "l36": "LSTM_CAMELS_DE_1h_lead36",
    "l48": "LSTM_CAMELS_DE_1h_lead48",
    "noQ": "LSTM_CAMELS_DE_1h_noQ",
    "w48": "LSTM_CAMELS_DE_1h_Q_F48",
    "bi": "BiLSTM_CAMELS_DE_1h_Q_F48",
    "bi8": "BiLSTM_CAMELS_DE_1h_Q_F48_preview8ep",
    "binoQ": "BiLSTM_CAMELS_DE_1h_noQ_F48",
    "w48_hh": "LSTM_CAMELS_DE_1h_Q_F48_HOYHOD",
    "l12_hh": "LSTM_CAMELS_DE_1h_lead12_HOYHOD",
    "noQ_hh": "LSTM_CAMELS_DE_1h_noQ_HOYHOD",
    "bi_hh": "BiLSTM_CAMELS_DE_1h_Q_F48_HOYHOD",
    "bi8_hh": "BiLSTM_CAMELS_DE_1h_Q_F48_preview8ep_HOYHOD",
    "season": "SEASON_CAMELS_DE_1h_HOYHODonly",
    "w48_mf": "LSTM_CAMELS_DE_1h_Q_F48_MF8ep",
    "l12_mf": "LSTM_CAMELS_DE_1h_lead12_MF8ep",
    "noQ_mf": "LSTM_CAMELS_DE_1h_noQ_MF8ep",
    "bi_mf": "BiLSTM_CAMELS_DE_1h_Q_F48_MF8ep",
}
LABEL = {
    "all4": "LSTM, all 4 leads", "l12": "LSTM, 12h lead", "l24": "LSTM, 24h lead", "l36": "LSTM, 36h lead",
    "l48": "LSTM, 48h lead", "noQ": "LSTM, no discharge", "w48": "LSTM, 48h window",
    "bi": "BiLSTM, 48h window (20 ep)", "bi8": "BiLSTM, 48h window (8 ep)", "binoQ": "BiLSTM, no discharge",
    "w48_hh": "LSTM, 48h window + HOY/HOD", "l12_hh": "LSTM, 12h lead + HOY/HOD",
    "noQ_hh": "LSTM, no discharge + HOY/HOD", "bi_hh": "BiLSTM 20 ep + HOY/HOD", "bi8_hh": "BiLSTM 8 ep + HOY/HOD",
    "season": "Season only (HOY/HOD)", "w48_mf": "LSTM, 48h window + MF", "l12_mf": "LSTM, 12h lead + MF",
    "noQ_mf": "LSTM, no discharge + MF", "bi_mf": "BiLSTM, 48h window + MF",
}

STEPS = [
    dict(title="Step 1 – Discharge as input: lead columns",
         text=["Discharge shifted 12, 24, 36 or 48 h ahead (one column each), or all four together.",
               "Question: which lead time helps the model most?"],
         mode="rank", runs=["all4", "l12", "l24", "l36", "l48"]),
    dict(title="Step 2 – With vs. without discharge",
         text=["Same LSTM, once with discharge (best lead, 12 h) and once with weather inputs only.",
               "Question: how much does discharge add?"],
         mode="rank", runs=["l12", "noQ"]),
    dict(title="Step 3 – 48 h future window and bidirectional LSTM",
         text=["Instead of one lead column, the model sees 96 h past + 48 h future of all inputs.",
               "Compared: normal LSTM vs. BiLSTM (20 and 8 epochs), and BiLSTM without discharge."],
         mode="rank", runs=["w48", "l12", "bi", "bi8", "binoQ"]),
    dict(title="Step 4 – Seasonality: hour of year + hour of day",
         text=["HOY (0–8783) and HOD (0–23) added as plain inputs to each model.",
               "Plus a baseline that sees only HOY and HOD."],
         mode="pairs", pairs=[("w48", "w48_hh"), ("l12", "l12_hh"), ("noQ", "noQ_hh"),
                               ("bi", "bi_hh"), ("bi8", "bi8_hh")], extra=["season"]),
    dict(title="Step 5 – Multi-frequency input (MF)",
         text=["About one year of history added: 24 weekly + 193 daily steps before the hourly window.",
               "MF models trained for 8 epochs (normal models: 20)."],
         mode="pairs", pairs=[("w48", "w48_mf"), ("l12", "l12_mf"), ("noQ", "noQ_mf"), ("bi", "bi_mf")]),
    dict(title="Step 6 – Overall: best model of each step",
         text=["Best model from each step side by side."],
         mode="rank", runs=["w48_mf", "w48", "l12", "bi", "noQ"]),
]


# ---------------------------------------------------------------- data
def load_nse():
    df = pd.read_csv(RES / "summaries" / "all_runs_combined.csv")
    df = df[(df["metric"].str.lower() == "nse") & df["feature"].isin(TARGETS)]
    per_seed = df.groupby(["experiment_name", "feature", "random_seed"])["value"].mean().reset_index()
    return per_seed.groupby(["experiment_name", "feature"])["value"].agg(["mean", "min", "max"])


def nse(stats, key, t, col="mean"):
    try:
        return float(stats.loc[(E[key], t), col])
    except KeyError:
        return np.nan


def regional_means(keys):
    cache = OUT / f"regional_means_seed{SEED}.csv"
    have = pd.read_csv(cache, index_col=0, parse_dates=True) if cache.exists() else pd.DataFrame()
    for k in keys:
        if f"{k}|sim|precipitation_mean" in have.columns:
            continue
        p = RES / f"{E[k]}_seed_{SEED}" / "testing_results.zarr"
        if not p.exists():
            print(f"  no testing_results.zarr for {E[k]}_seed_{SEED} -> no time series")
            continue
        ds = xr.open_zarr(p)
        for t in TARGETS:
            o = ds["y_obs"].sel(feature=t)
            s = ds["y_sim"].sel(feature=t)
            both = o.notnull() & s.notnull()
            have[f"{k}|obs|{t}"] = o.where(both).mean("gauge_id").compute().to_series()
            have[f"{k}|sim|{t}"] = s.where(both).mean("gauge_id").compute().to_series()
        print(f"  basin average computed: {LABEL[k]}")
        have.to_csv(cache)
    return have


def pick_events(obs, n=3, before=48, after=72):
    s = obs.dropna().copy()
    ev = []
    while len(ev) < n and len(s):
        t = s.idxmax()
        ev.append((t - pd.Timedelta(hours=before), t + pd.Timedelta(hours=after)))
        s = s[(s.index < t - pd.Timedelta(days=7)) | (s.index > t + pd.Timedelta(days=7))]
    return sorted(ev)


# ---------------------------------------------------------------- drawing helpers
def draw_bars(ax, keys, stats, title=None):
    x = np.arange(len(keys))
    w = 0.38
    for i, t in enumerate(TARGETS):
        m = np.array([nse(stats, k, t) for k in keys])
        lo = m - np.array([nse(stats, k, t, "min") for k in keys])
        hi = np.array([nse(stats, k, t, "max") for k in keys]) - m
        xx = x + (i - 0.5) * w
        ax.bar(xx, m, width=w * 0.95, color=BAR_COL[t], label=TLABEL[t], yerr=[lo, hi], capsize=3)
        for xi, v, h in zip(xx, m, hi):
            if np.isfinite(v):
                ax.text(xi, max(v, 0) + (h if np.isfinite(h) else 0) + 0.008, f"{v:.3f}",
                        ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL[k] for k in keys], fontsize=8, rotation=0 if len(keys) <= 3 else 15,
                       ha="center" if len(keys) <= 3 else "right")
    ax.set_ylabel("Test NSE (mean over 221 basins)")
    top = np.nanmax([nse(stats, k, t, "max") for k in keys for t in TARGETS])
    ax.set_ylim(min(0, np.nanmin([nse(stats, k, t) for k in keys for t in TARGETS]) - 0.02), top + 0.08)
    ax.axhline(0, color="k", lw=0.5)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    if title:
        ax.set_title(title, fontsize=10)


def draw_ts(ax, rm, keys, colors, t, a, b, stats, ev_no):
    obs_col = next((c for c in rm.columns if c.endswith(f"|obs|{t}")), None)
    if obs_col is None:
        ax.text(0.5, 0.5, "no time series available", ha="center", transform=ax.transAxes)
        return
    obs = rm[obs_col].loc[a:b]
    ax.fill_between(obs.index, 0, obs.values, step="mid", color="k", alpha=0.18, label="Observed")
    for k, c in zip(keys, colors):
        col = f"{k}|sim|{t}"
        if col in rm.columns:
            s = rm[col].loc[a:b]
            ax.plot(s.index, s.values, color=c, lw=1.4, label=f"{LABEL[k]} (NSE {nse(stats, k, t):.3f})")
    ax.set_title(f"{TLABEL[t]} – event {ev_no}: {a:%d %b %Y}", fontsize=9)
    ax.set_ylabel("mm/h (average of 221 basins)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7, loc="upper right")


class Writer:
    def __init__(self, pdf):
        self.pdf, self.step, self.page = pdf, 0, 0

    def save(self, fig, name):
        self.page += 1
        fig.savefig(OUT / f"{self.step:02d}_{self.page:02d}_{name}.png", dpi=150)
        self.pdf.savefig(fig)
        plt.close(fig)


def page_section(w, step):
    fig = plt.figure(figsize=(14, 4))
    fig.text(0.05, 0.65, step["title"], fontsize=22, weight="bold")
    for i, line in enumerate(step["text"]):
        fig.text(0.05, 0.45 - i * 0.12, line, fontsize=13)
    fig.text(0.05, 0.08, "Test period 2020–2024 · 221 basins · NSE = mean over basins, 3 seeds "
             "(whisker = seed min–max) · time series = seed 100, average of all basins", fontsize=9, color="0.4")
    w.save(fig, "section")


def page_bars(w, keys, stats, title, name):
    fig, ax = plt.subplots(figsize=(max(8, 2.2 * len(keys)), 5.5))
    draw_bars(ax, keys, stats, title)
    fig.tight_layout()
    w.save(fig, name)


def page_single(w, k, rm, events, stats):
    fig, axes = plt.subplots(len(events), 2, figsize=(14, 3.0 * len(events)), squeeze=False)
    for i, (a, b) in enumerate(events):
        for j, t in enumerate(TARGETS):
            draw_ts(axes[i, j], rm, [k], ["#d62728"], t, a, b, stats, i + 1)
    fig.suptitle(f"{LABEL[k]} – observed vs. predicted (average of 221 basins) – test NSE: "
                 f"mean {nse(stats, k, TARGETS[0]):.3f}, max {nse(stats, k, TARGETS[1]):.3f}", fontsize=11)
    fig.tight_layout()
    w.save(fig, f"single_{k}")


def page_compare(w, ka, kb, rm, events, stats, caption):
    fig = plt.figure(figsize=(14, 4.2 + 2.9 * len(events)))
    gs = fig.add_gridspec(len(events) + 1, 2, height_ratios=[1.3] + [1] * len(events))
    draw_bars(fig.add_subplot(gs[0, :]), [ka, kb], stats)
    for i, (a, b) in enumerate(events):
        for j, t in enumerate(TARGETS):
            draw_ts(fig.add_subplot(gs[i + 1, j]), rm, [ka, kb], ["#d62728", "#1f77b4"], t, a, b, stats, i + 1)
    fig.suptitle(f"{caption}: {LABEL[ka]} vs. {LABEL[kb]}", fontsize=12, weight="bold")
    fig.tight_layout()
    w.save(fig, f"compare_{ka}_vs_{kb}")


def ranked(keys, stats):
    return sorted(keys, key=lambda k: -np.nan_to_num(nse(stats, k, TARGETS[0]), nan=-9))


# ---------------------------------------------------------------- main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    stats = load_nse()
    all_keys = list(dict.fromkeys(
        k for s in STEPS for k in (s.get("runs", []) + [x for p in s.get("pairs", []) for x in p] + s.get("extra", []))))
    print("Computing basin averages (cached after the first run)...")
    rm = regional_means(all_keys)
    obs_col = next(c for c in rm.columns if c.endswith("|obs|precipitation_mean"))
    events = pick_events(rm[obs_col])
    print("Events:", [f"{a:%Y-%m-%d}" for a, _ in events])

    shown = set()
    with PdfPages(OUT / "presentation_figures.pdf") as pdf:
        w = Writer(pdf)
        for n, step in enumerate(STEPS, start=1):
            w.step, w.page = n, 0
            page_section(w, step)
            if step["mode"] == "rank":
                keys = ranked(step["runs"], stats)
                page_bars(w, keys, stats, f"{step['title']} – all runs (sorted by mean NSE)", "bars_all")
                for k in keys:
                    if k not in shown and n < len(STEPS):
                        page_single(w, k, rm, events, stats)
                        shown.add(k)
                best = keys[0]
                comps = [("Best vs. 2nd best" if len(keys) > 2 else "Comparison", keys[1])]
                if len(keys) >= 4:
                    comps.append(("Best vs. middle", keys[len(keys) // 2]))
                if len(keys) >= 3:
                    comps.append(("Best vs. worst", keys[-1]))
                for cap, other in comps:
                    page_compare(w, best, other, rm, events, stats, cap)
            else:
                new = [b for _, b in step["pairs"]] + step.get("extra", [])
                order = [x for p in step["pairs"] for x in p] + step.get("extra", [])
                page_bars(w, order, stats, f"{step['title']} – each model without vs. with", "bars_all")
                for k in new:
                    if k not in shown:
                        page_single(w, k, rm, events, stats)
                        shown.add(k)
                for a, b in step["pairs"]:
                    page_compare(w, b, a, rm, events, stats, "With vs. without")
            print(f"{step['title']}: done")
    print("Saved to", OUT)


if __name__ == "__main__":
    main()
