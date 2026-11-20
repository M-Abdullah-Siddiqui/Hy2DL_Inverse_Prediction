"""
Result figures for the thesis / supervisor meetings.

Reads results/summaries/all_runs_combined.csv (made by summarize_results.py) and writes
results/summaries/figures/
    fig1_discharge_effect.png      with vs. without discharge, mean over basins, seed min-max bars
    fig2_discharge_per_basin.png   every basin: NSE with vs. without discharge (1:1 line)
    fig3_model_comparison.png      LSTM vs. BiLSTM variants, seed min-max bars
    fig4_basin_distributions.png   box plots of per-basin NSE for every experiment
    all_figures.pdf                all of the above in one PDF
    summary_table.csv              the numbers behind the figures

Experiments that have not finished yet are simply left out, so the script can be rerun any time.

Usage (from Hy2DL-Testing/, after `module load jupyter/ai/2026-03-06`):
    python3 summarize_results.py
    python3 make_result_figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

SUMMARY = Path("results/summaries/all_runs_combined.csv")
OUT = Path("results/summaries/figures")
METRIC = "nse"

FEATURES = ["precipitation_mean", "precipitation_max", "precipitation_stdev"]
FEAT_LABEL = {"precipitation_mean": "mean", "precipitation_max": "max", "precipitation_stdev": "stdev"}
FEAT_COLOR = {"precipitation_mean": "#E07B39", "precipitation_max": "#3A6EA5", "precipitation_stdev": "#4A9A5B"}

# experiment_name -> short label (order = plotting order)
LABELS = {
    "LSTM_CAMELS_DE_1h_noQ": "LSTM\nno discharge",
    "LSTM_CAMELS_DE_1h_benchmark": "LSTM\nall 4 leads",
    "LSTM_CAMELS_DE_1h_lead12": "LSTM\n12h lead",
    "LSTM_CAMELS_DE_1h_lead24": "LSTM\n24h lead",
    "LSTM_CAMELS_DE_1h_lead36": "LSTM\n36h lead",
    "LSTM_CAMELS_DE_1h_lead48": "LSTM\n48h lead",
    "LSTM_CAMELS_DE_1h_Q_F48": "LSTM\n48h window",
    "BiLSTM_CAMELS_DE_1h_noQ_F48": "BiLSTM\nno discharge",
    "BiLSTM_CAMELS_DE_1h_Q_F48": "BiLSTM\n48h window",
    "BiLSTM_CAMELS_DE_1h_Q_F48_preview8ep": "BiLSTM\n8 epochs",
}

WITH_Q, WITHOUT_Q = "LSTM_CAMELS_DE_1h_lead12", "LSTM_CAMELS_DE_1h_noQ"
BI_WITH_Q, BI_WITHOUT_Q = "BiLSTM_CAMELS_DE_1h_Q_F48", "BiLSTM_CAMELS_DE_1h_noQ_F48"
MODEL_SET = ["LSTM_CAMELS_DE_1h_lead12", "LSTM_CAMELS_DE_1h_Q_F48",
             "BiLSTM_CAMELS_DE_1h_Q_F48", "BiLSTM_CAMELS_DE_1h_Q_F48_preview8ep"]


def load() -> pd.DataFrame:
    d = pd.read_csv(SUMMARY)
    d = d[d["metric"] == METRIC]
    d = d.drop_duplicates(subset=["experiment_name", "random_seed", "gauge_id", "feature"])
    return d[d["experiment_name"].isin(LABELS)]


def seed_scores(d: pd.DataFrame) -> pd.DataFrame:
    """Mean NSE over basins, per experiment / seed / feature."""
    return d.groupby(["experiment_name", "random_seed", "feature"])["value"].mean().reset_index()


def seed_stats(s: pd.DataFrame) -> pd.DataFrame:
    return (s.groupby(["experiment_name", "feature"])["value"]
             .agg(mean="mean", min="min", max="max", n_seeds="count").reset_index())


def basin_means(d: pd.DataFrame) -> pd.DataFrame:
    """Per-basin NSE averaged over seeds: rows (feature, gauge), columns experiments."""
    return d.groupby(["feature", "gauge_id", "experiment_name"])["value"].mean().unstack("experiment_name")


def grouped_bars(ax, stats, exps, title):
    exps = [e for e in exps if e in set(stats["experiment_name"])]
    if not exps:
        ax.text(0.5, 0.5, "no finished runs yet", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title)
        return
    w = 0.8 / len(FEATURES)
    for j, f in enumerate(FEATURES):
        sub = stats[stats["feature"] == f].set_index("experiment_name").loc[exps]
        x = np.arange(len(exps)) + (j - 1) * w
        ax.bar(x, sub["mean"], w, color=FEAT_COLOR[f], label=FEAT_LABEL[f],
               yerr=[sub["mean"] - sub["min"], sub["max"] - sub["mean"]], capsize=3)
    n = stats[stats["feature"] == FEATURES[0]].set_index("experiment_name").loc[exps, "n_seeds"]
    ax.set_xticks(np.arange(len(exps)))
    ax.set_xticklabels([f"{LABELS[e]}\n({int(k)} seed{'s' if k > 1 else ''})" for e, k in zip(exps, n)], fontsize=8.5)
    ax.set_ylabel(f"Test {METRIC.upper()} (mean over basins)")
    ax.set_title(title)
    ax.legend(fontsize=8, ncol=3, loc="upper center")
    ax.grid(axis="y", alpha=0.3)


def fig_discharge_effect(stats):
    pairs = [(WITHOUT_Q, WITH_Q, "LSTM"), (BI_WITHOUT_Q, BI_WITH_Q, "BiLSTM")]
    pairs = [p for p in pairs if {p[0], p[1]} <= set(stats["experiment_name"])]
    fig, axes = plt.subplots(1, max(len(pairs), 1), figsize=(6.5 * max(len(pairs), 1), 4.8), squeeze=False)
    for ax, (wo, wi, name) in zip(axes[0], pairs):
        grouped_bars(ax, stats, [wo, wi], f"{name}: with vs. without discharge")
        for j, f in enumerate(FEATURES):
            s = stats[stats["feature"] == f].set_index("experiment_name")
            gain = s.loc[wi, "mean"] - s.loc[wo, "mean"]
            ax.text(1 + (j - 1) * 0.8 / 3, s.loc[wi, "max"] + 0.01, f"+{gain:.2f}", ha="center", fontsize=8)
        ax.set_ylim(0, 0.65)
    if not pairs:
        axes[0][0].text(0.5, 0.5, "with/without runs not finished yet", ha="center", transform=axes[0][0].transAxes)
    fig.tight_layout()
    return fig


def fig_discharge_per_basin(bm):
    if not {WITH_Q, WITHOUT_Q} <= set(bm.columns):
        return None
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, f in zip(axes, FEATURES):
        x = bm.loc[f][[WITHOUT_Q, WITH_Q]].dropna()
        better = (x[WITH_Q] > x[WITHOUT_Q]).sum()
        ax.scatter(x[WITHOUT_Q], x[WITH_Q], s=12, color=FEAT_COLOR[f], alpha=0.7)
        lo = min(x.min().min(), 0) - 0.02
        ax.plot([lo, 1], [lo, 1], "k--", lw=1)
        ax.set_xlim(lo, 0.85)
        ax.set_ylim(lo, 0.85)
        ax.set_xlabel("NSE without discharge")
        ax.set_ylabel("NSE with discharge (12h lead)")
        ax.set_title(f"{FEAT_LABEL[f]}: better with discharge in {better}/{len(x)} basins")
        ax.grid(alpha=0.3)
    fig.suptitle("Each dot = one basin (NSE averaged over seeds). Above the dashed line = discharge helps.", fontsize=10)
    fig.tight_layout()
    return fig


def fig_model_comparison(stats):
    fig, ax = plt.subplots(figsize=(10, 5))
    grouped_bars(ax, stats, MODEL_SET, "Normal LSTM vs. BiLSTM (with discharge)")
    ax.set_ylim(0.3, 0.56)
    ax.text(0.01, 0.02, "y-axis zoomed", transform=ax.transAxes, fontsize=8, color="0.4")
    fig.tight_layout()
    return fig


def fig_distributions(bm):
    exps = [e for e in LABELS if e in bm.columns]
    fig, axes = plt.subplots(3, 1, figsize=(max(8, 1.3 * len(exps)), 11), sharex=True)
    for ax, f in zip(axes, FEATURES):
        data = [bm.loc[f][e].dropna().values for e in exps]
        bp = ax.boxplot(data, patch_artist=True, showfliers=True, flierprops={"markersize": 3})
        for patch in bp["boxes"]:
            patch.set_facecolor(FEAT_COLOR[f])
            patch.set_alpha(0.6)
        ax.set_ylabel(f"NSE ({FEAT_LABEL[f]})")
        ax.grid(axis="y", alpha=0.3)
    axes[-1].set_xticks(range(1, len(exps) + 1))
    axes[-1].set_xticklabels([LABELS[e] for e in exps], fontsize=8.5)
    axes[0].set_title("Per-basin NSE (averaged over seeds) for every experiment")
    fig.tight_layout()
    return fig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = load()
    stats = seed_stats(seed_scores(d))
    bm = basin_means(d)

    table = stats.copy()
    table["experiment"] = table["experiment_name"].map(lambda e: LABELS[e].replace("\n", " "))
    table[["mean", "min", "max"]] = table[["mean", "min", "max"]].round(4)
    table[["experiment", "feature", "mean", "min", "max", "n_seeds"]].to_csv(OUT / "summary_table.csv", index=False)

    figs = {
        "fig1_discharge_effect": fig_discharge_effect(stats),
        "fig2_discharge_per_basin": fig_discharge_per_basin(bm),
        "fig3_model_comparison": fig_model_comparison(stats),
        "fig4_basin_distributions": fig_distributions(bm),
    }
    with PdfPages(OUT / "all_figures.pdf") as pdf:
        for name, fig in figs.items():
            if fig is None:
                print(f"skipped {name} (runs not finished yet)")
                continue
            fig.savefig(OUT / f"{name}.png", dpi=150)
            pdf.savefig(fig)
            plt.close(fig)
            print(f"wrote {OUT / name}.png")

    print(f"wrote {OUT / 'all_figures.pdf'}")
    print(f"wrote {OUT / 'summary_table.csv'}\n")
    print(table.pivot(index="experiment", columns="feature", values="mean").round(3).to_string())


if __name__ == "__main__":
    main()
