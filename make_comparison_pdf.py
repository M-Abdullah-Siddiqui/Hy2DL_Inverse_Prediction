"""
Lead-time study: model skill vs. discharge lead time, averaged over seeds.

Reads every per-run CSV in results/summaries/ (made by summarize_results.py) and writes
  results/summaries/leadtime_comparison.pdf
      page 1: mean NSE vs. lead time, seed mean with min-max error bars,
              benchmark (all 4 lead columns) as a dashed line with shaded seed range
      page 2: table of the numbers + basin-by-basin check (12h vs. every other lead)
  results/summaries/leadtime_comparison_table.csv

Usage (from the project root, e.g. Hy2DL-Testing/):
    python3 make_comparison_pdf.py
"""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

SUMMARY_DIR = Path("results/summaries")
OUT_PDF = SUMMARY_DIR / "leadtime_comparison.pdf"
OUT_TABLE = SUMMARY_DIR / "leadtime_comparison_table.csv"

METRIC = "nse"
BENCHMARK_NAME = "LSTM_CAMELS_DE_1h_benchmark"
LEAD_PATTERN = re.compile(r"_lead(\d+)$")          # LSTM_CAMELS_DE_1h_lead12 -> 12
FEATURES = ["precipitation_mean", "precipitation_max", "precipitation_stdev"]
COLORS = {"precipitation_mean": "tab:orange", "precipitation_max": "tab:blue", "precipitation_stdev": "tab:green"}


def load_runs() -> pd.DataFrame:
    files = [f for f in SUMMARY_DIR.glob("*.csv")
             if f.name not in ("all_runs_combined.csv", OUT_TABLE.name)]
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df[df["metric"] == METRIC]
    # the same run can appear in more than one CSV (old duplicate files) -> keep one copy
    df = df.drop_duplicates(subset=["experiment_name", "random_seed", "gauge_id", "feature"])
    df["lead"] = df["experiment_name"].map(lambda n: int(m.group(1)) if (m := LEAD_PATTERN.search(n)) else None)
    return df


def per_seed_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Mean NSE over basins, one value per (run, seed, feature)."""
    return (df.groupby(["experiment_name", "lead", "random_seed", "feature"], dropna=False)["value"]
              .mean().reset_index(name="score"))


def seed_stats(scores: pd.DataFrame, keys) -> pd.DataFrame:
    return (scores.groupby(keys, dropna=False)["score"]
                  .agg(mean="mean", min="min", max="max", n_seeds="count").reset_index())


def basin_check(df: pd.DataFrame, ref_lead=12) -> pd.DataFrame:
    """Share of basins where the reference lead beats each other lead (NSE averaged over seeds)."""
    lead_df = df[df["lead"].notna()]
    basin = lead_df.groupby(["lead", "feature", "gauge_id"])["value"].mean().unstack("lead")
    rows = []
    for feat in FEATURES:
        b = basin.loc[feat]
        for other in sorted(c for c in b.columns if c != ref_lead):
            pair = b[[ref_lead, other]].dropna()
            rows.append({"feature": feat, "comparison": f"{ref_lead}h vs {int(other)}h",
                         "basins_where_ref_better_%": round(100 * (pair[ref_lead] > pair[other]).mean(), 1),
                         "n_basins": len(pair)})
    return pd.DataFrame(rows)


def main():
    df = load_runs()
    scores = per_seed_scores(df)

    leads = seed_stats(scores[scores["lead"].notna()], ["lead", "feature"]).sort_values(["feature", "lead"])
    bench = seed_stats(scores[scores["experiment_name"] == BENCHMARK_NAME], ["feature"])
    checks = basin_check(df)

    table = leads.copy()
    table["lead"] = table["lead"].astype(int).astype(str) + "h"
    bench_rows = bench.assign(lead="all 4 (benchmark)")
    table = pd.concat([table, bench_rows], ignore_index=True)[["feature", "lead", "mean", "min", "max", "n_seeds"]]
    table[["mean", "min", "max"]] = table[["mean", "min", "max"]].round(4)
    table.to_csv(OUT_TABLE, index=False)

    with PdfPages(OUT_PDF) as pdf:
        # ---------- page 1: plot ----------
        fig, ax = plt.subplots(figsize=(9, 5.5))
        for feat in FEATURES:
            d = leads[leads["feature"] == feat]
            c = COLORS[feat]
            ax.errorbar(d["lead"], d["mean"],
                        yerr=[d["mean"] - d["min"], d["max"] - d["mean"]],
                        fmt="-o", color=c, capsize=5, label=feat)
            b = bench[bench["feature"] == feat]
            if not b.empty:
                ax.axhline(b["mean"].iloc[0], color=c, ls="--", lw=1)
                ax.axhspan(b["min"].iloc[0], b["max"].iloc[0], color=c, alpha=0.12, lw=0)
        n_seeds = int(leads["n_seeds"].min())
        ax.set_title("Model skill vs. discharge lead time")
        ax.set_xlabel("Discharge lead time (hours)")
        ax.set_ylabel(f"Mean {METRIC.upper()} over basins")
        ax.set_xticks(sorted(leads["lead"].unique()))
        ax.grid(alpha=0.3)
        ax.legend(loc="center right")
        fig.text(0.01, 0.01,
                 f"Points: mean over seeds (min. {n_seeds} per lead); bars: min-max across seeds. "
                 "Dashed line + band: benchmark with all 4 lead columns (seed mean, min-max). "
                 "Note: y-axis is zoomed.", fontsize=7.5, color="0.35")
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        pdf.savefig(fig)
        plt.close(fig)

        # ---------- page 2: tables ----------
        fig, axes = plt.subplots(2, 1, figsize=(9, 9), gridspec_kw={"height_ratios": [3, 2]})
        for ax_t in axes:
            ax_t.axis("off")
        t1 = axes[0].table(cellText=table.values, colLabels=table.columns, loc="upper center", cellLoc="center")
        t1.auto_set_font_size(False)
        t1.set_fontsize(8)
        t1.scale(1, 1.25)
        axes[0].set_title(f"Mean {METRIC.upper()} over basins, statistics across seeds", fontsize=10)
        t2 = axes[1].table(cellText=checks.values, colLabels=checks.columns, loc="upper center", cellLoc="center")
        t2.auto_set_font_size(False)
        t2.set_fontsize(8)
        t2.scale(1, 1.25)
        axes[1].set_title("Basin-by-basin check: share of basins where 12h scores higher", fontsize=10)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

    # ---------- console verdict ----------
    print(table.to_string(index=False))
    print()
    print(checks.to_string(index=False))
    print("\nDo the seed ranges overlap?")
    for feat in FEATURES:
        d = leads[leads["feature"] == feat].set_index("lead")
        for a, b in [(12, 24), (12, 36), (12, 48), (36, 48)]:
            if a in d.index and b in d.index:
                hi, lo = (a, b) if d.loc[a, "mean"] >= d.loc[b, "mean"] else (b, a)
                separated = d.loc[hi, "min"] > d.loc[lo, "max"]
                print(f"  {feat:20s} {hi}h > {lo}h by {d.loc[hi, 'mean'] - d.loc[lo, 'mean']:.4f}  "
                      f"-> {'ranges do NOT overlap (robust)' if separated else 'ranges overlap (not conclusive)'}")
    print(f"\nWrote {OUT_PDF}\nWrote {OUT_TABLE}")


if __name__ == "__main__":
    main()
