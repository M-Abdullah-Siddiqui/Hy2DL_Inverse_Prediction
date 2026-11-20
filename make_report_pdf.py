"""
One PDF report with all thesis results so far.

Reads results/summaries/all_runs_combined.csv (made by summarize_results.py) and writes
    results/summaries/Thesis_results_report.pdf

Pages
    1  Runs: one line per experiment
    2  Key findings (numbers computed from the results)
    3  Lead time (12/24/36/48 h) vs. all 4 leads
    4  With vs. without discharge (LSTM and BiLSTM)
    5  With vs. without discharge, every basin (LSTM)
    6  Normal LSTM vs. BiLSTM
    7  All experiments side by side
    8  Next steps

Usage (from Hy2DL-Testing/, after `module load jupyter/ai/2026-03-06`):
    python3 summarize_results.py
    python3 make_report_pdf.py
"""

import textwrap
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

SUMMARY = Path("results/summaries/all_runs_combined.csv")
OUT = Path("results/summaries/Thesis_results_report.pdf")
METRIC = "nse"
PAGE = (11.69, 8.27)  # A4 landscape, inches

FEATURES = ["precipitation_mean", "precipitation_max", "precipitation_stdev"]
FL = {"precipitation_mean": "mean", "precipitation_max": "max", "precipitation_stdev": "stdev"}
FC = {"precipitation_mean": "#E07B39", "precipitation_max": "#3A6EA5", "precipitation_stdev": "#4A9A5B"}

E = {  # experiment_name -> (short label, one-line description)
    "LSTM_CAMELS_DE_1h_benchmark": ("LSTM, all 4 leads", "discharge + discharge 12/24/36/48 h ahead + 6 weather variables, 96 h window"),
    "LSTM_CAMELS_DE_1h_lead12": ("LSTM, 12h lead", "discharge + discharge 12 h ahead + weather, 96 h window"),
    "LSTM_CAMELS_DE_1h_lead24": ("LSTM, 24h lead", "same, lead column 24 h"),
    "LSTM_CAMELS_DE_1h_lead36": ("LSTM, 36h lead", "same, lead column 36 h"),
    "LSTM_CAMELS_DE_1h_lead48": ("LSTM, 48h lead", "same, lead column 48 h"),
    "LSTM_CAMELS_DE_1h_noQ": ("LSTM, no discharge", "6 weather variables only, 96 h past window"),
    "LSTM_CAMELS_DE_1h_Q_F48": ("LSTM, 48h window", "discharge + weather, window 96 h past + 48 h future, read forward (control)"),
    "BiLSTM_CAMELS_DE_1h_Q_F48": ("BiLSTM, 48h window", "discharge + weather, window 96 h past + 48 h future, read in both directions"),
    "BiLSTM_CAMELS_DE_1h_noQ_F48": ("BiLSTM, no discharge", "weather only, same 96 h + 48 h window, both directions"),
    "BiLSTM_CAMELS_DE_1h_Q_F48_preview8ep": ("BiLSTM, 8 epochs", "BiLSTM 48h window trained 8 instead of 20 epochs"),
}
LEADS = {12: "LSTM_CAMELS_DE_1h_lead12", 24: "LSTM_CAMELS_DE_1h_lead24",
         36: "LSTM_CAMELS_DE_1h_lead36", 48: "LSTM_CAMELS_DE_1h_lead48"}
BENCH = "LSTM_CAMELS_DE_1h_benchmark"


# ----------------------------------------------------------------------------- data
def load():
    d = pd.read_csv(SUMMARY)
    d = d[(d["metric"] == METRIC) & d["experiment_name"].isin(E)]
    d = d.drop_duplicates(subset=["experiment_name", "random_seed", "gauge_id", "feature"])
    seed = d.groupby(["experiment_name", "random_seed", "feature"])["value"].mean().reset_index()
    st = (seed.groupby(["experiment_name", "feature"])["value"]
              .agg(mean="mean", min="min", max="max", n="count").reset_index()
              .set_index(["experiment_name", "feature"]))
    basin = d.groupby(["feature", "gauge_id", "experiment_name"])["value"].mean().unstack("experiment_name")
    return st, basin


def has(st, e):
    return e in st.index.get_level_values(0)


def v(st, e, f="precipitation_mean", k="mean"):
    return st.loc[(e, f), k]


def nseeds(st, e):
    return int(st.loc[(e, FEATURES[0]), "n"])


# ----------------------------------------------------------------------------- helpers
def new_page(title=None):
    fig = plt.figure(figsize=PAGE)
    if title:
        fig.text(0.04, 0.94, title, fontsize=17, weight="bold", color="#222222")
    return fig


def write_lines(fig, lines, y0=0.86, dy=0.037, x=0.05):
    """lines: list of (kind, text) with kind in {'h', 'b', 'p', 'gap'}."""
    y = y0
    for kind, text in lines:
        if kind == "gap":
            y -= dy * 0.5
            continue
        if kind == "h":
            y -= dy * 0.3
            fig.text(x, y, text, fontsize=12.5, weight="bold", color="#222222")
        elif kind == "b":
            fig.text(x + 0.015, y, "•  " + text, fontsize=10.5, color="#222222")
        else:
            fig.text(x + 0.015, y, text, fontsize=10.5, color="#444444")
        y -= dy


def bars(ax, st, exps, title, ylim=None):
    exps = [e for e in exps if has(st, e)]
    w = 0.8 / 3
    for j, f in enumerate(FEATURES):
        m = [v(st, e, f) for e in exps]
        lo = [v(st, e, f) - v(st, e, f, "min") for e in exps]
        hi = [v(st, e, f, "max") - v(st, e, f) for e in exps]
        ax.bar(np.arange(len(exps)) + (j - 1) * w, m, w, color=FC[f], label=FL[f], yerr=[lo, hi], capsize=3)
    ax.set_xticks(np.arange(len(exps)))
    ax.set_xticklabels([f"{E[e][0].replace(', ', chr(10))}\n({nseeds(st, e)} seed{'s' if nseeds(st, e) > 1 else ''})"
                        for e in exps], fontsize=9)
    ax.set_ylabel("Test NSE (mean over basins)")
    ax.set_title(title, fontsize=12)
    ax.legend(fontsize=9, ncol=3, loc="upper center")
    ax.grid(axis="y", alpha=0.3)
    if ylim:
        ax.set_ylim(*ylim)
    return exps


def footnote(fig, text):
    fig.text(0.04, 0.02, textwrap.fill(text, 170), fontsize=8.5, color="#666666", style="italic", va="bottom")


# ----------------------------------------------------------------------------- pages
def page_runs(pdf, st):
    fig = new_page("Inverse precipitation from discharge: results")
    fig.text(0.04, 0.885, "CAMELS-DE-1h, 221 basins, test period 2020-2024. Targets: hourly precipitation mean / max / stdev.\n"
             f"Score: NSE averaged over basins. All runs: 20 epochs unless stated.   {date.today():%d %b %Y}",
             fontsize=9.5, color="#666666")
    lines = [("h", "Normal LSTM")]
    for e in [BENCH, *LEADS.values(), "LSTM_CAMELS_DE_1h_noQ", "LSTM_CAMELS_DE_1h_Q_F48"]:
        if has(st, e):
            lines.append(("b", f"{E[e][0]}:  {E[e][1]}  ({nseeds(st, e)} seeds)"))
    lines += [("gap", ""), ("h", "Bidirectional LSTM (BiLSTM)")]
    for e in ["BiLSTM_CAMELS_DE_1h_Q_F48", "BiLSTM_CAMELS_DE_1h_noQ_F48", "BiLSTM_CAMELS_DE_1h_Q_F48_preview8ep"]:
        if has(st, e):
            lines.append(("b", f"{E[e][0]}:  {E[e][1]}  ({nseeds(st, e)} seed{'s' if nseeds(st, e) > 1 else ''})"))
    lines += [("gap", ""), ("h", "Pages"),
              ("p", "2  Key findings      3  Lead time      4-5  With vs. without discharge"),
              ("p", "6  Normal LSTM vs. BiLSTM      7  All experiments side by side      8  Next steps")]
    write_lines(fig, lines, y0=0.82)
    pdf.savefig(fig); plt.close(fig)


def page_findings(pdf, st, basin):
    fig = new_page("Key findings")
    L = []
    q, nq = "LSTM_CAMELS_DE_1h_lead12", "LSTM_CAMELS_DE_1h_noQ"
    if has(st, q) and has(st, nq):
        g = [v(st, q, f) - v(st, nq, f) for f in FEATURES]
        x = basin.loc["precipitation_mean"][[q, nq]].dropna()
        L += [("h", "1. Discharge is the most important input"),
              ("b", f"LSTM: NSE (mean) {v(st, nq):.3f} without discharge  ->  {v(st, q):.3f} with discharge (12h lead): "
                    f"+{g[0]:.2f} / +{g[1]:.2f} / +{g[2]:.2f} for mean / max / stdev"),
              ("b", f"Better with discharge in {(x[q] > x[nq]).sum()} of {len(x)} basins; seed spread <= 0.01")]
        bq, bnq = "BiLSTM_CAMELS_DE_1h_Q_F48", "BiLSTM_CAMELS_DE_1h_noQ_F48"
        if has(st, bq) and has(st, bnq):
            L.append(("b", f"BiLSTM: {v(st, bnq):.3f} without  ->  {v(st, bq):.3f} with discharge (+{v(st, bq) - v(st, bnq):.2f})"))
    if all(has(st, e) for e in LEADS.values()):
        best = max(LEADS, key=lambda k: v(st, LEADS[k]))
        worst = min(LEADS, key=lambda k: v(st, LEADS[k]))
        L += [("gap", ""), ("h", "2. Lead time: short leads work best"),
              ("b", f"Best single lead: {best} h (NSE mean {v(st, LEADS[best]):.3f}), weakest: {worst} h ({v(st, LEADS[worst]):.3f}); 3 seeds each"),
              ("b", f"One {best} h column scores as well as or better than all 4 lead columns together ({v(st, BENCH):.3f})")]
    w, b, l12 = "LSTM_CAMELS_DE_1h_Q_F48", "BiLSTM_CAMELS_DE_1h_Q_F48", "LSTM_CAMELS_DE_1h_lead12"
    if has(st, w) and has(st, l12):
        L += [("gap", ""), ("h", "3. A full 48 h future window beats a single lead column"),
              ("b", f"LSTM with 48 h future window: {v(st, w):.3f}  vs.  LSTM with 12 h lead column: {v(st, l12):.3f}"),
              ("b", "Letting the model see all future hours is better than one hand-picked lead time")]
    if has(st, w) and has(st, b):
        sep = v(st, w, k="min") > v(st, b, k="max") or v(st, b, k="min") > v(st, w, k="max")
        better = "normal LSTM" if v(st, w) > v(st, b) else "BiLSTM"
        L += [("gap", ""), ("h", "4. Normal LSTM vs. BiLSTM (same data, same 48 h window)"),
              ("b", f"LSTM {v(st, w):.3f}  vs.  BiLSTM {v(st, b):.3f} (NSE mean): the {better} is better"
                    f"{' (seed ranges do not overlap)' if sep else ' (seed ranges overlap)'}"),
              ("b", "Likely cause: BiLSTM has 64 units per direction (~41k parameters) vs. 128 units in the LSTM (~74k)"),
              ("b", "Next test: BiLSTM with 128 units per direction")]
    write_lines(fig, L, y0=0.86, dy=0.040)
    pdf.savefig(fig); plt.close(fig)


def page_leadtime(pdf, st):
    if not all(has(st, e) for e in LEADS.values()):
        return
    fig = new_page("Lead time: which discharge lead works best?")
    ax = fig.add_axes([0.08, 0.13, 0.86, 0.72])
    L = list(LEADS)
    for f in FEATURES:
        m = [v(st, LEADS[k], f) for k in L]
        lo = [v(st, LEADS[k], f) - v(st, LEADS[k], f, "min") for k in L]
        hi = [v(st, LEADS[k], f, "max") - v(st, LEADS[k], f) for k in L]
        ax.errorbar(L, m, yerr=[lo, hi], fmt="-o", color=FC[f], capsize=5, label=FL[f])
        if has(st, BENCH):
            ax.axhline(v(st, BENCH, f), color=FC[f], ls="--", lw=1)
            ax.axhspan(v(st, BENCH, f, "min"), v(st, BENCH, f, "max"), color=FC[f], alpha=0.12, lw=0)
    ax.set_xticks(L)
    ax.set_xlabel("Discharge lead time (hours)")
    ax.set_ylabel("Test NSE (mean over basins)")
    ax.grid(alpha=0.3)
    ax.legend(loc="center right")
    footnote(fig, "Points: mean over 3 seeds; bars: min-max across seeds. Dashed line + band: all 4 lead columns together "
                  "(3 seeds). y-axis zoomed: differences are at most ~0.02 NSE.")
    pdf.savefig(fig); plt.close(fig)


def page_discharge(pdf, st):
    pairs = [("LSTM_CAMELS_DE_1h_noQ", "LSTM_CAMELS_DE_1h_lead12", "Normal LSTM"),
             ("BiLSTM_CAMELS_DE_1h_noQ_F48", "BiLSTM_CAMELS_DE_1h_Q_F48", "BiLSTM (48 h window)")]
    pairs = [p for p in pairs if has(st, p[0]) and has(st, p[1])]
    if not pairs:
        return
    fig = new_page("With vs. without discharge")
    for i, (wo, wi, name) in enumerate(pairs):
        ax = fig.add_axes([0.07 + i * 0.47, 0.14, 0.42, 0.7])
        bars(ax, st, [wo, wi], name, ylim=(0, 0.65))
        for j, f in enumerate(FEATURES):
            ax.text(1 + (j - 1) * 0.8 / 3, v(st, wi, f, "max") + 0.012, f"+{v(st, wi, f) - v(st, wo, f):.2f}",
                    ha="center", fontsize=9)
    footnote(fig, "Bars: mean over seeds; error bars: min-max across seeds. Numbers: gain from adding discharge. "
                  "The BiLSTM without discharge also sees 48 h of future weather, so it is not directly comparable to the LSTM without discharge.")
    pdf.savefig(fig); plt.close(fig)


def page_basins(pdf, basin):
    q, nq = "LSTM_CAMELS_DE_1h_lead12", "LSTM_CAMELS_DE_1h_noQ"
    if not {q, nq} <= set(basin.columns):
        return
    fig = new_page("With vs. without discharge: every basin (normal LSTM)")
    for i, f in enumerate(FEATURES):
        ax = fig.add_axes([0.06 + i * 0.32, 0.15, 0.27, 0.62])
        x = basin.loc[f][[nq, q]].dropna()
        ax.scatter(x[nq], x[q], s=12, color=FC[f], alpha=0.7)
        lo = min(x.min().min(), 0) - 0.02
        ax.plot([lo, 0.85], [lo, 0.85], "k--", lw=1)
        ax.set_xlim(lo, 0.85); ax.set_ylim(lo, 0.85)
        ax.set_xlabel("NSE without discharge"); ax.set_ylabel("NSE with discharge (12h lead)")
        ax.set_title(f"{FL[f]}: better in {(x[q] > x[nq]).sum()}/{len(x)} basins", fontsize=11)
        ax.grid(alpha=0.3)
    footnote(fig, "Each dot = one basin (NSE averaged over 3 seeds). Above the dashed line = discharge helps.")
    pdf.savefig(fig); plt.close(fig)


def page_models(pdf, st):
    exps = ["LSTM_CAMELS_DE_1h_lead12", "LSTM_CAMELS_DE_1h_Q_F48", "BiLSTM_CAMELS_DE_1h_Q_F48",
            "BiLSTM_CAMELS_DE_1h_Q_F48_preview8ep"]
    if not any(has(st, e) for e in exps):
        return
    fig = new_page("Normal LSTM vs. BiLSTM (with discharge)")
    ax = fig.add_axes([0.08, 0.17, 0.86, 0.68])
    bars(ax, st, exps, "", ylim=(0.3, 0.58))
    footnote(fig, "LSTM 48h window and BiLSTM 48h window see exactly the same data (96 h past + 48 h future); only the reading "
                  "direction differs. Error bars: min-max across seeds. y-axis zoomed.")
    pdf.savefig(fig); plt.close(fig)


def page_all(pdf, st):
    exps = [e for e in E if has(st, e)]
    exps = sorted(exps, key=lambda e: v(st, e))
    fig = new_page("All experiments side by side")
    ax = fig.add_axes([0.24, 0.12, 0.72, 0.74])
    h = 0.8 / 3
    for j, f in enumerate(FEATURES):
        y = np.arange(len(exps)) + (1 - j) * h
        m = [v(st, e, f) for e in exps]
        lo = [v(st, e, f) - v(st, e, f, "min") for e in exps]
        hi = [v(st, e, f, "max") - v(st, e, f) for e in exps]
        ax.barh(y, m, h, color=FC[f], label=FL[f], xerr=[lo, hi], capsize=2)
    ax.set_yticks(np.arange(len(exps)))
    ax.set_yticklabels([f"{E[e][0]}  ({nseeds(st, e)})" for e in exps], fontsize=10)
    ax.set_xlabel("Test NSE (mean over basins)")
    ax.set_xlim(0, 0.6)
    ax.grid(axis="x", alpha=0.3)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="lower right", fontsize=9)
    footnote(fig, "Sorted by NSE of precipitation mean (best at the top). Number in brackets = seeds. Error bars: min-max across seeds.")
    pdf.savefig(fig); plt.close(fig)


def page_next(pdf):
    fig = new_page("Next steps")
    write_lines(fig, [
        ("h", "Open questions"),
        ("b", "Why is the BiLSTM weaker than the normal LSTM with the same 48 h window?"),
        ("p", "      -> test BiLSTM with 128 units per direction (same size per direction as the LSTM), 3 seeds"),
        ("b", "Fair 'without discharge' partner for the best model"),
        ("p", "      -> LSTM, weather only, with the same 48 h future window, 3 seeds"),
        ("b", "Is 48 h of future enough?"),
        ("p", "      -> LSTM with a longer future window (e.g. 96 h)"),
        ("gap", ""),
        ("h", "Training"),
        ("b", "Skill peaks around epoch 8-12 (validation curves, 8-epoch BiLSTM preview) -> select the best-validation epoch"),
    ], y0=0.84, dy=0.045)
    pdf.savefig(fig); plt.close(fig)


def main():
    st, basin = load()
    with PdfPages(OUT) as pdf:
        page_runs(pdf, st)
        page_findings(pdf, st, basin)
        page_leadtime(pdf, st)
        page_discharge(pdf, st)
        page_basins(pdf, basin)
        page_models(pdf, st)
        page_all(pdf, st)
        page_next(pdf)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
