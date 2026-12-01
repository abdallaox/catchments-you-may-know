"""Figure: cumulative distributions of the test NSE and KGE over the catchments, gauged (top) and ungauged (bottom).

Split 0, test period 1998-2008, seed median per catchment, from results/analysis/per_basin.csv (run
analysis_main_table.py first). On the ungauged row the LC-HBV is calibrated on those catchments (an upper
reference, not a regionalisation). The median of each model is given in the legend.

  python scripts/figures/fig_performance.py      # -> figures/performance_cdf.png
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sys
for _d in ("training", "evaluation", "supplement", "figures"):          # scripts import helpers from each other
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / _d))
from graph_runs import MAIN_LABEL, MAIN_RUNS  # noqa: E402


HERE = Path(__file__).resolve().parents[2]
RUNS = Path(os.environ.get("GBHYDRO_RUN_DIR", Path(__file__).resolve().parents[2] / "results"))
INK, MUTED = "#222222", "#555555"
DONOR = MAIN_LABEL
# label in the figure: (model name in per_basin.csv, colour, line style, line width). CYMK-HBV takes the orange of
# the schematic; the learned and calibrated references are coloured, the classical methods are greys.
STYLE = {"CYMK-HBV": (DONOR, "#eb6834", "-", 2.6),
         "RPL-HBV": ("RPL-HBV", "#2a78d6", "-", 1.8),
         "LC-HBV": ("LC-HBV", "#8e44ad", "--", 1.8),
         "WAP3 (attributes)": ("WAP3 (attributes)", "#444444", "-", 1.4),
         "nearest gauge": ("Nearest gauge", "#444444", "--", 1.4),
         "SVR": ("SVR", "#9a9a9a", "-", 1.4),
         "mean parameters": ("Mean parameters", "#9a9a9a", ":", 1.6)}
ROWS = {"gauged": ["CYMK-HBV", "RPL-HBV", "LC-HBV"],
        "ungauged": ["CYMK-HBV", "RPL-HBV", "LC-HBV", "WAP3 (attributes)", "nearest gauge", "SVR", "mean parameters"]}


def cdf_panel(ax, pb, st, metric, legend):
    for lab in ROWS[st][::-1]:                                  # CYMK-HBV drawn last, on top
        model, col, ls, lw = STYLE[lab]
        v = pb[(pb.model == model) & (pb.set == st)][metric].dropna().sort_values().to_numpy()
        if not len(v):
            continue
        name = lab + ("*" if lab == "LC-HBV" and st == "ungauged" else "")
        ax.plot(v.clip(-0.5, 1), np.arange(1, len(v) + 1) / len(v), color=col, ls=ls, lw=lw,
                label=f"{name} ({np.median(v):.2f})")
    ax.set_xlim(-0.5, 1); ax.set_ylim(0, 1)
    ax.set_xticks([-0.5, 0, 0.5, 1]); ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xlabel(metric, fontsize=10, color=INK)
    ax.grid(color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=9, colors=INK)
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], frameon=False, fontsize=8.3, loc="upper left", title="median",
              title_fontsize=8, alignment="left", labelcolor=INK)


def main():
    pb = pd.read_csv(RUNS / "analysis" / "per_basin.csv")
    pb = pb[(pb.split == 0) & (pb.kind == "seed_median")]
    dest = Path(__file__).resolve().parents[2] / "figures"
    dest.mkdir(exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8.6))
    for r, st in enumerate(["gauged", "ungauged"]):
        n = pb[(pb.model == DONOR) & (pb.set == st)].NSE.notna().sum()
        for c, metric in enumerate(["NSE", "KGE"]):
            cdf_panel(axes[r, c], pb, st, metric, legend=(c == 0))
        axes[r, 0].set_ylabel("fraction of catchments", fontsize=10, color=INK)
        axes[r, 0].set_title(f"({'ab'[r]}) {st} catchments (n = {n})", loc="left", fontsize=10, color=INK)
    fig.suptitle("test period 1998 to 2008, median over seeds per catchment; * calibrated on these catchments' own "
                 "flow (upper reference)", x=0.01, ha="left", fontsize=10, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(dest / "performance_cdf.png", dpi=150)

    print("wrote", dest / "performance_cdf.png")


if __name__ == "__main__":
    main()
