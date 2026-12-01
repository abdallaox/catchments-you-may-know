"""Figure: the donors of all ungauged catchments, as distributions across the catchments (main split, mean over the
five seeds per catchment; donors_whole_per_basin.csv from analysis_donors.py --model whole).

  a  share of the weight carried by the five largest donors (an even spread over 482 donors would give 1%)
  b  weighted distance to the donors (km), against the mean distance to all donors
  c  weighted attribute distance to the donors (standardised attributes), against the mean over all donors

  python scripts/figures/fig_donor_summary.py      # -> figures/donor_summary.png
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RUNS = Path(os.environ.get("GBHYDRO_RUN_DIR", Path(__file__).resolve().parents[2] / "results"))
INK, GREY = "#222222", "#9a9a9a"
CYMK = "#eb6834"


def cdf(ax, v, **kw):
    v = np.sort(np.asarray(v, float))
    ax.plot(v, np.arange(1, len(v) + 1) / len(v), **kw)


def main():
    d = pd.read_csv(RUNS / "analysis" / "donors_whole_per_basin.csv")
    d = d[(d.split == 0) & (d.set == "ungauged")].groupby("basin")[["top5_share", "km_w", "km_all", "attr_w",
                                                                    "attr_all"]].mean()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), gridspec_kw={"wspace": 0.28})
    a, b, c = axes
    cdf(a, 100 * d.top5_share, color=CYMK, lw=2.2, label="CYMK-HBV")
    a.axvline(100 * 5 / 482, color=GREY, ls="--", lw=1.2, label="even spread over\nall donors (1%)")
    a.set_xlim(0, 100)
    a.set_xlabel("weight on the five largest donors (%)", fontsize=9.5, color=INK)
    a.set_title(f"a  concentration (median {100 * d.top5_share.median():.0f}%)", loc="left", fontsize=10, color=INK)
    cdf(b, d.km_w, color=CYMK, lw=2.2, label="donors of CYMK-HBV")
    cdf(b, d.km_all, color=GREY, lw=1.6, ls="--", label="average over all 482 donors")
    b.set_xlabel("distance from the borrower (km)", fontsize=9.5, color=INK)
    b.set_title(f"b  distance (median {d.km_w.median():.0f} against {d.km_all.median():.0f} km)", loc="left",
                fontsize=10, color=INK)
    cdf(c, d.attr_w, color=CYMK, lw=2.2, label="donors of CYMK-HBV")
    cdf(c, d.attr_all, color=GREY, lw=1.6, ls="--", label="average over all 482 donors")
    c.set_xlabel("difference in the 33 attributes (standardised)", fontsize=9.5, color=INK)
    c.set_title(f"c  similarity (median {d.attr_w.median():.1f} against {d.attr_all.median():.1f})", loc="left",
                fontsize=10, color=INK)
    for ax in axes:
        ax.set_ylim(0, 1)
        ax.grid(color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=9, colors=INK)
        ax.legend(frameon=False, fontsize=8.5, loc="lower right" if ax is not a else "upper left")
    a.set_ylabel("fraction of ungauged catchments", fontsize=9.5, color=INK)
    out = Path(__file__).resolve().parents[2] / "figures" / "donor_summary.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    print("wrote", out, f"n = {len(d)}")


if __name__ == "__main__":
    main()
