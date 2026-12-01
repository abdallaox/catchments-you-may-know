"""Figure: how good the donors chosen by CYMK-HBV are, as nested sets.

For every ungauged catchment the 482 donors are ordered by their weight (seed 0). The sets are all 482 donors, the
20 and the 5 with the largest weights, and the largest one. Each set is labelled with the median test NSE of the
132 ungauged catchments when the best donor of the set is used (from oracle_donor.py: every ungauged catchment run
with the fitted parameter set of every donor). Only the innermost set can be reached without a gauge.
The catchment without flow in the test period is left out of every median (oracle_test.csv holds -inf for it).

  python scripts/figures/fig_donor_nested.py [--run donor_s0]      # -> figures/donor_nested.png
"""
import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch

RUNS = Path(os.environ.get("GBHYDRO_RUN_DIR", Path(__file__).resolve().parents[2] / "results"))
INK, MUTED = "#222222", "#555555"
FILL = ["#fdf1ea", "#f9d6c3", "#f3ae8c", "#eb6834"]          # light to the CYMK-HBV orange
SETS = [(482, "all 482 donors"), (20, "20 largest weights"), (5, "5 largest weights"), (1, "largest weight")]
RADII = [4.2, 3.2, 2.2, 1.2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="donor_s0")
    a = ap.parse_args()
    run = RUNS / a.run
    pairs = np.load(run / "oracle_pairs_test_cymk.npy")                      # [ungauged, donors] test NSE
    o = pd.read_csv(run / "oracle_test.csv")
    z = np.load(run / "attention_layer1.npz")
    row = {int(b): i for i, b in enumerate(z["nodes"])}
    order = np.argsort(-np.stack([z["weights"][row[int(b)]] for b in o.basin]), 1)
    ok = np.isfinite(pairs).any(1)
    best = lambda k: np.max(np.take_along_axis(pairs[ok], order[ok][:, :k], 1), 1)
    nse = {k: float(np.median(best(k))) for k, _ in SETS}
    lc = float(o["LC-HBV"][ok].median())
    print({k: round(v, 4) for k, v in nse.items()}, "LC-HBV", round(lc, 4), "n", int(ok.sum()))

    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    for r, c in zip(RADII, FILL):
        ax.add_patch(Circle((0, r), r, facecolor=c, edgecolor="white", lw=1.6))
    # the LC-HBV as a dashed ring just outside all donors: the reference that borrowing approaches
    ax.add_patch(Circle((0, RADII[0]), RADII[0] + 0.2, facecolor="none", edgecolor=MUTED, lw=1.2, ls=(0, (5, 4))))
    for i, ((k, name), r) in enumerate(zip(SETS, RADII)):
        last = i == len(SETS) - 1
        y = r if last else 2 * r - 1.0
        col = "white" if last else INK
        ax.text(0, y + 0.27, name, ha="center", va="center", fontsize=10, color=col)
        ax.text(0, y - 0.27, f"NSE {nse[k]:.2f}" if last else f"best gives NSE {nse[k]:.2f}", ha="center", va="center",
                fontsize=10.5, color=col, fontweight="bold")
    handles = [Patch(facecolor=FILL[3], edgecolor="none"),
               tuple(Patch(facecolor=c, edgecolor="#e9c9b8", lw=0.5) for c in FILL[:3][::-1]),
               Line2D([], [], color=MUTED, lw=1.4, ls="--")]
    labels = ["the donor with the largest weight:\nwhat CYMK-HBV can use",
              "larger sets by weight; which member\nis best is only known with the\nobserved flow",
              f"LC-HBV, own calibration: NSE {lc:.2f}"]
    leg = ax.legend(handles, labels, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.15)}, loc="center left",
                    bbox_to_anchor=(0.6, 0.54), frameon=False, fontsize=9.5, labelcolor=INK, handlelength=2.6,
                    labelspacing=1.3, title="Donors of an ungauged catchment,\nordered by weight",
                    title_fontsize=10.5, alignment="left")
    leg.get_title().set_fontweight("bold")
    ax.text(0.607, 0.2, "NSE: median over the " + str(int(ok.sum())) + " ungauged\ncatchments, test period",
            transform=ax.transAxes, ha="left", va="top", fontsize=9, color=MUTED, style="italic", linespacing=1.3)
    leg.get_title().set_color(INK)
    ax.set_xlim(-4.6, 11.6); ax.set_ylim(-0.35, 8.75)
    ax.set_aspect("equal"); ax.axis("off")
    fig.tight_layout(pad=0.3)
    (Path(__file__).resolve().parents[2] / "figures").mkdir(exist_ok=True)
    fig.savefig(Path(__file__).resolve().parents[2] / "figures" / "donor_nested.png", dpi=200)
    print("wrote", Path(__file__).resolve().parents[2] / "figures" / "donor_nested.png")


if __name__ == "__main__":
    main()
