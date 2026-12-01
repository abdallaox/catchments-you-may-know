"""Figure: where CYMK-HBV and the LC-HBV perform well and poorly, in the style of the companion benchmark
(plot_spatial_maps.py, plot_gap_maps.py).

Three maps of the 669 catchments, each drawn at its gauge, test period 1998-2008, seed median per catchment (median
of the five calibrations for the LC-HBV), from analysis/per_basin.csv (analysis_main_table.py):
  (a) test NSE of CYMK-HBV    (b) test NSE of the LC-HBV    (c) CYMK-HBV minus LC-HBV
NSE maps: viridis, dark = better, everything below 0.6 in the lightest colour, as in the companion benchmark. Difference:
red = CYMK-HBV better, clipped at +-0.3. Ringed markers: the catchments that borrow their parameters (ungauged and
validation); plain dots: the gauged catchments (donors).

  python scripts/figures/fig_spatial_maps.py      # -> figures/spatial_maps.png
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors
from matplotlib.lines import Line2D

for _d in ("training", "evaluation", "supplement", "figures"):          # scripts import helpers from each other
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / _d))
from graph_runs import MAIN_LABEL  # noqa: E402
from gbhydro.data import load_outline_rings  # noqa: E402

HERE = Path(__file__).resolve().parents[2]
RUNS = Path(os.environ.get("GBHYDRO_RUN_DIR", Path(__file__).resolve().parents[2] / "results"))
INK, MUTED, RING = "#222222", "#555555", "#e41a1c"       # red ring: shows on the dark dots too
VMIN, VMAX, LIM = 0.6, 0.95, 0.3
EDGE = (0.13, 0.13, 0.13, 0.45)       # soft outline, so the pale markers stay visible without a hard black edge


def main():
    pb = pd.read_csv(RUNS / "analysis" / "per_basin.csv")
    pb = pb[(pb.split == 0) & (pb.kind == "seed_median")]
    a = pb[pb.model == MAIN_LABEL].set_index("basin")
    b = pb[pb.model == "LC-HBV"].set_index("basin")
    d = pd.DataFrame({"cymk": a.NSE, "lc": b.NSE, "set": a.set}).dropna(subset=["cymk", "lc"])
    d["diff"] = d.cymk - d.lc
    d["borrows"] = d.set != "gauged"
    xy = pd.read_csv(HERE / "config" / "gauge_coordinates.csv", index_col="gauge_id").loc[d.index] / 1e3
    rings = load_outline_rings()
    print(d.groupby("set")[["cymk", "lc", "diff"]].median().round(3).to_string())
    for st, g in d.groupby("set"):
        print(f"{st}: n {len(g)}, Spearman rho CYMK-HBV vs LC-HBV {g.cymk.corr(g.lc, method='spearman'):.2f}; "
              f"NSE < 0.5: CYMK-HBV {(g.cymk < 0.5).sum()}, LC-HBV {(g.lc < 0.5).sum()}, both {((g.cymk < 0.5) & (g.lc < 0.5)).sum()}")
    med = lambda col, sel: d.loc[sel, col].median()
    gau, ung = d.set == "gauged", d.set == "ungauged"

    fig = plt.figure(figsize=(13.2, 6.6))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 0.035, 1, 0.035], left=0.01, right=0.94, top=0.86, bottom=0.07,
                          wspace=0.06)
    axes = [fig.add_subplot(gs[0, j]) for j in (0, 1, 3)]
    panels = [("cymk", f"(a) CYMK-HBV\nmedian NSE: gauged {med('cymk', gau):.2f}, ungauged {med('cymk', ung):.2f}"),
              ("lc", f"(b) LC-HBV\nmedian NSE: gauged {med('lc', gau):.2f}, ungauged {med('lc', ung):.2f}"),
              ("diff", f"(c) CYMK-HBV minus LC-HBV\nmedian: gauged {med('diff', gau):+.3f}, ungauged {med('diff', ung):+.3f}")]
    for ax, (col, title) in zip(axes, panels):
        for rx, ry in rings:
            ax.plot(rx, ry, color="#cccccc", lw=0.6, zorder=1)
        kw = (dict(cmap="RdBu_r", norm=colors.Normalize(-LIM, LIM)) if col == "diff"
              else dict(cmap="viridis_r", norm=colors.Normalize(VMIN, VMAX)))
        v = d[col].clip(-LIM, LIM) if col == "diff" else d[col]
        for sel, mark, size in ((~d.borrows, "o", 8), (d.borrows, "^", 22)):          # borrowers on top, as triangles
            sc = ax.scatter(xy.gauge_easting[sel], xy.gauge_northing[sel], c=v[sel], s=size, marker=mark, lw=0.4,
                            edgecolors=EDGE, zorder=3 if mark == "^" else 2, **kw)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(title, loc="left", fontsize=10, color=INK, linespacing=1.35)
        if col == "lc":
            cb = fig.colorbar(sc, cax=fig.add_subplot(gs[0, 2]), extend="min")
            cb.set_label("NSE, test period 1998 to 2008", fontsize=9, color=INK)
        elif col == "diff":
            cb = fig.colorbar(sc, cax=fig.add_subplot(gs[0, 4]), extend="both")
            cb.set_label("difference in NSE (red: CYMK-HBV better)", fontsize=9, color=INK)
        if col != "cymk":
            cb.ax.tick_params(labelsize=9, colors=INK)
    for cax in fig.axes[3:]:                                                         # colour bars shorter than the maps
        p = cax.get_position()
        cax.set_position([p.x0, p.y0 + 0.15 * p.height, p.width, 0.7 * p.height])
    h = [Line2D([], [], marker="o", ls="none", ms=4, mfc="white", mec=EDGE, mew=0.6),
         Line2D([], [], marker="^", ls="none", ms=6, mfc="white", mec=EDGE, mew=0.6)]
    fig.legend(h, [f"gauged catchment (donor, n = {int(gau.sum())})",
                   f"ungauged or validation catchment, which borrows its parameters (n = {int(d.borrows.sum())})"],
               loc="lower left", bbox_to_anchor=(0.02, 0.0), ncol=2, frameon=False, fontsize=9.5, labelcolor=INK,
               handletextpad=0.3, columnspacing=2.0)
    (Path(__file__).resolve().parents[2] / "figures").mkdir(exist_ok=True)
    fig.savefig(Path(__file__).resolve().parents[2] / "figures" / "spatial_maps.png", dpi=170, bbox_inches="tight")
    print("wrote", Path(__file__).resolve().parents[2] / "figures" / "spatial_maps.png")


if __name__ == "__main__":
    main()
