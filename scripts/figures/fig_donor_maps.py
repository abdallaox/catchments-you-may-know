"""Figure: who ungauged catchments borrow from (CYMK-HBV).

donor_maps.png
  a-c  three ungauged catchments (default: the most upland, the most groundwater-fed, a lowland clay catchment;
       override with --basins), seed 0 only. Faint grey edges to all 482 gauged catchments (the fully connected graph,
       all of which the model uses); the top-5 donors drawn on top, coloured by weight on reversed viridis (yellow small, dark purple large).
       Bottom row: close-up around the catchment (box sized to hold the three largest donors, 80-300 km), weights
       printed. Stability of the donors across seeds is in the appendix table (analysis_stability.py).
The headers give the donor skill (weighted gauged test NSE of the donors): run analysis_where.py first.

  python scripts/figures/fig_donor_maps.py [--basins 12345 23456 34567]   # -> figures/
"""
import argparse
import json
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
from matplotlib import colors
from matplotlib.collections import LineCollection
from scipy.stats import spearmanr

from gbhydro.data import load_outline_rings

HERE = Path(__file__).resolve().parents[2]
ROOT = Path(__file__).resolve().parents[2]
RUNS = Path(os.environ.get("GBHYDRO_RUN_DIR", Path(__file__).resolve().parents[2] / "results"))
INK, GREY, LIGHT = "#222222", "#777777", "#c8c8c8"
TARGET, EDGE, DOT = "#f47230", "#9a9a9a", "#1f5fae"
SEED, TOP = 0, 5                               # one seed (median ungauged NSE of the five), its top-5 donors
W_MAX = 0.5                                    # colour ramp 0-50%
CMAP = colors.ListedColormap(plt.cm.viridis_r(np.linspace(0.08, 1.0, 256)))   # yellow (small) to dark purple (large)
NORM = colors.Normalize(0, W_MAX)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--basins", type=int, nargs="*")
    a = ap.parse_args()
    z = np.load(ROOT / "data" / "processed" / "camels_gb.npz", allow_pickle=True)
    basins = z["basins"].astype(int)
    xy = pd.read_csv(HERE / "config" / "gauge_coordinates.csv", index_col="gauge_id").loc[basins].to_numpy(float) / 1e3
    pos = {b: i for i, b in enumerate(basins)}
    sp = json.loads((RUNS / MAIN_RUNS[0].format(0) / "split.json").read_text())
    f = np.load(RUNS / MAIN_RUNS[0].format(SEED) / "attention_layer1.npz", allow_pickle=True)
    nodes = [int(b) for b in f["nodes"]]
    W = f["weights"][[nodes.index(b) for b in basins]]
    W = W / W.sum(1, keepdims=True)                                                 # [669, 482], one seed
    donors = np.array([pos[int(b)] for b in f["donors"]])
    nse0 = pd.read_csv(RUNS / MAIN_RUNS[0].format(SEED) / "metrics_test.csv", index_col="basin").NSE
    don0 = pd.read_csv(RUNS / "analysis" / "donors_whole_per_basin.csv")
    don0 = don0[(don0.split == 0) & (don0.seed == SEED)].set_index("basin")

    rel = pd.read_csv(RUNS / "analysis" / "reliability_whole.csv", index_col=0)
    rel = rel[rel.set == "ungauged"]
    data = ROOT / "data" / "camels_gb" / "data"
    att = pd.read_csv(data / "CAMELS_GB_topographic_attributes.csv", index_col="gauge_id")[["gauge_name", "elev_mean"]] \
        .join(pd.read_csv(data / "CAMELS_GB_hydrologic_attributes.csv", index_col="gauge_id")[["baseflow_index"]]) \
        .join(pd.read_csv(data / "CAMELS_GB_soil_attributes.csv", index_col="gauge_id")[["clay_perc"]])
    held = att.loc[[b for b in sp["ungauged"] if b in rel.index]]
    if a.basins:
        picks = a.basins
    else:
        up = held.elev_mean.idxmax()
        gw = held.drop(up).baseflow_index.idxmax()
        low = held[(held.elev_mean < held.elev_mean.quantile(0.33))].drop([up, gw], errors="ignore")
        picks = [up, low.clay_perc.idxmax(), 63001, gw]          # a upland, b clay, c wet Wales (Ystwyth), d chalk
    rings = load_outline_rings()

    def draw(ax, i, w, zoom):
        for r in rings:
            ax.plot(r[0], r[1], color="#cccccc", lw=0.6, zorder=0)
        # the fully connected graph: a faint edge to every gauged catchment
        ax.add_collection(LineCollection([[xy[i], xy[d]] for d in donors], colors=EDGE,
                                         linewidths=0.2, alpha=0.08 if zoom else 0.15, zorder=1))
        ax.scatter(xy[donors, 0], xy[donors, 1], s=5 if zoom else 2, color=LIGHT, lw=0, zorder=1.5)
        keep = np.argsort(w)[-TOP:]                                           # top 5, darkest drawn last
        for j in keep:
            d = donors[j]
            c = CMAP(NORM(min(w[j], W_MAX)))
            ax.plot([xy[i, 0], xy[d, 0]], [xy[i, 1], xy[d, 1]], color=c, lw=1.8 if zoom else 1.2,
                    solid_capstyle="round", zorder=2)
            ax.scatter(xy[d, 0], xy[d, 1], s=18 if zoom else 9, color=c, lw=0, zorder=3)
            if zoom:
                ax.annotate(f"{w[j]:.0%}" if w[j] >= 0.005 else "<1%", xy[d], xytext=(5, 4), textcoords="offset points", fontsize=8.5,
                            color=INK, zorder=5, annotation_clip=True)
        ax.scatter(*xy[i], marker="*", s=110 if zoom else 70, color=TARGET, lw=0, zorder=4)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        return keep

    # one map of GB in the middle (top-5 donors of the four examples, no grey edges, boxes a-d), the four close-ups
    # around it (with the faint edge to every gauged catchment and the weights): a, c on the left, b, d on the right
    fig = plt.figure(figsize=(17, 12))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1.5, 1], wspace=0.04, hspace=0.24, bottom=0.12, top=0.95)
    main = fig.add_subplot(gs[:, 1])
    for r in rings:
        main.plot(r[0], r[1], color="#bbbbbb", lw=0.7, zorder=0)
    main.scatter(xy[donors, 0], xy[donors, 1], s=3, color=LIGHT, lw=0, zorder=1)
    slots = {0: gs[0, 0], 1: gs[0, 2], 2: gs[1, 0], 3: gs[1, 2]}
    for k, b in enumerate(picks):
        i = pos[b]
        w = W[i]
        L = "abcd"[k]
        keep = np.argsort(w)[-TOP:]
        for j in keep:                                                     # top-5 donors on the main map
            d = donors[j]
            c = CMAP(NORM(min(w[j], W_MAX)))
            main.plot([xy[i, 0], xy[d, 0]], [xy[i, 1], xy[d, 1]], color=c, lw=1.4, solid_capstyle="round", zorder=2)
            main.scatter(xy[d, 0], xy[d, 1], s=10, color=c, lw=0, zorder=3)
        main.scatter(*xy[i], marker="*", s=95, color=TARGET, lw=0, zorder=4)
        big = keep[-3:]                                                    # the three largest donors set the box
        R = float(np.clip(1.15 * np.abs(xy[donors[big]] - xy[i]).max(), 40, 150))
        main.add_patch(plt.Rectangle(xy[i] - R, 2 * R, 2 * R, fill=False, ec=GREY, lw=0.8, ls="--", zorder=5))
        main.text(xy[i, 0] - R + 4, xy[i, 1] + R - 4, L, fontsize=12, fontweight="bold", color=INK, va="top",
                  ha="left", zorder=6)
        zx = fig.add_subplot(slots[k])
        draw(zx, i, w, zoom=True)
        zx.set_xlim(xy[i, 0] - R, xy[i, 0] + R); zx.set_ylim(xy[i, 1] - R, xy[i, 1] + R)
        far = [j for j in keep if np.abs(xy[donors[j]] - xy[i]).max() > R]
        zx.set_title(f"{L}  {str(att.loc[b, 'gauge_name'])}", loc="left", fontsize=12, color=INK, pad=30)
        zx.text(0, 1.012, f"BFI {att.loc[b, 'baseflow_index']:.2f}, elevation {att.loc[b, 'elev_mean']:.0f} m\n"
                f"NSE {nse0[b]:.2f}, donor skill {don0.loc[b, 'donor_skill']:.2f}, "
                f"top 5 carry {w[keep].sum():.0%} of the weight",
                transform=zx.transAxes, fontsize=9, color=GREY, va="bottom", ha="left", linespacing=1.3)
        for s_ in zx.spines.values():
            s_.set_color("#bbbbbb"); s_.set_linestyle("--")
    main.set_aspect("equal"); main.set_xticks([]); main.set_yticks([])
    main.set_xlim(120, 660); main.set_ylim(0, 1000)
    for s_ in main.spines.values():
        s_.set_visible(False)
    cax = fig.add_axes([0.24, 0.07, 0.25, 0.012])
    cb = fig.colorbar(plt.cm.ScalarMappable(NORM, CMAP), cax=cax, orientation="horizontal", extend="max")
    cb.set_label(f"weight of the top {TOP} donors (seed {SEED})", fontsize=10, color=INK)
    cb.ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    cb.ax.tick_params(labelsize=9, colors=INK)
    h = [plt.Line2D([], [], marker="*", ls="", color=TARGET, ms=10, label="ungauged catchment"),
         plt.Line2D([], [], color=plt.cm.viridis(0.45), lw=1.5, marker="o", ms=4, label=f"top {TOP} donors"),
         plt.Line2D([], [], color=EDGE, lw=0.8, label="edge to every gauged catchment (all 482 are used)")]
    fig.legend(handles=h, loc="lower left", ncol=1, frameon=False, fontsize=10, bbox_to_anchor=(0.55, 0.025))
    dest = Path(__file__).resolve().parents[2] / "figures"
    dest.mkdir(exist_ok=True)
    fig.savefig(dest / "donor_maps.png", dpi=200, bbox_inches="tight")
    print("picked", picks, "->", dest / "donor_maps.png")


if __name__ == "__main__":
    main()
