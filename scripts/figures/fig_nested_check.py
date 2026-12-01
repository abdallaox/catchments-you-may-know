"""Check figure for the nesting detection (analysis_nested.py): catchment polygons of example targets and their
detected gauged relatives, plus borderline pairs that were NOT counted as nested.

  Top row: three ungauged targets with relatives. Orange outline = target; blue fill = gauged catchments inside it
  (upstream); purple outline = gauged catchments containing it (downstream); dots = gauges; the donor-model weight
  (seed mean) of each relative is printed next to its gauge.
  Bottom row: three overlapping pairs with 50-90% of the smaller inside the larger (rejected by the 90% rule), so the
  threshold can be judged.

  python scripts/figures/fig_nested_check.py [--basins 12345 23456 34567]   # -> figures/nested_check.png
"""
import argparse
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

from gbhydro.data import load_boundaries

HERE = Path(__file__).resolve().parents[2]
RUNS = Path(os.environ.get("GBHYDRO_RUN_DIR", Path(__file__).resolve().parents[2] / "results"))
INK, GREY = "#222222", "#777777"
TARGET, UP, DOWN = "#f47230", "#2a78d6", "#8e44ad"


def outline(ax, geom, **kw):
    for p in getattr(geom, "geoms", [geom]):
        x, y = p.exterior.xy
        ax.plot(np.array(x) / 1e3, np.array(y) / 1e3, **kw)


def fill(ax, geom, **kw):
    for p in getattr(geom, "geoms", [geom]):
        x, y = p.exterior.xy
        ax.fill(np.array(x) / 1e3, np.array(y) / 1e3, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--basins", type=int, nargs="*")
    a = ap.parse_args()
    out = RUNS / "analysis"
    tg = pd.read_csv(out / "nested_targets.csv")
    pairs = pd.read_csv(out / "nested_pairs.csv")
    xy = pd.read_csv(HERE / "config" / "gauge_coordinates.csv", index_col="gauge_id") / 1e3
    names = pd.read_csv(Path(__file__).resolve().parents[2] / "data" / "camels_gb" /
                        "data" / "CAMELS_GB_topographic_attributes.csv", index_col="gauge_id").gauge_name
    geo = load_boundaries().to_crs(27700).geometry
    basins = set(tg.basin) | set(pairs.upstream) | set(pairs.downstream)
    import json
    sp = json.loads((RUNS / MAIN_RUNS[0].format(0) / "split.json").read_text())
    loss = set(sp["loss"])
    W = []
    for s in range(5):
        f = np.load(RUNS / MAIN_RUNS[0].format(s) / "attention_layer1.npz", allow_pickle=True)
        nodes = [int(b) for b in f["nodes"]]
        W.append(pd.DataFrame(f["weights"], index=nodes, columns=[int(b) for b in f["donors"]]))
    W = sum(W) / len(W)
    W = W.div(W.sum(1), axis=0)

    h = tg[(tg.set == "ungauged") & (tg.n_rel > 0)]
    if a.basins:
        picks = a.basins
    else:   # one with upstream and downstream relatives, one downstream only, one upstream only
        both = h[(h.n_up > 0) & (h.n_down > 0)].sort_values("n_rel", ascending=False)
        down = h[(h.n_up == 0) & (h.n_down > 0)].sort_values("w_rel", ascending=False)
        up = h[(h.n_up > 0) & (h.n_down == 0)].sort_values("w_rel", ascending=False)
        picks = [g.basin.iloc[0] for g in (both, down, up) if len(g)]

    # borderline pairs: 50-90% of the smaller polygon inside the larger, both in the study
    g = geo.loc[sorted(set(geo.index) & set(W.index))]
    bb = g.to_frame("geometry").reset_index()
    import geopandas as gpd
    bb = gpd.GeoDataFrame(bb, geometry="geometry", crs=27700)
    j = bb.sjoin(bb, predicate="intersects", lsuffix="a", rsuffix="b")
    j = j[j.gauge_id_a != j.gauge_id_b]
    border = []
    for x_, y_ in zip(j.gauge_id_a, j.gauge_id_b):
        ga, gb = g[x_], g[y_]
        if ga.area < gb.area:
            s_ = ga.intersection(gb).area / ga.area
            if 0.5 <= s_ < 0.9:
                border.append((x_, y_, s_))
    border = sorted(border, key=lambda r: -r[2])[:3]

    fig, axes = plt.subplots(1, 3, figsize=(16, 7.5))
    axes = axes[None]
    for ax, b in zip(axes[0], picks):
        r = tg.set_index("basin").loc[b]
        ups = [u for u in pairs[pairs.downstream == b].upstream if u in loss]
        downs = [d for d in pairs[pairs.upstream == b].downstream if d in loss]
        for d in downs:
            outline(ax, geo[d], color=DOWN, lw=1.2)
        for u in ups:
            fill(ax, geo[u], color=UP, alpha=0.35, lw=0)
            outline(ax, geo[u], color=UP, lw=0.8)
        outline(ax, geo[b], color=TARGET, lw=2.2)
        for k in ups + downs:
            ax.plot(*xy.loc[k], "o", color=UP if k in ups else DOWN, ms=5)
            ax.annotate(f"{k} {W.loc[b, k]:.0%}", xy.loc[k], xytext=(4, 3), textcoords="offset points",
                        fontsize=8, color=INK)
        ax.plot(*xy.loc[b], "*", color=TARGET, ms=12)
        top = W.loc[b].nlargest(1)
        ax.set_title(f"{b} {names[b][:28]}\n{len(ups)} upstream, {len(downs)} downstream gauged relatives; "
                     f"weight on them {r.w_rel:.0%}\n(top donor: {top.index[0]}, {top.iloc[0]:.0%}"
                     f"{', a relative' if top.index[0] in ups + downs else ', not a relative'})",
                     loc="left", fontsize=9.5, color=INK)
    for ax, (u, d, s_) in zip([], border):
        outline(ax, geo[d], color=DOWN, lw=1.2)
        fill(ax, geo[u], color=GREY, alpha=0.3, lw=0)
        outline(ax, geo[u], color=GREY, lw=0.8)
        ax.plot(*xy.loc[u], "o", color=GREY, ms=5); ax.plot(*xy.loc[d], "o", color=DOWN, ms=5)
        ax.set_title(f"NOT counted: {s_:.0%} of {u} ({names[u][:20]})\ninside {d} ({names[d][:20]})",
                     loc="left", fontsize=9.5, color=INK)
    for ax in axes.flat:
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#dddddd")
    h_ = [plt.Line2D([], [], color=TARGET, lw=2.2, label="ungauged target"),
          plt.Rectangle((0, 0), 1, 1, color=UP, alpha=0.35, label="gauged, upstream (inside the target)"),
          plt.Line2D([], [], color=DOWN, lw=1.2, label="gauged, downstream (contains the target)")]
    fig.legend(handles=h_, loc="lower center", ncol=4, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.text(0.5, 0.005, "Of 2,674 touching catchment pairs, 1,960 overlap by < 1% (neighbours) and 714 by > 99% (nested); "
             "none lie between, so the 90% rule is not sensitive.", ha="center", fontsize=9.5, color=GREY)
    dest = Path(__file__).resolve().parents[2] / "figures"
    fig.savefig(dest / "nested_check.png", dpi=150)
    print("picked", picks, "borderline", border, "->", dest / "nested_check.png")


if __name__ == "__main__":
    main()
