"""Supplement figure: the catchment sets of the main split (gauged donors, validation, ungauged), drawn at the gauges.

  python scripts/figures/fig_catchment_sets.py      # -> figures/catchment_sets.png
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

for _d in ("training", "evaluation", "supplement", "figures"):          # scripts import helpers from each other
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / _d))
from graph_runs import MAIN_RUNS  # noqa: E402
from gbhydro.data import load_outline_rings  # noqa: E402

HERE = Path(__file__).resolve().parents[2]
RUNS = Path(os.environ.get("GBHYDRO_RUN_DIR", Path(__file__).resolve().parents[2] / "results"))
INK = "#222222"
# set: (label, colour, marker size, marker, zorder)
SETS = {"loss": ("gauged (donors)", "#8a8a8a", 9, "o", 1),
        "val": ("validation", "#2a78d6", 22, "s", 2),
        "ungauged": ("ungauged", "#eb6834", 26, "^", 3)}


def main():
    sp = json.loads((RUNS / MAIN_RUNS[0].format(0) / "split.json").read_text())
    xy = pd.read_csv(HERE / "config" / "gauge_coordinates.csv", index_col="gauge_id")[
        ["gauge_easting", "gauge_northing"]] / 1e3
    fig, ax = plt.subplots(figsize=(6.0, 8.0))
    for r in load_outline_rings():
        ax.plot(r[0], r[1], color="#cccccc", lw=0.6, zorder=0)
    for key, (label, col, s, mk, z) in SETS.items():
        p = xy.loc[sp[key]]
        ax.scatter(p.gauge_easting, p.gauge_northing, s=s, c=col, marker=mk, lw=0.3, edgecolor="white", zorder=z,
                   label=f"{label} ({len(p)})")
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.legend(frameon=False, fontsize=10, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, labelcolor=INK,
              handletextpad=0.3, columnspacing=1.0)
    out = Path(__file__).resolve().parents[2] / "figures" / "catchment_sets.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
