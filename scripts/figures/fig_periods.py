"""Supplement figure: the training, test and validation periods, shown on two example catchments.

Per catchment one panel: monthly rainfall as bars hanging from the top (right axis, reversed) and the observed daily
flow (left axis), on a background coloured by period: spin-up (first year, stores only), training, test and
validation (early stopping). Two gauged catchments with complete records and different regimes: Harwood Beck
(upland, flashy) and the Mimram (chalk).

  python scripts/figures/fig_periods.py      # -> figures/periods.png
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUNS = Path(os.environ.get("GBHYDRO_RUN_DIR", Path(__file__).resolve().parents[2] / "results"))
INK = "#222222"
PERIODS = [("spin-up (stores only)", "1970-10-01", "1971-09-30", "#e6e6e6"),
           ("training", "1971-10-01", "1997-12-31", "#dbe8f6"),
           ("test", "1998-01-01", "2008-12-31", "#fde2cf"),
           ("validation (early stopping)", "2009-01-01", "2015-09-30", "#dcefdc")]
EXAMPLES = {25012: "Harwood Beck at Harwood, an upland catchment with flashy flow",
            38003: "Mimram at Panshanger Park, a chalk catchment fed by groundwater"}
RAIN, FLOW = "#5b8ec9", "#222222"


def main():
    z = np.load(ROOT / "data" / "processed" / "camels_gb.npz", allow_pickle=True)
    dates = pd.to_datetime(z["dates"])
    basins = list(z["basins"].astype(int))
    jp = [str(n) for n in z["forcing_names"]].index("precipitation")
    fig, axes = plt.subplots(len(EXAMPLES), 1, figsize=(12, 7.4), sharex=True, gridspec_kw={"hspace": 0.3})
    for k, (ax, (b, title)) in enumerate(zip(axes, EXAMPLES.items())):
        i = basins.index(b)
        q = pd.Series(z["target"][i], index=dates)
        p = pd.Series(z["forcing"][i, :, jp], index=dates).resample("MS").mean()
        ax.plot(q.index, q.values, color=FLOW, lw=0.4, zorder=2)
        top = np.nanmax(q)
        ax.set_ylim(0, top * 1.45)                                   # room above the flow for the rain bars
        ax.set_ylabel("daily flow (mm d$^{-1}$)", fontsize=9.5, color=INK)
        rx = ax.twinx()                                             # lower layer: period colours and rain bars
        for _, a, e, c in PERIODS:
            rx.axvspan(pd.Timestamp(a), pd.Timestamp(e) + pd.Timedelta(days=1), color=c, lw=0, zorder=0)
        rx.bar(p.index, p.values, width=28, color=RAIN, lw=0, align="edge", zorder=1)
        rx.set_ylim(p.max() * 3.2, 0)                               # reversed: bars hang from the top
        rx.set_ylabel("monthly rainfall\n(mm d$^{-1}$)", fontsize=9.5, color=RAIN)
        rx.tick_params(axis="y", colors=RAIN, labelsize=9)
        ax.set_zorder(rx.get_zorder() + 1); ax.patch.set_visible(False)
        ax.tick_params(labelsize=9, colors=INK)
        for s in ("top",):
            ax.spines[s].set_visible(False); rx.spines[s].set_visible(False)
        ax.set_title(f"{'ab'[k]}  {title}", loc="left", fontsize=10.5, color=INK)
    axes[0].set_xlim(dates[0], dates[-1])
    h = [plt.Rectangle((0, 0), 1, 1, color=c, label=f"{n}: {a[:4]} to {e[:4]}") for n, a, e, c in PERIODS]
    fig.legend(handles=h, loc="upper center", ncol=4, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 1.0))
    out = Path(__file__).resolve().parents[2] / "figures" / "periods.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
