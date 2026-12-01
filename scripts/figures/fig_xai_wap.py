"""Figure: which attributes count in the donor choice, learned (donor model) vs WAP3 (attributes), side by side.

Same borrower groups (top 10% of the 669 catchments by one attribute), same attribution (integrated gradients over
the donor's attributes, baseline = the average catchment, x = 0), same ratio to a typical catchment.
  donor model  as fig_xai_types.py (analysis/xai_all_abs.csv)
  WAP3         score s_ij = -||x_i - x_j||^2 on the 33 standardised attributes, every attribute counted equally;
               for this quadratic score integrated gradients is exact: IG_ijk = x_jk (2 x_ik - x_jk), the amount
               attribute k brings donor j closer to i than the average catchment. Donors and weights as WAP3:
               the 3 nearest gauged (loss) catchments, inverse-distance weights. A_ik = sum_j w_ij IG_ijk.

  python scripts/figures/fig_xai_wap.py      # -> figures/donor_xai_wap.png, analysis/xai_types_wap.csv
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
for _d in ("training", "evaluation", "supplement", "figures"):          # scripts import helpers from each other
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / _d))
from graph_runs import MAIN_LABEL, MAIN_RUNS  # noqa: E402
from matplotlib import colors

ROOT = Path(__file__).resolve().parents[2]
RUNS = Path(os.environ.get("GBHYDRO_RUN_DIR", Path(__file__).resolve().parents[2] / "results"))
INK, MUTED = "#222222", "#555555"
# borrower groups: name -> (attribute, label); a group is the catchments at or above its 90th percentile
TYPES = {"snowy": ("frac_snow", "snow fraction"),
         "high": ("elev_mean", "elevation"),
         "wet": ("p_mean", "mean rainfall"),
         "dry": ("aridity", "aridity"),
         "groundwater": ("frac_high_perc", "productive aquifer"),
         "clay": ("clay_perc", "clay"),
         "arable": ("crop_perc", "cropland")}


def ratios(a, x, cols):
    base = a[cols].mean()
    M, n = {}, {}
    for t, (attr, _) in TYPES.items():
        grp = a.index.intersection(x.index[x[attr] >= x[attr].quantile(0.9)])
        M[t] = a.loc[grp, cols].mean() / base
        n[t] = len(grp)
    return pd.DataFrame(M).T, n


def wap_attributions(x, names, loss, train):
    xs = (x - x[train].mean(0)) / x[train].std(0)                      # same standardisation as the model
    d = np.linalg.norm(xs[:, None] - xs[loss][None], axis=-1)          # [N, K]
    self_ = loss[None, :] == np.arange(len(x))[:, None]
    d[self_] = np.inf
    near = np.argsort(d, 1)[:, :3]
    w = 1.0 / np.take_along_axis(d, near, 1)
    w /= w.sum(1, keepdims=True)
    xj = xs[loss][near]                                                # [N, 3, F]
    ig = xj * (2 * xs[:, None] - xj)                                   # [N, 3, F]
    return np.abs((w[..., None] * ig).sum(1))                          # |A_ik| [N, F]


def heat(ax, M, n, cols, title):
    im = ax.imshow(M.to_numpy(), cmap="RdBu_r", norm=colors.LogNorm(1 / 3, 3))
    for i in range(len(M)):
        for j in range(len(cols)):
            v = M.iloc[i, j]
            ax.text(j, i, f"{v:.1f}×", ha="center", va="center", fontsize=9.5,
                    color="white" if abs(np.log(v)) > 0.75 else INK, fontweight="bold" if i == j else "normal")
        ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.6))
    ax.set_xticks(range(len(cols)), [TYPES[t][1] for t in TYPES], rotation=30, ha="right", fontsize=10, color=INK)
    ax.set_xlabel("attribute of the donor", fontsize=10, color=INK)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    return im


def main():
    z = np.load(ROOT / "data" / "processed" / "camels_gb.npz", allow_pickle=True)
    basins, names = z["basins"].astype(int), list(z["attr_names"])
    xraw = z["attrs"].astype(float)
    x = pd.DataFrame(xraw, index=basins, columns=names)
    pos = {b: i for i, b in enumerate(basins)}
    sp = json.loads((RUNS / MAIN_RUNS[0].format(0) / "split.json").read_text())
    loss = np.array([pos[b] for b in sp["loss"]])
    train = np.array([pos[b] for b in sp["loss"] + sp["val"]])
    cols = [v[0] for v in TYPES.values()]
    learned = pd.read_csv(RUNS / "analysis" / "xai_all_abs.csv", index_col="basin")
    wap = pd.DataFrame(wap_attributions(xraw, names, loss, train), index=basins, columns=names)
    Ml, n = ratios(learned, x, cols)
    Mw, _ = ratios(wap, x, cols)
    Mw.to_csv(RUNS / "analysis" / "xai_types_wap.csv")
    diag = pd.DataFrame({"CYMK-HBV": [Ml.loc[t, a] for t, (a, _) in TYPES.items()],
                         "WAP3": [Mw.loc[t, a] for t, (a, _) in TYPES.items()]}, index=list(TYPES))
    off = lambda M: np.exp(np.mean([abs(np.log(M.iloc[i, j])) for i in range(len(M)) for j in range(len(M)) if i != j]))
    print("own attribute (diagonal):\n" + diag.round(2).to_string())
    print(f"rank of own attribute in its row: donor model {[int((Ml.loc[t] >= Ml.loc[t, a]).sum()) for t, (a, _) in TYPES.items()]}, "
          f"WAP3 {[int((Mw.loc[t] >= Mw.loc[t, a]).sum()) for t, (a, _) in TYPES.items()]}")
    print(f"typical off-diagonal departure from 1x: donor model {off(Ml):.2f}x, WAP3 {off(Mw):.2f}x")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.6))
    heat(axes[0], Ml, n, cols, "(a) CYMK-HBV (learned similarity)")
    im = heat(axes[1], Mw, n, cols, "(b) WAP3 (fixed attribute distance)")
    axes[0].set_yticks(range(len(Ml)), [f"{t} borrowers (n = {n[t]})" for t in TYPES], fontsize=10, color=INK)
    axes[1].set_yticks([])
    fig.subplots_adjust(wspace=0.06, right=0.9, bottom=0.2)
    fig.canvas.draw()                                    # the square cells fix the panel height: read it back
    p0, p1 = axes[0].get_position(), axes[1].get_position()
    cax = fig.add_axes([p1.x1 + 0.014, p1.y0, 0.013, p1.height])            # colour ramp upright, right of the panels
    cb = fig.colorbar(im, cax=cax, orientation="vertical", ticks=[1 / 3, 0.5, 1, 2, 3], extend="both")
    cb.ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    cb.ax.set_yticklabels(["3\u00d7 less", "2\u00d7 less", "as for a typical\ncatchment", "2\u00d7 more", "3\u00d7 more"],
                          fontsize=9.5, color=INK)
    cb.set_label("how much the attribute counts in the group's choice of donors", fontsize=10, color=INK, labelpad=8)
    # what a number means, with one cell as the example
    ex = Ml.loc["groundwater", TYPES["groundwater"][0]]
    fig.text(p0.x0, p0.y0 - 0.2,
             f"How to read a cell: {ex:.1f}\u00d7 in panel (a) means that, for the groundwater borrowers, the productive aquifer "
             "of a donor counts\n"
             f"{ex:.1f} times more in their choice of donors than it does for a typical catchment. "
             "Boxes mark each group's own attribute.",
             ha="left", va="top", fontsize=10, color=MUTED, linespacing=1.4)
    fig.savefig(Path(__file__).resolve().parents[2] / "figures" / "donor_xai_wap.png", dpi=170, bbox_inches="tight")
    print("wrote", Path(__file__).resolve().parents[2] / "figures" / "donor_xai_wap.png")


if __name__ == "__main__":
    main()
