"""Figure: why each of the four map catchments (fig_donor_maps.py, a-d) chose its largest donor (analysis_xai.py first).

For the largest donor of each catchment (seed 0, as the map), the integrated-gradients contribution of each of the
donor's attributes to its score, relative to an average catchment (xai_pairs_seed0.csv). The eight largest in
absolute value are shown, dark = favours the donor, light = counts against it. Label colour = attribute family.

  python scripts/figures/fig_xai_decisions.py      # -> figures/donor_xai_decisions.png
"""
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
from analysis_xai import FAMILY  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RUNS = Path(os.environ.get("GBHYDRO_RUN_DIR", Path(__file__).resolve().parents[2] / "results"))
INK, GREY = "#222222", "#888888"
POS, NEG = "#4a4a4a", "#c4c4c4"
STAR, HIGH = "#c0392b", 90        # star: borrower and donor both at or above this percentile of the attribute
FAM_COL = {"climate": "#2a78d6", "soil": "#8c6d31", "land cover": "#2e9e5b", "hydrogeology": "#8e44ad",
           "topography": "#eb6834", "reservoirs": "#8a8a8a"}
PICKS = [12005, 31023, 63001, 42016]          # the map's a-d: upland, clay, wet Wales, chalk
DESC = {12005: "a snowy upland catchment", 31023: "a clay, arable catchment", 63001: "a wet catchment in mid Wales",
        42016: "a chalk stream"}              # what the reader should expect before reading the bars
TOPN = 8
NAMES = {"p_mean": "mean rainfall", "pet_mean": "mean PET", "aridity": "aridity", "p_seasonality": "rainfall seasonality",
         "frac_snow": "snow fraction", "high_prec_freq": "heavy-rain frequency", "high_prec_dur": "heavy-rain duration",
         "low_prec_freq": "dry-day frequency", "low_prec_dur": "dry-spell duration", "area": "area",
         "elev_mean": "elevation", "dpsbar": "slope", "dwood_perc": "deciduous woodland",
         "ewood_perc": "evergreen woodland", "grass_perc": "grassland", "crop_perc": "cropland",
         "urban_perc": "urban", "sand_perc": "sand", "silt_perc": "silt", "clay_perc": "clay",
         "organic_perc": "organic soil", "porosity_hypres": "soil porosity", "conductivity_hypres": "soil conductivity",
         "tawc": "soil water capacity", "root_depth": "root depth", "soil_depth_pelletier": "soil depth",
         "frac_high_perc": "productive aquifer", "frac_mod_perc": "moderately productive aquifer",
         "inter_high_perc": "productive aquifer, intermittent", "inter_mod_perc": "moderate aquifer, intermittent",
         "no_gw_perc": "no groundwater", "num_reservoir": "reservoirs", "reservoir_cap": "reservoir capacity"}


def main():
    pairs = pd.read_csv(RUNS / "analysis" / "xai_pairs_seed0.csv")
    names = [c for c in pairs.columns if c in FAMILY]
    gname = pd.read_csv(ROOT / "data" / "camels_gb" / "data" / "CAMELS_GB_topographic_attributes.csv",
                        index_col="gauge_id").gauge_name
    z = np.load(ROOT / "data" / "processed" / "camels_gb.npz", allow_pickle=True)
    raw = pd.DataFrame(z["attrs"].astype(float), index=z["basins"].astype(int), columns=list(z["attr_names"]))
    pct = raw.rank(pct=True) * 100                                         # percentile among the 669 catchments
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.8))
    for k, (ax, b) in enumerate(zip(axes.flat, PICKS)):
        p = pairs[(pairs.basin == b) & (pairs["rank"] == 1)].iloc[0]
        d = int(p.donor)
        v = p[names].astype(float)
        v = v.reindex(v.abs().sort_values(ascending=False).index[:TOPN])[::-1]
        ax.barh(range(len(v)), v, color=[POS if x > 0 else NEG for x in v], height=0.62)
        ax.set_yticks(range(len(v)), [NAMES[n] for n in v.index], fontsize=9.5)
        for lab, n in zip(ax.get_yticklabels(), v.index):
            lab.set_color(FAM_COL[FAMILY[n]])
        ax.axvline(0, color=GREY, lw=0.9)
        for s in ("top", "right", "bottom"):
            ax.spines[s].set_visible(False)
        ax.set_xticks([])                                                  # compare bar lengths, no numbers
        lim = 1.08 * v.abs().max()
        ax.set_xlim(-lim, lim)                                             # zero in the middle of every panel
        ax.set_xlabel("← counts against this donor        favours this donor →", fontsize=9, color=INK)
        # where the borrower and its donor rank among all 669 catchments for each attribute (percentile)
        tr = matplotlib.transforms.blended_transform_factory(ax.transAxes, ax.transData)
        # two columns at fixed distances (points) from the right edge of the panel, each header centred on its numbers
        xb, xd, xs, top = 34, 82, 108, len(v) - 0.45

        def put(dx, y, s, **kw):
            ax.annotate(s, xy=(1.0, y), xycoords=tr, xytext=(dx, 0), textcoords="offset points", annotation_clip=False, **kw)

        put((xb + xd) / 2, top + 0.42, "percentile", fontsize=8, color=GREY, va="bottom", ha="center")
        for dx, head in ((xb, "borrower"), (xd, "donor")):
            put(dx, top, head, fontsize=8, color=GREY, va="bottom", ha="center")
        for y, n in enumerate(v.index):
            both = pct.loc[b, n] >= HIGH and pct.loc[d, n] >= HIGH
            for dx, val in ((xb, pct.loc[b, n]), (xd, pct.loc[d, n])):
                put(dx, y, f"{val:.0f}", fontsize=9, color=INK, va="center", ha="center",
                    fontweight="bold" if both else "normal")
            if both:
                put(xs, y, "\u2605", fontsize=12, color=STAR, va="center", ha="center")
        ax.set_title(f"({'abcd'[k]}) {gname[b]}, {DESC[b]},\n      chooses {gname[d]} ({p.weight:.0%})",
                     loc="left", fontsize=10.5, color=INK, pad=24, linespacing=1.3)
    shown = set()
    for ax in axes.flat:
        shown |= {FAMILY[[k for k, v in NAMES.items() if v == t.get_text()][0]] for t in ax.get_yticklabels()}
    h = [plt.Rectangle((0, 0), 1, 1, color=c, label=f) for f, c in FAM_COL.items() if f in shown]
    fig.legend(handles=h, loc="lower center", ncol=len(h), frameon=False, fontsize=9,
               title="attribute family (label colour)", title_fontsize=9, bbox_to_anchor=(0.36, -0.05))
    star = plt.Line2D([], [], marker="*", color=STAR, ms=11, mew=0, ls="none")
    fig.legend([star], [f"borrower and donor both at or above\nthe {HIGH}th percentile of the attribute"], loc="lower center",
               frameon=False, fontsize=9, bbox_to_anchor=(0.8, -0.055), handletextpad=0.3)
    fig.tight_layout(h_pad=2.2, w_pad=3.0)
    out = Path(__file__).resolve().parents[2] / "figures" / "donor_xai_decisions.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    print("wrote", out)
    for b in PICKS:
        p = pairs[(pairs.basin == b) & (pairs["rank"] == 1)].iloc[0]
        v = p[names].astype(float)
        print(b, gname[b], "->", gname[int(p.donor)], f"{p.weight:.0%}", "top:",
              ", ".join(f"{NAMES[n]} {v[n]:+.1f}" for n in v.abs().sort_values(ascending=False).index[:4]))


if __name__ == "__main__":
    main()
