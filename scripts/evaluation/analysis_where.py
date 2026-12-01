"""Reliability signal and where the donor model gains (pandas/scipy, CPU, seconds). Needs analysis_main_table.py and
analysis_donors.py (--model whole and groups) first.

1  Reliability: does the quality of a catchment's donors predict its error? Per ungauged / validation-node catchment
   (split 0), donor features averaged over the 5 seeds (eff_donors, top5_share, km_w, attr_w, donor_skill,
   seed_jaccard, plus the spread of NSE over seeds) against its seed-median NSE: Spearman rho and p, and median NSE
   per tercile of each feature.
2  Where it gains: per ungauged catchment, donor model minus RPL-HBV (same split) and minus WAP3 (attributes), against
   catchment character: BFI, aridity, snow fraction, elevation, area, highly productive aquifer share, distance to the
   nearest gauged donor (km) and in attributes. BFI is a flow signature: used here only to describe the result,
   never as an input. Spearman rho and median difference per tercile.
Outputs in results/analysis/: reliability.csv, reliability_terciles.csv, where.csv, where_terciles.csv.

  python scripts/evaluation/analysis_where.py                 # whole-set model
  python scripts/evaluation/analysis_where.py --model groups
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import sys
for _d in ("training", "evaluation", "supplement", "figures"):          # scripts import helpers from each other
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / _d))
from graph_runs import GROUPS_LABEL, MAIN_LABEL, MAIN_RUNS, NEURAL_LABEL  # noqa: E402
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parents[2]
ROOT = Path(__file__).resolve().parents[2]
RUNS = Path(os.environ.get("GBHYDRO_RUN_DIR", Path(__file__).resolve().parents[2] / "results"))
MODELS = {"whole": (MAIN_LABEL, MAIN_RUNS[0], "donors_whole_per_basin.csv"),
          "neural": (NEURAL_LABEL, "donor_scoregat_s{}", "donors_neural_per_basin.csv"),
          "groups": (GROUPS_LABEL, "donor_groupsTrue_s{}", "donors_per_basin.csv")}
FEATURES = ["eff_donors", "top5_share", "km_w", "attr_w", "donor_skill", "seed_jaccard", "nse_seed_spread"]
CHARACTER = ["baseflow_index", "aridity", "frac_snow", "elev_mean", "area", "frac_high_perc", "km_nearest_gauge",
             "attr_nearest_donor"]


def rho_table(df, y, xs):
    rows = []
    for x in xs:
        d = df[[x, y]].dropna()
        r, p = spearmanr(d[x], d[y])
        t = pd.qcut(d[x].rank(method="first"), 3, labels=["low", "mid", "high"])
        med = d.groupby(t, observed=True)[y].median()
        rows.append({"feature": x, "n": len(d), "rho": r, "p": p, **{f"{y} {k} third": v for k, v in med.items()}})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="whole", choices=list(MODELS))
    key = ap.parse_args().model
    name, pat, dfile = MODELS[key]
    out = RUNS / "analysis"
    pb = pd.read_csv(out / "per_basin.csv")
    pb = pb[(pb.split == 0) & (pb.kind == "seed_median")]
    don = pd.read_csv(out / dfile)
    don = don[don.split == 0].groupby(["basin", "head"])[FEATURES[:-1]].mean().groupby("basin").mean()
    nse = pd.concat([pd.read_csv(RUNS / pat.format(s) / "metrics_test.csv", index_col="basin").NSE for s in range(5)], axis=1)
    don["nse_seed_spread"] = nse.std(1).reindex(don.index)

    me = pb[pb.model == name].set_index("basin")
    rel = don.join(me[["NSE", "set"]], how="inner")
    res = [rho_table(g, "NSE", FEATURES).assign(set=s) for s, g in rel.groupby("set")]
    res.append(rho_table(rel, "NSE", FEATURES).assign(set="all targets"))
    rel_t = pd.concat(res, ignore_index=True)

    z = np.load(ROOT / "data" / "processed" / "camels_gb.npz", allow_pickle=True)
    basins = z["basins"].astype(int)
    pos = {b: i for i, b in enumerate(basins)}
    sp = json.loads((RUNS / pat.format(0) / "split.json").read_text())
    loss = np.array([pos[b] for b in sp["loss"]])
    train = np.array([pos[b] for b in sp["loss"] + sp["val"]])
    x = z["attrs"].astype(float)
    xs = (x - x[train].mean(0)) / x[train].std(0)
    xy = pd.read_csv(HERE / "config" / "gauge_coordinates.csv", index_col="gauge_id").loc[basins].to_numpy(float) / 1e3
    km = np.linalg.norm(xy[:, None] - xy[loss][None], axis=-1)
    ad = np.linalg.norm(xs[:, None] - xs[loss][None], axis=-1)
    km[loss, np.arange(len(loss))] = np.inf; ad[loss, np.arange(len(loss))] = np.inf
    data = ROOT / "data" / "camels_gb" / "data"
    att = pd.read_csv(data / "CAMELS_GB_hydrologic_attributes.csv", index_col="gauge_id")[["baseflow_index"]] \
        .join(pd.read_csv(data / "CAMELS_GB_climatic_attributes.csv", index_col="gauge_id")[["aridity", "frac_snow"]]) \
        .join(pd.read_csv(data / "CAMELS_GB_topographic_attributes.csv", index_col="gauge_id")[["elev_mean", "area"]]) \
        .join(pd.read_csv(data / "CAMELS_GB_hydrogeology_attributes.csv", index_col="gauge_id")[["frac_high_perc"]]) \
        .join(pd.read_csv(data / "CAMELS_GB_topographic_attributes.csv", index_col="gauge_id")[["gauge_name"]])
    att = att.reindex(basins)
    att["km_nearest_gauge"] = km.min(1); att["attr_nearest_donor"] = ad.min(1)

    wh = []
    for other in ("RPL-HBV", "WAP3 (attributes)"):
        o = pb[pb.model == other].set_index("basin").NSE
        d = (me.NSE - o).dropna()
        d = d[me.loc[d.index, "set"] == "ungauged"]
        df = att.join(d.rename("diff"), how="inner")
        wh.append(rho_table(df, "diff", CHARACTER).assign(other=other))
        att[f"diff_vs_{other}"] = d
    where_t = pd.concat(wh, ignore_index=True)

    rel.join(att, how="left").to_csv(out / f"reliability_{key}.csv")
    rel_t.to_csv(out / f"reliability_terciles_{key}.csv", index=False)
    att[att.index.isin(me[me.set == "ungauged"].index)].to_csv(out / f"where_{key}.csv")
    where_t.to_csv(out / f"where_terciles_{key}.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    fmt = lambda t: t.assign(rho=t.rho.round(2), p=t.p.map(lambda v: f"{v:.2g}")).round(3)
    print(f"{name}: reliability, Spearman rho of donor features with NSE, and median NSE per third:")
    print(fmt(rel_t).to_string(index=False))
    print(f"\n{name}: where it gains on the ungauged catchments, rho of (donor model - other) with character, "
          "median difference per third:")
    print(fmt(where_t).to_string(index=False))


if __name__ == "__main__":
    main()
