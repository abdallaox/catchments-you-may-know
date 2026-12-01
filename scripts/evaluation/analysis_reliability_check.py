"""Two checks on the reliability result (donor skill predicts ungauged NSE, rho ~0.73; analysis_where.py).

1  Is it the learned donors, or regional difficulty? On the 133 ungauged catchments (split 0), Spearman rho with
   the test NSE of:
     donor model skill       weighted gauged NSE of the donor model's donors (as in analysis_where.py)
     WAP3 skill              inverse-distance-weighted LC-HBV test NSE of the 3 attribute-nearest donors (the WAP3
                             donors), against WAP3's own NSE and against the donor model's NSE
     nearest-5 gauge skill   mean LC-HBV test NSE of the 5 nearest gauged catchments by distance (no model at all)
     own LC-HBV NSE          the catchment calibrated on its own flow (not available when ungauged: an upper bound
                             on what any regionalisation of HBV can reach there)
2  Outliers: ungauged catchments with donor skill >= 0.6 but NSE < 0.3. Their own LC-HBV NSE (does HBV fail there
   even when calibrated?), BFI, aridity, area, reservoirs, abstractions, aquifer share, flow-record completeness.
Outputs in results/analysis/: reliability_check.csv, reliability_outliers.csv.

  python scripts/evaluation/analysis_reliability_check.py
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import sys
for _d in ("training", "evaluation", "supplement", "figures"):          # scripts import helpers from each other
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / _d))
from graph_runs import MAIN_LABEL, MAIN_RUNS  # noqa: E402
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parents[2]
ROOT = Path(__file__).resolve().parents[2]
RUNS = Path(os.environ.get("GBHYDRO_RUN_DIR", Path(__file__).resolve().parents[2] / "results"))
D = MAIN_LABEL


def main():
    out = RUNS / "analysis"
    pb = pd.read_csv(out / "per_basin.csv")
    pb = pb[(pb.split == 0) & (pb.kind == "seed_median")].pivot_table(index="basin", columns="model", values="NSE")
    rel = pd.read_csv(out / "reliability_whole.csv", index_col=0)
    rel = rel[rel.set == "ungauged"]
    sp = json.loads((RUNS / MAIN_RUNS[0].format(0) / "split.json").read_text())
    loss = np.array(sp["loss"])
    lc = pd.concat([pd.read_csv(ROOT / "results" / f"hbv_local_r{r}" / "metrics_test.csv", index_col="basin").NSE
                    for r in range(5)], axis=1).median(1)                 # LC-HBV test NSE, every catchment

    don = pd.read_csv(RUNS / "classical" / "donors.csv")
    w3 = don[don.method == "wap3_attr"].set_index("basin")
    wap_skill = {}
    for b, r in w3.iterrows():
        ds = [r.donor1, r.donor2, r.donor3]; ws = [r.weight1, r.weight2, r.weight3]
        wap_skill[b] = np.average([lc[int(d)] for d in ds], weights=ws)
    xy = pd.read_csv(HERE / "config" / "gauge_coordinates.csv", index_col="gauge_id") / 1e3
    near5 = {}
    for b in rel.index:
        d = np.linalg.norm(xy.loc[loss].to_numpy() - xy.loc[b].to_numpy(), axis=1)
        near5[b] = lc[loss[np.argsort(d)[:5]]].mean()

    t = pd.DataFrame({"nse_donor": rel.NSE, "nse_wap3": pb["WAP3 (attributes)"].reindex(rel.index),
                      "skill_donor": rel.donor_skill, "skill_wap3": pd.Series(wap_skill).reindex(rel.index),
                      "skill_near5": pd.Series(near5), "lc_own": lc.reindex(rel.index)})
    t.to_csv(out / "reliability_check.csv")
    rows = []
    for skill, label in [("skill_donor", "donor model's donors"), ("skill_wap3", "WAP3 donors (LC-HBV NSE)"),
                         ("skill_near5", "5 nearest gauges (LC-HBV NSE)"), ("lc_own", "own LC-HBV (not available)")]:
        for nse, who in [("nse_donor", "donor model"), ("nse_wap3", "WAP3")]:
            d = t[[skill, nse]].dropna()
            rows.append({"skill from": label, "NSE of": who, "rho": round(spearmanr(d[skill], d[nse]).statistic, 2),
                         "n": len(d)})
    print("1  Spearman rho, skill signal vs ungauged test NSE (133 ungauged, split 0):")
    print(pd.DataFrame(rows).pivot(index="skill from", columns="NSE of", values="rho").to_string())

    data = ROOT / "data" / "camels_gb" / "data"
    att = pd.read_csv(data / "CAMELS_GB_topographic_attributes.csv", index_col="gauge_id")[["gauge_name", "area"]] \
        .join(pd.read_csv(data / "CAMELS_GB_hydrologic_attributes.csv", index_col="gauge_id")[["baseflow_index"]]) \
        .join(pd.read_csv(data / "CAMELS_GB_climatic_attributes.csv", index_col="gauge_id")[["aridity"]]) \
        .join(pd.read_csv(data / "CAMELS_GB_hydrogeology_attributes.csv", index_col="gauge_id")[["frac_high_perc"]]) \
        .join(pd.read_csv(data / "CAMELS_GB_humaninfluence_attributes.csv", index_col="gauge_id")
              [["num_reservoir", "reservoir_cap", "surfacewater_abs", "groundwater_abs", "discharges"]])
    comp = pd.read_csv(ROOT / "config" / "flow_completeness.csv", index_col=0) \
        if (ROOT / "config" / "flow_completeness.csv").exists() else None
    o = t[(t.skill_donor >= 0.6) & (t.nse_donor < 0.3)].join(att)
    if comp is not None:
        o = o.join(comp[["test"]].rename(columns={"test": "flow_complete_test"}))
    o = o.sort_values("nse_donor")
    o.to_csv(out / "reliability_outliers.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(f"\n2  Outliers (donor skill >= 0.6, NSE < 0.3): {len(o)} of {len(t)}")
    print(o.round(2).to_string())
    print(f"\nAll ungauged, medians for comparison: BFI {att.baseflow_index.reindex(t.index).median():.2f}, "
          f"aridity {att.aridity.reindex(t.index).median():.2f}, "
          f"groundwater_abs {att.groundwater_abs.reindex(t.index).median():.3f}, "
          f"own LC-HBV NSE {t.lc_own.median():.2f}")


if __name__ == "__main__":
    main()
