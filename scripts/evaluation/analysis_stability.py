"""Appendix: how stable are the donors across the 5 seeds of the main donor model (graph_runs.MAIN_RUNS, CYMK-HBV)?

Per ungauged and validation-node catchment, from the top-5 donors of each seed:
  jaccard_top5   mean Jaccard overlap of the top-5 sets over the 10 seed pairs (1 = same five; chance ~0.005)
  n_distinct     distinct donors in the union of the five top-5 sets (5 = always the same, 25 = never shared)
  recurring_w    share of a seed's weight carried by donors that are in the top 5 of at least 3 of the 5 seeds
                 (mean over seeds)
  km_top1        median distance (km) between the top-1 donors of two seeds (0 = same donor)
  nse_range      max - min test NSE over the seeds
Summary per set: median and interquartile range. Examples (--basins, default the three map catchments): top-5
donors and weights of every seed, with gauge names.
Outputs in results/analysis/: stability_per_basin.csv, stability_summary.csv, stability_examples.csv.

  python scripts/evaluation/analysis_stability.py [--basins 12005 42016 31023]
"""
import argparse
import itertools
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import sys
for _d in ("training", "evaluation", "supplement", "figures"):          # scripts import helpers from each other
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / _d))
from graph_runs import MAIN_LABEL, MAIN_RUNS  # noqa: E402

HERE = Path(__file__).resolve().parents[2]
ROOT = Path(__file__).resolve().parents[2]
RUNS = Path(os.environ.get("GBHYDRO_RUN_DIR", Path(__file__).resolve().parents[2] / "results"))
SEEDS, TOP = range(5), 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--basins", type=int, nargs="*", default=[12005, 42016, 31023])
    a = ap.parse_args()
    z = np.load(ROOT / "data" / "processed" / "camels_gb.npz", allow_pickle=True)
    basins = z["basins"].astype(int)
    pos = {b: i for i, b in enumerate(basins)}
    xy = pd.read_csv(HERE / "config" / "gauge_coordinates.csv", index_col="gauge_id").loc[basins].to_numpy(float) / 1e3
    sp = json.loads((RUNS / MAIN_RUNS[0].format(0) / "split.json").read_text())
    kind = {**{b: "validation node" for b in sp["val"]}, **{b: "ungauged" for b in sp["ungauged"]}}
    targets = sorted(kind)
    W, nse = [], []
    for s in SEEDS:
        f = np.load(RUNS / MAIN_RUNS[0].format(s) / "attention_layer1.npz", allow_pickle=True)
        nodes = [int(b) for b in f["nodes"]]
        w = f["weights"][[nodes.index(b) for b in targets]]
        W.append(w / w.sum(1, keepdims=True))
        nse.append(pd.read_csv(RUNS / MAIN_RUNS[0].format(s) / "metrics_test.csv", index_col="basin").NSE.reindex(targets))
    donors = np.array([int(b) for b in f["donors"]])
    W = np.stack(W)                                                        # [seeds, T, K]
    top = np.argsort(-W, 2)[:, :, :TOP]                                    # [seeds, T, 5]
    rows = []
    for t, b in enumerate(targets):
        sets = [set(top[s, t]) for s in SEEDS]
        count = pd.Series([j for s_ in sets for j in s_]).value_counts()
        rec = set(count[count >= 3].index)
        top1 = [top[s, t, 0] for s in SEEDS]
        rows.append({"basin": b, "set": kind[b],
                     "jaccard_top5": np.mean([len(x & y) / len(x | y) for x, y in itertools.combinations(sets, 2)]),
                     "n_distinct": len(set().union(*sets)),
                     "recurring_w": np.mean([W[s, t, list(rec)].sum() if rec else 0.0 for s in SEEDS]),
                     "km_top1": np.median([np.linalg.norm(xy[pos[donors[x]]] - xy[pos[donors[y]]])
                                           for x, y in itertools.combinations(top1, 2)]),
                     "nse_range": float(np.ptp([n[b] for n in nse]))})
    per = pd.DataFrame(rows)
    cols = ["jaccard_top5", "n_distinct", "recurring_w", "km_top1", "nse_range"]
    q = per.groupby("set")[cols].quantile([0.25, 0.5, 0.75]).unstack()
    summ = pd.DataFrame({c: [f"{q[(c, 0.5)][s]:.2f} ({q[(c, 0.25)][s]:.2f}-{q[(c, 0.75)][s]:.2f})" for s in q.index]
                         for c in cols}, index=q.index)

    names = pd.read_csv(ROOT / "data" / "camels_gb" / "data" / "CAMELS_GB_topographic_attributes.csv",
                        index_col="gauge_id").gauge_name
    ex = []
    for b in a.basins:
        t = targets.index(b)
        for s in SEEDS:
            for r, j in enumerate(top[s, t]):
                ex.append({"basin": b, "name": names[b], "seed": s, "rank": r + 1, "donor": donors[j],
                           "donor_name": names[donors[j]], "weight": round(float(W[s, t, j]), 3),
                           "km": round(float(np.linalg.norm(xy[pos[b]] - xy[pos[donors[j]]])), 0)})
    ex = pd.DataFrame(ex)

    out = RUNS / "analysis"
    per.to_csv(out / "stability_per_basin.csv", index=False)
    summ.to_csv(out / "stability_summary.csv")
    ex.to_csv(out / "stability_examples.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 200)
    print("Donor stability across 5 seeds, median (interquartile range):")
    print(summ.to_string())
    print("\nExamples: top-5 donors per seed (weight):")
    for b, g in ex.groupby("basin", sort=False):
        print(f"\n{b} {g.name.iloc[0]}")
        print(g.pivot(index="rank", columns="seed", values="donor_name").to_string())
        print(g.pivot(index="rank", columns="seed", values="weight").to_string())


if __name__ == "__main__":
    main()
