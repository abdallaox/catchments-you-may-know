"""Who does each catchment borrow from, per process? Donor analysis of the groups model (numpy/pandas, CPU, minutes).

Runs donor_groupsTrue_s0..4 (split 0) and donor_groupsTrue_sp1_s0..4 (split 1); attention_layer{1..4}.npz are the
weights [669, 482] of the snow, soil, response and routing heads. Targets: validation nodes and ungauged catchments.
Per run, head and target:
  eff_donors     exp(entropy) of the weights (482 = even, 1 = one donor)
  top5_share     weight on the five largest donors
  km_w           weighted mean gauge distance to the donors (km); km_all = unweighted mean over the pool
  attr_w         weighted mean distance in the 33 standardised attributes; attr_all = unweighted
  ov_attr5       share of the five largest donors among the 5 nearest in attributes (WAP3/kNN-type donors)
  ov_km5         share among the 5 nearest gauges (chance 5/482 = 0.010)
  w_wap3         weight the head puts on the 3 attribute-nearest donors that WAP3 (attributes) uses
  donor_skill    weighted mean gauged test NSE of the donors (same run)
Across runs: seed_jaccard = Jaccard overlap of the top-10 donors between pairs of seeds (per target and head);
head_jaccard = overlap of top-10 donors between two heads of the same run (are the donors process-specific?).
Attribute relevance per head: Spearman rho across targets between the target attribute and the weighted donor-mix
attribute (mean over seeds); high = the head picks donors that match the target in that attribute.
Weight correlation: Pearson r of the full 482 weights of a target, same process across seeds vs different processes
(same or other seed); if other-process r is as high as same-process r, the processes do not have distinct donors.
Outputs in results/analysis/: donors_per_basin.csv, donors_summary.csv, donors_seed_jaccard.csv,
donors_head_jaccard.csv, donors_attribute_relevance.csv, donors_weight_correlation.csv.

  python scripts/evaluation/analysis_donors.py                 # groups model
  python scripts/evaluation/analysis_donors.py --model whole   # whole-set model (outputs donors_whole_*.csv)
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
from graph_runs import NEURAL_RUNS, MAIN_RUNS  # noqa: E402

HERE = Path(__file__).resolve().parents[2]
RUNS = Path(os.environ.get("GBHYDRO_RUN_DIR", Path(__file__).resolve().parents[2] / "results"))
NPZ = Path(__file__).resolve().parents[2] / "data" / "processed" / "camels_gb.npz"
MODELS = {"groups": (["snow", "soil", "response", "routing"], {0: "donor_groupsTrue_s{}", 1: "donor_groupsTrue_sp1_s{}"}),
          "whole": (["all"], MAIN_RUNS),            # main model (dot product)
          "neural": (["all"], NEURAL_RUNS)}
HEADS, PATTERN = MODELS["groups"]
TOP = 10


def main():
    global HEADS, PATTERN
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="whole", choices=list(MODELS))
    model = ap.parse_args().model
    HEADS, PATTERN = MODELS[model]
    tag = "" if model == "groups" else f"_{model}"
    z = np.load(NPZ, allow_pickle=True)
    basins, names = z["basins"].astype(int), list(z["attr_names"])
    pos = {b: i for i, b in enumerate(basins)}
    x = z["attrs"].astype(float)
    xy = pd.read_csv(HERE / "config" / "gauge_coordinates.csv", index_col="gauge_id").loc[basins].to_numpy(float) / 1e3
    out = RUNS / "analysis"
    out.mkdir(exist_ok=True)
    per, tops, rel, wfull = [], {}, [], {}
    for split, pat in PATTERN.items():
        for seed in range(5):
            run = RUNS / pat.format(seed)
            if not (run / "attention_layer1.npz").exists():
                print("missing", run.name); continue
            sp = json.loads((run / "split.json").read_text())
            train = np.array([pos[b] for b in sp["loss"] + sp["val"]])
            xs = (x - x[train].mean(0)) / x[train].std(0)
            kind = {**{pos[b]: "validation node" for b in sp["val"]}, **{pos[b]: "ungauged" for b in sp["ungauged"]}}
            m = pd.read_csv(run / "metrics_test.csv", index_col="basin").NSE
            for h, head in enumerate(HEADS):
                a = np.load(run / f"attention_layer{h + 1}.npz", allow_pickle=True)
                nodes = np.array([pos[int(b)] for b in a["nodes"]])
                donors = np.array([pos[int(b)] for b in a["donors"]])
                row = {n: r for r, n in enumerate(nodes)}
                tg = np.array(sorted(kind))
                w = a["weights"][[row[t] for t in tg]].astype(float)                 # [T, K]
                w = w / w.sum(1, keepdims=True)
                km = np.linalg.norm(xy[tg][:, None] - xy[donors][None], axis=-1)
                ad = np.linalg.norm(xs[tg][:, None] - xs[donors][None], axis=-1)
                p = np.clip(w, 1e-12, None)
                order = np.argsort(-w, 1)
                top5 = order[:, :5]
                near_a = np.argsort(ad, 1)[:, :5]; near_k = np.argsort(km, 1)[:, :5]
                take = lambda mat, i: np.take_along_axis(mat, i, 1)
                skill = m.reindex(basins[donors]).to_numpy()
                ok = np.isfinite(skill)
                per.append(pd.DataFrame({
                    "split": split, "seed": seed, "head": head, "basin": basins[tg], "set": [kind[t] for t in tg],
                    "eff_donors": np.exp(-(p * np.log(p)).sum(1)), "top5_share": take(w, top5).sum(1),
                    "km_w": (w * km).sum(1), "km_all": km.mean(1), "attr_w": (w * ad).sum(1), "attr_all": ad.mean(1),
                    "ov_attr5": [len(set(i) & set(j)) / 5 for i, j in zip(top5, near_a)],
                    "ov_km5": [len(set(i) & set(j)) / 5 for i, j in zip(top5, near_k)],
                    "w_wap3": take(w, near_a[:, :3]).sum(1),
                    "donor_skill": (w[:, ok] * skill[ok]).sum(1) / w[:, ok].sum(1),
                    "top1_donor": basins[donors[order[:, 0]]], "top1_weight": take(w, order[:, :1])[:, 0]}))
                tops[(split, seed, head)] = (basins[tg], basins[donors][order[:, :TOP]])
                wfull[(split, seed, head)] = w
                mixed = w @ xs[donors]                                                     # donor-mix attributes [T, 33]
                r = [pd.Series(xs[tg, k]).corr(pd.Series(mixed[:, k]), method="spearman") for k in range(len(names))]
                rel.append(pd.DataFrame({"split": split, "seed": seed, "head": head, "attribute": names, "rho": r}))
            print(f"{run.name} done")
    per = pd.concat(per, ignore_index=True)

    jac, jac_basin = [], []
    for split in PATTERN:
        for head in HEADS:
            seeds = sorted(s for (sp_, s, h) in tops if sp_ == split and h == head)
            for s1, s2 in itertools.combinations(seeds, 2):
                b1, t1 = tops[(split, s1, head)]; _, t2 = tops[(split, s2, head)]
                j = np.array([len(set(a) & set(b)) / len(set(a) | set(b)) for a, b in zip(t1, t2)])
                jac_basin.append(pd.DataFrame({"split": split, "head": head, "basin": b1, "j": j}))
    jb = pd.concat(jac_basin).groupby(["split", "head", "basin"]).j.mean().rename("seed_jaccard").reset_index()
    per = per.merge(jb, on=["split", "head", "basin"], how="left")
    hj = []
    for (split, seed, h1) in tops:
        for h2 in HEADS:
            if HEADS.index(h2) <= HEADS.index(h1) or (split, seed, h2) not in tops:
                continue
            _, t1 = tops[(split, seed, h1)]; _, t2 = tops[(split, seed, h2)]
            hj.append({"split": split, "seed": seed, "pair": f"{h1}-{h2}",
                       "jaccard": np.mean([len(set(a) & set(b)) / len(set(a) | set(b)) for a, b in zip(t1, t2)])})
    hj = pd.DataFrame(hj, columns=["split", "seed", "pair", "jaccard"]).groupby(["split", "pair"]).jaccard.mean().round(3).unstack("split")
    seedj = per.groupby(["split", "set", "head"]).seed_jaccard.median().round(3).unstack("head")[HEADS]

    cols = ["eff_donors", "top5_share", "km_w", "km_all", "attr_w", "attr_all", "ov_attr5", "ov_km5", "w_wap3",
            "donor_skill", "seed_jaccard"]
    summ = per.groupby(["split", "set", "head", "seed"])[cols].median().groupby(["split", "set", "head"]).median()
    summ = summ.reindex(HEADS, level="head").round(3)
    rel = pd.concat(rel).groupby(["split", "head", "attribute"]).rho.mean().unstack("head")[HEADS].round(3)

    # full weight vectors: same process across seeds vs different processes in the same seed vs both different
    def rowcorr(a, b):
        a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True)
        return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))
    wc = []
    keys = list(wfull)
    for k1, k2 in itertools.combinations(keys, 2):
        if k1[0] != k2[0]:
            continue
        same_seed, same_head = k1[1] == k2[1], k1[2] == k2[2]
        if same_seed and same_head:
            continue
        comp = "same process, other seed" if same_head else ("other process, same seed" if same_seed
                                                             else "other process, other seed")
        wc.append({"split": k1[0], "comparison": comp, "pair": "-".join(sorted([k1[2], k2[2]])) if not same_head
                   else k1[2], "r": float(np.median(rowcorr(wfull[k1], wfull[k2])))})
    wc = pd.DataFrame(wc, columns=["split", "comparison", "pair", "r"])
    wcs = wc.groupby(["split", "comparison", "pair"]).r.mean().round(3).unstack("split")

    per.to_csv(out / f"donors{tag}_per_basin.csv", index=False)
    summ.to_csv(out / f"donors{tag}_summary.csv")
    seedj.to_csv(out / f"donors{tag}_seed_jaccard.csv")
    hj.to_csv(out / f"donors{tag}_head_jaccard.csv")
    rel.to_csv(out / f"donors{tag}_attribute_relevance.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 200)
    print("\nDonor quality per head (median over targets, then seeds):")
    print(summ.to_string())
    print(f"\nSeed agreement, Jaccard of top-{TOP} donors (median over targets; chance ~{TOP / 482:.3f}):")
    print(seedj.to_string())
    print(f"\nOverlap of top-{TOP} donors between heads of the same run (1 = same donors for both processes):")
    print(hj.to_string())
    wcs.to_csv(out / f"donors{tag}_weight_correlation.csv")
    print("\nCorrelation of full weight vectors (median over targets, mean over pairs):")
    print(wcs.to_string())
    print("\nAttribute relevance: Spearman rho, target attribute vs donor-mix attribute across targets (split 0 / 1):")
    r = rel.loc[0].join(rel.loc[1], rsuffix=" sp1") if 1 in rel.index.get_level_values(0) else rel.loc[0]
    print(r.sort_values(HEADS[min(1, len(HEADS) - 1)], ascending=False).to_string())


if __name__ == "__main__":
    main()
