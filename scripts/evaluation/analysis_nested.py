"""Does the donor model find a target's gauged relatives on the same river, without being told the river network?

CAMELS-GB boundaries are whole contributing areas, so nesting is containment: catchment A is upstream of B when
at least 90% of A's polygon lies inside B's (and A is smaller). For every target (ungauged and validation nodes,
split 0) its gauged relatives are the loss nodes nested with it: upstream (inside the target) or downstream
(containing it). Per target with at least one relative, from the main donor model (graph_runs.MAIN_RUNS, fully neural score, mean over seeds):
  w_rel        weight on its relatives (chance = n_rel / 482)
  rel_top1     a relative is the top donor;  rel_top5  a relative is among the top 5
  w_up, w_down weight on upstream and downstream relatives
Classical baselines on the same targets: is a relative the nearest gauge? among the 3 attribute-nearest (WAP3) donors?
Skill: median test NSE (seed median) with and without a gauged relative, donor model and others, and the paired
difference donor model minus RPL-HBV / WAP3 / nearest gauge in each group.
Outputs in results/analysis/: nested_pairs.csv, nested_targets.csv, printed summary.

  python scripts/evaluation/analysis_nested.py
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

from gbhydro.data import load_boundaries

HERE = Path(__file__).resolve().parents[2]
ROOT = Path(__file__).resolve().parents[2]
RUNS = Path(os.environ.get("GBHYDRO_RUN_DIR", Path(__file__).resolve().parents[2] / "results"))
INSIDE = 0.9


def nested_pairs(basins):
    g = load_boundaries().loc[basins].to_crs(27700)[["geometry"]].reset_index()
    g["area"] = g.geometry.area
    j = g.sjoin(g, predicate="intersects", lsuffix="a", rsuffix="b")
    j = j[j.gauge_id_a != j.gauge_id_b]
    geo = g.set_index("gauge_id").geometry
    rows = []
    for a, b in zip(j.gauge_id_a, j.gauge_id_b):
        ga, gb = geo[a], geo[b]
        if ga.area >= gb.area:                                  # a = smaller (upstream candidate)
            continue
        share = ga.intersection(gb).area / ga.area
        if share >= INSIDE:
            rows.append({"upstream": a, "downstream": b, "share_inside": share, "area_ratio": ga.area / gb.area})
    return pd.DataFrame(rows)


def main():
    z = np.load(ROOT / "data" / "processed" / "camels_gb.npz", allow_pickle=True)
    basins = z["basins"].astype(int)
    pos = {b: i for i, b in enumerate(basins)}
    x = z["attrs"].astype(float)
    xy = pd.read_csv(HERE / "config" / "gauge_coordinates.csv", index_col="gauge_id").loc[basins].to_numpy(float) / 1e3
    sp = json.loads((RUNS / MAIN_RUNS[0].format(0) / "split.json").read_text())
    loss = set(sp["loss"])
    train = [pos[b] for b in sp["loss"] + sp["val"]]
    xs = (x - x[train].mean(0)) / x[train].std(0)
    out = RUNS / "analysis"
    pairs = nested_pairs(basins)
    pairs.to_csv(out / "nested_pairs.csv", index=False)
    print(f"{len(pairs)} nested pairs among {len(basins)} catchments "
          f"({pd.concat([pairs.upstream, pairs.downstream]).nunique()} catchments involved)")

    kind = {**{b: "validation node" for b in sp["val"]}, **{b: "ungauged" for b in sp["ungauged"]}}
    W = []
    for s in range(5):
        f = np.load(RUNS / MAIN_RUNS[0].format(s) / "attention_layer1.npz", allow_pickle=True)
        nodes = [int(b) for b in f["nodes"]]
        w = f["weights"][[nodes.index(b) for b in kind]]
        W.append(w / w.sum(1, keepdims=True))
    donors = np.array([int(b) for b in f["donors"]])
    col = {b: k for k, b in enumerate(donors)}
    W = np.stack(W)                                                        # [5, T, 482]
    dpos = np.array([pos[d] for d in donors])
    rows = []
    for t, b in enumerate(kind):
        up = [u for u in pairs[pairs.downstream == b].upstream if u in loss]
        down = [d for d in pairs[pairs.upstream == b].downstream if d in loss]
        rel = up + down
        km = np.linalg.norm(xy[dpos] - xy[pos[b]], axis=1)
        ad = np.linalg.norm(xs[dpos] - xs[pos[b]], axis=1)
        r = {"basin": b, "set": kind[b], "n_up": len(up), "n_down": len(down), "n_rel": len(rel),
             "nearest_gauge": donors[np.argmin(km)]}
        if rel:
            c = [col[k] for k in rel]
            cu, cd = [col[k] for k in up], [col[k] for k in down]
            tops = np.argsort(-W[:, t], 1)
            r.update({"w_rel": W[:, t, c].sum(1).mean(), "w_up": W[:, t, cu].sum(1).mean() if cu else 0.0,
                      "w_down": W[:, t, cd].sum(1).mean() if cd else 0.0, "chance": len(rel) / len(donors),
                      "rel_top1": np.mean([tp[0] in c for tp in tops]),
                      "rel_top5": np.mean([len(set(tp[:5]) & set(c)) > 0 for tp in tops]),
                      "rel_is_nearest_gauge": donors[np.argmin(km)] in rel,
                      "rel_in_wap3_attr": len(set(donors[np.argsort(ad)[:3]]) & set(rel)) > 0})
        rows.append(r)
    tg = pd.DataFrame(rows)
    tg["has_rel"] = tg.n_rel > 0

    pb = pd.read_csv(out / "per_basin.csv")
    pb = pb[(pb.split == 0) & (pb.kind == "seed_median")].pivot_table(index="basin", columns="model", values="NSE")
    tg = tg.join(pb, on="basin")
    tg.to_csv(out / "nested_targets.csv", index=False)

    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    print("\nTargets with a gauged relative on the same river:")
    print(tg.groupby("set").agg(n=("basin", "size"), with_relative=("has_rel", "sum"),
                                upstream=("n_up", lambda v: (v > 0).sum()),
                                downstream=("n_down", lambda v: (v > 0).sum())).to_string())
    h = tg[tg.has_rel]
    cols = ["w_rel", "chance", "w_up", "w_down", "rel_top1", "rel_top5", "rel_is_nearest_gauge", "rel_in_wap3_attr"]
    print("\nWhere a relative exists (mean over targets; weights and top-k are seed means):")
    print(h.groupby("set")[cols].mean().round(3).to_string())
    print(h[cols].mean().round(3).rename("all targets").to_frame().T.to_string())
    up_only, down_only = h[(h.n_up > 0) & (h.n_down == 0)], h[(h.n_down > 0) & (h.n_up == 0)]
    print(f"\nOnly upstream relatives: n {len(up_only)}, weight {up_only.w_rel.mean():.3f}, top-5 {up_only.rel_top5.mean():.2f}"
          f"\nOnly downstream relatives: n {len(down_only)}, weight {down_only.w_rel.mean():.3f}, "
          f"top-5 {down_only.rel_top5.mean():.2f}")

    D = MAIN_LABEL
    others = ["RPL-HBV", "WAP3 (attributes)", "Nearest gauge", "LC-HBV"]
    print("\nMedian test NSE by group (ungauged + validation nodes):")
    print(tg.groupby("has_rel")[[D] + others].median().round(3).to_string())
    print("\nPaired median difference donor model minus other, by group (share donor better):")
    for has, g in tg.groupby("has_rel"):
        s = "  ".join(f"{o}: {(g[D] - g[o]).median():+.3f} ({((g[D] - g[o]) > 0).mean():.0%})" for o in others[:3])
        print(f"  has relative {has!s:5s} (n {len(g)}): {s}")
    hi = h[h.w_rel >= h.w_rel.median()]; lo = h[h.w_rel < h.w_rel.median()]
    print(f"\nWith a relative: donor-model NSE when it leans on it (weight >= median {h.w_rel.median():.2f}) "
          f"{hi[D].median():.3f} vs not {lo[D].median():.3f}")


if __name__ == "__main__":
    main()
