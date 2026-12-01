"""Main results table and paired per-catchment tests for the paper (no training, CPU, a few minutes).

Per split (0 = main, 1 = robustness), every model is scored per catchment on the test period 1998-2008 in two ways:
  seed_median  median NSE/KGE over the seeds (restarts for LC-HBV) of each catchment
  ensemble     NSE/KGE of the mean simulated flow over the seeds (needs the simulated series sim_test.parquet of
               the runs, which are not in the repository; skipped when they are absent)
Sets come from the donor run's split.json: gauged (482 loss nodes), validation node (54, flow hidden), ungauged (133).
The LC-HBV is calibrated on every catchment (a gauged reference everywhere).
Paired tests (references = the main (dot product), neural-score and groups donor models): per catchment difference reference - other, median difference, share of
catchments where the reference is better, 95% bootstrap interval of the median difference (2000
resamples of catchments; 0 inside = a tie), Wilcoxon signed-rank p (two-sided, zero differences dropped).
Outputs in results/analysis/: per_basin.csv, table_main.csv, table_paired.csv.

  python scripts/evaluation/analysis_main_table.py
"""
import itertools
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import sys
for _d in ("training", "evaluation", "supplement", "figures"):          # scripts import helpers from each other
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / _d))
from graph_runs import NEURAL_LABEL, NEURAL_RUNS, GROUPS_LABEL, GROUPS_RUNS, MAIN_LABEL, MAIN_RUNS  # noqa: E402

from gbhydro.metrics import all_metrics

RUNS = Path(os.environ.get("GBHYDRO_RUN_DIR", Path(__file__).resolve().parents[2] / "results"))
REF = GROUPS_LABEL                    # its split.json defines the sets (identical for every donor run of a split)
REFS = [MAIN_LABEL, NEURAL_LABEL, GROUPS_LABEL]   # paired tests: each against every other model
SEEDS = range(5)
GRAPH = {sp: {MAIN_LABEL: MAIN_RUNS[sp], NEURAL_LABEL: NEURAL_RUNS[sp], REF: GROUPS_RUNS[sp], "RPL-HBV": f"mlp{'_sp1' if sp else ''}_s{{}}"}
         for sp in (0, 1)}
CLASSICAL = {"wap3_attr": "WAP3 (attributes)", "wap3_space": "WAP3 (distance)", "knn1_attr": "Nearest (attributes)",
             "knn1_space": "Nearest gauge", "svr": "SVR", "mean": "Mean parameters"}
POSTHOC = {"qwap3_lc": "Flow-averaged WAP3"}
SETS = ["gauged", "validation node", "ungauged"]


def read_metrics(f):
    m = pd.read_csv(f, dtype={"basin": str})
    return m.set_index("basin")[["NSE", "KGE"]]


def ensemble(runs):
    """NSE and KGE of the mean simulated flow over the runs, per basin (from sim_test.parquet)."""
    sims = [pd.read_parquet(r / "sim_test.parquet") for r in runs if (r / "sim_test.parquet").exists()]
    if len(sims) < 2:
        return None
    s = pd.concat(sims).astype({"basin": str}).groupby(["basin", "date"]).agg(sim=("sim", "mean"), obs=("obs", "first"))
    out = {}
    for b, g in s.groupby(level="basin"):
        ok = np.isfinite(g.obs.to_numpy())
        if ok.sum() > 1:
            m = all_metrics(g.sim.to_numpy()[ok], g.obs.to_numpy()[ok])
            out[b] = {"NSE": m["NSE"], "KGE": m["KGE"]}
    return pd.DataFrame(out).T


def collect(split):
    ref_dir = RUNS / GRAPH[split][REF].format(0)
    sp = json.loads((ref_dir / "split.json").read_text())
    label = {**{str(b): "gauged" for b in sp["loss"]}, **{str(b): "validation node" for b in sp["val"]},
             **{str(b): "ungauged" for b in sp["ungauged"]}}
    rows, seeds = [], []

    def add(model, kind, df):
        df = df.copy()
        df["set"] = [label.get(b) for b in df.index]
        df = df[df.set.notna()]
        rows.append(df.assign(split=split, model=model, kind=kind).rename_axis("basin").reset_index())

    def add_seeds(model, per_seed):
        if not per_seed:
            return
        add(model, "seed_median", pd.concat(per_seed).groupby(level=0).median())
        for i, df in enumerate(per_seed):
            df = df.assign(set=[label.get(b) for b in df.index]).dropna(subset=["set"])
            for s, g in df.groupby("set"):
                seeds.append({"split": split, "model": model, "seed": i, "set": s, "NSE": g.NSE.median()})

    for model, pat in GRAPH[split].items():
        runs = [RUNS / pat.format(s) for s in SEEDS if (RUNS / pat.format(s) / "metrics_test.csv").exists()]
        add_seeds(model, [read_metrics(r / "metrics_test.csv") for r in runs])
        e = ensemble(runs)
        if e is not None:
            add(model, "ensemble", e)
        print(f"split {split}: {model} {len(runs)} runs")
    add_seeds("LC-HBV", [read_metrics(RUNS / f"hbv_local_r{s}" / "metrics_test.csv") for s in SEEDS])
    cdir = RUNS / ("classical" if split == 0 else f"classical_sp{split}")
    c = pd.read_csv(cdir / "metrics_test.csv", dtype={"basin": str})
    for meth, name in CLASSICAL.items():
        add(name, "seed_median", c[c.method == meth].set_index("basin")[["NSE", "KGE"]])
    ph = ref_dir / "posthoc_test.csv"
    if ph.exists():
        p = pd.read_csv(ph, dtype={"basin": str})
        for meth, name in POSTHOC.items():
            add(name, "seed_median", p[p.method == meth].set_index("basin")[["NSE", "KGE"]])
    return pd.concat(rows), pd.DataFrame(seeds)


def paired(pb):
    out = []
    for (split, kind), g in pb.groupby(["split", "kind"]):
        for r, s in itertools.product(REFS, SETS):
            ref = g[(g.model == r) & (g.set == s)].set_index("basin").NSE
            if ref.empty:
                continue
            for model in g.model.unique():
                if model == r or (model in REFS and REFS.index(model) < REFS.index(r)):
                    continue
                oth = g[(g.model == model) & (g.set == s)].set_index("basin").NSE
                both = ref.index.intersection(oth.index)
                d = (ref[both] - oth[both]).dropna()
                if len(d) < 10:
                    continue
                nz = d[d != 0]
                boot = np.median(np.random.default_rng(0).choice(d.to_numpy(), (2000, len(d))), 1)
                out.append({"ref": r, "split": split, "kind": kind, "set": s, "other": model, "n": len(d),
                            "median_diff": d.median(), "ci_low": np.percentile(boot, 2.5),
                            "ci_high": np.percentile(boot, 97.5), "mean_diff": d.mean(), "ref_better": (d > 0).mean(),
                            "ref_better_by_0.05": (d > 0.05).mean(), "other_better_by_0.05": (d < -0.05).mean(),
                            "wilcoxon_p": wilcoxon(nz).pvalue if len(nz) >= 10 else np.nan})
    return pd.DataFrame(out)


def main():
    out = RUNS / "analysis"
    out.mkdir(exist_ok=True)
    parts = [collect(s) for s in (0, 1)]
    pb = pd.concat([p[0] for p in parts], ignore_index=True)
    sd = pd.concat([p[1] for p in parts], ignore_index=True)
    pb.to_csv(out / "per_basin.csv", index=False)
    med = pb.groupby(["split", "kind", "model", "set"])[["NSE", "KGE"]].median().round(3).unstack("set")
    med.columns = [f"{m} {s}" for m, s in med.columns]
    rng = sd.groupby(["split", "model", "set"]).NSE.agg(["min", "max"]).round(3)
    rng = (rng["min"].astype(str) + "-" + rng["max"].astype(str)).unstack("set").add_prefix("seed range ")
    tab = med.reset_index().merge(rng.reset_index(), on=["split", "model"], how="left")
    tab.loc[tab.kind == "ensemble", [c for c in tab if c.startswith("seed range")]] = ""
    tab = tab.sort_values(["split", "kind", "NSE ungauged"], ascending=[True, False, False])
    cols = ["split", "kind", "model"] + [f"NSE {s}" for s in SETS] + [f"KGE {s}" for s in SETS] + \
           [f"seed range {s}" for s in SETS]
    tab = tab[[c for c in cols if c in tab]]
    tab.to_csv(out / "table_main.csv", index=False)
    pt = paired(pb)
    pt.to_csv(out / "table_paired.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 200)
    print("\nMedian NSE per set (and per-seed range):")
    print(tab.to_string(index=False))
    print(f"\nPaired per catchment, reference minus other (NSE):")
    show = pt.assign(median_diff=pt.median_diff.round(3), mean_diff=pt.mean_diff.round(3),
                     ci95=[f"[{a:+.3f}, {b:+.3f}]" for a, b in zip(pt.ci_low, pt.ci_high)],
                     ref_better=(100 * pt.ref_better).round(0), wilcoxon_p=pt.wilcoxon_p.map(lambda p: f"{p:.3g}"))
    print(show[["ref", "split", "kind", "set", "other", "n", "median_diff", "ci95", "ref_better", "wilcoxon_p"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
