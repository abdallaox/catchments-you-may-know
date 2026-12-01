"""Explainable AI for the donor decision: which catchment attributes make a gauged catchment a donor?

Main donor model (graph_runs.MAIN_RUNS), dot-product score s_ij = c e(x_i).e(x_j) / sqrt(d); with `--runs neural` the
GATv2 ablation, s_ij = a . LeakyReLU(W1 x_i + b + W2 x_j) (exact closed-form IG). Weight w_ij = softmax_j s_ij. For a target
i and donor j, integrated gradients (Sundararajan et al. 2017; the Aumann-Shapley value, a Shapley-type attribution)
over the donor's 33 standardised attributes from the baseline x_j = 0 (the average training catchment) splits
  s_ij - s_i,avg  =  log w_ij - log w_i,avg  =  sum_k IG_ijk
i.e. the log-odds of choosing donor j over an average gauge, exactly among the attributes (completeness is checked).
Per target: A_ik = sum_j w_ij IG_ijk (attribution of its actual donor choice). Global importance of attribute k:
mean over targets of |A_ik|, per seed, then mean and range over seeds. Targets: the 133 ungauged and 54 validation
nodes (split 0); a second pass over all 669 catchments for the global ranking.
Outputs in results/analysis/: xai_global.csv, xai_targets.csv (seed mean A_ik), xai_pairs_seed0.csv (IG of
the five top donors of every target, seed 0), xai_check.txt (completeness error).

  python scripts/evaluation/analysis_xai.py
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import sys
import torch
import yaml
from torch.func import jacrev, vmap

from gbhydro.dataset import Study
from graphhbv.model import DonorHBV
from graphhbv.split import node_split

for _d in ("training", "evaluation", "supplement", "figures"):          # scripts import helpers from each other
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / _d))
from graph_runs import NEURAL_RUNS, MAIN_RUNS  # noqa: E402

RUNS = Path(os.environ.get("GBHYDRO_RUN_DIR", Path(__file__).resolve().parents[2] / "results"))
STEPS = 64
FAMILY = {**{k: "climate" for k in ["p_mean", "pet_mean", "aridity", "p_seasonality", "frac_snow", "high_prec_freq",
                                     "high_prec_dur", "low_prec_freq", "low_prec_dur"]},
          **{k: "topography" for k in ["area", "elev_mean", "dpsbar"]},
          **{k: "land cover" for k in ["dwood_perc", "ewood_perc", "grass_perc", "crop_perc", "urban_perc"]},
          **{k: "soil" for k in ["sand_perc", "silt_perc", "clay_perc", "organic_perc", "porosity_hypres",
                                 "conductivity_hypres", "tawc", "root_depth", "soil_depth_pelletier"]},
          **{k: "hydrogeology" for k in ["frac_high_perc", "frac_mod_perc", "inter_high_perc", "inter_mod_perc",
                                         "no_gw_perc"]},
          **{k: "reservoirs" for k in ["num_reservoir", "reservoir_cap"]}}


@torch.no_grad()
def integrated_gradients(model, x, targets, donors):
    """IG [T, K, F] of s_ij over the donor attributes, baseline 0, and the completeness error."""
    if model.score == "gat":
        return ig_gat(model, x, targets, donors)
    enc = model.enc
    c = torch.exp(model.log_scale) / model.emb_dim ** 0.5
    xd = x[donors]                                                        # [K, F]
    e_t = enc(x[targets])                                                 # [T, d]
    alphas = (torch.arange(STEPS, dtype=x.dtype) + 0.5) / STEPS           # midpoint rule
    with torch.enable_grad():
        J = torch.stack([vmap(jacrev(enc))(a * xd) for a in alphas]).mean(0)   # [K, d, F], path-averaged Jacobian
    ig = c * torch.einsum("td,kdf->tkf", e_t, J) * xd[None]              # [T, K, F]
    s = c * e_t @ enc(xd).T                                               # [T, K]
    s0 = c * e_t @ enc(torch.zeros(1, x.shape[1], dtype=x.dtype)).T      # [T, 1] average donor
    err = (ig.sum(-1) - (s - s0)).abs().max().item() / (s - s0).abs().max().item()
    return ig, err


@torch.no_grad()
def ig_gat(model, x, targets, donors):
    """Exact IG for the GATv2 score s_ij = a . LeakyReLU(u_i + W2 x_j), u_i = W1 x_i + b (one head). W2 has no bias,
    so on the path x_j -> alpha x_j each unit is u + alpha v (v = W2 x_j), linear in alpha with at most one kink; the
    path-mean slope of LeakyReLU(0.2) is 0.2 + 0.8 p, p = the share of the path where u + alpha v > 0."""
    assert model.heads == 1
    lr = torch.nn.functional.leaky_relu
    a = model.ga[0]                                                       # [h]
    u = model.g1(x[targets])                                              # [T, h]
    W2 = model.g2.weight                                                  # [h, F]
    xd = x[donors]                                                        # [K, F]
    U, V = u[:, None], (xd @ W2.T)[None]                                  # [T, 1, h], [1, K, h]
    r = -U / torch.where(V == 0, torch.ones_like(V), V)                   # kink position alpha*
    p = torch.where(V > 0, (1 - r).clamp(0, 1), torch.where(V < 0, r.clamp(0, 1), (U > 0).to(x.dtype)))
    ig = torch.einsum("tkh,hf->tkf", (0.2 + 0.8 * p) * a, W2) * xd[None]  # [T, K, F]
    s = (lr(U + V, 0.2) * a).sum(-1)                                      # [T, K]
    s0 = (lr(u, 0.2) * a).sum(-1, keepdim=True)                           # [T, 1] average donor (x_j = 0)
    full = model.scores()[0][targets]                 # the model's own scores, as a check
    err = max((ig.sum(-1) - (s - s0)).abs().max().item(), (full - s).abs().max().item()) / (s - s0).abs().max().item()
    return ig, err


def main():
    st = Study(device="cpu")
    names = list(st.attr_names) if hasattr(st, "attr_names") else None
    if names is None:
        z = np.load(Path(__file__).resolve().parents[2] / "data" / "processed" /
                    "camels_gb.npz", allow_pickle=True)
        names = list(z["attr_names"])
    basins = np.asarray(st.basins).astype(int)
    split = node_split(st, seed=0)
    donors = torch.as_tensor(split["loss"])
    targets = np.concatenate([split["val"], split["ungauged"]])
    kind = np.array(["validation node"] * len(split["val"]) + ["ungauged"] * len(split["ungauged"]))
    x = st.x_s.float().cpu()
    neural = "--runs" in sys.argv and sys.argv[sys.argv.index("--runs") + 1] == "neural"
    pat, tag = (NEURAL_RUNS[0], "_neural") if neural else (MAIN_RUNS[0], "")
    out = RUNS / "analysis"
    glob, per_t, per_all, checks, pairs = [], [], [], [], []
    for seed in range(5):
        run = RUNS / pat.format(seed)
        kw = yaml.safe_load((run / "config.yml").read_text()).get("model_kw") or {}
        sd = torch.load(run / "best.pt", map_location="cpu")["model"]
        model = DonorHBV(x, donors, **kw).float()
        model.load_state_dict(sd)
        model.eval()
        w_all = model.weights().detach()                                  # [N, K], self masked
        for label, tg in [("targets", targets), ("all catchments", np.arange(len(basins)))]:
            ig, err = integrated_gradients(model, x, torch.as_tensor(tg), donors)
            checks.append(f"seed {seed} {label}: max relative completeness error {err:.2e}")
            w = w_all[torch.as_tensor(tg)]                                # [T, K]
            A = torch.einsum("tk,tkf->tf", w, ig).numpy()                 # [T, F]
            glob.append(pd.DataFrame({"seed": seed, "over": label, "attribute": names,
                                      "importance": np.abs(A).mean(0)}))
            if label == "all catchments":
                per_all.append(pd.DataFrame(np.abs(A), columns=names).assign(seed=seed, basin=basins[tg]))
            if label == "targets":
                per_t.append(pd.DataFrame(A, columns=names).assign(seed=seed, basin=basins[tg], set=kind))
                if seed == 0:
                    top = torch.topk(w, 5, -1)
                    for t in range(len(tg)):
                        for r in range(5):
                            j = top.indices[t, r].item()
                            pairs.append({"basin": basins[tg[t]], "rank": r + 1, "donor": basins[donors[j]],
                                          "weight": top.values[t, r].item(), "log_odds": ig[t, j].sum().item(),
                                          **dict(zip(names, ig[t, j].numpy()))})
        print(f"seed {seed} done")
    g = pd.concat(glob)
    g = g.groupby(["over", "attribute"]).importance.agg(["mean", "min", "max"]).reset_index()
    g["family"] = g.attribute.map(FAMILY)
    g["share"] = g["mean"] / g.groupby("over")["mean"].transform("sum")
    g = g.sort_values(["over", "mean"], ascending=[True, False])
    g.to_csv(out / f"xai_global{tag}.csv", index=False)
    pt = pd.concat(per_t).groupby(["basin", "set"])[names].mean().reset_index()
    pt.to_csv(out / f"xai_targets{tag}.csv", index=False)
    pd.concat(per_all).groupby("basin")[names].mean().to_csv(out / f"xai_all_abs{tag}.csv")   # |A_ik|, seed mean
    pd.DataFrame(pairs).to_csv(out / f"xai_pairs_seed0{tag}.csv", index=False)
    (out / f"xai_check{tag}.txt").write_text("\n".join(checks) + "\n")
    print("\n".join(checks))
    pd.set_option("display.width", 200)
    for over, gg in g.groupby("over"):
        print(f"\nGlobal importance of each attribute for the donor choice ({over}; mean |attribution| in "
              f"log-weight, seed mean and range; share of the total):")
        print(gg[["attribute", "family", "mean", "min", "max", "share"]].round(3).to_string(index=False))
        print(gg.groupby("family").share.sum().sort_values(ascending=False).round(3).to_string())


if __name__ == "__main__":
    main()
