"""Post-hoc variants of a trained donor run (no retraining): how the donors are combined for the ungauged catchments.

Targets: the 54 validation nodes and 133 held-out catchments, test period 1998-2008, one continuous HBV run each.
Methods (p = average the donors' parameters, then simulate; q = simulate every donor, average the flows):
  learned          the run as trained (check: must match summary_test.json)
  sharpen{s}       donor logits times s (s < 1 spreads the weight over more donors)
  (groups runs: every method uses the per-group weights; qtop{k} members take the m-th donor per group)
  top{k}           only the k largest learned weights, renormalised (p)
  qtop{k}          the same k donors and weights, flows averaged (q)
  wap3_learnedpar  classical WAP (3 attribute-nearest, inverse distance) with the run's fitted donor parameters
  learnedw_lcpar   the run's weights with LC-HBV donor parameters
  wap3_lc / qwap3_lc  classical WAP with LC-HBV parameters, parameter vs flow averaging
Writes results/<run>/posthoc_test.csv (method, basin, set, metrics) and prints medians.

  python scripts/evaluation/donor_posthoc.py --run donor_s0
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

for _d in ("training", "evaluation", "supplement", "figures"):          # scripts import helpers from each other
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / _d))
from classical import HI, LO, lc_parameters, nearest  # noqa: E402
from gbhydro.dataset import Study  # noqa: E402
from gbhydro.metrics import all_metrics  # noqa: E402
from gbhydro.models.hbv import LocalHBV  # noqa: E402
from gbhydro.study import DEVICE, RUN_DIR  # noqa: E402
from graphhbv.model import DonorHBV  # noqa: E402
from graphhbv.split import node_split  # noqa: E402


@torch.no_grad()
def simulate_test(study, rows, theta, batch=1024):
    """Continuous runs for (row, physical parameter set) pairs -> test-period flows [n, T_test]."""
    t0, t1 = study.periods["test"]
    out = []
    for i in range(0, len(rows), batch):
        r = torch.as_tensor(rows[i:i + batch], device=study.device)
        m = LocalHBV(len(r)).to(study.device)
        m.u.data = torch.as_tensor((theta[i:i + batch] - LO) / (HI - LO), dtype=torch.float32, device=study.device)
        b = {"p": study._raw["precipitation"][r], "t": study._raw["temperature"][r], "pet": study._raw["pet"][r],
             "rows": torch.arange(len(r), device=study.device)}
        out.append(m(b)["q_routed"][:, t0:t1 + 1].cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="donor_s0")
    ap.add_argument("--split_seed", type=int, default=0)
    a = ap.parse_args()
    run = Path(RUN_DIR) / a.run
    study = Study(device=DEVICE)
    split = node_split(study, seed=a.split_seed)
    donors, b = split["loss"], study.basins
    targets = np.concatenate([split["val"], split["ungauged"]])
    label = {**{x: "validation node" for x in b[split["val"]]}, **{x: "held-out" for x in b[split["ungauged"]]}}
    sd = torch.load(run / "best.pt", map_location=study.device)["model"]
    kw = {"correct": "corr.0.weight" in sd, "transfer": "D.weight" in sd, "score": "gat" if "ga" in sd else "dot",
          "groups": sd["log_scale"].ndim == 1 if "ga" not in sd else sd["ga"].shape[0] > 1}
    model = DonorHBV(study.x_s, donors, **kw).to(study.device)
    model.load_state_dict(sd)
    model.eval()
    print(f"run {a.run}: {kw}")
    own = (LO + (HI - LO) * torch.sigmoid(model.theta * model.param_scale).cpu().numpy())   # [K, 14] physical
    lc = lc_parameters(b)
    tt = torch.as_tensor(targets, device=study.device)

    # each method: list of (target index into `targets`, parameter set, weight on its flow)
    methods = {}
    def p_avg(name, w, pars):                                   # parameters averaged in unit space, one run
        u = w @ ((pars - LO) / (HI - LO))
        methods[name] = [(i, LO + (HI - LO) * u[i], 1.0) for i in range(len(targets))]
    def q_avg(name, w, pars):                                   # one run per donor with weight > 0, flows averaged
        methods[name] = [(i, pars[j], w[i, j]) for i in range(len(targets)) for j in np.nonzero(w[i])[0]]
    def p_model(name, sharpen=1.0, topk=0):                     # the model's own mix (per group if groups)
        model.sharpen, model.topk = sharpen, topk
        u = model.unit_parameters()[tt].cpu().numpy()
        model.sharpen, model.topk = 1.0, 0
        methods[name] = [(i, LO + (HI - LO) * u[i], 1.0) for i in range(len(targets))]
    def q_model(name, k, sharpen=1.0):                          # k members (per-group ranks), flows averaged
        model.members, model.sharpen = k, sharpen
        u, mw = model.member_parameters(tt)
        model.members, model.sharpen = 0, 1.0
        u, mw = LO + (HI - LO) * u.cpu().numpy(), mw.cpu().numpy()
        methods[name] = [(i, u[i, m], mw[i, m]) for i in range(len(targets)) for m in range(k) if mw[i, m] > 0]

    p_model("learned")
    for s in (0.75, 0.5, 0.25):
        p_model(f"sharpen{s}", sharpen=s)
    for k in (1, 3, 5, 10):
        p_model(f"top{k}", topk=k)
        if k > 1:
            q_model(f"qtop{k}", k)
    q_model("qtop5_sharpen0.5", 5, sharpen=0.5)
    x = study.x_s.cpu().numpy()
    idx, dist = nearest(x, targets, donors, 3)
    wap = np.zeros((len(targets), len(donors)))
    inv = 1.0 / np.maximum(dist, 1e-6)
    np.put_along_axis(wap, idx, inv / inv.sum(1, keepdims=True), 1)
    p_avg("wap3_learnedpar", wap, own)
    wl = model.head_weights()[model.gid][:, tt].cpu().numpy()  # [14, B, K]: the weights each parameter uses
    u = np.einsum("pbk,kp->bp", wl, (lc[donors] - LO) / (HI - LO))
    methods["learnedw_lcpar"] = [(i, LO + (HI - LO) * u[i], 1.0) for i in range(len(targets))]
    p_avg("wap3_lc", wap, lc[donors])
    q_avg("qwap3_lc", wap, lc[donors])

    names = list(methods)
    flat = [(n, i, p, w) for n in names for (i, p, w) in methods[n]]
    print(f"{len(flat)} simulations for {len(names)} methods")
    q = simulate_test(study, targets[np.array([f[1] for f in flat])], np.stack([f[2] for f in flat]))
    agg = {}
    for (n, i, _, w), qi in zip(flat, q):
        agg[(n, i)] = agg.get((n, i), 0.0) + w * qi
    t0, t1 = study.periods["test"]
    obs = study.target[torch.as_tensor(targets, device=study.device)][:, t0:t1 + 1].cpu().numpy()
    recs = []
    for (n, i), s in agg.items():
        ok = np.isfinite(obs[i])
        if ok.sum() < 2:
            continue
        recs.append({"method": n, "basin": b[targets[i]], "set": label[b[targets[i]]], **all_metrics(s[ok], obs[i][ok])})
    met = pd.DataFrame(recs)
    met.to_csv(run / "posthoc_test.csv", index=False)
    summ = met.groupby(["method", "set"])[["NSE", "KGE"]].median().round(3).unstack("set")
    pd.set_option("display.width", 200)
    print(summ.loc[names].to_string())


if __name__ == "__main__":
    main()
