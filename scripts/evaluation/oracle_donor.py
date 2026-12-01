"""How good could donor borrowing be? An upper reference for CYMK-HBV, no training.

Every ungauged catchment is run with the whole parameter set of every one of the 482 donors (133 x 482 continuous
HBV runs), once with the donor parameters CYMK-HBV fitted (run donor_s0) and once with the LC-HBV parameters. For
each catchment:

  best donor (test)    the highest test NSE over the donors: no choice of a single donor can do better
  best donor (train)   the donor with the highest NSE in the training period, scored in the test period: an honest
                       version of the same (the donor is chosen without the test years)
  rank of CYMK's donor where the largest donor of CYMK-HBV stands among the 482 (1 = the best)

If the best donor is close to the LC-HBV, the similarity is what limits CYMK-HBV and a better profile (for example
one that also reads the forcing) can help. If it is not, borrowing whole parameter sets cannot reach the LC-HBV.

  python scripts/evaluation/oracle_donor.py --run donor_s0      # -> results/<run>/oracle_test.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

for _d in ("training", "evaluation", "supplement", "figures"):          # scripts import helpers from each other
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / _d))
from classical import HI, LO, lc_parameters  # noqa: E402
from gbhydro.dataset import Study  # noqa: E402
from gbhydro.models.hbv import LocalHBV  # noqa: E402
from gbhydro.study import DEVICE, RUN_DIR  # noqa: E402
from graphhbv.split import node_split  # noqa: E402


def nse_period(q, obs, t0, t1):
    """NSE per row on the days t0..t1 with observed flow. q, obs [n, T] on the device."""
    q, o = q[:, t0:t1 + 1], obs[:, t0:t1 + 1]
    ok = torch.isfinite(o)
    o0 = torch.where(ok, o, torch.zeros_like(o))
    n = ok.sum(1).clamp(min=1)
    mean = o0.sum(1) / n
    num = (torch.where(ok, q - o0, torch.zeros_like(o)) ** 2).sum(1)
    den = (torch.where(ok, o0 - mean[:, None], torch.zeros_like(o)) ** 2).sum(1)
    return 1 - num / den


@torch.no_grad()
def all_pairs(study, targets, theta, batch=4096):
    """Test and train NSE [n_targets, n_donors] of every target run with every donor's physical parameters."""
    nt, nd = len(targets), len(theta)
    rows = np.repeat(targets, nd)
    pars = np.tile((theta - LO) / (HI - LO), (nt, 1))
    out = {"test": [], "train": []}
    for i in range(0, len(rows), batch):
        r = torch.as_tensor(rows[i:i + batch], device=study.device)
        m = LocalHBV(len(r)).to(study.device)
        m.u.data = torch.as_tensor(pars[i:i + batch], dtype=torch.float32, device=study.device)
        b = {"p": study._raw["precipitation"][r], "t": study._raw["temperature"][r], "pet": study._raw["pet"][r],
             "rows": torch.arange(len(r), device=study.device)}
        q = m(b)["q_routed"]
        obs = study.target[r]
        for k in out:
            t0, t1 = study.periods[k]
            out[k].append(nse_period(q, obs, max(t0, 365), t1).cpu().numpy())
        print(f"  {min(i + batch, len(rows))} / {len(rows)}", flush=True)
    return {k: np.concatenate(v).reshape(nt, nd) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="donor_s0")
    ap.add_argument("--split_seed", type=int, default=0)
    a = ap.parse_args()
    run = Path(RUN_DIR) / a.run
    study = Study(device=DEVICE)
    split = node_split(study, seed=a.split_seed)
    donors, targets, b = split["loss"], split["ungauged"], study.basins
    sd = torch.load(run / "best.pt", map_location="cpu")["model"]
    own = LO + (HI - LO) * torch.sigmoid(sd["theta"] * 10.0).numpy()          # param_scale = 10
    lc = lc_parameters(b)
    top = pd.read_csv(run / "top_donors.csv", index_col="basin")
    met = pd.read_csv(run / "metrics_test.csv", index_col="basin")
    res = pd.DataFrame({"CYMK-HBV": met["NSE"].reindex(b[targets]).to_numpy()}, index=pd.Index(b[targets], name="basin"))
    lc_nse = pd.concat([pd.read_csv(Path(RUN_DIR) / f"hbv_local_r{r}" / "metrics_test.csv",
                                    index_col="basin")["NSE"] for r in range(5)], axis=1).median(1)
    res["LC-HBV"] = lc_nse.reindex(res.index).to_numpy()
    dpos = {x: j for j, x in enumerate(b[donors])}
    for tag, theta in (("cymk", own), ("lc", lc[donors])):
        print(f"donor parameters: {tag}")
        n = all_pairs(study, targets, theta)
        te, tr = np.nan_to_num(n["test"], nan=-np.inf), np.nan_to_num(n["train"], nan=-np.inf)
        res[f"best_test_{tag}"] = te.max(1)
        res[f"best_train_{tag}"] = te[np.arange(len(targets)), tr.argmax(1)]
        res[f"top5_test_{tag}"] = np.sort(te, 1)[:, -5]                      # the fifth best donor
        if tag == "cymk":
            j = np.array([dpos[d] for d in top.loc[res.index, "donor1"]])
            res["cymk_top_donor_alone"] = te[np.arange(len(targets)), j]
            res["rank_of_cymk_top_donor"] = (te > te[np.arange(len(targets)), j][:, None]).sum(1) + 1
        np.save(run / f"oracle_pairs_test_{tag}.npy", n["test"].astype(np.float32))
    res.to_csv(run / "oracle_test.csv")
    pd.set_option("display.width", 200)
    print("\nmedian test NSE over the 133 ungauged catchments (132 with flow):")
    print(res.median().round(3).to_string())
    print(f"\nCYMK's largest donor is among the best 5 of 482 in {100 * (res.rank_of_cymk_top_donor <= 5).mean():.0f}% "
          f"and the best 50 in {100 * (res.rank_of_cymk_top_donor <= 50).mean():.0f}% of the catchments")


if __name__ == "__main__":
    main()
