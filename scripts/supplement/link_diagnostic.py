"""Diagnostic: is the top-donor link predictable once the nodes hold information about the flow?

Same task, set-up and training as link_pyg.py set-up B (hidden catchments, early stopping, five folds). Only what a
node holds changes:

  0  the 33 attributes (what an ungauged catchment has)
  1  + flow signatures of CAMELS-GB (baseflow index, runoff ratio, mean flow, Q5, Q95, slope of the flow duration
     curve, elasticity, frequency and duration of high and low flows, ...)
  2  + the catchment's own LC-HBV parameters (14)
  3  + both

Levels 1 to 3 are a deliberate cheat: an ungauged catchment has no flow, so no signatures and no calibrated
parameters, and the signatures cover the whole record. They show what information is missing, not a method.
The similarity links of the graph stay those of the attributes at every level.

  python scripts/supplement/link_diagnostic.py      # -> data/pairs/link_diagnostic.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

for _d in ("training", "evaluation", "supplement", "figures"):          # scripts import helpers from each other
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / _d))
import link_pyg as lp  # noqa: E402
from gbhydro.data import ROOT  # noqa: E402
from gbhydro.models.hbv import PARAMS, RANGES  # noqa: E402
from gbhydro.data import load_attributes  # noqa: E402
from gbhydro.dataset import Study  # noqa: E402
from graphhbv.split import node_split  # noqa: E402

HERE = Path(__file__).resolve().parents[2]
LO = np.array([RANGES[p][0] for p in PARAMS])
HI = np.array([RANGES[p][1] for p in PARAMS])


def lc_parameters(basins):
    """LC-HBV parameters [n_basins, 14], best restart per catchment by train NSE (as scripts/classical.py, which
    cannot be imported here because scikit-learn is not in the local environment)."""
    pars, nse = [], []
    for r in range(5):
        d = ROOT / "results" / f"hbv_local_r{r}"
        pars.append(pd.read_csv(d / "parameters_test.csv", index_col="basin").loc[basins, PARAMS].to_numpy())
        nse.append(pd.read_csv(d / "calibration.csv", index_col="basin").loc[basins, "train_NSE"].to_numpy())
    best = np.nanargmax(np.nan_to_num(np.stack(nse), nan=-np.inf), 0)
    return np.stack(pars)[best, np.arange(len(basins))]


def zscore(a):
    a = np.asarray(a, dtype=np.float32)
    z = (a - np.nanmean(a, 0)) / (np.nanstd(a, 0) + 1e-9)
    return np.nan_to_num(z, nan=0.0)


def main():
    study = Study(device="cpu")
    split = node_split(study, seed=0)
    don, b = split["loss"], study.basins
    names = json.loads((HERE / "results" / "pairs" / "basins.json").read_text())
    assert names["gauged"] == b[don].tolist(), "table and split disagree"
    Y = torch.as_tensor(np.nan_to_num(np.load(HERE / "results" / "pairs" / "gauged_lc_train.npy"), nan=-np.inf)).float()
    n = len(don)
    Y.fill_diagonal_(float("-inf"))
    ok = torch.isfinite(Y).any(1)
    xa = study.x_s.float()[torch.as_tensor(don)]
    sig = load_attributes(["hydrologic"]).reindex([int(v) for v in b[don]])
    sig = sig.select_dtypes("number")
    print("flow signatures:", list(sig.columns))
    xs = torch.as_tensor(zscore(sig.to_numpy()))
    xp = torch.as_tensor(zscore((lc_parameters(b)[don] - LO) / (HI - LO)))
    feats = {"0 attributes": xa, "1 + flow signatures": torch.cat([xa, xs], 1),
             "2 + own HBV parameters": torch.cat([xa, xp], 1), "3 + both": torch.cat([xa, xs, xp], 1)}
    spaces = {"nearest by attributes": xa, "nearest by flow signatures": xs, "nearest by HBV parameters": xp}
    nb = torch.cdist(xa, xa).fill_diagonal_(float("inf")).topk(lp.KNN, 1, largest=False).indices
    a = torch.zeros(n, n, dtype=torch.bool); a[torch.arange(n)[:, None], nb] = True
    sim = (a | a.T).nonzero().T
    notself = ~torch.eye(n, dtype=torch.bool)
    folds = torch.as_tensor(np.random.default_rng(0).permutation(n) % 5)
    rows = []
    for f in range(5):
        te, va = folds == f, folds == (f + 1) % 5
        tr = ~(te | va)
        best = Y.masked_fill(~tr[None, :], float("-inf")).argmax(1)
        cand = notself & tr[None, :]
        pick = lambda msk: (torch.nonzero(msk & ok).squeeze(1), best[msk & ok], cand[msk & ok])
        sets = {"train": pick(tr), "val": pick(va), "test": pick(te)}
        sets["msg"] = (sets["train"][0], sets["train"][1])
        src, dst, cd = sets["test"]
        got = Y[src].masked_fill(~cd, float("-inf"))
        for name, sp in spaces.items():                         # no learning: the closest training catchment
            s = (-torch.cdist(sp, sp))[src]
            _, r = lp.measure(s, src, dst, cd)
            first = s.masked_fill(~cd, float("-inf")).argmax(1)
            rows.append({"node holds": name, "model": "rule", "fold": f, "test_right": 100 * (r == 1).float().mean().item(),
                         "test_in_first_10": 100 * (r <= 10).float().mean().item(), "test_median_rank": r.float().median().item(),
                         "nse_of_chosen": got.gather(1, first[:, None]).squeeze(1).median().item(),
                         "nse_of_best": got.max(1).values.median().item()})
        for name, x in feats.items():
            for kind in ("mlp", "gat"):
                rows.append({"node holds": name, "model": {"mlp": "no graph", "gat": "GATv2"}[kind], "fold": f,
                             **lp.run(x, sim, sets, kind, f)})
        print(f"fold {f} done", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(HERE / "results" / "pairs" / "link_diagnostic.csv", index=False)
    cols = ["train_loss", "val_loss", "test_loss", "train_right", "test_right", "test_in_first_10", "test_median_rank",
            "nse_of_chosen", "nse_of_best", "best_epoch"]
    pd.set_option("display.width", 230); pd.set_option("display.max_columns", 20)
    print(f"\nhidden catchments, five folds. Loss when guessing: {np.log(0.6 * n):.2f}")
    print(d.groupby(["node holds", "model"], sort=False)[cols].mean().round(2).to_string())


if __name__ == "__main__":
    main()
