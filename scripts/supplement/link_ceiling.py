"""Diagnostic ceiling: how good a donor can be chosen if the nodes hold a perfect description of the flow behaviour?
A deliberate cheat, not a method: the flow signatures and calibrated parameters come from the observed
flow of the catchment itself, which an ungauged catchment does not have, and the signatures cover the whole record.

Same hidden-catchment set-up, early stopping and soft target as link_soft.py. Only what a node holds changes:

  0  the 33 attributes
  1  + the CAMELS-GB flow signatures
  2  + the catchment's own LC-HBV parameters
  3  + both

Counted: the NSE of the catchment with the donor the model puts first, against the NSE with its best donor.
  1 cross-validation on the gauged catchments (training-period NSE from the table)
  2 the 133 ungauged catchments (test-period NSE from oracle_pairs_test_lc.npy)

  python scripts/supplement/link_ceiling.py      # -> data/pairs/link_ceiling_ungauged.csv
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
from link_diagnostic import HI, LO, lc_parameters  # noqa: E402
from link_soft import cost, targets, train  # noqa: E402
from gbhydro.data import load_attributes  # noqa: E402
from gbhydro.dataset import Study  # noqa: E402
from graphhbv.split import node_split  # noqa: E402

HERE = Path(__file__).resolve().parents[2]
KINDS = {"mlp": "no graph", "gat": "GATv2"}


def main():
    study = Study(device="cpu")
    split = node_split(study, seed=0)
    don, ung, b = split["loss"], split["ungauged"], study.basins
    names = json.loads((HERE / "results" / "pairs" / "basins.json").read_text())
    assert names["gauged"] == b[don].tolist() and names["ungauged"] == b[ung].tolist(), "table and split disagree"
    Y = torch.as_tensor(np.nan_to_num(np.load(HERE / "results" / "pairs" / "gauged_lc_train.npy"), nan=-np.inf)).float()
    n, nu = len(don), len(ung)
    Y.fill_diagonal_(float("-inf"))
    ok = torch.isfinite(Y).any(1)
    both = np.concatenate([don, ung])
    xa = study.x_s.float()[torch.as_tensor(both)]
    sig = load_attributes(["hydrologic"]).reindex([int(v) for v in b[both]]).select_dtypes("number").to_numpy(np.float32)
    par = ((lc_parameters(b)[both] - LO) / (HI - LO)).astype(np.float32)

    def z(a):                                                   # standardised with the gauged catchments only
        return torch.as_tensor(np.nan_to_num((a - np.nanmean(a[:n], 0)) / (np.nanstd(a[:n], 0) + 1e-9), nan=0.0))

    xs, xp = z(sig), z(par)
    feats = {"0 attributes": xa, "1 + flow signatures": torch.cat([xa, xs], 1),
             "2 + own HBV parameters": torch.cat([xa, xp], 1), "3 + both": torch.cat([xa, xs, xp], 1)}
    spaces = {"nearest by attributes": xa, "nearest by flow signatures": xs, "nearest by HBV parameters": xp,
              "nearest by signatures and parameters": torch.cat([xs, xp], 1)}
    nb = torch.cdist(xa[:n], xa[:n]).fill_diagonal_(float("inf")).topk(lp.KNN, 1, largest=False).indices
    a = torch.zeros(n, n, dtype=torch.bool); a[torch.arange(n)[:, None], nb] = True
    sim = (a | a.T).nonzero().T
    notself = ~torch.eye(n, dtype=torch.bool)
    folds = torch.as_tensor(np.random.default_rng(0).permutation(n) % 5)

    # ---- 1. cross-validation on the gauged catchments
    rows = []
    for f in range(5):
        te, va = folds == f, folds == (f + 1) % 5
        tr = ~(te | va)
        cand = notself & tr[None, :]
        Yc = Y.masked_fill(~cand, float("-inf"))
        best1 = Yc.argmax(1)
        tr_rows, va_rows, te_rows = (torch.nonzero(msk & ok).squeeze(1) for msk in (tr, va, te))
        for name, sp in spaces.items():
            first = torch.cdist(sp[:n], sp[:n])[te_rows].masked_fill(~cand[te_rows], float("inf")).argmin(1)
            got, bst, rk = cost(first, Yc[te_rows])
            rows.append(pd.DataFrame({"node holds": name, "model": "rule", "got": got, "best": bst, "rank": rk}))
        T = targets(Y, cand, "soft")
        for name, x in feats.items():
            for kind in KINDS:
                m, full = train(x[:n], sim, tr_rows, va_rows, T, cand, best1, kind, f)
                with torch.no_grad():
                    s = m(x[:n], *full, te_rows).masked_fill(~cand[te_rows], float("-inf"))
                got, bst, rk = cost(s.argmax(1), Yc[te_rows])
                rows.append(pd.DataFrame({"node holds": name, "model": KINDS[kind], "got": got, "best": bst, "rank": rk}))
        print(f"cross-validation fold {f} done", flush=True)
    cv = pd.concat(rows)
    cv["lost"] = cv.best - cv.got
    agg = dict(nse_with_chosen=("got", "median"), nse_with_best=("best", "median"), nse_lost=("lost", "median"),
               within_002=("lost", lambda v: 100 * (v <= 0.02).mean()), within_005=("lost", lambda v: 100 * (v <= 0.05).mean()),
               median_rank=("rank", "median"))
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
    print("\n1. CROSS-VALIDATION, gauged catchments never seen in training (training-period NSE, one donor)")
    print(cv.groupby(["node holds", "model"], sort=False).agg(**agg).round(3).to_string())

    # ---- 2. the ungauged catchments
    pairs = np.nan_to_num(np.load(HERE / "results" / "pairs" / "oracle_pairs_test_lc.npy"), nan=-np.inf)
    has = np.isfinite(pairs).any(1)
    nbu = torch.cdist(xa[n:], xa[:n]).topk(lp.KNN, 1, largest=False).indices
    attach = torch.stack([nbu.reshape(-1), (n + torch.arange(nu))[:, None].expand(-1, lp.KNN).reshape(-1)])
    all_rows = torch.nonzero(ok).squeeze(1)
    g_all = lp.graph(n + nu, torch.cat([sim, attach], 1), (all_rows, Y.argmax(1)[all_rows]))
    rows_u = n + torch.arange(nu)
    res = {"best possible donor": pairs.max(1)}
    for name, sp in spaces.items():
        res[name] = pairs[np.arange(nu), torch.cdist(sp[n:], sp[:n]).argmin(1).numpy()]
    for name, x in feats.items():
        for kind in KINDS:
            ss = []
            for f in range(5):
                va = folds == f
                tr = ~va
                cand = notself & tr[None, :]
                best1 = Y.masked_fill(~cand, float("-inf")).argmax(1)
                m, _ = train(x[:n], sim, torch.nonzero(tr & ok).squeeze(1), torch.nonzero(va & ok).squeeze(1),
                             targets(Y, cand, "soft"), cand, best1, kind, f)
                with torch.no_grad():
                    s = m(x, *g_all, rows_u)[:, :n]
                ss.append(((s - s.mean(1, keepdim=True)) / (s.std(1, keepdim=True) + 1e-9)).numpy())
            res[f"{name}, {KINDS[kind]}"] = pairs[np.arange(nu), np.mean(ss, 0).argmax(1)]
        print(f"ungauged, level {name} done", flush=True)
    res = pd.DataFrame(res, index=pd.Index(b[ung], name="basin"))[has]
    res.to_csv(HERE / "results" / "pairs" / "link_ceiling_ungauged.csv")
    lost = res["best possible donor"].to_numpy()[:, None] - res.to_numpy()
    out = pd.DataFrame({"median NSE": res.median().round(3), "median NSE lost": np.median(lost, 0).round(3),
                        "within 0.02 of the best (%)": (100 * (lost <= 0.02).mean(0)).round(0),
                        "within 0.05 (%)": (100 * (lost <= 0.05).mean(0)).round(0)}, index=res.columns)
    print(f"\n2. UNGAUGED CATCHMENTS, test period, {len(res)} catchments, one donor each. References from the paper's"
          " results: CYMK-HBV 0.756, WAP3 0.765, WAP3 with flows averaged 0.779, LC-HBV 0.826")
    print(out.to_string())


if __name__ == "__main__":
    main()
