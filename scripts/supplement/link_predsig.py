"""The honest version of the ceiling diagnostic: flow signatures PREDICTED from the attributes.

1 a small network learns the 14 CAMELS-GB flow signatures from the 33 attributes on the gauged catchments. Gauged
  catchments get out-of-fold predictions (five folds), the ungauged ones the mean of the five fold models. No flow of
  an ungauged catchment is used anywhere.
2 donors are chosen as in link_ceiling.py (soft target, hidden catchments, early stopping, no graph and GATv2) with
  nodes that hold: the attributes | attributes + predicted signatures | attributes + true signatures (the cheat).
3 the 133 ungauged catchments: first donor's LC-HBV parameters, test-period NSE from oracle_pairs_test_lc.npy.

  python scripts/supplement/link_predsig.py      # -> data/pairs/link_predsig_ungauged.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

for _d in ("training", "evaluation", "supplement", "figures"):          # scripts import helpers from each other
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / _d))
import link_pyg as lp  # noqa: E402
from link_soft import targets, train  # noqa: E402
from gbhydro.data import load_attributes  # noqa: E402
from gbhydro.dataset import Study  # noqa: E402
from graphhbv.split import node_split  # noqa: E402

HERE = Path(__file__).resolve().parents[2]
KINDS = {"mlp": "no graph", "gat": "GATv2"}


def fit_signatures(xtr, ytr, xva, yva, seed):
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Linear(xtr.shape[1], 64), nn.Tanh(), nn.Dropout(0.2), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, ytr.shape[1]))
    opt = torch.optim.Adam(m.parameters(), lr=3e-3, weight_decay=1e-3)
    best, state, wait = np.inf, None, 0
    for ep in range(1, 2001):
        m.train()
        loss = ((m(xtr) - ytr) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 10 == 0:
            m.eval()
            with torch.no_grad():
                vl = ((m(xva) - yva) ** 2).mean().item()
            if vl < best - 1e-5:
                best, wait, state = vl, 0, {a: b.clone() for a, b in m.state_dict().items()}
            else:
                wait += 10
                if wait >= 100:
                    break
    m.load_state_dict(state)
    return m.eval()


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
    sg = load_attributes(["hydrologic"]).reindex([int(v) for v in b[both]]).select_dtypes("number")
    cols = list(sg.columns)
    sg = sg.to_numpy(np.float32)
    xs = torch.as_tensor(np.nan_to_num((sg - np.nanmean(sg[:n], 0)) / (np.nanstd(sg[:n], 0) + 1e-9), nan=0.0))
    folds = torch.as_tensor(np.random.default_rng(0).permutation(n) % 5)

    # ---- 1. signatures predicted from the attributes
    pred = torch.zeros(n + nu, xs.shape[1])
    for f in range(5):
        te, va = folds == f, folds == (f + 1) % 5
        tr = ~(te | va)
        m = fit_signatures(xa[:n][tr], xs[:n][tr], xa[:n][va], xs[:n][va], f)
        with torch.no_grad():
            pred[:n][te] = m(xa[:n][te])
            pred[n:] += m(xa[n:]) / 5
    r2 = lambda p, t: 1 - ((p - t) ** 2).sum(0) / ((t - t.mean(0)) ** 2).sum(0)
    q = pd.DataFrame({"gauged, out of fold": r2(pred[:n], xs[:n]).numpy(), "ungauged": r2(pred[n:], xs[n:]).numpy()}, index=cols)
    pd.set_option("display.width", 200)
    print("1. How well the signatures are predicted from the attributes (R2, 1 = perfect):")
    print(q.round(2).to_string())

    # ---- 2. choose donors and score the ungauged catchments
    feats = {"attributes": xa, "attributes + predicted signatures": torch.cat([xa, pred], 1),
             "attributes + true signatures (cheat)": torch.cat([xa, xs], 1)}
    nb = torch.cdist(xa[:n], xa[:n]).fill_diagonal_(float("inf")).topk(lp.KNN, 1, largest=False).indices
    a = torch.zeros(n, n, dtype=torch.bool); a[torch.arange(n)[:, None], nb] = True
    sim = (a | a.T).nonzero().T
    notself = ~torch.eye(n, dtype=torch.bool)
    pairs = np.nan_to_num(np.load(HERE / "results" / "pairs" / "oracle_pairs_test_lc.npy"), nan=-np.inf)
    has = np.isfinite(pairs).any(1)
    nbu = torch.cdist(xa[n:], xa[:n]).topk(lp.KNN, 1, largest=False).indices
    attach = torch.stack([nbu.reshape(-1), (n + torch.arange(nu))[:, None].expand(-1, lp.KNN).reshape(-1)])
    all_rows = torch.nonzero(ok).squeeze(1)
    g_all = lp.graph(n + nu, torch.cat([sim, attach], 1), (all_rows, Y.argmax(1)[all_rows]))
    rows_u = n + torch.arange(nu)
    res = {"best possible donor": pairs.max(1),
           "nearest by attributes": pairs[np.arange(nu), torch.cdist(xa[n:], xa[:n]).argmin(1).numpy()],
           "nearest by predicted signatures": pairs[np.arange(nu), torch.cdist(pred[n:], pred[:n]).argmin(1).numpy()],
           "nearest by true signatures (cheat)": pairs[np.arange(nu), torch.cdist(xs[n:], xs[:n]).argmin(1).numpy()]}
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
        print(f"done: {name}", flush=True)
    res = pd.DataFrame(res, index=pd.Index(b[ung], name="basin"))[has]
    res.to_csv(HERE / "results" / "pairs" / "link_predsig_ungauged.csv")
    lost = res["best possible donor"].to_numpy()[:, None] - res.to_numpy()
    out = pd.DataFrame({"median NSE": res.median().round(3), "median NSE lost": np.median(lost, 0).round(3),
                        "within 0.05 of the best (%)": (100 * (lost <= 0.05).mean(0)).round(0)}, index=res.columns)
    print(f"\n2. UNGAUGED CATCHMENTS, test period, {len(res)} catchments, one donor each. From the paper's results: "
          "CYMK-HBV 0.756, WAP3 0.765, WAP3 with flows averaged 0.779, LC-HBV 0.826")
    print(out.to_string())


if __name__ == "__main__":
    main()
