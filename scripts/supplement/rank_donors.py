"""Can the good donors be recognised? Learning to rank donors from the transfer table.

Label: gauged_lc_train.npy [482, 482], NSE of gauged catchment i in the TRAINING period with the LC-HBV parameters
of gauged catchment j (pair_table.py). No test year and no ungauged catchment is in it. Rankers score every
(borrower, donor) pair from what is known without flow at the borrower:

  nearest   minus the attribute distance (the classical choice, no learning)
  friends   uses the known edges of the graph: the donors that worked for the m gauged catchments most like the
            borrower (the mean of their table rows; "friends of friends", no learning)
  dot       the CYMK score: one profile network for both, scaled dot product
  tower     separate borrower and donor networks plus a donor term (the score may be asymmetric)
  pair      a network on [x_i, x_j, |x_i - x_j|, gauge distance]
  hgb       gradient boosting on the same pair features (regression of the NSE)

The three networks are trained to reproduce, per borrower, the ranking of its donors (cross-entropy between the
softmax of the scores and the softmax of NSE / tau).

Protocol:
  1 five-fold cross-validation over the gauged BORROWERS (rows): a ranker never sees the row of a borrower it is
    scored on. Score = training-period NSE of the chosen donor, read from the table. This is the model selection.
  2 every ranker is then fitted on all 482 rows and applied once to the 133 ungauged catchments. Their chosen donors
    are run through HBV with the LC-HBV parameters and scored on the TEST period: the largest donor alone (top1),
    the parameters of the 3 largest averaged (p3), and the flows of the 3 / 5 / 10 largest averaged (q3, q5, q10).
  References from the same code: WAP3 on attributes (parameters and flows), the oracle (best donor of 482).

  python scripts/supplement/rank_donors.py      # -> results/pairs/rank_test.csv, rank_summary.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingRegressor

for _d in ("training", "evaluation", "supplement", "figures"):          # scripts import helpers from each other
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / _d))
from classical import HI, LO, coordinates, lc_parameters  # noqa: E402
from donor_posthoc import simulate_test  # noqa: E402
from gbhydro.dataset import Study  # noqa: E402
from gbhydro.metrics import all_metrics  # noqa: E402
from gbhydro.study import DEVICE, RUN_DIR  # noqa: E402
from graphhbv.split import node_split  # noqa: E402

TAU, EPOCHS, LR, WD = 0.05, 400, 2e-3, 1e-4


def pair_features(xb, xd, kb, kd):
    """[nb, nd, F]: borrower attributes, donor attributes, absolute difference, log gauge distance."""
    nb, nd = len(xb), len(xd)
    dist = np.log1p(np.linalg.norm(kb[:, None] - kd[None], axis=-1))[..., None] / 5.0
    return np.concatenate([np.broadcast_to(xb[:, None], (nb, nd, xb.shape[1])),
                           np.broadcast_to(xd[None], (nb, nd, xd.shape[1])),
                           np.abs(xb[:, None] - xd[None]), dist], -1).astype(np.float32)


class Dot(nn.Module):
    def __init__(self, f):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(f, 64), nn.Tanh(), nn.Linear(64, 32), nn.Tanh())
        self.log_scale = nn.Parameter(torch.zeros(()))

    def forward(self, xb, xd, pf):
        return torch.exp(self.log_scale) * self.enc(xb) @ self.enc(xd).T / 32 ** 0.5


class Tower(nn.Module):
    def __init__(self, f):
        super().__init__()
        self.b = nn.Sequential(nn.Linear(f, 64), nn.Tanh(), nn.Linear(64, 32), nn.Tanh())
        self.d = nn.Sequential(nn.Linear(f, 64), nn.Tanh(), nn.Linear(64, 32), nn.Tanh())
        self.q = nn.Sequential(nn.Linear(f, 32), nn.Tanh(), nn.Linear(32, 1))
        self.log_scale = nn.Parameter(torch.zeros(()))

    def forward(self, xb, xd, pf):
        return torch.exp(self.log_scale) * self.b(xb) @ self.d(xd).T / 32 ** 0.5 + self.q(xd).T


class Pair(nn.Module):
    def __init__(self, f):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3 * f + 1, 128), nn.Tanh(), nn.Dropout(0.2), nn.Linear(128, 64), nn.Tanh(),
                                 nn.Linear(64, 1))

    def forward(self, xb, xd, pf):
        return self.net(pf).squeeze(-1)


def fit_net(cls, xb, xd, pf, y, mask, seed, device):
    """y [nb, nd] NSE labels; mask True where a pair must not be used (the borrower itself)."""
    torch.manual_seed(seed)
    m = cls(xb.shape[1]).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=LR, weight_decay=WD)
    xb, xd, pf = (torch.as_tensor(a, device=device) for a in (xb, xd, pf))
    y = torch.as_tensor(np.clip(y, -1, 1), dtype=torch.float32, device=device)
    mask = torch.as_tensor(mask, device=device)
    target = torch.softmax((y / TAU).masked_fill(mask, float("-inf")), -1)
    for _ in range(EPOCHS):
        m.train()
        s = m(xb, xd, pf).masked_fill(mask, float("-inf"))
        loss = -(target * torch.log_softmax(s, -1).masked_fill(mask, 0.0)).sum(-1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()


@torch.no_grad()
def net_scores(m, xb, xd, pf, device):
    return m(*(torch.as_tensor(a, device=device) for a in (xb, xd, pf))).cpu().numpy()


def fit_hgb(pf, y, mask, seed):
    X, t = pf[~mask], np.clip(y[~mask], -1, 1)
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0,
                                         random_state=seed).fit(X, t)


def rankers(device):
    nets = {"dot": Dot, "tower": Tower, "pair": Pair}
    out = {k: (lambda xb, xd, pf, y, mask, seed, c=c: fit_net(c, xb, xd, pf, y, mask, seed, device)) for k, c in nets.items()}
    out["hgb"] = lambda xb, xd, pf, y, mask, seed: fit_hgb(pf, y, mask, seed)
    return out


def score(model, xb, xd, pf, device):
    if isinstance(model, HistGradientBoostingRegressor):
        return model.predict(pf.reshape(-1, pf.shape[-1])).reshape(pf.shape[:2])
    return net_scores(model, xb, xd, pf, device)


def main():
    out = Path(RUN_DIR) / "pairs"
    study = Study(device=DEVICE)
    dev = study.device
    split = node_split(study, seed=0)
    don, ung, b = split["loss"], split["ungauged"], study.basins
    names = json.loads((out / "basins.json").read_text())
    assert names["gauged"] == b[don].tolist() and names["ungauged"] == b[ung].tolist(), "table and split disagree"
    Y = np.nan_to_num(np.load(out / "gauged_lc_train.npy"), nan=-1.0)             # [482, 482] train-period NSE
    x, xy = study.x_s.cpu().numpy().astype(np.float32), coordinates(b)
    xg, kg = x[don], xy[don]
    PF = pair_features(xg, xg, kg, kg)
    eye = np.eye(len(don), dtype=bool)
    methods = rankers(dev)

    # ---- 1. cross-validation over the gauged borrowers (training-period NSE of the chosen donor, from the table)
    folds = np.random.default_rng(0).permutation(len(don)) % 5
    cv = {k: np.full(len(don), np.nan) for k in list(methods) + ["nearest", "friends5", "friends20", "oracle", "random"]}
    Ym = np.where(eye, -np.inf, Y)
    Yoff = np.where(eye, np.nan, Y)                            # a catchment's own parameters are not a transfer
    for f in range(5):
        te, tr = np.nonzero(folds == f)[0], np.nonzero(folds != f)[0]
        for k, fit in methods.items():
            m = fit(xg[tr], xg, PF[tr], Y[tr], eye[tr], 0)
            s = np.where(eye[te], -np.inf, score(m, xg[te], xg, PF[te], dev))
            cv[k][te] = Y[te, s.argmax(1)]
        d = np.where(eye[te], np.inf, np.linalg.norm(xg[te][:, None] - xg[None], axis=-1))
        cv["nearest"][te] = Y[te, d.argmin(1)]
        dtr = np.linalg.norm(xg[te][:, None] - xg[tr][None], axis=-1)       # friends: what worked for the gauged
        for mm in (5, 20):                                                    # catchments most like me (known edges)
            nb = tr[np.argsort(dtr, 1)[:, :mm]]
            s = np.where(eye[te], -np.inf, np.nanmean(Yoff[nb], 1))
            cv[f"friends{mm}"][te] = Y[te, s.argmax(1)]
        cv["oracle"][te] = Ym[te].max(1)
        cv["random"][te] = np.median(np.where(eye[te], np.nan, Y[te]), 1) if False else np.nanmedian(np.where(eye[te], np.nan, Y[te]), 1)
        print(f"fold {f} done", flush=True)
    print("\n1. CROSS-VALIDATION over gauged borrowers: training-period NSE of the single chosen donor (median)")
    print(pd.Series({k: np.median(v) for k, v in cv.items()}).round(3).to_string())

    # ---- 2. fit on all gauged rows, apply once to the ungauged catchments, score on the test period with HBV
    lc = lc_parameters(b)[don]
    u = (lc - LO) / (HI - LO)
    PFu = pair_features(x[ung], xg, xy[ung], kg)
    t0, t1 = study.periods["test"]
    obs = study.target[torch.as_tensor(ung, device=dev), t0:t1 + 1].cpu().numpy()
    has = np.isfinite(obs).any(1)
    pairs_te = np.nan_to_num(np.load(Path(RUN_DIR) / "donor_s0" / "oracle_pairs_test_lc.npy"), nan=-np.inf)

    def run(rows, theta):
        return simulate_test(study, np.asarray(rows), np.asarray(theta, dtype=np.float32))

    def nse_of(q):
        return np.array([all_metrics(q[i], obs[i])["NSE"] if has[i] else np.nan for i in range(len(ung))])

    cache = {}
    def donor_flows(idx):                                      # flows of target i with whole donor sets idx[i, :]
        need = sorted({(i, j) for i in range(len(ung)) for j in idx[i] if (i, j) not in cache})
        if need:
            q = run([ung[i] for i, _ in need], lc[[j for _, j in need]])
            cache.update({key: q[n] for n, key in enumerate(need)})
        return np.stack([np.stack([cache[(i, j)] for j in idx[i]]) for i in range(len(ung))])   # [n, k, T]

    def evaluate(tag, s, res):
        order = np.argsort(-s, 1)
        res[f"{tag} top1"] = nse_of(donor_flows(order[:, :1])[:, 0])
        res[f"{tag} p3"] = nse_of(run(ung, LO + (HI - LO) * u[order[:, :3]].mean(1)))
        for k in (3, 5, 10):
            res[f"{tag} q{k}"] = nse_of(donor_flows(order[:, :k]).mean(1))

    res = {}
    da = np.linalg.norm(x[ung][:, None] - xg[None], axis=-1)
    evaluate("nearest", -da, res)
    for mm in (5, 20):                                         # friends: the mean table row of my mm most similar
        evaluate(f"friends{mm}", np.nanmean(Yoff[np.argsort(da, 1)[:, :mm]], 1), res)   # gauged catchments
    idx = np.argsort(da, 1)[:, :3]                             # classical WAP3: inverse-distance weights
    w = 1.0 / np.maximum(np.take_along_axis(da, idx, 1), 1e-6); w /= w.sum(1, keepdims=True)
    res["WAP3 (parameters)"] = nse_of(run(ung, LO + (HI - LO) * (w[..., None] * u[idx]).sum(1)))
    res["WAP3 (flows)"] = nse_of((w[..., None] * donor_flows(idx)).sum(1))
    res["oracle (best of 482)"] = np.where(has, pairs_te.max(1), np.nan)
    for k, fit in methods.items():
        ss = []
        for seed in range(3):                                  # three fits, scores averaged (ranks are what matter)
            m = fit(xg, xg, PF, Y, eye, seed)
            s = score(m, x[ung], xg, PFu, dev)
            ss.append((s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-9))
        s = np.mean(ss, 0)
        evaluate(k, s, res)
        rk = np.argsort(np.argsort(-s, 1), 1)
        best5 = np.argsort(-pairs_te, 1)[:, :5]
        print(f"{k}: median rank it gives to the 5 truly best donors {np.median(np.take_along_axis(rk, best5, 1)[has]) + 1:.0f}"
              f" of 482; its top donor is among the true best 5 in "
              f"{100 * np.mean([(np.argsort(-s[i])[0] in best5[i]) for i in np.nonzero(has)[0]]):.0f}%", flush=True)
    res = pd.DataFrame(res, index=pd.Index(b[ung], name="basin"))
    res.to_csv(out / "rank_test.csv")
    ref = res["WAP3 (parameters)"]
    summ = pd.DataFrame({"median NSE": res.median(), "better than WAP3 (%)": [100 * (res[c] > ref)[has].mean() for c in res]}).round(3)
    summ.to_csv(out / "rank_summary.csv")
    pd.set_option("display.width", 200)
    print("\n2. UNGAUGED CATCHMENTS, test period (132 with flow). CYMK-HBV as trained: 0.753")
    print(summ.to_string())


if __name__ == "__main__":
    main()
