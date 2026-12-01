"""Softer targets for the donor links, trained properly.

Same graph, models, hidden-catchment set-up and early stopping as link_pyg.py (set-up B). Only the target changes:

  top1   1 for the best donor, 0 for the rest (as before)
  top5   the five best donors share the weight equally
  soft   every donor gets a weight by how good it is: softmax of NSE / 0.05, so a donor 0.05 NSE behind the best
         carries about a third of the best one's weight, and a poor donor almost none

Loss: cross-entropy between the softmax of the model's scores and these weights. What is counted is not "the right
link" but what the choice costs: the NSE of the catchment with the donor the model puts first, against the NSE with
its best donor.

  1 cross-validation on the gauged catchments (60 / 20 / 20, five rotations; training-period NSE from the table)
  2 the 133 ungauged catchments: five models (four fifths train, one fifth stops the training), scores averaged, the
    first donor's LC-HBV parameters borrowed, test-period NSE read from oracle_pairs_test_lc.npy

  python scripts/supplement/link_soft.py      # -> data/pairs/link_soft_ungauged.csv, figures/link_soft_cdf.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

for _d in ("training", "evaluation", "supplement", "figures"):          # scripts import helpers from each other
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / _d))
import link_pyg as lp  # noqa: E402
from gbhydro.dataset import Study  # noqa: E402
from graphhbv.split import node_split  # noqa: E402

HERE = Path(__file__).resolve().parents[2]
TAU = 0.05
TARGETS = ["top1", "top5", "soft"]
KINDS = {"mlp": "no graph", "gat": "GATv2"}


def targets(Y, cand, kind):
    """[n, n] weights per row over the allowed donors (rows sum to one)."""
    Yc = Y.clamp(min=-1).masked_fill(~cand, float("-inf"))
    if kind == "soft":
        return torch.softmax(Yc / TAU, 1)
    k = 1 if kind == "top1" else 5
    T = torch.zeros_like(Y)
    T.scatter_(1, Yc.topk(k, 1).indices, 1.0 / k)
    return T


def loss_of(scores, rows, T, cand):
    s = scores.masked_fill(~cand[rows], float("-inf"))
    logp = torch.log_softmax(s, 1).masked_fill(~cand[rows], 0.0)
    return -(T[rows] * logp).sum(1).mean()


def train(x, sim, tr_rows, va_rows, T, cand, best1, kind, seed):
    """tr_rows / va_rows: catchments with a row; best1 [n]: top donor (the links the graph model may see)."""
    torch.manual_seed(seed)
    n = len(x)
    m = lp.Net(x.shape[1], kind)
    opt = torch.optim.Adam(m.parameters(), lr=lp.LR, weight_decay=lp.WD)
    g = torch.Generator().manual_seed(seed)
    full = lp.graph(n, sim, (tr_rows, best1[tr_rows]))
    k = int(lp.SEEN * len(tr_rows))
    best, state, wait = np.inf, None, 0
    for ep in range(1, lp.MAX_EPOCHS + 1):
        m.train()
        perm = tr_rows[torch.randperm(len(tr_rows), generator=g)]
        seen, hid = perm[:k], perm[k:]
        loss = loss_of(m(x, *lp.graph(n, sim, (seen, best1[seen])), hid), hid, T, cand)
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % lp.EVERY == 0:
            m.eval()
            with torch.no_grad():
                vl = loss_of(m(x, *full, va_rows), va_rows, T, cand).item()
            if vl < best - 1e-4:
                best, wait = vl, 0
                state = {a: b.clone() for a, b in m.state_dict().items()}
            else:
                wait += lp.EVERY
                if wait >= lp.PATIENCE:
                    break
    m.load_state_dict(state)
    return m.eval(), full


def cost(first, Yrow):
    """NSE with the chosen donor, with the best donor, and the rank of the chosen donor among the allowed ones."""
    got = Yrow.gather(1, first[:, None]).squeeze(1)
    return got, Yrow.max(1).values, (Yrow > got[:, None]).sum(1) + 1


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
    xg, xu = study.x_s.float()[torch.as_tensor(don)], study.x_s.float()[torch.as_tensor(ung)]
    nb = torch.cdist(xg, xg).fill_diagonal_(float("inf")).topk(lp.KNN, 1, largest=False).indices
    a = torch.zeros(n, n, dtype=torch.bool); a[torch.arange(n)[:, None], nb] = True
    sim = (a | a.T).nonzero().T
    notself = ~torch.eye(n, dtype=torch.bool)
    folds = torch.as_tensor(np.random.default_rng(0).permutation(n) % 5)
    dist = torch.cdist(xg, xg)

    # ---- 1. cross-validation on the gauged catchments
    rows = []
    for f in range(5):
        te, va = folds == f, folds == (f + 1) % 5
        tr = ~(te | va)
        cand = notself & tr[None, :]
        Yc = Y.masked_fill(~cand, float("-inf"))
        best1 = Yc.argmax(1)
        tr_rows, va_rows, te_rows = (torch.nonzero(msk & ok).squeeze(1) for msk in (tr, va, te))
        got, bst, rk = cost(dist[te_rows].masked_fill(~cand[te_rows], float("inf")).argmin(1), Yc[te_rows])
        rows.append(pd.DataFrame({"target": "none", "model": "nearest by attributes", "got": got, "best": bst, "rank": rk}))
        for tg in TARGETS:
            T = targets(Y, cand, tg)
            for kind in KINDS:
                m, full = train(xg, sim, tr_rows, va_rows, T, cand, best1, kind, f)
                with torch.no_grad():
                    s = m(xg, *full, te_rows).masked_fill(~cand[te_rows], float("-inf"))
                got, bst, rk = cost(s.argmax(1), Yc[te_rows])
                rows.append(pd.DataFrame({"target": tg, "model": KINDS[kind], "got": got, "best": bst, "rank": rk}))
        print(f"cross-validation fold {f} done", flush=True)
    cv = pd.concat(rows)
    cv["lost"] = cv.best - cv.got
    t = cv.groupby(["target", "model"], sort=False).agg(
        nse_with_chosen=("got", "median"), nse_with_best=("best", "median"), nse_lost=("lost", "median"),
        within_002_of_best=("lost", lambda v: 100 * (v <= 0.02).mean()), within_005_of_best=("lost", lambda v: 100 * (v <= 0.05).mean()),
        median_rank=("rank", "median"))
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
    print("\n1. CROSS-VALIDATION, gauged catchments never seen in training (training-period NSE, one donor)")
    print(t.round(3).to_string())

    # ---- 2. the ungauged catchments
    pairs = np.nan_to_num(np.load(HERE / "results" / "pairs" / "oracle_pairs_test_lc.npy"), nan=-np.inf)
    has = np.isfinite(pairs).any(1)
    nbu = torch.cdist(xu, xg).topk(lp.KNN, 1, largest=False).indices
    attach = torch.stack([nbu.reshape(-1), (n + torch.arange(nu))[:, None].expand(-1, lp.KNN).reshape(-1)])
    x_all = torch.cat([xg, xu])
    all_rows = torch.nonzero(ok).squeeze(1)
    g_all = lp.graph(n + nu, torch.cat([sim, attach], 1), (all_rows, Y.argmax(1)[all_rows]))
    rows_u = n + torch.arange(nu)
    res = {"nearest by attributes": pairs[np.arange(nu), torch.cdist(xu, xg).argmin(1).numpy()], "best possible donor": pairs.max(1)}
    for tg in TARGETS:
        for kind in KINDS:
            ss = []
            for f in range(5):
                va = folds == f
                tr = ~va
                cand = notself & tr[None, :]
                best1 = Y.masked_fill(~cand, float("-inf")).argmax(1)
                m, _ = train(xg, sim, torch.nonzero(tr & ok).squeeze(1), torch.nonzero(va & ok).squeeze(1),
                             targets(Y, cand, tg), cand, best1, kind, f)
                with torch.no_grad():
                    s = m(x_all, *g_all, rows_u)[:, :n]
                ss.append(((s - s.mean(1, keepdim=True)) / (s.std(1, keepdim=True) + 1e-9)).numpy())
            res[f"{tg}, {KINDS[kind]}"] = pairs[np.arange(nu), np.mean(ss, 0).argmax(1)]
        print(f"ungauged, target {tg} done", flush=True)
    res = pd.DataFrame(res, index=pd.Index(b[ung], name="basin"))
    res[~has] = np.nan
    res.to_csv(HERE / "results" / "pairs" / "link_soft_ungauged.csv")
    pb = pd.read_csv(HERE / "data" / "analysis" / "per_basin.csv")
    pb = pb[(pb.split == 0) & (pb.set == "ungauged") & (pb.kind == "seed_median")].pivot(index="basin", columns="model", values="NSE")
    allm = pb[["CYMK-HBV", "RPL-HBV", "LC-HBV", "WAP3 (attributes)", "Flow-averaged WAP3", "Nearest gauge", "Mean parameters"]].join(res, how="inner")
    allm = allm[allm["LC-HBV"].notna()]
    med = allm.median()
    lost = (allm["best possible donor"].to_numpy()[:, None] - allm[list(res.columns)].to_numpy())
    print(f"\n2. UNGAUGED CATCHMENTS, test period, {len(allm)} catchments, one donor each")
    out = pd.DataFrame({"median NSE": med.round(3)})
    out.loc[list(res.columns), "within 0.02 of the best donor (%)"] = (100 * (lost <= 0.02).mean(0)).round(0)
    out.loc[list(res.columns), "within 0.05 (%)"] = (100 * (lost <= 0.05).mean(0)).round(0)
    print(out.sort_values("median NSE", ascending=False).to_string())

    def cdf(ax, v, **kw):
        v = np.sort(v.dropna().to_numpy())
        ax.plot(np.clip(v, 0.2, 1), np.arange(1, len(v) + 1) / len(v), **kw)

    fig, ax = plt.subplots(figsize=(9.5, 6.4))
    for name, col, ls, lw in (("Mean parameters", "#9a9a9a", ":", 1.5), ("Nearest gauge", "#9a9a9a", "--", 1.5),
                              ("nearest by attributes", "#6f6f6f", "-.", 1.5), ("WAP3 (attributes)", "#444444", "-", 1.6),
                              ("CYMK-HBV", "#eb6834", "-", 2.0), ("LC-HBV", "#8e44ad", "--", 1.8),
                              ("best possible donor", "#222222", ":", 1.8)):
        cdf(ax, allm[name], color=col, ls=ls, lw=lw, label=f"{name}  {med[name]:.2f}")
    for name, col in (("top1, GATv2", "#a6d5e8"), ("top5, GATv2", "#3d9bd1"), ("soft, GATv2", "#0b4f8a")):
        cdf(ax, allm[name], color=col, lw=2.6, label=f"link prediction ({name.split(',')[0]} target)  {med[name]:.2f}")
    ax.set_xlim(0.2, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("test NSE (values below 0.2 are drawn at 0.2)", fontsize=10)
    ax.set_ylabel(f"fraction of the {len(allm)} ungauged catchments", fontsize=10)
    ax.set_title("Ungauged catchments: one donor chosen by link prediction, three kinds of target", loc="left", fontsize=11)
    ax.grid(color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper left", title="median NSE", title_fontsize=9, alignment="left")
    fig.savefig(HERE / "figures" / "link_soft_cdf.png", dpi=170, bbox_inches="tight")
    print("wrote figures/link_soft_cdf.png")


if __name__ == "__main__":
    main()
