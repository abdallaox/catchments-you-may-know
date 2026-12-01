"""Use the link prediction for the ungauged catchments: every one of the 133 ungauged catchments gets
the top donor the model predicts, borrows that donor's LC-HBV parameters, and is scored on the test period. The NSE
of an ungauged catchment with one donor's parameters is read from oracle_pairs_test_lc.npy (oracle_donor.py), which
holds exactly these HBV runs for all 133 x 482 pairs, so no new HBV run is needed.

Training (set-up B of link_pyg.py, hidden catchments, with early stopping): the 482 gauged catchments are split five
ways; four fifths train, one fifth is the validation set that stops the training. The five models' scores are
averaged. An ungauged catchment enters the graph with its attributes and similarity links to its 10 nearest gauged
catchments; it has no donor link and is no donor.

  python scripts/supplement/link_ungauged.py      # -> data/pairs/link_ungauged.csv, figures/link_ungauged_cdf.png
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
LABEL = {"mlp": "link prediction, no graph", "sage": "link prediction, GraphSAGE", "gat": "link prediction, GATv2",
         "gat+ncn": "link prediction, GATv2 + common neighbours"}


def train(x, sim, sets, kind, seed):
    """As link_pyg.run, early stopping on the validation loss, but returns the model at its best epoch."""
    torch.manual_seed(seed)
    n = len(x)
    m = lp.Net(x.shape[1], kind)
    opt = torch.optim.Adam(m.parameters(), lr=lp.LR, weight_decay=lp.WD)
    ts, td, tc = sets["train"]
    g = torch.Generator().manual_seed(seed)
    full = lp.graph(n, sim, sets["msg"])
    k = int(lp.SEEN * len(ts))
    best, state, wait, best_ep = np.inf, None, 0, 0
    for ep in range(1, lp.MAX_EPOCHS + 1):
        m.train()
        perm = torch.randperm(len(ts), generator=g)
        seen, hid = perm[:k], perm[k:]
        loss, _ = lp.measure(m(x, *lp.graph(n, sim, (ts[seen], td[seen])), ts[hid]), ts[hid], td[hid], tc[hid])
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % lp.EVERY == 0:
            m.eval()
            with torch.no_grad():
                vl, _ = lp.measure(m(x, *full, sets["val"][0]), *sets["val"])
            if vl.item() < best - 1e-4:
                best, wait, best_ep = vl.item(), 0, ep
                state = {a: b.clone() for a, b in m.state_dict().items()}
            else:
                wait += lp.EVERY
                if wait >= lp.PATIENCE:
                    break
    m.load_state_dict(state)
    return m.eval(), best, best_ep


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
    pairs = np.nan_to_num(np.load(HERE / "results" / "pairs" / "oracle_pairs_test_lc.npy"), nan=-np.inf)   # [133, 482]
    has = np.isfinite(pairs).any(1)
    # graph of the gauged catchments (training) and the graph with the ungauged catchments attached (prediction)
    nb = torch.cdist(xg, xg).fill_diagonal_(float("inf")).topk(lp.KNN, 1, largest=False).indices
    a = torch.zeros(n, n, dtype=torch.bool); a[torch.arange(n)[:, None], nb] = True
    sim = (a | a.T).nonzero().T
    nbu = torch.cdist(xu, xg).topk(lp.KNN, 1, largest=False).indices                    # [nu, KNN] gauged neighbours
    attach = torch.stack([nbu.reshape(-1), (n + torch.arange(nu))[:, None].expand(-1, lp.KNN).reshape(-1)])
    sim_all = torch.cat([sim, attach], 1)                                               # messages gauged -> ungauged only
    x_all = torch.cat([xg, xu])
    best_all = Y.argmax(1)
    msg_all = (torch.nonzero(ok).squeeze(1), best_all[ok])                              # every gauged catchment's link
    g_all = lp.graph(n + nu, sim_all, msg_all)
    rows_u = n + torch.arange(nu)
    notself = ~torch.eye(n, dtype=torch.bool)
    folds = torch.as_tensor(np.random.default_rng(0).permutation(n) % 5)

    res = {}
    d0 = torch.cdist(xu, xg).numpy()
    res["nearest by attributes (same lookup)"] = pairs[np.arange(nu), d0.argmin(1)]
    res["best possible donor"] = pairs.max(1)
    info = []
    for kind in lp.KINDS:
        ss = []
        for f in range(5):
            va = folds == f
            tr = ~va
            best = Y.masked_fill(~tr[None, :], float("-inf")).argmax(1)
            cand = notself & tr[None, :]
            pick = lambda msk: (torch.nonzero(msk & ok).squeeze(1), best[msk & ok], cand[msk & ok])
            sets = {"train": pick(tr), "val": pick(va)}
            sets["msg"] = (sets["train"][0], sets["train"][1])
            m, vl, ep = train(xg, sim, sets, kind, f)
            with torch.no_grad():
                s = m(x_all, *g_all, rows_u)[:, :n]                                    # donors: the gauged catchments
            ss.append(((s - s.mean(1, keepdim=True)) / (s.std(1, keepdim=True) + 1e-9)).numpy())
            info.append((kind, f, round(vl, 2), ep))
        s = np.mean(ss, 0)
        first = s.argmax(1)
        res[LABEL[kind]] = pairs[np.arange(nu), first]
        rank = (pairs > pairs[np.arange(nu), first][:, None]).sum(1) + 1
        print(f"{LABEL[kind]}: its donor is the truly best in {100 * np.mean(rank[has] == 1):.0f}%, among the best 5 in "
              f"{100 * np.mean(rank[has] <= 5):.0f}%, median rank {np.median(rank[has]):.0f} of 482", flush=True)
    print("validation loss and stopping epoch per fold:", info)
    res = pd.DataFrame(res, index=pd.Index(b[ung], name="basin"))
    res[~has] = np.nan
    res.to_csv(HERE / "results" / "pairs" / "link_ungauged.csv")

    pb = pd.read_csv(HERE / "data" / "analysis" / "per_basin.csv")
    pb = pb[(pb.split == 0) & (pb.set == "ungauged") & (pb.kind == "seed_median")].pivot(index="basin", columns="model", values="NSE")
    allm = pb.join(res, how="inner")
    allm = allm[allm["LC-HBV"].notna()]
    med = allm.median().round(3)
    pd.set_option("display.width", 200)
    print(f"\nmedian test NSE, {len(allm)} ungauged catchments:")
    print(med.sort_values(ascending=False).to_string())

    def cdf(ax, v, **kw):
        v = np.sort(v.dropna().to_numpy())
        ax.plot(np.clip(v, 0.2, 1), np.arange(1, len(v) + 1) / len(v), **kw)

    link_cols = {"mlp": "#7fcdbb", "sage": "#41b6c4", "gat": "#1d91c0", "gat+ncn": "#0c2c84"}
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6), sharey=True, gridspec_kw={"wspace": 0.06})
    classical = [("WAP3 (attributes)", "-"), ("WAP3 (distance)", "--"), ("Nearest (attributes)", "-."), ("Nearest gauge", ":"),
                 ("SVR", (0, (5, 1))), ("Mean parameters", (0, (1, 1)))]
    for name, ls in classical:
        cdf(axes[0], allm[name], color="#6f6f6f", ls=ls, lw=1.5, label=f"{name}  {med[name]:.2f}")
    refs = [("CYMK-HBV", "#eb6834", "-"), ("RPL-HBV", "#8e44ad", "-"), ("LC-HBV", "#444444", "--"),
            ("best possible donor", "#444444", ":")]
    for name, col, ls in refs:
        cdf(axes[1], allm[name], color=col, ls=ls, lw=1.8, label=f"{name}  {med[name]:.2f}")
    for ax in axes:
        for kind, col in link_cols.items():
            cdf(ax, allm[LABEL[kind]], color=col, lw=2.4, label=f"{LABEL[kind]}  {med[LABEL[kind]]:.2f}")
        ax.set_xlim(0.2, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("test NSE (values below 0.2 are drawn at 0.2)", fontsize=10)
        ax.grid(color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(frameon=False, fontsize=8.8, loc="upper left", title="median NSE", title_fontsize=9, alignment="left")
    axes[0].set_ylabel(f"fraction of the {len(allm)} ungauged catchments", fontsize=10)
    axes[0].set_title("a  link prediction (top donor) against the classical methods", loc="left", fontsize=11)
    axes[1].set_title("b  against CYMK-HBV, RPL-HBV, local calibration and the best possible donor", loc="left", fontsize=11)
    fig.savefig(HERE / "figures" / "link_ungauged_cdf.png", dpi=170, bbox_inches="tight")
    print("wrote figures/link_ungauged_cdf.png")


if __name__ == "__main__":
    main()
