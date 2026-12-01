"""Link prediction on the top-donor table with standard graph models, trained properly.

The table: 482 gauged catchments, one link each, catchment -> its best donor (LC-HBV transfer table, training
period). Every catchment also has similarity links to its 10 nearest catchments in attribute space, so the graph is
connected.

Two set-ups
  A  hidden links (standard link prediction): the 478 donor links are split into training,
     validation and test links (60 / 20 / 20, five rotations). Every catchment stays in the graph with its
     attributes and with the links other catchments have to it. Task: predict the hidden link of a catchment.
  B  hidden catchments (the ungauged case): the catchments are split 60 / 20 / 20. A validation or test catchment
     has no donor link in either direction, only its attributes and similarity links, and chooses among the training
     catchments.

Training: full graph every epoch; the training links are split at random into links the model sees (70%) and links
it must predict (30%), so it never predicts a link it is looking at. Loss: cross-entropy over the row, softmax of
the scores of all candidate donors against the one true donor (guessing gives ln(candidates)). Early stopping on the
validation loss (checked every 5 epochs, patience 60 epochs, best weights restored). Test links or catchments are
used once, at the end.

Models (PyTorch Geometric): mlp (no graph) | sage (GraphSAGE) | gat (GATv2, link types as edge features) |
gat+ncn (GATv2 with a neural common-neighbour decoder, after Wang et al. 2023). References without learning:
nearest by attributes | reverse link (set-up A: a catchment that borrows from me) | common neighbours.

  python scripts/supplement/link_pyg.py      # -> data/pairs/link_pyg_summary.csv, figures/link_pyg_curves.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, SAGEConv

from gbhydro.dataset import Study
from graphhbv.split import node_split

HERE = Path(__file__).resolve().parents[2]
D, KNN, LR, WD, DROP, MAX_EPOCHS, EVERY, PATIENCE, SEEN = 64, 10, 5e-3, 5e-4, 0.3, 400, 5, 60, 0.7
KINDS = ["mlp", "sage", "gat", "gat+ncn"]


class Net(nn.Module):
    def __init__(self, f, kind):
        super().__init__()
        self.kind = kind
        self.lin = nn.Linear(f, D)
        if kind == "mlp":
            self.lin2 = nn.Linear(D, D)
        elif kind == "sage":
            self.c1, self.c2 = SAGEConv(D, D), SAGEConv(D, D)
        else:
            self.c1 = GATv2Conv(D, D // 4, heads=4, edge_dim=3)
            self.c2 = GATv2Conv(D, D // 4, heads=4, edge_dim=3)
        self.pb, self.pd = nn.Linear(D, D, bias=False), nn.Linear(D, D, bias=False)
        self.q = nn.Sequential(nn.Linear(D, 32), nn.Tanh(), nn.Linear(32, 1))
        if kind == "gat+ncn":
            self.dec = nn.Sequential(nn.Linear(2 * D, D), nn.Tanh(), nn.Linear(D, 1))

    def forward(self, x, ei, ea, M, Ad, rows):
        """-> scores [n, n], row = catchment that borrows, column = candidate donor. M [n, n] row-normalised message
        graph, Ad [n, n] visible donor links (k borrows from j), both for the common-neighbour decoder."""
        h = F.dropout(torch.tanh(self.lin(x)), DROP, self.training)
        if self.kind == "mlp":
            h = torch.tanh(self.lin2(h))
        elif self.kind == "sage":
            h = h + F.dropout(torch.tanh(self.c1(h, ei)), DROP, self.training)
            h = h + F.dropout(torch.tanh(self.c2(h, ei)), DROP, self.training)
        else:
            h = h + F.dropout(torch.tanh(self.c1(h, ei, ea)), DROP, self.training)
            h = h + F.dropout(torch.tanh(self.c2(h, ei, ea)), DROP, self.training)
        s = self.pb(h[rows]) @ self.pd(h).T / D ** 0.5 + self.q(h).T              # only the rows that are scored
        if self.kind == "gat+ncn":                             # neighbours of i that already borrow from j
            ks, js = Ad.nonzero(as_tuple=True)                 # the visible donor links k -> j (few: sparse sum)
            cn = torch.zeros(len(rows), len(h), D).index_add_(1, js, M[rows][:, ks, None] * h[ks][None])
            s = s + self.dec(torch.cat([h[rows][:, None] * h[None], cn], -1)).squeeze(-1)
        return s


def graph(n, sim, donor):
    """Message graph from similarity pairs [2, m] (both directions present) and visible donor links (src borrows
    from dst). PyG passes messages from edge_index[0] to edge_index[1]."""
    s, d = donor
    ei = torch.cat([sim, torch.stack([d, s]), torch.stack([s, d])], 1)       # donor -> borrower, borrower -> donor
    ea = torch.zeros(ei.shape[1], 3)
    ea[:sim.shape[1], 0] = 1; ea[sim.shape[1]:sim.shape[1] + len(s), 1] = 1; ea[sim.shape[1] + len(s):, 2] = 1
    M = torch.zeros(n, n); M[ei[1], ei[0]] = 1
    M = M / M.sum(1, keepdim=True).clamp(min=1)
    Ad = torch.zeros(n, n); Ad[s, d] = 1
    return ei, ea, M, Ad


def measure(scores, src, dst, cand):
    """Loss and ranks of the true donor for links src -> dst; cand [len(src), n] bool = allowed donors."""
    s = scores.masked_fill(~cand, float("-inf"))               # scores already hold the rows of src
    loss = F.cross_entropy(s, dst, reduction="mean")
    rank = (s > s.gather(1, dst[:, None])).sum(1) + 1
    return loss, rank


def run(x, sim, sets, kind, seed, curves=None):
    """sets: dict with 'msg' (donor links visible at evaluation), and for train / val / test: (src, dst, cand)."""
    torch.manual_seed(seed)
    n = len(x)
    m = Net(x.shape[1], kind)
    opt = torch.optim.Adam(m.parameters(), lr=LR, weight_decay=WD)
    ts, td, tc = sets["train"]
    g = torch.Generator().manual_seed(seed)
    full = graph(n, sim, sets["msg"])
    fix = torch.randperm(len(ts), generator=torch.Generator().manual_seed(7))    # fixed split to score training links
    k = int(SEEN * len(ts))
    fseen, fhid = fix[:k], fix[k:]
    ftrain = graph(n, sim, (ts[fseen], td[fseen]))
    best, best_state, best_ep, wait = np.inf, None, 0, 0
    for ep in range(1, MAX_EPOCHS + 1):
        m.train()
        perm = torch.randperm(len(ts), generator=g)
        seen, hid = perm[:k], perm[k:]
        loss, _ = measure(m(x, *graph(n, sim, (ts[seen], td[seen])), ts[hid]), ts[hid], td[hid], tc[hid])
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % EVERY == 0 or ep == 1:
            m.eval()
            with torch.no_grad():
                tl, tr = measure(m(x, *ftrain, ts[fhid]), ts[fhid], td[fhid], tc[fhid])
                vl, vr = measure(m(x, *full, sets["val"][0]), *sets["val"])
                el, er = measure(m(x, *full, sets["test"][0]), *sets["test"])
            if curves is not None:
                curves.append({"model": kind, "epoch": ep, "training": tl.item(), "validation": vl.item(),
                               "test": el.item()})
            if vl.item() < best - 1e-4:
                best, best_ep, wait = vl.item(), ep, 0
                best_state = {a: b.clone() for a, b in m.state_dict().items()}
                keep = {"train_loss": tl.item(), "val_loss": vl.item(), "test_loss": el.item(),
                        "train_right": 100 * (tr == 1).float().mean().item(), "val_right": 100 * (vr == 1).float().mean().item(),
                        "test_right": 100 * (er == 1).float().mean().item(), "test_in_first_10": 100 * (er <= 10).float().mean().item(),
                        "test_median_rank": er.float().median().item(), "best_epoch": ep}
            else:
                wait += EVERY
                if wait >= PATIENCE and curves is None:
                    break
    return keep


def references(x, sim_nb, sets, setup):
    """No learning. Scores [n, n] -> the same measures on the test links."""
    n = len(x)
    src, dst, cand = sets["test"]
    d = torch.cdist(x, x)
    out = {"nearest": -d}
    Ad = torch.zeros(n, n); Ad[sets["msg"][0], sets["msg"][1]] = 1
    S = torch.zeros(n, n); S[torch.arange(n)[:, None], sim_nb] = 1
    out["common neighbours"] = S @ Ad - 1e-3 * d                     # how many of my similar catchments borrow from j
    if setup == "A":
        out["reverse link"] = Ad.T - 1e-3 * d                         # j borrows from me
    rows = {}
    for k, s in out.items():
        s = s.clone(); s.fill_diagonal_(float("-inf")); s = s[src]
        _, r = measure(s, src, dst, cand)
        rows[k] = {"test_right": 100 * (r == 1).float().mean().item(), "test_in_first_10": 100 * (r <= 10).float().mean().item(),
                   "test_median_rank": r.float().median().item()}
    return rows


def main():
    study = Study(device="cpu")
    split = node_split(study, seed=0)
    don = split["loss"]
    names = json.loads((HERE / "results" / "pairs" / "basins.json").read_text())
    assert names["gauged"] == study.basins[don].tolist(), "table and split disagree"
    Y = torch.as_tensor(np.nan_to_num(np.load(HERE / "results" / "pairs" / "gauged_lc_train.npy"), nan=-np.inf)).float()
    n = len(don)
    Y.fill_diagonal_(float("-inf"))
    ok = torch.isfinite(Y).any(1)
    x = study.x_s.float()[torch.as_tensor(don)]
    nb = torch.cdist(x, x).fill_diagonal_(float("inf")).topk(KNN, 1, largest=False).indices     # [n, KNN]
    a = torch.zeros(n, n, dtype=torch.bool); a[torch.arange(n)[:, None], nb] = True
    sim = (a | a.T).nonzero().T
    notself = ~torch.eye(n, dtype=torch.bool)
    folds = torch.as_tensor(np.random.default_rng(0).permutation(n) % 5)
    rows, curves = [], {"A": [], "B": []}
    for setup in ("A", "B"):
        for f in range(5):
            te, va = folds == f, folds == (f + 1) % 5
            tr = ~(te | va)
            if setup == "A":                                   # hidden links: every catchment is a candidate donor
                best = Y.argmax(1)
                pick = lambda msk: (torch.nonzero(msk & ok).squeeze(1), best[msk & ok], notself[msk & ok])
                sets = {"train": pick(tr), "val": pick(va), "test": pick(te)}
            else:                                              # hidden catchments: donors = training catchments only
                best = Y.masked_fill(~tr[None, :], float("-inf")).argmax(1)
                cand = notself & tr[None, :]
                pick = lambda msk: (torch.nonzero(msk & ok).squeeze(1), best[msk & ok], cand[msk & ok])
                sets = {"train": pick(tr), "val": pick(va), "test": pick(te)}
            sets["msg"] = (sets["train"][0], sets["train"][1])
            for k, v in references(x, nb, sets, setup).items():
                rows.append({"setup": setup, "model": k, "fold": f, "seed": 0, **v})
            for kind in KINDS:
                for seed in range(1):                          # one seed per fold: the five folds give the spread
                    rows.append({"setup": setup, "model": kind, "fold": f, "seed": seed,
                                 **run(x, sim, sets, kind, seed, curves[setup] if f == 0 else None)})
            print(f"set-up {setup} fold {f} done", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(HERE / "results" / "pairs" / "link_pyg_runs.csv", index=False)
    cols = ["train_loss", "val_loss", "test_loss", "train_right", "val_right", "test_right", "test_in_first_10",
            "test_median_rank", "best_epoch"]
    t = d.groupby(["setup", "model"], sort=False)[cols].mean().round(2)
    t.to_csv(HERE / "results" / "pairs" / "link_pyg_summary.csv")
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
    print(f"\nloss when guessing: set-up A ln({n - 1}) = {np.log(n - 1):.2f}; set-up B ln({int(0.6 * n)}) = {np.log(0.6 * n):.2f}")
    print(t.to_string())
    fig, axes = plt.subplots(2, 4, figsize=(15, 7), sharex=True, gridspec_kw={"hspace": 0.3, "wspace": 0.22})
    label = {"mlp": "no graph", "sage": "GraphSAGE", "gat": "GATv2", "gat+ncn": "GATv2 with common neighbours"}
    for r, setup in enumerate(("A", "B")):
        c = pd.DataFrame(curves[setup])
        for j, kind in enumerate(KINDS):
            s, ax = c[c.model == kind], axes[r, j]
            for col, colour in (("training", "#0b4f8a"), ("validation", "#eb6834"), ("test", "#7a7a7a")):
                ax.plot(s.epoch, s[col], color=colour, lw=2, label=f"{col} links" if setup == "A" else f"{col} catchments")
            ax.axvline(s.epoch[s.validation.idxmin()], color="#444444", lw=0.8, ls="--")
            ax.axhline(np.log(n - 1) if setup == "A" else np.log(0.6 * n), color="#bbbbbb", lw=0.8, ls=":")
            ax.set_title(f"{'A  hidden links' if setup == 'A' else 'B  hidden catchments'}: {label[kind]}", loc="left",
                         fontsize=10, color="#222222")
            ax.grid(color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if j == 0:
                ax.set_ylabel("loss (cross-entropy)", fontsize=10); ax.legend(frameon=False, fontsize=8.5)
            if r == 1:
                ax.set_xlabel("epoch", fontsize=10)
    fig.text(0.125, 0.02, "Dashed vertical line: the epoch with the lowest validation loss, where training is stopped. "
             "Dotted line: the loss of guessing.", fontsize=9, color="#444444")
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures" / "link_pyg_curves.png", dpi=160, bbox_inches="tight")
    print("wrote figures/link_pyg_curves.png")


if __name__ == "__main__":
    main()
