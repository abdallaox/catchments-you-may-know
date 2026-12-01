"""Train and evaluate the streamflow GAT (graphhbv.gatq): no HBV, no LSTM, 365-day windows like the LSTM.

  python scripts/training/train_gatq.py --layers 2 --seed 0      # run gatq_l2_s0: fully connected GATv2, 2 layers
  python scripts/training/train_gatq.py --layers 0 --seed 0      # run gatq_l0_s0: same model without the graph
  python scripts/training/train_gatq.py --layers 2 --smoke

Same node split as the graph experiment: loss on the 482 loss nodes (NSE*), early stopping on the 54 validation
nodes (median NSE, validation period 2009-2015), test 1998-2008 for every node, labelled trained / validation node /
held-out. Training as the companion benchmark's LSTM (study.yml `training`): every training day is a target, 365-day input,
Adam with lr 1e-3 -> 5e-4 (epoch 20) -> 1e-4 (25), 30 epochs, patience 5, gradient clip 1. A batch is `days` whole
days (all 669 nodes each). No flow enters the graph, so the 187 other nodes need no hiding.
Outputs: log.csv, best.pt, metrics_test.csv, summary_test.json, sim_test.parquet and, with layers > 0,
attention_layer*.npz (attention averaged over the test days and heads; nodes and donors = all catchments) and
top_donors.csv (self excluded).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gbhydro.dataset import Study
from gbhydro.loss import EPS
from gbhydro.metrics import all_metrics
from gbhydro.study import DEVICE, RUN_DIR, STUDY
from graphhbv.gatq import GATQ
from graphhbv.split import node_split


def windows(st, days: torch.Tensor) -> torch.Tensor:
    L = st.seq_length
    idx = days[:, None] + torch.arange(-L + 1, 1, device=days.device)[None]      # [B, L]
    return st.x_d[:, idx].permute(1, 0, 2, 3)                                    # [B, N, L, F]


@torch.no_grad()
def simulate(st, model, period, days_per_batch=16, attention=False):
    """Simulated flow [N, T_period] for every node; mean attention per layer [N, N] if asked."""
    model.eval()
    t0, t1 = st.periods[period]
    t0 = max(t0, st.seq_length - 1)
    days = torch.arange(t0, t1 + 1, device=st.device)
    qs, att_sum = [], None
    for i in range(0, len(days), days_per_batch):
        d = days[i:i + days_per_batch]
        if attention and len(model.gat):
            q, atts = model(windows(st, d), st.x_s, True)
            a = [x.mean(1).sum(0) for x in atts]                                 # sum over days of the head mean
            att_sum = a if att_sum is None else [s + x for s, x in zip(att_sum, a)]
        else:
            q = model(windows(st, d), st.x_s)
        qs.append(q.T)
    q = torch.cat(qs, 1).cpu().numpy()
    att = [(s / len(days)).cpu().numpy() for s in att_sum] if att_sum is not None else []
    return q, t0, t1, att


def metrics(st, q, t0, t1, rows):
    obs = st.target[:, t0:t1 + 1].cpu().numpy()
    out = {}
    for r in rows:
        ok = np.isfinite(obs[r])
        if ok.sum() > 1:
            out[st.basins[r]] = all_metrics(q[r, ok], obs[r, ok])
    return pd.DataFrame(out).T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--days", type=int, default=8, help="days (whole graphs) per batch")
    ap.add_argument("--name", default=None)
    ap.add_argument("--self_only", action="store_true", help="control: same layers, attention on self only (no edges)")
    ap.add_argument("--patience", type=int, default=None, help="early stopping patience (default study.yml, 5)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default=DEVICE)
    a = ap.parse_args()
    cfg = STUDY["training"]
    name = a.name or f"gatq_l{a.layers}{'_self' if a.self_only else ''}{f'_p{a.patience}' if a.patience else ''}_s{a.seed}"
    if a.smoke:
        name = "smoke_" + name
    run = Path(RUN_DIR) / name
    run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    st = Study(device=a.device)
    split = node_split(st)
    loss_rows = torch.as_tensor(split["loss"], device=st.device)
    (run / "split.json").write_text(json.dumps({k: st.basins[v].tolist() for k, v in split.items()}))
    model = GATQ(st.x_d.shape[-1], st.x_s.shape[-1], st.seq_length, layers=a.layers, self_only=a.self_only).to(st.device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    print(f"run {name}: {sum(p.numel() for p in model.parameters()):,} weights, layers {a.layers}, device {a.device}")

    t0, t1 = st.periods["train"]
    days = np.arange(max(t0, st.seq_length - 1), t1 + 1)
    y_all = st.target[loss_rows]                                                 # [K, T]
    has = torch.isfinite(y_all[:, days]).any(0).cpu().numpy()
    days = days[has]
    w = 1.0 / (torch.nan_to_num(st.q_std[loss_rows], nan=1.0) + EPS) ** 2        # NSE* weights [K]
    sched = {int(k): float(v) for k, v in cfg["learning_rate"].items()}
    best, best_ep, since, log = -np.inf, 0, 0, []
    epochs = 2 if a.smoke else int(cfg["epochs"])
    for ep in range(1, epochs + 1):
        for g in opt.param_groups:
            g["lr"] = sched[max(k for k in sched if k <= ep - 1)]
        model.train()
        rng = np.random.default_rng(a.seed * 1000 + ep)
        order = rng.permutation(days)
        tic, tot, n = time.time(), 0.0, 0
        for i in range(0, len(order), a.days):
            if a.smoke and n >= 20:
                break
            d = torch.as_tensor(order[i:i + a.days], device=st.device)
            q = model(windows(st, d), st.x_s)[:, loss_rows]                      # [B, K]
            y = y_all[:, d].T
            m = torch.isfinite(y)
            if not m.any():
                continue
            err = (q - torch.where(m, y, torch.zeros_like(y))) ** 2 * w[None]
            loss = err[m].mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_gradient_norm"])
            opt.step()
            tot, n = tot + loss.item(), n + 1
        qv, v0, v1, _ = simulate(st, model, "validation")
        mv = metrics(st, qv, v0, v1, split["val"])
        val = float(mv["NSE"].median())
        star = val > best
        if star:
            best, best_ep, since = val, ep, 0
            torch.save(model.state_dict(), run / "best.pt")
        else:
            since += 1
        log.append({"epoch": ep, "loss": tot / max(n, 1), "val_NSE": val, "val_KGE": float(mv["KGE"].median()),
                    "seconds": time.time() - tic})
        print(f"epoch {ep:2d}  loss {tot / max(n, 1):.4f}  val NSE {val:.3f}  KGE {mv['KGE'].median():.3f}  "
              f"({time.time() - tic:.0f}s){'  *' if star else ''}", flush=True)
        pd.DataFrame(log).to_csv(run / "log.csv", index=False)
        if since >= (a.patience or cfg["early_stopping_patience"]):
            print(f"early stop: best {best:.3f} @ {best_ep}")
            break

    model.load_state_dict(torch.load(run / "best.pt", map_location=st.device))
    q, s0, s1, att = simulate(st, model, "test", attention=True)
    rows = np.arange(len(st.basins))
    m = metrics(st, q, s0, s1, rows)
    b = st.basins
    label = {**{x: "held-out" for x in b[split["ungauged"]]}, **{x: "validation node" for x in b[split["val"]]},
             **{x: "trained" for x in b[split["loss"]]}}
    m["set"] = [label[x] for x in m.index]
    m.index.name = "basin"
    m.to_csv(run / "metrics_test.csv")
    summ = m.groupby("set")[["NSE", "KGE"]].median().round(3)
    print(f"test 1998-2008, best epoch {best_ep}:\n{summ.to_string()}")
    (run / "summary_test.json").write_text(json.dumps(
        {"best_epoch": best_ep, **{f"{s}_{k}": float(v) for s, r in summ.iterrows() for k, v in r.items()}}, indent=1))
    obs = st.target[:, s0:s1 + 1].cpu().numpy()
    bi, ti = np.nonzero(np.isfinite(obs))
    pd.DataFrame({"basin": b[bi], "date": st.dates[ti + s0], "sim": q[bi, ti], "obs": obs[bi, ti]}
                 ).to_parquet(run / "sim_test.parquet", index=False)
    for i, w_ in enumerate(att if not a.self_only else []):
        np.savez_compressed(run / f"attention_layer{i + 1}.npz", weights=w_, nodes=b, donors=b)
    if att and not a.self_only:
        w_ = att[-1].copy()
        np.fill_diagonal(w_, 0.0)
        top = np.argsort(-w_, 1)[:, :5]
        pd.DataFrame({"basin": b, "self_weight": np.diag(att[-1]).round(4),
                      **{f"donor{j + 1}": b[top[:, j]] for j in range(5)},
                      **{f"weight{j + 1}": w_[np.arange(len(w_)), top[:, j]].round(4) for j in range(5)}}
                     ).to_csv(run / "top_donors.csv", index=False)


if __name__ == "__main__":
    main()
