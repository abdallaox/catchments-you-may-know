"""Train and evaluate one run of the graph experiment (always continuous training, as the RPL-HBV of the paper).

  python scripts/training/train_graph.py --model graph --seed 0        # run graph_s0: attention over catchments -> HBV
  python scripts/training/train_graph.py --model mlp --seed 0          # run mlp_s0: the RPL-HBV on the same node split
  python scripts/training/train_graph.py --model graph --seed 0 --smoke

Settings are the companion benchmark's `training` + `training_continuous` (drift penalty off, as the RPL-HBV paper runs).
Differences from the paper runs: the loss uses the 482 loss nodes, not all 536 training catchments, and early
stopping reads the 54 hidden validation nodes (validation period), not 100 training catchments.
Outputs per run: log.csv, best.pt, metrics_test.csv (set = trained / validation node / held-out),
parameters_test.csv, and for the graph model attention_layer*.npz (donor weights of every node).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gbhydro.dataset import Study
from gbhydro.loss import EPS
from gbhydro.metrics import all_metrics
from gbhydro.models.hbv import PARAMS
from gbhydro.models import build
from gbhydro.study import DEVICE, RUN_DIR, STUDY
from gbhydro.train import Trainer
from graphhbv.model import DonorHBV, GraphHBV
from graphhbv.split import apply_split, node_split


class GraphTrainer(Trainer):
    """The shared trainer, with early stopping on the hidden validation nodes and three-way labels in the results."""

    def __init__(self, study, model, run_dir, cfg, **kw):
        super().__init__(study, model, run_dir, cfg, **kw)
        self.val_rows = study.sets["val_nodes"]

    def _save(self, name):
        """cfg min_epoch: no best.pt before that epoch (validation on 54 nodes is noisy and can peak by chance in the
        first epochs, before the per-catchment parameters have settled); the best score is reset so later epochs count."""
        if name == "best.pt" and self.epoch < int(self.cfg.get("min_epoch", 0)):
            self.best, self.best_epoch = -np.inf, 0
            return
        super()._save(name)

    def _epoch_continuous(self):
        if hasattr(self.model, "resample_hidden"):                  # donor model: new hidden donors every epoch
            self.model.resample_hidden(self.seed * 1000 + self.epoch)
        if float(self.cfg.get("hidden_weight", 1.0)) == 1.0 and getattr(self.model, "p_lstm", None) is None:
            yield from super()._epoch_continuous()
        else:
            yield from self._epoch_weighted(float(self.cfg.get("hidden_weight", 1.0)))

    def _epoch_weighted(self, hw: float):
        """The shared continuous epoch (gbhydro Trainer._epoch_continuous, drift penalty off), with the squared errors
        of the hidden donors weighted hw times those of the visible donors; normalised by the summed weights, so
        hw = 1 is the plain loss. Gives the flow of catchments predicted from their donors more say in the donors'
        parameters (pushes each donor towards a set that also works for the catchments that borrow from it)."""
        cfg, st, m = self.cfg, self.study, self.model
        rows = st.sets["train"]
        t0, t1 = st.periods["train"]
        first_target = max(t0, st.seq_length - 1)
        chunk, nb = int(cfg.get("chunk_days", 365)), int(cfg.get("batch_basins", 32))
        rng = np.random.default_rng(self.seed * 1000 + self.epoch)
        table, n_steps = {}, 0
        for c0 in range(t0, t1 + 1, chunk):
            c1 = min(c0 + chunk, t1 + 1)
            order = rng.permutation(len(rows))
            for j in range(0, len(order), nb):
                idx = order[j:j + nb]
                r = torch.as_tensor(rows[idx], device=st.device)
                batch = {"x_d": st.x_d[r, c0:c1], "x_s": st.x_s[r], "p": st._raw["precipitation"][r, c0:c1],
                         "t": st._raw["temperature"][r, c0:c1], "pet": st._raw["pet"][r, c0:c1], "rows": r}
                state = {k: v[idx] for k, v in table.items()} if table else None
                if hasattr(m, "set_window"):                    # day-by-day weather LSTM: the chunk being simulated
                    m.set_window(c0, c1, c0 == t0)
                out = m(batch, state)
                for k, v in out["state"].items():
                    if k not in table:
                        table[k] = torch.zeros((len(rows),) + v.shape[1:], device=st.device, dtype=v.dtype)
                    table[k][idx] = v.detach()
                q = out["q_routed"]
                y = st.target[r, c0:c1]
                mask = torch.isfinite(y) & torch.isfinite(st.q_std[r])[:, None]
                mask[:, :max(0, first_target - c0)] = False
                if not mask.any():
                    continue
                y = torch.where(mask, y, torch.zeros_like(y))
                std = torch.nan_to_num(st.q_std[r], nan=1.0)[:, None].expand_as(y)
                hidden = m.hidden_now[m.donor_pos[r].clamp(min=0)] & (m.donor_pos[r] >= 0)
                w = torch.where(hidden, hw, 1.0)[:, None].expand_as(y)[mask]
                loss = (w * ((q - y) ** 2 / (std + EPS) ** 2)[mask]).sum() / w.sum()
                yield loss
                n_steps += 1
                if self.max_batches and n_steps >= self.max_batches:
                    return

    def evaluate_as_ungauged(self, period="test"):
        """Donor model only: every gauged catchment simulated with the mix of the other donors' parameters
        (leave-one-out style regionalisation score on the 482 gauged catchments)."""
        self.model.force_mix = True
        try:
            df = self.simulate(self.study.sets["train"], period)
        finally:
            self.model.force_mix = False
        m = df.groupby("basin").apply(lambda g: pd.Series(all_metrics(g["sim"].to_numpy(), g["obs"].to_numpy())),
                                      include_groups=False)
        m.to_csv(self.run_dir / f"metrics_{period}_trained_as_ungauged.csv")
        self.log(f"{period}, trained catchments from their donors only: median NSE {m['NSE'].median():.3f}  "
                 f"KGE {m['KGE'].median():.3f}")
        return m

    def evaluate(self, basin_set="all", period="test", tag=None):
        m = super().evaluate(basin_set, period, tag)
        b = self.study.basins
        label = {**{x: "held-out" for x in b[self.study.sets["spatial_test"]]},
                 **{x: "validation node" for x in b[self.study.sets["val_nodes"]]},
                 **{x: "trained" for x in b[self.study.sets["train"]]}}
        m["set"] = [label[x] for x in m.index]
        tag = tag or period
        m.to_csv(self.run_dir / f"metrics_{tag}.csv")
        summary = m.groupby("set")[["NSE", "KGE"]].median().round(3)
        self.log(f"{tag} by node type:\n{summary.to_string()}")
        (self.run_dir / f"summary_{tag}.json").write_text(json.dumps(
            {"best_epoch": self.best_epoch, **{f"{s}_{k}": float(v) for s, r in summary.iterrows() for k, v in r.items()}},
            indent=1))
        return m


def coordinates(study) -> np.ndarray:
    """Gauge easting and northing (km, British National Grid) of every node, in study.basins order. Read from
    config/gauge_coordinates.csv (copied from CAMELS_GB_topographic_attributes.csv; the raw files are not on the
    cluster)."""
    a = pd.read_csv(Path(__file__).resolve().parents[2] / "config" / "gauge_coordinates.csv",
                    index_col="gauge_id").loc[study.basins]
    return a[["gauge_easting", "gauge_northing"]].to_numpy(float) / 1000.0


def knn_blocked(study, donors: np.ndarray, k: int) -> torch.Tensor:
    """[N, K] True where donor j is not among node i's k nearest gauged donors (by gauge distance, self excluded)."""
    xy = coordinates(study)
    d = np.linalg.norm(xy[:, None] - xy[donors][None], axis=-1)           # [N, K] km
    d[donors, np.arange(len(donors))] = np.inf
    near = np.argsort(d, 1)[:, :k]
    blocked = np.ones_like(d, dtype=bool)
    np.put_along_axis(blocked, near, False, 1)
    return torch.from_numpy(blocked)


def save_attention(model, study, run_dir: Path):
    donors = (model.donors if hasattr(model, "donors") else model.pnet.donors).cpu().numpy()   # DonorHBV vs GraphHBV
    for i, w in enumerate(model.attention()):
        np.savez_compressed(run_dir / f"attention_layer{i + 1}.npz", weights=w.cpu().numpy(),
                            nodes=study.basins, donors=study.basins[donors])
    att = model.attention()
    heads = list(getattr(model, "GROUPS", {})) if getattr(model, "heads", 1) > 1 else []
    # graph / gat: last layer only; donor model with groups: one file per process group
    for tag, w in ([(f"_{h}", a) for h, a in zip(heads, att)] if heads else [("", att[-1])]):
        w = w.cpu().numpy()
        top = np.argsort(-w, 1)[:, :5]
        pd.DataFrame({"basin": study.basins,
                      **{f"donor{j + 1}": study.basins[donors[top[:, j]]] for j in range(5)},
                      **{f"weight{j + 1}": w[np.arange(len(w)), top[:, j]].round(4) for j in range(5)}}
                     ).to_csv(run_dir / f"top_donors{tag}.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["graph", "gat", "donor", "mlp"])
    ap.add_argument("--knn", type=int, default=0, help="restrict each node to its K nearest gauged donors (0 = fully connected)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split_seed", type=int, default=0, help="node split: 0 = companion benchmark held-out set, s > 0 = another random 133")
    ap.add_argument("--name", default=None)
    ap.add_argument("--cfg", default=None, help="JSON overrides on the training config")
    ap.add_argument("--kw", default="{}", help='model kwargs as JSON, e.g. \'{"layers": 1}\'')
    ap.add_argument("--eval_only", action="store_true", help="skip training; evaluate best.pt of an existing run")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default=DEVICE)
    a = ap.parse_args()

    kw = json.loads(a.kw)
    name = a.name or (f"{a.model}{f'_knn{a.knn}' if a.knn else ''}"
                      f"{'_' + '_'.join(f'{k}{v}' for k, v in kw.items()) if kw else ''}"
                      f"{f'_sp{a.split_seed}' if a.split_seed else ''}_s{a.seed}")
    cfg = {**STUDY["training"], **STUDY["training_continuous"]}
    if a.cfg:
        cfg.update(json.loads(a.cfg))
    if a.smoke:
        cfg.update(epochs=2)
        name = f"smoke_{name}"
    study = Study(device=a.device)
    split = node_split(study, seed=a.split_seed)
    apply_split(study, split)
    print(f"run {name}  device {a.device}  model {a.model} {kw}  nodes: {len(split['loss'])} loss, "
          f"{len(split['val'])} validation, {len(split['ungauged'])} ungauged")
    torch.manual_seed(a.seed)
    if a.model in ("graph", "gat"):
        blocked = knn_blocked(study, split["loss"], a.knn) if a.knn else None
        model = GraphHBV(study.x_s, split["loss"], net="attn" if a.model == "graph" else "gat", blocked=blocked,
                         compile_step=study.device.type == "cuda", **kw)
        model.kw = {**kw, "net": "attn" if a.model == "graph" else "gat", "knn": a.knn}
    elif a.model == "donor":
        blocked = knn_blocked(study, split["loss"], a.knn) if a.knn else None
        mkw = dict(kw)
        fy = int(mkw.pop("forcing_years", 0))          # profile also reads the last fy years of training-period forcing
        if fy:
            t1 = study.periods["train"][1]
            mkw["f_all"] = study.x_d[:, t1 - 365 * fy + 1:t1 + 1]
        if mkw.pop("signatures", False):                 # DIAGNOSTIC, a cheat: flow signatures of every node in the profile
            from gbhydro.data import load_attributes
            sg = load_attributes(["hydrologic"]).reindex([int(v) for v in study.basins]).select_dtypes("number").to_numpy(np.float32)
            ref = sg[split["loss"]]                      # standardised with the gauged catchments only
            mkw["x_extra"] = torch.as_tensor(np.nan_to_num((sg - np.nanmean(ref, 0)) / (np.nanstd(ref, 0) + 1e-9), nan=0.0),
                                             device=study.device)
        if mkw.pop("forcing_lstm", False):               # profile from an LSTM reading forcing + attributes day by day
            mkw["f_seq"] = study.x_d
        model = DonorHBV(study.x_s, split["loss"], blocked=blocked, compile_step=study.device.type == "cuda", **mkw)
        model.kw = kw
    else:
        model = build("hbv", study, **kw)
    print(f"{sum(p.numel() for p in model.parameters()):,} weights")
    run_dir = Path(RUN_DIR) / name
    tr = GraphTrainer(study, model, run_dir, cfg, seed=a.seed, max_batches=20 if a.smoke else None)
    (run_dir / "split.json").write_text(json.dumps({k: study.basins[v].tolist() for k, v in split.items()}))
    if not a.eval_only:
        tr.fit()
    tr.evaluate("all", "test")
    if a.model in ("graph", "gat", "donor"):
        save_attention(model, study, run_dir)
    if a.model == "donor":
        tr.evaluate_as_ungauged("test")
        if getattr(model, "pnet", None) is not None:              # blend: the learned share of the attribute network
            lam = dict(zip(model.GROUPS, model.lambdas().tolist()))
            (run_dir / "blend_lambda.json").write_text(json.dumps(lam, indent=1))
            print(f"lambda (share from attributes): {lam}")
        pd.DataFrame(model.mixed_parameters().cpu().numpy(), index=study.basins, columns=PARAMS
                     ).rename_axis("basin").to_csv(run_dir / "parameters_from_donors.csv")


if __name__ == "__main__":
    main()
