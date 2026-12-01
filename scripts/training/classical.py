"""Classical regionalisation baselines with the LC-HBV parameters, after Ougahi and Rowan (2026, Sci. Rep. 16:19982).

Donor pool: the 482 loss nodes of the graph experiment (the same catchments the graph models listen to).
Targets:    the 54 validation nodes and the 133 ungauged catchments; scored on the test period 1998-2008 from one
            continuous run over the record, with the same HBV core and metrics as every other model.
Donor parameters: LC-HBV, per catchment the restart (of 5) with the highest train-period NSE
            (Ougahi and Rowan keep the best of 10 SCE-UA runs).

Methods (distance = Euclidean on the 33 standardised attributes, 'attr', or between gauges in km, 'space'):
  knn1     nearest donor, whole parameter set (k = 1)
  wap3     inverse-distance-weighted mean of the 3 nearest donors' parameters (weights sum to 1)
  svr      one RBF support vector regression per parameter, attributes -> parameter in unit space [0, 1]
           (scikit-learn defaults C = 1, epsilon = 0.1, gamma = 'scale', as the paper; unit space so that epsilon
           means the same for every parameter)
  mean     unweighted mean of all donors' parameters (a floor)
  *_cl     the same with donors restricted to the target's cluster: k-means (k = 6, seed 0) on the standardised
           attributes of all 669 catchments (the paper clusters UMAP coordinates of 15 attributes; no UMAP here)
  local    the target's own LC-HBV parameters (gauged reference, not a regionalisation)
Differences from the paper: fixed donor/target split instead of leave-one-out; our 33 attributes, not 15; no UMAP.

Outputs in results/classical/: metrics_test.csv (method, basin, set, all metrics), summary_test.csv
(median NSE and KGE by method and set), donors.csv (knn and wap donors and weights per target), parameters.csv.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.svm import SVR

from gbhydro.data import ROOT
from gbhydro.dataset import Study
from gbhydro.metrics import all_metrics
from gbhydro.models.hbv import PARAMS, RANGES, LocalHBV
from gbhydro.study import DEVICE, RUN_DIR
from graphhbv.split import node_split

HERE = Path(__file__).resolve().parents[2]
LO = np.array([RANGES[p][0] for p in PARAMS])
HI = np.array([RANGES[p][1] for p in PARAMS])
N_CLUSTERS = 6


def lc_parameters(basins) -> np.ndarray:
    """LC-HBV parameters [n_basins, 14], best restart per catchment by train NSE."""
    pars, nse = [], []
    for r in range(5):
        d = ROOT / "results" / f"hbv_local_r{r}"
        pars.append(pd.read_csv(d / "parameters_test.csv", index_col="basin").loc[basins, PARAMS].to_numpy())
        nse.append(pd.read_csv(d / "calibration.csv", index_col="basin").loc[basins, "train_NSE"].to_numpy())
    best = np.nanargmax(np.nan_to_num(np.stack(nse), nan=-np.inf), 0)
    return np.stack(pars)[best, np.arange(len(basins))]


def coordinates(basins) -> np.ndarray:
    a = pd.read_csv(HERE / "config" / "gauge_coordinates.csv", index_col="gauge_id").loc[basins]
    return a[["gauge_easting", "gauge_northing"]].to_numpy(float) / 1000.0


def nearest(feat, targets, donors, k):
    """Indices into `donors` of the k nearest per target, and their distances."""
    d = np.linalg.norm(feat[targets][:, None] - feat[donors][None], axis=-1)
    idx = np.argsort(d, 1)[:, :k]
    return idx, np.take_along_axis(d, idx, 1)


def regionalise(theta, feat, targets, donors, method, k, pools=None):
    """Parameters [len(targets), 14] for one distance-based method; pools: per-target donor subset (clusters)."""
    out, rec = np.empty((len(targets), len(PARAMS))), []
    for i, t in enumerate(targets):
        pool = donors if pools is None else pools[i]
        idx, dist = nearest(feat, np.array([t]), pool, k)
        idx, dist = idx[0], dist[0]
        if method == "knn":
            w = np.zeros(k); w[0] = 1.0
        else:                                                   # inverse distance weights, normalised
            w = 1.0 / np.maximum(dist, 1e-6); w /= w.sum()
        out[i] = (w[:, None] * theta[pool[idx]]).sum(0)
        rec.append((pool[idx], w))
    return out, rec


def svr(theta, x, targets, donors, pools=None):
    u = (theta - LO) / (HI - LO)
    out = np.empty((len(targets), len(PARAMS)))
    groups = {None: np.arange(len(targets))} if pools is None else {}
    if pools is not None:                                       # one fit per cluster
        for i, p in enumerate(pools):
            groups.setdefault(tuple(p), []).append(i)
    for pool, idx in groups.items():
        pool = donors if pool is None else np.array(pool)
        idx = np.array(idx)
        for j in range(len(PARAMS)):
            m = SVR(kernel="rbf", C=1.0, epsilon=0.1, gamma="scale").fit(x[pool], u[pool, j])
            out[idx, j] = np.clip(m.predict(x[targets[idx]]), 0.0, 1.0)
    return LO + (HI - LO) * out


@torch.no_grad()
def simulate(study, rows, theta, batch=1024):
    """Continuous HBV runs over the record for (target row, parameter set) pairs -> q [n, T]."""
    model = LocalHBV(len(rows)).to(study.device)
    model.u.data = torch.as_tensor((theta - LO) / (HI - LO), dtype=torch.float32, device=study.device)
    qs = []
    for i in range(0, len(rows), batch):
        r = torch.as_tensor(rows[i:i + batch], device=study.device)
        b = {"p": study._raw["precipitation"][r], "t": study._raw["temperature"][r], "pet": study._raw["pet"][r],
             "rows": torch.arange(i, i + len(r), device=study.device)}
        qs.append(model(b)["q_routed"].cpu().numpy())
    return np.concatenate(qs)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--split_seed", type=int, default=0)
    a = ap.parse_args()
    study = Study(device=DEVICE)
    split = node_split(study, seed=a.split_seed)
    donors, b = split["loss"], study.basins
    targets = np.concatenate([split["val"], split["ungauged"]])
    label = {**{x: "validation node" for x in b[split["val"]]}, **{x: "held-out" for x in b[split["ungauged"]]}}
    theta = lc_parameters(b)
    x = study.x_s.cpu().numpy()
    feats = {"attr": x, "space": coordinates(b)}
    cluster = KMeans(N_CLUSTERS, n_init=10, random_state=0).fit_predict(x)
    pools = [donors[cluster[donors] == cluster[t]] for t in targets]
    print(f"donors {len(donors)}, targets {len(targets)}; cluster sizes {np.bincount(cluster).tolist()}, "
          f"smallest donor pool {min(len(p) for p in pools)}")

    methods, donor_rows = {}, []
    for space, f in feats.items():
        for name, k in (("knn", 1), ("wap", 3)):
            for cl in (False, True):
                key = f"{name}{k}_{space}{'_cl' if cl else ''}"
                methods[key], rec = regionalise(theta, f, targets, donors, name, k, pools if cl else None)
                for t, (d, w) in zip(targets, rec):
                    donor_rows.append({"method": key, "basin": b[t], **{f"donor{j + 1}": b[d[j]] for j in range(k)},
                                       **{f"weight{j + 1}": round(float(w[j]), 4) for j in range(k)}})
    methods["svr"] = svr(theta, x, targets, donors)
    methods["svr_cl"] = svr(theta, x, targets, donors, pools)
    methods["mean"] = np.repeat(theta[donors].mean(0, keepdims=True), len(targets), 0)
    methods["local"] = theta[targets]

    names = list(methods)
    rows = np.tile(targets, len(names))
    q = simulate(study, rows, np.concatenate([methods[m] for m in names]))
    obs = study.target[torch.as_tensor(targets, device=study.device)].cpu().numpy()
    t0, t1 = study.periods["test"]
    recs = []
    for i, m in enumerate(names):
        for j, t in enumerate(targets):
            o, s = obs[j, t0:t1 + 1], q[i * len(targets) + j, t0:t1 + 1]
            ok = np.isfinite(o)
            if ok.sum() < 2:
                continue
            recs.append({"method": m, "basin": b[t], "set": label[b[t]], **all_metrics(s[ok], o[ok])})
    out = Path(RUN_DIR) / ("classical" + (f"_sp{a.split_seed}" if a.split_seed else ""))
    out.mkdir(parents=True, exist_ok=True)
    met = pd.DataFrame(recs)
    met.to_csv(out / "metrics_test.csv", index=False)
    summ = met.groupby(["method", "set"])[["NSE", "KGE"]].median().round(3).unstack("set")
    summ.to_csv(out / "summary_test.csv")
    pd.DataFrame(donor_rows).to_csv(out / "donors.csv", index=False)
    pd.concat([pd.DataFrame(methods[m], columns=PARAMS).assign(method=m, basin=b[targets]) for m in names]
              ).to_csv(out / "parameters.csv", index=False)
    (out / "clusters.json").write_text(json.dumps({int(k): int(v) for k, v in zip(b, cluster)}))
    print(summ.sort_values(("NSE", "held-out"), ascending=False).to_string())


if __name__ == "__main__":
    main()
