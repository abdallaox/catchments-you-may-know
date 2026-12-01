"""Sanity check of the HBV stores of CYMK-HBV: do the internal states make sense, also where the
parameters are borrowed?

Every catchment is run once, continuously over the whole record, with the parameters it has in CYMK-HBV (seed 0:
its own set for a donor, the donor mix for the validation and ungauged catchments; parameters_test.csv of the run)
and with its LC-HBV parameters (calibrated on its own flow) as the reference.

  figure   the four ungauged map catchments (fig_donor_maps.py a-d): flow, snow, soil moisture, upper and lower zone
           over three years of the test period, CYMK-HBV against LC-HBV
  table    per catchment: test NSE of both, store limits (no negative store, soil moisture below FC), drift of the
           lower zone, daily correlation of every store between CYMK-HBV and LC-HBV (test period), and the realism
           scores of the companion benchmark against ERA5-Land (soil-moisture anomaly correlation, snow correlation)

  python scripts/figures/fig_stores.py [--run donor_s0]   # -> figures/stores_examples.png,
                                                  #    results/analysis/stores_check.csv
"""
import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import xarray as xr

for _d in ("training", "evaluation", "supplement", "figures"):          # scripts import helpers from each other
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / _d))
from classical import HI, LO, lc_parameters  # noqa: E402
from gbhydro.dataset import Study  # noqa: E402
from gbhydro.models.hbv import PARAMS, STORES, LocalHBV  # noqa: E402
from gbhydro.study import DEVICE  # noqa: E402
from graphhbv.split import node_split  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RUNS = Path(os.environ.get("GBHYDRO_RUN_DIR", Path(__file__).resolve().parents[2] / "results"))

INK, MUTED, OBS = "#222222", "#555555", "#9a9a9a"
CYMK, LC = "#eb6834", "#8e44ad"
PICKS = {12005: "Muick at Invermuick, snowy upland", 31023: "West Glen at Easton Wood, clay and arable",
         63001: "Ystwyth at Pont Llolwyn, wet mid Wales", 42016: "Itchen at Easton, chalk stream"}
START, END = pd.Timestamp("2003-10-01"), pd.Timestamp("2006-09-30")
PANELS = [("snow", "snow, mm"), ("soil_moisture", "soil moisture, mm"), ("upper_storage", "upper zone, mm"),
          ("lower_storage", "lower zone, mm")]


# Helpers from the store-realism analysis of the companion benchmark (camels-gb-benchmark).
LAYERS = {"volumetric_soil_water_layer_1_mean": 7, "volumetric_soil_water_layer_2_mean": 21, "volumetric_soil_water_layer_3_mean": 72}
SPINUP_END = pd.Timestamp("1975-10-01")


def anomalies(x: np.ndarray, dates: pd.DatetimeIndex, half_window: int = 15) -> np.ndarray:
    """x [B, T] minus its day-of-year climatology smoothed over +-half_window days (circular)."""
    doy = dates.dayofyear.values - 1
    clim = np.zeros((x.shape[0], 366)); cnt = np.zeros(366)
    np.add.at(clim.T, doy, np.nan_to_num(x).T); np.add.at(cnt, doy, 1)
    clim = clim / np.maximum(cnt, 1)
    k = np.ones(2 * half_window + 1) / (2 * half_window + 1)
    pad = np.concatenate([clim[:, -half_window:], clim, clim[:, :half_window]], 1)
    smooth = np.stack([np.convolve(r, k, mode="valid") for r in pad])
    return x - smooth[:, doy]


def corr_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a - np.nanmean(a, 1, keepdims=True); b = b - np.nanmean(b, 1, keepdims=True)
    num = np.nansum(a * b, 1); den = np.sqrt(np.nansum(a * a, 1) * np.nansum(b * b, 1))
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


@torch.no_grad()
def simulate(study, theta, batch=256):
    """Continuous run of every catchment with its physical parameters theta [n, 14] -> flow and stores [n, T]."""
    out = {}
    for i in range(0, len(theta), batch):
        r = torch.arange(i, min(i + batch, len(theta)), device=study.device)
        m = LocalHBV(len(r)).to(study.device)
        m.u.data = torch.as_tensor((theta[i:i + batch] - LO) / (HI - LO), dtype=torch.float32, device=study.device)
        res = m({"p": study._raw["precipitation"][r], "t": study._raw["temperature"][r], "pet": study._raw["pet"][r],
                 "rows": torch.arange(len(r), device=study.device)})
        out.setdefault("q", []).append(res["q_routed"].cpu().numpy())
        for k in STORES:
            out.setdefault(k, []).append(res["stores"][k].cpu().numpy())
    out = {k: np.concatenate(v) for k, v in out.items()}
    out["snow"] = out["snowpack"] + out["liquid_water"]
    return out


def nse(sim, obs):
    ok = np.isfinite(obs)
    return np.array([1 - ((s[k] - o[k]) ** 2).sum() / ((o[k] - o[k].mean()) ** 2).sum() if k.sum() > 1 else np.nan
                     for s, o, k in zip(sim, obs, ok)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="donor_s0")
    a = ap.parse_args()
    torch.set_num_threads(4)
    study = Study(device=DEVICE)
    split = node_split(study)
    basins = [int(b) for b in study.basins]
    dates = study.dates
    obs = study.target.cpu().numpy()
    par = {"CYMK-HBV": pd.read_csv(RUNS / a.run / "parameters_test.csv", index_col="basin").loc[basins, PARAMS].to_numpy(),
           "LC-HBV": lc_parameters(basins)}
    sim = {k: simulate(study, v) for k, v in par.items()}
    t0, t1 = study.periods["test"]
    test = np.zeros(len(dates), bool); test[t0:t1 + 1] = True
    full = np.asarray(dates >= SPINUP_END)

    # ---- table
    d = pd.DataFrame(index=pd.Index(basins, name="basin"))
    d["set"] = "donor"
    d.iloc[split["val"], 0] = "validation"; d.iloc[split["ungauged"], 0] = "ungauged"
    era = xr.open_dataset(ROOT / "data/processed/era5land_catchments.nc")
    w = np.array(list(LAYERS.values()), float); w /= w.sum()
    era_soil = sum(wi * era[v].values for v, wi in zip(LAYERS, w))
    era_swe = era["snow_depth_water_equivalent_mean"].values
    wy = np.where(dates.month >= 10, dates.year + 1, dates.year)
    peak = pd.DataFrame(era_swe.T, index=dates).groupby(wy).max().loc[1976:2015].median().values
    d["snowy"] = peak > 10.0
    years = (np.arange(len(dates)) - np.arange(len(dates))[full].mean()) / 365.25
    for name, s in sim.items():
        tag = "cymk" if name == "CYMK-HBV" else "lc"
        d[f"nse_{tag}"] = nse(s["q"][:, test], obs[:, test])
        d[f"min_store_{tag}"] = np.min([s[k].min(1) for k in STORES], 0)
        d[f"soil_over_fc_{tag}"] = (s["soil_moisture"] / par[name][:, [PARAMS.index("FC")]]).max(1)
        y = s["lower_storage"][:, full]
        d[f"lower_trend_mm_yr_{tag}"] = ((y - y.mean(1, keepdims=True)) * years[full]).sum(1) / (years[full] ** 2).sum()
        d[f"lower_mean_mm_{tag}"] = y.mean(1)
        d[f"soil_era5_anom_r_{tag}"] = corr_rows(anomalies(s["soil_moisture"], dates)[:, full], anomalies(era_soil, dates)[:, full])
        d[f"snow_era5_r_{tag}"] = corr_rows(s["snow"][:, full], era_swe[:, full])
    for k, _ in PANELS:
        d[f"r_{k}"] = corr_rows(sim["CYMK-HBV"][k][:, test], sim["LC-HBV"][k][:, test])
    (RUNS / "analysis").mkdir(exist_ok=True)
    d.to_csv(RUNS / "analysis" / "stores_check.csv")
    pd.set_option("display.width", 250)
    print("check against the run:", pd.read_csv(RUNS / a.run / "metrics_test.csv", index_col="basin")
          .reindex(basins)["NSE"].sub(d.nse_cymk.values).abs().max().round(4), "= largest difference in test NSE")
    print("limits, all catchments: lowest store", d.min_store_cymk.min().round(4), "mm; largest soil moisture / FC",
          d.soil_over_fc_cymk.max().round(4))
    cols = ["nse_cymk", "nse_lc", "soil_era5_anom_r_cymk", "soil_era5_anom_r_lc", "lower_trend_mm_yr_cymk",
            "lower_trend_mm_yr_lc"] + [f"r_{k}" for k, _ in PANELS]
    print("medians by set:\n", d.groupby("set")[cols].median().round(3).to_string())
    sn = d[d.snowy]
    print("snowy catchments (ERA5-Land peak > 10 mm):\n", sn.groupby("set")[["snow_era5_r_cymk", "snow_era5_r_lc", "r_snow"]]
          .agg(["median", "count"]).round(3).to_string())
    print("the four examples:\n", d.loc[list(PICKS)].round(3).T.to_string())

    # ---- figure
    win = np.asarray((dates >= START) & (dates <= END)); x = dates[win]
    fig, axes = plt.subplots(len(PANELS) + 1, len(PICKS), figsize=(13.5, 9.2), sharex=True)
    for j, (b, label) in enumerate(PICKS.items()):
        i = basins.index(b)
        ax = axes[0, j]
        ax.plot(x, obs[i, win], color=OBS, lw=1.6, label="observed flow")
        for name, c, lw in (("LC-HBV", LC, 0.9), ("CYMK-HBV", CYMK, 1.0)):
            ax.plot(x, sim[name]["q"][i, win], color=c, lw=lw)
        ax.set_title(f"{'abcd'[j]}  {label}", loc="left", fontsize=9.5, color=INK)
        ax.text(0.99, 0.95, f"test NSE: CYMK-HBV {d.nse_cymk[b]:.2f}, LC-HBV {d.nse_lc[b]:.2f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=8, color=MUTED)
        for r, (k, _) in enumerate(PANELS, 1):
            for name, c, lw in (("LC-HBV", LC, 1.0), ("CYMK-HBV", CYMK, 1.3)):
                axes[r, j].plot(x, sim[name][k][i, win], color=c, lw=lw, label=name if (r, j) == (1, 0) else None)
            if k == "soil_moisture":
                for name, c in (("LC-HBV", LC), ("CYMK-HBV", CYMK)):
                    axes[r, j].axhline(par[name][i, PARAMS.index("FC")], color=c, lw=0.7, ls=":")
        for r in range(len(PANELS) + 1):
            ax = axes[r, j]
            ax.set_ylim(0, None)
            ax.tick_params(labelsize=8, colors=INK)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        axes[-1, j].xaxis.set_major_locator(mdates.YearLocator(month=10)); axes[-1, j].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    for r, lab in enumerate(["flow, mm d$^{-1}$"] + [p[1] for p in PANELS]):
        axes[r, 0].set_ylabel(lab, fontsize=9, color=INK)
    h = [plt.Line2D([], [], color=OBS, lw=1.6), plt.Line2D([], [], color=CYMK, lw=1.3), plt.Line2D([], [], color=LC, lw=1.0),
         plt.Line2D([], [], color=MUTED, lw=0.7, ls=":")]
    fig.legend(h, ["observed flow", "CYMK-HBV (borrowed parameters)", "LC-HBV (calibrated on the catchment's own flow)",
                   "field capacity FC"], loc="upper center", ncol=4, frameon=False, fontsize=9, labelcolor=INK)
    fig.align_ylabels(axes[:, 0])
    fig.tight_layout(rect=(0, 0, 1, 0.965), h_pad=0.5, w_pad=0.8)
    (Path(__file__).resolve().parents[2] / "figures").mkdir(exist_ok=True)
    fig.savefig(Path(__file__).resolve().parents[2] / "figures" / "stores_examples.png", dpi=170)
    print("wrote", Path(__file__).resolve().parents[2] / "figures" / "stores_examples.png")


if __name__ == "__main__":
    main()
