# Catchments you may know: a differentiable, explainable graph-based framework for parameter regionalisation in conceptual hydrological models

[![DOI](https://zenodo.org/badge/github/1479809177.svg)](https://doi.org/10.5281/zenodo.24729374)

Code, results and figures for the paper *Catchments you may know: a differentiable, explainable graph-based
framework for parameter regionalisation in conceptual hydrological models* (in preparation).

Catchments You May Know (CYMK) treats the regionalisation of the parameters of a conceptual hydrological model as a
graph learning problem. The catchments are the nodes of a graph. Every gauged catchment holds its own set of model
parameters and is a donor. Every catchment is connected to all donors, and the weights of these edges are learned
from the streamflow: an ungauged catchment borrows the weighted mean of the parameters of its donors, the
conceptual model runs in every catchment, and the error in the flow is backpropagated through the model to the
weights and to the donors' parameters. Calibration and regionalisation happen in one training.

The paper shows the framework with the HBV model on 669 catchments of CAMELS-GB (CYMK-HBV) and compares it with:

| model | how a catchment gets its 14 HBV parameters | run names |
|---|---|---|
| **CYMK-HBV** | gauged: its own learned set; ungauged: the learned mix of the donors' sets | `donor_s0..4` |
| **RPL-HBV** | regional parameter learning: a network from the catchment attributes | `mlp_s0..4` |
| **LC-HBV** | local calibration on the catchment's own flow (DDS) | `hbv_local_r0..4` |
| **classical regionalisation** | nearest neighbour and WAP3 (attribute or gauge distance), SVR, mean parameters, all with the LC-HBV parameters of the donors | `classical` |

Run names are the folder names under `results/`. Runs with `_sp1` use the second split (another random set of 133
ungauged catchments). In the code CYMK-HBV is the model `donor` and the RPL-HBV is the model `mlp`.

## Repository layout

```
config/            study.yml (periods, inputs, attributes, training settings), the catchment lists, gauge coordinates
src/gbhydro/       data loading, the differentiable HBV, training and metrics (shared with the companion benchmark,
                   https://github.com/abdallaox/camels-gb-benchmark)
src/graphhbv/      CYMK: the graph model (model.py, class DonorHBV), the catchment split (split.py), and the
                   streamflow graph network of Sect. S8 (gatq.py)
scripts/
  data/            1. build the input arrays from CAMELS-GB and ERA5-Land
  training/        2. train CYMK-HBV and the RPL-HBV, calibrate the LC-HBV, run the classical techniques
  evaluation/      3. tables of scores, donor statistics, explainable AI, river relatives, the best possible donor
  supplement/      3b. the extra experiments of Sect. S10 (transfer table, link prediction, flow signatures)
  figures/         4. every figure of the paper and supplement
  tables/          5. the LaTeX tables of the paper and supplement
results/           per run: settings, trained weights (best.pt), test metrics, parameters, donors and their weights;
                   results/analysis/ the summary files behind the tables and figures; results/pairs/ Sect. S10
figures/           the figures as they appear in the paper
paper/tables/      the LaTeX tables as they appear in the paper; paper/figures_tikz/ the schematic (Fig. 1)
cluster/           Slurm job scripts used for training on a GPU cluster
tests/             unit tests (the donor mix, the masks, the catchment split)
```

## Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync                          # creates .venv from uv.lock
uv run python tests/run_tests.py # unit tests (or: uv run pytest)
uv sync --extra links            # only for scripts/supplement/link_pyg.py (PyTorch Geometric)
```

On Linux, PyTorch comes from the CUDA 12.6 index; elsewhere the PyPI build is used. Set `GBHYDRO_DEVICE=cuda:0` to
train on a GPU (the default is `cpu`).

## Data

The data are not redistributed here. Download them into `data/` (ignored by git):

| data | source | place in |
|---|---|---|
| CAMELS-GB v1 (Coxon et al. 2020) | EIDC, https://doi.org/10.5285/8344e4f3-d2ea-44f5-8afa-86d2987543a9 | `data/camels_gb/` (so that `data/camels_gb/data/CAMELS_GB_*_attributes.csv` exists) |
| ERA5-Land catchment means from Caravan v1.6 (Kratzert et al. 2023) | Zenodo, https://doi.org/10.5281/zenodo.15529786 | `data/caravan/archive/Caravan-nc.tar.gz` |

ERA5-Land soil water and snow are used only to check the model stores (Sect. S11), never as inputs.

## Reproducing the paper

Every command runs from the repository root. Step 2 needs a GPU for reasonable run times. Steps 3 to 5 run on a
CPU from the committed `results/`, which hold the trained weights of every run, so nothing has to be retrained.

**1. Data** (minutes)

```bash
uv run python scripts/data/make_basin_lists.py        # optional: config/ already holds the lists used
uv run python scripts/data/prepare_data.py            # -> data/processed/camels_gb.npz
uv run python scripts/data/prepare_era5land.py extract
uv run python scripts/data/prepare_era5land.py build  # -> data/processed/era5land_catchments.nc
```

**2. Training.** Each run writes `results/<name>/` (settings, weights `best.pt`, test metrics, parameters, and for
CYMK-HBV the donors and their weights). On a Slurm cluster wrap these in `sbatch cluster/train.sbatch ...`
(arguments of `train_graph.py`) or `sbatch cluster/run.sbatch <script> ...`.

```bash
# main models, main split and second split
for s in 0 1 2 3 4; do
  uv run python scripts/training/train_graph.py --model donor --seed $s                  # CYMK-HBV   donor_s$s
  uv run python scripts/training/train_graph.py --model mlp --seed $s                    # RPL-HBV    mlp_s$s
  uv run python scripts/training/train_graph.py --model donor --seed $s --split_seed 1   # donor_sp1_s$s
  uv run python scripts/training/train_graph.py --model mlp --seed $s --split_seed 1     # mlp_sp1_s$s
done
uv run python scripts/training/calibrate_hbv.py --iters 3000 --restarts 5                # LC-HBV     hbv_local_r0..4
uv run python scripts/training/classical.py                                              # classical/ (needs the LC-HBV)
uv run python scripts/training/classical.py --split_seed 1                               # classical_sp1/

# variants of CYMK-HBV (Table S7)
for s in 0 1 2 3 4; do
  for sp in 0 1; do
    uv run python scripts/training/train_graph.py --model donor --seed $s --split_seed $sp --kw '{"score": "gat"}'   # donor_scoregat[_sp1]_s$s
    uv run python scripts/training/train_graph.py --model donor --seed $s --split_seed $sp --kw '{"groups": true}'   # donor_groupsTrue[_sp1]_s$s
  done
done
uv run python scripts/training/train_graph.py --model donor --seed 0 --kw '{"hard": true}' --name donor_hard_s0

# richer profiles (Table S8)
uv run python scripts/training/train_graph.py --model donor --seed 0 --kw '{"forcing_years": 10}' --name donor_forc10_s0
uv run python scripts/training/train_graph.py --model donor --seed 0 --kw '{"forcing_lstm": true}' --name donor_flstm_s0
uv run python scripts/training/train_graph.py --model donor --seed 0 --kw '{"forcing_lstm": true, "lstm_profile": true}' --name donor_lstmprof_s0
uv run python scripts/training/train_graph.py --model donor --seed 0 --kw '{"signatures": true}' --name donor_sig_s0

# streamflow graph network without HBV (Sect. S8), with and without edges
for s in 0 1 2; do
  uv run python scripts/training/train_gatq.py --layers 2 --patience 10 --seed $s --name gatq_l2_p10_s$s
  uv run python scripts/training/train_gatq.py --layers 2 --patience 10 --seed $s --self_only --name gatq_l2_self_p10_s$s
done
```

To evaluate an existing run again without training (this also writes the simulated series `sim_test.parquet`, which
are too large for the repository), add `--eval_only` to its `train_graph.py` command.

**3. Evaluation** (CPU, minutes, except where noted)

```bash
uv run python scripts/evaluation/analysis_main_table.py         # scores per catchment, medians, paired differences
uv run python scripts/evaluation/analysis_donors.py             # how concentrated, near and similar the donors are
uv run python scripts/evaluation/analysis_where.py              # donor skill, where CYMK-HBV gains or loses
uv run python scripts/evaluation/analysis_stability.py          # the donors across the five seeds
uv run python scripts/evaluation/analysis_nested.py             # gauged catchments on the same river
uv run python scripts/evaluation/analysis_xai.py                # integrated gradients of the donor score
uv run python scripts/evaluation/analysis_reliability_check.py  # catchments that fail although their donors are good
uv run python scripts/evaluation/donor_posthoc.py --run donor_s0   # largest donor only, five largest only (Table S7)
uv run python scripts/evaluation/oracle_donor.py --run donor_s0    # every ungauged catchment with every donor (GPU)
```

**3b. Extra experiments of Sect. S10** (GPU; the logs with the numbers of Table S8 are in `results/pairs/`)

```bash
uv run python scripts/supplement/pair_table.py        # transfer table: every gauged catchment with every donor's parameters
uv run python scripts/supplement/rank_donors.py       # learning to rank donors from the transfer table
uv run python scripts/supplement/link_soft.py         # the CYMK score trained on the transfer table
uv run python scripts/supplement/link_pyg.py          # link prediction with graph attention networks
uv run python scripts/supplement/link_ungauged.py     # the link models applied to the ungauged catchments
uv run python scripts/supplement/link_diagnostic.py   # what the nodes hold: attributes, flow signatures, own parameters
uv run python scripts/supplement/link_ceiling.py      # the same, scored on the ungauged catchments
uv run python scripts/supplement/link_predsig.py      # flow signatures predicted from the attributes
```

**4. Figures** and **5. Tables**: each script writes one figure to `figures/`, or the LaTeX tables to
`paper/tables/`.

### Figures

| paper | file | script (`scripts/figures/`) |
|---|---|---|
| Fig. 1 | `schematic_cymk.png` | TikZ source in `paper/figures_tikz/` |
| Fig. 2 | `performance_cdf.png` | `fig_performance.py` |
| Fig. 3 | `spatial_maps.png` | `fig_spatial_maps.py` |
| Fig. 4 | `donor_maps.png` | `fig_donor_maps.py` |
| Fig. 5 | `donor_nested.png` | `fig_donor_nested.py` |
| Fig. 6 | `donor_xai_decisions.png` | `fig_xai_decisions.py` |
| Fig. 7 | `donor_xai_wap.png` | `fig_xai_wap.py` |
| Fig. S1 | `catchment_sets.png` | `fig_catchment_sets.py` |
| Fig. S2 | `periods.png` | `fig_periods.py` |
| Fig. S3 | `donor_summary.png` | `fig_donor_summary.py` |
| Fig. S4 | `nested_check.png` | `fig_nested_check.py` |
| Fig. S5 | `stores_examples.png` | `fig_stores.py` |

### Tables

| paper | file in `paper/tables/` | made by |
|---|---|---|
| Table 2; S4, S5, S6, S7 | `table_performance`; `tableS_performance_split0`, `tableS_performance_split1`, `tableS_stability`, `tableS_ablations` | `scripts/tables/make_tables.py` |
| Table S1, S2 | `tableS_attributes`, `tableS_hbv_params` | the table scripts of the companion benchmark (same attributes and HBV) |
| Table 3 | written in the text | printed by `scripts/evaluation/analysis_nested.py` |
| Table S8 | written in the text | `oracle_donor.py`, the `summary_test.json` of the Table S8 runs, and the logs in `results/pairs/` |

## Notes on the evaluation

- Every model is evaluated in one continuous run over the record (1970 to 2015) and scored on the test period 1998
  to 2008, separately for the 482 gauged catchments (the donors) and the 133 ungauged catchments. The 54 validation
  catchments are treated as ungauged and are used only to stop training.
- The score of a catchment is the median over the five seeds (the five calibrations for the LC-HBV). One gauged and
  one ungauged catchment have no flow in the test period, so the scores cover 481 and 132 catchments.
- Two models are compared by their medians, by the share of catchments in which one has the higher NSE, and by
  the cumulative distributions of their scores.

## Licence and citation

Code: MIT (see `LICENSE`). Results, figures and tables: CC BY 4.0 (see `results/LICENSE`). CAMELS-GB and ERA5-Land
keep their own licences. If you use this work, please cite the paper and the archived release, https://doi.org/10.5281/zenodo.24729374 (see `CITATION.cff`).
