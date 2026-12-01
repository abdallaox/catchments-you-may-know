"""Node split for the graph experiment.

Split 0 (default, the main split): the 536 training catchments of the companion benchmark are split once into
  loss nodes        ~90%: streamflow in the loss; they form the donor pool of the graph
  validation nodes  ~10%: streamflow hidden from the loss; early stopping on their validation-period NSE
and the 133 held-out catchments of the companion benchmark stay ungauged (scored on the test period only), so the numbers
compare with the companion benchmark (LSTM, RPL-HBV, LC-HBV).
Split s > 0 (robustness): a different random set of 133 ungauged catchments drawn from all 669 (seed 1000 + s),
then 10% of the rest as validation nodes. No benchmark LSTM exists for these; attribute standardisation still uses
the companion benchmark's 536 training catchments (attributes only, no flow).
Every arm of the experiment uses the same split, so they are compared on equal terms.
"""
import numpy as np

SPLIT_SEED = 0
VAL_FRACTION = 0.10


def node_split(study, val_fraction: float = VAL_FRACTION, seed: int = SPLIT_SEED) -> dict:
    """Row indices {'loss', 'val', 'ungauged'} into study.basins. Split 0 is identical to the original split."""
    if seed == 0:
        train = np.sort(study.sets.get("train_all", study.sets["train"]))
        ungauged = np.sort(study.sets.get("spatial_test_main", study.sets["spatial_test"]))
        rng = np.random.default_rng(SPLIT_SEED)
    else:
        rows = np.arange(len(study.basins))
        n_test = len(study.sets.get("spatial_test_main", study.sets["spatial_test"]))
        rng = np.random.default_rng(1000 + seed)
        ungauged = np.sort(rng.choice(rows, n_test, replace=False))
        train = np.setdiff1d(rows, ungauged)
    n_val = int(round(val_fraction * len(train)))
    val = np.sort(rng.choice(train, n_val, replace=False))
    loss = np.setdiff1d(train, val)
    return {"loss": loss, "val": val, "ungauged": ungauged}


def apply_split(study, split: dict):
    """Point the shared trainer at the loss nodes. The original lists are kept as sets['train_all'] and
    sets['spatial_test_main']; sets['spatial_test'] becomes the split's ungauged nodes."""
    study.sets.setdefault("train_all", study.sets["train"])
    study.sets.setdefault("spatial_test_main", study.sets["spatial_test"])
    study.sets["train"] = split["loss"]
    study.sets["val_nodes"] = split["val"]
    study.sets["spatial_test"] = split["ungauged"]
    return study
