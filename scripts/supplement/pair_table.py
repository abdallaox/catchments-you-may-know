"""Transfer table among the gauged catchments: every gauged catchment run with the LC-HBV parameter set
of every gauged catchment (482 x 482 continuous HBV runs). Entry [i, j] = NSE of catchment i with the parameters of j.
The training-period table is the label for learning to rank donors (no test years, no ungauged catchment in it); the
test-period table is kept for checks. The same table for the ungauged catchments is oracle_pairs_test_lc.npy
(oracle_donor.py).

  python scripts/supplement/pair_table.py      # -> results/pairs/gauged_lc_{train,test}.npy, basins.json
"""
import json
import sys
from pathlib import Path

import numpy as np

for _d in ("training", "evaluation", "supplement", "figures"):          # scripts import helpers from each other
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / _d))
from classical import lc_parameters  # noqa: E402
from gbhydro.dataset import Study  # noqa: E402
from gbhydro.study import DEVICE, RUN_DIR  # noqa: E402
from graphhbv.split import node_split  # noqa: E402
from oracle_donor import all_pairs  # noqa: E402


def main():
    out = Path(RUN_DIR) / "pairs"
    out.mkdir(parents=True, exist_ok=True)
    study = Study(device=DEVICE)
    split = node_split(study, seed=0)
    donors, b = split["loss"], study.basins
    n = all_pairs(study, donors, lc_parameters(b)[donors])
    for k, v in n.items():
        np.save(out / f"gauged_lc_{k}.npy", v.astype(np.float32))
    (out / "basins.json").write_text(json.dumps({"gauged": b[donors].tolist(), "ungauged": b[split["ungauged"]].tolist()}))
    d = np.nan_to_num(n["train"], nan=-9)
    own = np.diag(d)
    np.fill_diagonal(d, -9)
    print(f"train period, median over gauged catchments: own parameters {np.median(own):.3f}, "
          f"best other donor {np.median(d.max(1)):.3f}, median donor {np.median(np.median(d, 1)):.3f}")


if __name__ == "__main__":
    main()
