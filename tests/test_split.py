"""Node split: split 0 reproduces the original split; other seeds give a disjoint, complete partition."""
import numpy as np
from types import SimpleNamespace

from graphhbv.split import apply_split, node_split


def fake_study():
    rng = np.random.default_rng(5)
    rows = np.arange(669)
    test = np.sort(rng.choice(rows, 133, replace=False))
    return SimpleNamespace(basins=rows + 1000, sets={"train": np.setdiff1d(rows, test), "spatial_test": test})


def test_split0_is_original():
    st = fake_study()
    s = node_split(st)
    train = np.sort(st.sets["train"])
    val = np.sort(np.random.default_rng(0).choice(train, int(round(0.1 * len(train))), replace=False))
    assert (s["val"] == val).all() and (s["ungauged"] == st.sets["spatial_test"]).all()
    apply_split(st, s)
    assert (node_split(st)["val"] == val).all()              # unchanged after apply_split


def test_other_split_is_partition():
    st = fake_study()
    s = node_split(st, seed=1)
    allr = np.concatenate([s["loss"], s["val"], s["ungauged"]])
    assert len(allr) == 669 and len(np.unique(allr)) == 669 and len(s["ungauged"]) == 133
    assert not np.array_equal(s["ungauged"], st.sets["spatial_test"])
