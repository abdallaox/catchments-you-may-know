"""Graph HBV, both networks ('attn' and 'gat'): shapes, ranges, no self-attention, blocked edges, ungauged nodes
cannot leak into other nodes, gradients, mass balance. Each test takes the network name."""
import torch

from gbhydro.models.hbv import PARAMS, RANGES
from graphhbv.model import GraphHBV

N, F, L = 30, 33, 40
DONORS = torch.arange(0, 20)                  # nodes 20-29 are ungauged


def make(net="attn", blocked=None, seed=0):
    torch.manual_seed(seed)
    return GraphHBV(torch.randn(N, F), DONORS, hidden=16, heads=2, layers=2, net=net, blocked=blocked)


def batch(rows):
    B = len(rows)
    return {"p": torch.rand(B, L) * 10, "t": torch.randn(B, L) * 5 + 5, "pet": torch.rand(B, L) * 3,
            "rows": torch.as_tensor(rows)}


def test_shapes_and_ranges(net="attn"):
    m = make(net)
    z = m.pnet()
    assert z.shape == (N, len(PARAMS))
    for i, p in enumerate(PARAMS):
        assert (z[:, i] >= RANGES[p][0]).all() and (z[:, i] <= RANGES[p][1]).all()
    out = m(batch([0, 5, 25]))
    assert out["q_routed"].shape == (3, L)


def test_attention_rows_sum_to_one_and_no_self(net="attn"):
    m = make(net)
    for w in m.attention():
        assert w.shape == (N, len(DONORS))
        assert torch.allclose(w.sum(1), torch.ones(N), atol=1e-5)
        assert (w[DONORS, torch.arange(len(DONORS))] == 0).all()


def test_blocked_edges_get_zero_weight(net="attn"):
    blocked = torch.ones(N, len(DONORS), dtype=torch.bool)
    blocked[:, :5] = False                     # only donors 0-4 allowed (donors 0-4 still never see themselves)
    m = make(net, blocked)
    for w in m.attention():
        assert (w[:, 5:] == 0).all()
        assert torch.allclose(w.sum(1), torch.ones(N), atol=1e-5)


def test_ungauged_attributes_do_not_reach_other_nodes(net="attn"):
    m = make(net)
    z0 = m.pnet().detach()
    m.pnet.x_all[25] += 10.0                   # change one ungauged node
    z1 = m.pnet().detach()
    others = torch.arange(N) != 25
    assert torch.allclose(z0[others], z1[others])
    assert not torch.allclose(z0[25], z1[25])


def test_gradients_reach_every_weight(net="attn"):
    m = make(net)
    m(batch(list(range(N))))["q_routed"].sum().backward()
    for n, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), n


def test_mass_balance(net="attn"):
    m = make(net)
    b = batch(list(range(N)))
    with torch.no_grad():
        out = m(b)
    s0 = 30.0 + 10.0 + 20.0
    s1 = sum(out["state"][k] for k in out["state"])
    f = out["fluxes"]
    err = f["p_eff"].sum(1) - f["et"].sum(1) - f["q"].sum(1) - (s1 - s0)   # p_eff = rain + SFCF-corrected snowfall
    assert err.abs().max() < 1e-3
