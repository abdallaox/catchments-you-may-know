"""Donor model ('catchments you may know'): who uses own vs mixed parameters, weights, no leakage, gradients."""
import torch

from gbhydro.models.hbv import PARAMS, RANGES
from graphhbv.model import DonorHBV

N, F, L = 30, 33, 40
DONORS = torch.arange(0, 20)                  # nodes 20-29 are ungauged


def make(seed=0):
    torch.manual_seed(seed)
    m = DonorHBV(torch.randn(N, F), DONORS, emb=8, hidden=16, hide=0.25)
    with torch.no_grad():
        m.theta.normal_(0, 0.2)                # donors differ, so a mix differs from any one donor
    return m


def batch(rows):
    B = len(rows)
    return {"p": torch.rand(B, L) * 10, "t": torch.randn(B, L) * 5 + 5, "pet": torch.rand(B, L) * 3,
            "rows": torch.as_tensor(rows)}


def test_eval_donors_own_others_mix():
    m = make().eval()
    u = m.unit_parameters()
    own = torch.sigmoid(m.theta * m.param_scale)
    assert torch.allclose(u[DONORS], own)
    assert torch.allclose(u[20:], (m.weights() @ own)[20:])


def test_training_hides_a_share_of_donors():
    m = make().train()
    m.resample_hidden(1)
    h = m.hidden_now
    assert h.sum() == 5
    u = m.unit_parameters()
    own = torch.sigmoid(m.theta * m.param_scale)
    mix = m.weights() @ own
    assert torch.allclose(u[DONORS[h]], mix[DONORS[h]])
    assert torch.allclose(u[DONORS[~h]], own[~h])


def test_force_mix_uses_donors_for_everyone():
    m = make().eval()
    m.force_mix = True
    own = torch.sigmoid(m.theta * m.param_scale)
    assert torch.allclose(m.unit_parameters(), m.weights() @ own)


def test_weights_sum_to_one_no_self():
    w = make().weights()
    assert w.shape == (N, len(DONORS))
    assert torch.allclose(w.sum(1), torch.ones(N), atol=1e-5)
    assert (w[DONORS, torch.arange(len(DONORS))] == 0).all()


def test_ranges_and_shapes():
    m = make().eval()
    k = m.parameters_for(batch([0, 25]))
    for p in PARAMS:
        assert k[p].shape == (2,)
        assert (k[p] >= RANGES[p][0]).all() and (k[p] <= RANGES[p][1]).all()
    assert m(batch([0, 25]))["q_routed"].shape == (2, L)


def test_ungauged_attributes_do_not_reach_other_nodes():
    m = make().eval()
    u0 = m.unit_parameters().detach()
    m.x_all[25] += 10.0
    u1 = m.unit_parameters().detach()
    others = torch.arange(N) != 25
    assert torch.allclose(u0[others], u1[others])


def test_hidden_donor_loss_trains_similarity_and_other_donors():
    m = make().train()
    m.resample_hidden(1)
    j = int(torch.nonzero(m.hidden_now)[0])                     # one hidden donor alone in the batch
    m(batch([int(DONORS[j])]))["q_routed"].sum().backward()
    assert m.enc[0].weight.grad.abs().sum() > 0 and m.log_scale.grad is not None
    g = m.theta.grad.abs().sum(1)
    assert g[j] == 0                             # its own streamflow never reaches its own parameters
    others = torch.arange(len(DONORS)) != j
    assert (g[others] > 0).all()                 # it reaches every donor it listens to


def test_correction_starts_at_zero_and_stays_local():
    torch.manual_seed(0)
    m = DonorHBV(torch.randn(N, F), DONORS, emb=8, hidden=16, correct=True).eval()
    with torch.no_grad():
        m.theta.normal_(0, 0.2)
    own = torch.sigmoid(m.theta * m.param_scale)
    assert torch.allclose(m.unit_parameters()[20:], (m.weights() @ own)[20:], atol=1e-5)
    with torch.no_grad():
        m.corr[-1].bias.fill_(0.5)
    u0 = m.unit_parameters().detach()
    m.x_all[25] += 10.0
    u1 = m.unit_parameters().detach()
    others = torch.arange(N) != 25
    assert torch.allclose(u0[others], u1[others])


def test_topk_and_sharpen():
    m = make().eval()
    m.topk = 3
    w = m.weights()
    assert ((w > 0).sum(1) == 3).all() and torch.allclose(w.sum(1), torch.ones(N), atol=1e-5)
    m.topk, m.sharpen = 0, 0.0
    w = m.weights()
    assert torch.allclose(w[25], torch.full((len(DONORS),), 1 / len(DONORS)), atol=1e-6)


def test_groups_use_their_own_head():
    torch.manual_seed(0)
    m = DonorHBV(torch.randn(N, F), DONORS, emb=8, hidden=16, groups=True).eval()
    with torch.no_grad():
        m.theta.normal_(0, 0.2)
    w = m.head_weights()
    assert w.shape == (4, N, len(DONORS)) and torch.allclose(w.sum(-1), torch.ones(4, N), atol=1e-5)
    own = torch.sigmoid(m.theta * m.param_scale)
    u = m.unit_parameters()
    for g, idx in enumerate(m.GROUPS.values()):
        assert torch.allclose(u[20:, idx], (w[g] @ own)[20:, idx], atol=1e-5)


def test_transfer_starts_as_plain_mix_and_stays_local():
    torch.manual_seed(0)
    m = DonorHBV(torch.randn(N, F), DONORS, emb=8, hidden=16, transfer=True, groups=True).eval()
    with torch.no_grad():
        m.theta.normal_(0, 0.2)
    w = m.head_weights()[m.gid]
    own = torch.sigmoid(m.theta * m.param_scale)
    assert torch.allclose(m.unit_parameters()[20:], torch.einsum("pnk,kp->np", w, own)[20:], atol=1e-5)
    with torch.no_grad():
        m.D.weight.normal_(0, 0.3)
    u0 = m.unit_parameters().detach()
    assert not torch.allclose(u0[20:], torch.einsum("pnk,kp->np", w, own)[20:].detach(), atol=1e-3)
    m.x_all[25] += 10.0
    u1 = m.unit_parameters().detach()
    others = torch.arange(N) != 25
    assert torch.allclose(u0[others], u1[others], atol=1e-6)
    r = m(batch([0, 25]))["q_routed"]
    r.sum().backward()
    assert m.D.weight.grad.abs().sum() > 0


def members_model(k=3, groups=True):
    torch.manual_seed(0)
    m = DonorHBV(torch.randn(N, F), DONORS, emb=8, hidden=16, groups=groups, members=k)
    with torch.no_grad():
        m.theta.normal_(0, 0.2)
    return m


def test_members_visible_donor_runs_its_own_set():
    m = members_model().eval()
    plain = DonorHBV(m.x_all, DONORS, emb=8, hidden=16, groups=True)
    plain.load_state_dict(m.state_dict())
    plain.eval()
    b = batch([0, 3])
    assert torch.allclose(m(b)["q_routed"], plain(b)["q_routed"], atol=1e-5)


def test_one_member_is_the_top_donor():
    m = members_model(k=1, groups=False).eval()
    plain = DonorHBV(m.x_all, DONORS, emb=8, hidden=16)
    plain.load_state_dict(m.state_dict())
    plain.eval(); plain.topk = 1
    b = batch([22, 27])
    assert torch.allclose(m(b)["q_routed"], plain(b)["q_routed"], atol=1e-5)


def test_members_average_whole_runs_and_chain_state():
    m = members_model().eval()
    rows = torch.tensor([21, 25])
    u, mw = m.member_parameters(rows)
    assert u.shape == (2, 3, 14) and torch.allclose(mw.sum(1), torch.ones(2), atol=1e-5)
    out = m(batch([21, 25]))
    assert out["state"]["soil_moisture"].shape == (2, 3)
    out2 = m(batch([21, 25]), out["state"])
    assert out2["q_routed"].shape == (2, L) and torch.isfinite(out2["q_routed"]).all()


def test_members_no_leakage_and_gradients():
    m = members_model().eval()
    others = torch.tensor([i for i in range(N) if i != 25])
    u0 = m.member_parameters(others)[0].detach()
    m.x_all[25] += 10.0
    assert torch.allclose(u0, m.member_parameters(others)[0].detach())
    m = members_model().train()
    m.resample_hidden(1)
    j = int(torch.nonzero(m.hidden_now)[0])
    m(batch([int(DONORS[j])]))["q_routed"].sum().backward()
    assert m.log_scale.grad.abs().sum() > 0
    g = m.theta.grad.abs().sum(1)
    assert g[j] == 0 and (g > 0).sum() >= 3


def test_gat_score_weights_leakage_gradients():
    torch.manual_seed(0)
    m = DonorHBV(torch.randn(N, F), DONORS, emb=8, hidden=16, groups=True, score="gat", members=3).train()
    with torch.no_grad():
        m.theta.normal_(0, 0.2)
    w = m.head_weights()
    assert w.shape == (4, N, len(DONORS)) and torch.allclose(w.sum(-1), torch.ones(4, N), atol=1e-5)
    assert (w[:, DONORS, torch.arange(len(DONORS))] == 0).all()
    others = torch.arange(N) != 25
    w0 = w[:, others].detach()
    m.x_all[25] += 10.0
    assert torch.allclose(w0, m.head_weights()[:, others].detach(), atol=1e-6)
    m.resample_hidden(1)
    j = int(torch.nonzero(m.hidden_now)[0])
    m(batch([int(DONORS[j])]))["q_routed"].sum().backward()
    assert m.ga.grad.abs().sum() > 0 and m.g1.weight.grad.abs().sum() > 0 and m.g2.weight.grad.abs().sum() > 0


def test_member_donors_fixed_within_an_epoch():
    m = members_model().train()
    m.resample_hidden(1)
    rows = torch.tensor([21, 25])
    before = m.member_parameters(rows)[0].detach()
    with torch.no_grad():
        m.enc[0].weight.normal_(0, 2.0)                    # weights change a lot within the epoch
    after, mw = m.member_parameters(rows)
    assert torch.allclose(before, after.detach())          # same donors (same parameter sets) per member
    assert torch.allclose(mw.sum(1), torch.ones(2), atol=1e-5)


def test_blocked_donors_get_no_weight():
    torch.manual_seed(0)
    blocked = torch.zeros(N, len(DONORS), dtype=torch.bool)
    blocked[:, 10:] = True                                   # only donors 0-9 allowed
    m = DonorHBV(torch.randn(N, F), DONORS, emb=8, hidden=16, groups=True, blocked=blocked).eval()
    w = m.head_weights()
    assert (w[..., 10:] == 0).all() and torch.allclose(w.sum(-1), torch.ones(4, N), atol=1e-5)


def test_avg_heads_one_weight_per_donor_and_scale_cap():
    torch.manual_seed(0)
    m = DonorHBV(torch.randn(N, F), DONORS, emb=8, hidden=16, avg_heads=4).eval()
    with torch.no_grad():
        m.theta.normal_(0, 0.2)
    w = m.head_weights()
    assert w.shape == (1, N, len(DONORS)) and torch.allclose(w.sum(-1), torch.ones(1, N), atol=1e-5)
    own = torch.sigmoid(m.theta * m.param_scale)
    assert torch.allclose(m.unit_parameters()[20:], (w[0] @ own)[20:], atol=1e-5)   # whole sets, one weight each
    c = DonorHBV(torch.randn(N, F), DONORS, emb=8, hidden=16, scale_cap=2.0)
    with torch.no_grad():
        c.log_scale.fill_(5.0)
    s_cap = c.scores()
    c.scale_cap = 0.0
    assert torch.allclose(s_cap * torch.exp(torch.tensor(5.0)) / 2.0, c.scores(), atol=1e-4)


def test_pair_net_scores():
    torch.manual_seed(0)
    x = torch.randn(N, F)
    dot = DonorHBV(x, DONORS, emb=8, hidden=16, groups=True).eval()
    dn = DonorHBV(x, DONORS, emb=8, hidden=16, groups=True, score="dotnn").eval()
    dn.load_state_dict({**dn.state_dict(), **dot.state_dict()})
    assert torch.allclose(dn.scores(), dot.scores(), atol=1e-6)          # dotnn starts as the dot product
    m = DonorHBV(x, DONORS, emb=8, hidden=16, groups=True, score="diffnn").train()
    w = m.head_weights()
    assert torch.allclose(w.sum(-1), torch.ones(4, N), atol=1e-5) and (w[:, DONORS, torch.arange(len(DONORS))] == 0).all()
    others = torch.arange(N) != 25
    w0 = w[:, others].detach()
    m.x_all[25] += 10.0
    assert torch.allclose(w0, m.head_weights()[:, others].detach(), atol=1e-6)
    m.resample_hidden(1)
    j = int(torch.nonzero(m.hidden_now)[0])
    m(batch([int(DONORS[j])]))["q_routed"].sum().backward()
    assert m.p1.grad.abs().sum() > 0 and m.p2.grad.abs().sum() > 0


def test_blend_is_a_mix_of_own_guess_and_donors():
    torch.manual_seed(0)
    m = DonorHBV(torch.randn(N, F), DONORS, emb=8, hidden=16, blend=True).eval()
    with torch.no_grad():
        m.theta.normal_(0, 0.2)
        m.lam_logit.copy_(torch.tensor([10.0, -10.0, 0.0, 0.0]))     # snow ~ all attributes, soil ~ all donors
    own = torch.sigmoid(m.theta * m.param_scale)
    u = m.unit_parameters()
    guess, donors = torch.sigmoid(m.pnet(m.x_all)), m.weights() @ own
    assert torch.allclose(u[20:, :5], guess[20:, :5], atol=1e-3)
    assert torch.allclose(u[20:, 5:8], donors[20:, 5:8], atol=1e-3)
    assert torch.allclose(u[DONORS], own)                            # gauged keep their own parameters
    others = torch.arange(N) != 25
    u0 = u[others].detach()
    m.x_all[25] += 10.0
    assert torch.allclose(u0, m.unit_parameters()[others].detach(), atol=1e-6)
    m.train(); m.resample_hidden(1)
    j = int(torch.nonzero(m.hidden_now)[0])
    m(batch([int(DONORS[j])]))["q_routed"].sum().backward()
    assert m.pnet[0].weight.grad.abs().sum() > 0 and m.lam_logit.grad.abs().sum() > 0


def test_lam_init():
    m = DonorHBV(torch.randn(N, F), DONORS, emb=8, hidden=16, blend=True, lam_init=0.95)
    assert torch.allclose(m.lambdas(), torch.full((4,), 0.95), atol=1e-6)
