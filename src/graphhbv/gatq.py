"""GAT that predicts streamflow directly (no HBV, no LSTM): a test of whether any signal is worth passing between
catchments.

One sample = one day t and the whole graph (all 669 catchments). Per node: the last 365 days of the dynamic inputs
(flattened) and the 33 static attributes -> MLP encoder -> node embedding; `layers` GATv2 layers over the fully
connected graph (every node attends to every node, itself included); a linear head gives the streamflow of day t
(sequence-to-one, as the LSTM of the companion benchmark). layers = 0 is the same model without the graph (each catchment
alone): the comparison that measures what the edges carry.
"""
import torch
import torch.nn as nn


class GATv2Dense(nn.Module):
    """Dense multi-head GATv2 over all nodes of a batch of graphs; residual + LayerNorm."""

    def __init__(self, d: int = 64, heads: int = 4, self_only: bool = False):
        super().__init__()
        self.h, self.dh, self.self_only = heads, d // heads, self_only
        self.w1 = nn.Linear(d, d)                  # receiver part of the pair score
        self.w2 = nn.Linear(d, d, bias=False)      # sender part
        self.a = nn.Parameter(torch.randn(heads, self.dh) / self.dh ** 0.5)
        self.v = nn.Linear(d, d)                   # the message: what the GAT decides to pass
        self.out = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, h: torch.Tensor, return_attention: bool = False):
        B, N, _ = h.shape
        hi = self.w1(h).view(B, N, self.h, self.dh)
        hj = self.w2(h).view(B, N, self.h, self.dh)
        z = nn.functional.leaky_relu(hi[:, :, None] + hj[:, None], 0.2)          # [B, N(i), N(j), H, dh]
        e = torch.einsum("bijhd,hd->bhij", z, self.a)                             # [B, H, N, N]
        if self.self_only:                        # control: the same layer, but no edges (each node attends to itself)
            e = e.masked_fill(~torch.eye(N, dtype=torch.bool, device=e.device), float("-inf"))
        att = torch.softmax(e, -1)
        v = self.v(h).view(B, N, self.h, self.dh).transpose(1, 2)                 # [B, H, N, dh]
        m = (att @ v).transpose(1, 2).reshape(B, N, -1)
        h = self.norm(h + self.out(m))
        return (h, att) if return_attention else h


class GATQ(nn.Module):
    name = "gatq"

    def __init__(self, n_dyn: int, n_static: int, seq_length: int = 365, hidden: int = 128, d: int = 64,
                 heads: int = 4, layers: int = 2, dropout: float = 0.4, self_only: bool = False):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n_dyn * seq_length + n_static, hidden), nn.ReLU(), nn.Linear(hidden, d))
        self.gat = nn.ModuleList([GATv2Dense(d, heads, self_only) for _ in range(layers)])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d, 1)

    def forward(self, x_win: torch.Tensor, x_s: torch.Tensor, return_attention: bool = False):
        """x_win [B, N, L, F] standardised dynamic inputs; x_s [N, S] standardised attributes -> q [B, N]."""
        B, N = x_win.shape[:2]
        h = self.enc(torch.cat([x_win.reshape(B, N, -1), x_s[None].expand(B, -1, -1)], -1))
        atts = []
        for layer in self.gat:
            if return_attention:
                h, a = layer(h, True)
                atts.append(a)
            else:
                h = layer(h)
        q = self.head(self.drop(h)).squeeze(-1)
        return (q, atts) if return_attention else q
