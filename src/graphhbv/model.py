"""Graph-regionalised HBV: every catchment is a node of one fully connected graph; an attention network over the
graph predicts the 14 HBV parameters of each node; the HBV core of the RPL-HBV (gbhydro.models.hbv) turns them
into discharge.

Node features are the standardised static attributes (the same 33 as the RPL-HBV; they already summarise the
climate: p_mean, pet_mean, aridity, seasonality, snow fraction, precipitation frequency and duration).

Who listens to whom:
  * queries: every node (gauged, validation and ungauged)
  * keys / values: the gauged training nodes only (the "donor pool"), and never the node itself
So a gauged node and an ungauged node are in the same position (both see only other gauged nodes), the attention
weights read as donor weights, and the attributes of an ungauged node cannot influence any other node.
"""
import torch
import torch.nn as nn

from gbhydro.models.hbv import INITIAL, PARAMS, RANGES, STORES, RegionalHBV, hbv_step, route


class GraphParameterNet(nn.Module):
    def __init__(self, x_all: torch.Tensor, donors, hidden: int = 64, heads: int = 4, layers: int = 2):
        super().__init__()
        n, f = x_all.shape
        donors = torch.as_tensor(donors, dtype=torch.long)
        self.register_buffer("x_all", x_all.clone().float())                # [N, F] attributes of every node
        self.register_buffer("donors", donors)                              # [K] row indices of the donor pool
        mask = torch.zeros(n, len(donors), dtype=torch.bool)
        mask[donors, torch.arange(len(donors))] = True                      # True = not allowed: no self-attention
        self.register_buffer("mask", mask)
        self.enc = nn.Sequential(nn.Linear(f, hidden), nn.Tanh(), nn.Linear(hidden, hidden))
        self.attn = nn.ModuleList(nn.MultiheadAttention(hidden, heads, batch_first=True) for _ in range(layers))
        self.norm1 = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.ffn = nn.ModuleList(nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, hidden))
                                 for _ in range(layers))
        self.norm2 = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.head = nn.Linear(hidden, len(PARAMS))
        nn.init.zeros_(self.head.bias)                                      # mid-range start, as the RPL-HBV
        self.register_buffer("lo", torch.tensor([RANGES[p][0] for p in PARAMS]))
        self.register_buffer("hi", torch.tensor([RANGES[p][1] for p in PARAMS]))

    def embed(self, return_attention: bool = False):
        """Node embeddings [N, hidden]; with return_attention also the head-averaged weights per layer [N, K]."""
        h, weights = self.enc(self.x_all), []
        for attn, n1, ffn, n2 in zip(self.attn, self.norm1, self.ffn, self.norm2):
            kv = h[self.donors][None]
            a, w = attn(h[None], kv, kv, attn_mask=self.mask, need_weights=return_attention, average_attn_weights=True)
            h = n1(h + a[0])
            h = n2(h + ffn(h))
            if return_attention:
                weights.append(w[0])
        return (h, weights) if return_attention else h

    def forward(self) -> torch.Tensor:
        """HBV parameters of every node inside RANGES, [N, 14]."""
        return self.lo + (self.hi - self.lo) * torch.sigmoid(self.head(self.embed()))


class GATv2Layer(nn.Module):
    """One dense GATv2 layer (Brody et al. 2022) from every node to the donor pool.
    score_ij = a . LeakyReLU(W_q h_i + W_k h_j), softmax over allowed donors j, message W_v h_j, heads concatenated.
    The node's own state enters through a skip W_r h_i (self is not a donor, so GAT's usual self-loop is replaced)."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.q, self.k, self.v, self.r = (nn.Linear(d, d, bias=False) for _ in range(4))
        self.a = nn.Parameter(torch.randn(heads, self.dh) / self.dh ** 0.5)
        self.bias = nn.Parameter(torch.zeros(d))

    def forward(self, h, donors, blocked):
        n, k = h.shape[0], len(donors)
        q = self.q(h).view(n, self.h, self.dh)                            # [N, H, dh]
        kk = self.k(h[donors]).view(k, self.h, self.dh)                   # [K, H, dh]
        e = torch.nn.functional.leaky_relu(q[:, None] + kk[None], 0.2)    # [N, K, H, dh]
        s = (e * self.a).sum(-1).masked_fill(blocked[:, :, None], float("-inf"))   # [N, K, H]
        w = torch.softmax(s, 1)
        v = self.v(h[donors]).view(k, self.h, self.dh)
        msg = torch.einsum("nkh,khd->nhd", w, v).reshape(n, -1)
        return torch.nn.functional.elu(self.r(h) + msg + self.bias), w.mean(-1)


class GATParameterNet(GraphParameterNet):
    """Same encoder, head, donor pool and masking as GraphParameterNet; GATv2 layers in place of dot-product attention."""

    def __init__(self, x_all, donors, hidden: int = 64, heads: int = 4, layers: int = 2):
        super().__init__(x_all, donors, hidden, heads, layers)
        del self.attn, self.norm1, self.ffn, self.norm2
        self.gat = nn.ModuleList(GATv2Layer(hidden, heads) for _ in range(layers))

    def embed(self, return_attention: bool = False):
        h, weights = self.enc(self.x_all), []
        for layer in self.gat:
            h, w = layer(h, self.donors, self.mask)
            weights.append(w)
        return (h, weights) if return_attention else h


NETS = {"attn": GraphParameterNet, "gat": GATParameterNet}


class DonorHBV(RegionalHBV):
    """'Catchments you may know': donor regionalisation with learned parameters and a learned similarity.

      gauged donor j      own HBV parameters, free values fitted to its own streamflow (unit space, sigmoid)
      every catchment i   embedding e_i = f(attributes); similarity s_ij = scale * e_i . e_j / sqrt(d)
      weights             a_ij = softmax over donors j != i of s_ij   (the "who listens to whom")
      hidden / ungauged   theta_i = sum_j a_ij theta_j  (a mix of the donors' fitted parameters, nothing else)

    Training: at the start of every epoch a random share `hide` of the donors is hidden for the whole epoch; they
    use the mix instead of their own parameters, so their streamflow trains the similarity and the donors'
    parameters (leave-out regionalisation inside the training). Evaluation: donors use their own parameters,
    every other catchment (validation nodes, held-out) the mix.
    The free parameters are stored divided by `param_scale`, so Adam moves them `param_scale` times faster than
    the network weights (per-catchment calibration would otherwise lag).
    correct=True: the mix is shifted by a small attribute network in logit space, theta_i = sigmoid(logit(mix_i)
    + c(x_i)), last layer zero at the start (donor mix + an RPL-style correction from the catchment's own attributes).
    groups=True: one similarity (head) per process group (snow, soil, response, routing; GROUPS), so a catchment
    can take its snow parameters from other donors than its groundwater parameters.
    transfer=True: the donor's parameters are adjusted for the attribute difference before mixing,
    theta_i = sum_j a_ij sigmoid(logit theta_j + D (x_i - x_j)), D linear [33 -> 14], zero at the start (a learned
    transfer law; lets an ungauged catchment leave the range of its donors' parameters).
    members=k (flow averaging): a catchment that borrows is not run once with averaged parameters but k times, member
    m with whole donor parameter sets, and the k flows are averaged. Member m takes, per process group, the m-th
    ranked donor of that group (without groups: the m-th donor's full set); member weight = the mean over groups of
    the top-k weights renormalised to one. Every member is a parameter set that was fitted to a real catchment (group
    by group), so averaging cannot create a set no donor has. Members carry their own stores from chunk to chunk.
    Catchments that use their own parameters run k identical members with weights (1, 0, ...).
    score='gat': GATv2 pair scores instead of the embedding dot product (see scores()).
    avg_heads=H: H similarity heads (each its own profile and sharpness) averaged into one weight per donor, so the
    donor still lends its whole set (multi-aspect similarity without splitting the parameters).
    scale_cap=c: the learned sharpness exp(log_scale) is capped at c (forces more donors; base learned ~11).
    blend=True: a catchment that borrows gets lambda * NN(x_i) + (1 - lambda) * (donor mix), NN = the RPL-HBV
    attribute network, lambda learned per process (snow, soil, response, routing); lambda = 1 is the RPL-HBV,
    lambda = 0 the donor model. Gauged catchments keep their own fitted parameters. lam_init: lambda at the start
    (0.95 = almost only the attribute network; if training lowers it, the neighbours add something).
    sharpen / topk: evaluation-time changes to the weights (logits times sharpen; keep the topk largest), 1 / 0 = off."""
    name = "donor_hbv"
    GROUPS = {"snow": [0, 1, 2, 3, 4], "soil": [5, 6, 7], "response": [8, 9, 10, 11, 12], "routing": [13]}

    def __init__(self, x_all: torch.Tensor, donors, emb: int = 32, hidden: int = 64, hide: float = 0.2,
                 param_scale: float = 10.0, correct: bool = False, groups: bool = False, transfer: bool = False,
                 members: int = 0, score: str = "dot", blocked: torch.Tensor | None = None,
                 avg_heads: int = 0, scale_cap: float = 0.0, blend: bool = False, lam_init: float = 0.5,
                 f_all: torch.Tensor | None = None, f_hidden: int = 32, f_seq: torch.Tensor | None = None, lstm_profile: bool = False, x_extra: torch.Tensor | None = None, hard: bool = False,
                 compile_step: bool = False):
        nn.Module.__init__(self)
        # f_seq [N, T, n_dyn]: the standardised daily forcing of every node over the
        # whole record (a reference to the study's tensor, not a copy). An LSTM reads the forcing and the attributes
        # day by day, as the parameter network of Feng et al. (2022), and its output on the LAST simulated day joins
        # the attributes as input of the profile network. Training: the days of the current one-year chunk, with the
        # LSTM state of every node carried from chunk to chunk (set_window). Evaluation: the whole record, so every
        # catchment has one profile and one list of donors.
        self.p_lstm, self.f_seq, self.window, self._pcache = None, None, None, None
        # x_extra [N, e]: extra node descriptors that only the profile network reads, next to the 33
        # attributes. Used for the diagnostic that gives every node its flow signatures (a deliberate cheat).
        # hard=True: every catchment borrows from exactly ONE donor, the one with the largest weight, in
        # training and in evaluation. The forward pass uses a one-hot weight; the gradient is that of the softmax
        # (straight-through), so the scores can still be learned.
        self.hard = bool(hard)
        if x_extra is None:
            self.x_extra = None
        else:
            self.register_buffer("x_extra", x_extra.clone().float(), persistent=False)
        if f_seq is not None:
            # lstm_profile=True: the LSTM replaces the profile network. Its output on the last day
            # IS the profile e (32 values, in -1..1 like the tanh profile), so the old attribute network is not used.
            self.lstm_profile = bool(lstm_profile)
            if self.lstm_profile:
                f_hidden = emb
            assert f_all is None, "f_seq (day by day) and f_all (fixed block) are alternatives"
            self.f_seq = f_seq
            self.p_lstm = nn.LSTM(f_seq.shape[-1] + x_all.shape[1], f_hidden, batch_first=True)
            self.register_buffer("h_prev", torch.zeros(x_all.shape[0], f_hidden), persistent=False)
            self.register_buffer("c_prev", torch.zeros(x_all.shape[0], f_hidden), persistent=False)
            self.register_buffer("h_next", torch.zeros(x_all.shape[0], f_hidden), persistent=False)
            self.register_buffer("c_next", torch.zeros(x_all.shape[0], f_hidden), persistent=False)
        # f_all [N, Lf, n_dyn]: standardised daily forcing of every node over a fixed period. An LSTM
        # reads it and its mean hidden state joins the attributes as input of the profile network, so the similarity
        # can use the weather of a catchment (known for ungauged catchments too), not only its attributes.
        self.f_lstm = None
        if f_all is not None:
            self.register_buffer("f_all", f_all.clone().float(), persistent=False)
            self.f_lstm = nn.LSTM(f_all.shape[-1], f_hidden, batch_first=True)
        assert not (avg_heads and groups), "avg_heads averages heads into one weight per donor; groups splits them"
        self.avg_heads, self.scale_cap = avg_heads, scale_cap
        assert not (members and (correct or transfer or blend)), "flow averaging uses the donors' own sets only"
        self.pnet = None
        if blend:                                                  # own guess from attributes (the RPL-HBV network)
            self.pnet = nn.Sequential(nn.Linear(x_all.shape[1], hidden), nn.Tanh(), nn.Linear(hidden, hidden),
                                      nn.Tanh(), nn.Linear(hidden, len(PARAMS)))
            nn.init.zeros_(self.pnet[-1].bias)                     # mid-range start, as the RPL-HBV
            self.lam_logit = nn.Parameter(torch.full((len(self.GROUPS),), float(torch.logit(torch.tensor(lam_init)))))
        pg = torch.zeros(len(PARAMS), dtype=torch.long)
        for g, idx in enumerate(self.GROUPS.values()):
            pg[idx] = g
        self.register_buffer("pgid", pg, persistent=False)         # parameter -> process (for lambda)
        self.members = members
        self.member_idx = None                                     # [H, N, k], set by resample_hidden
        n = x_all.shape[0]
        donors = torch.as_tensor(donors, dtype=torch.long)
        self.register_buffer("x_all", x_all.clone().float())
        self.register_buffer("donors", donors)
        pos = torch.full((n,), -1, dtype=torch.long)
        pos[donors] = torch.arange(len(donors))
        self.register_buffer("donor_pos", pos)                    # row -> column in the donor pool, -1 if not a donor
        self.register_buffer("hidden_now", torch.zeros(len(donors), dtype=torch.bool))
        mask = torch.zeros(n, len(donors), dtype=torch.bool)
        mask[donors, torch.arange(len(donors))] = True            # never your own donor
        if blocked is not None:                                    # optional: only the k nearest donors allowed
            mask = mask | blocked.to(mask.device)
        self.register_buffer("mask", mask)
        self.theta = nn.Parameter(torch.zeros(len(donors), len(PARAMS)))   # logits / param_scale; 0 = mid-range
        self.param_scale, self.hide, self.emb_dim = param_scale, hide, emb
        self.force_mix = False                                     # True: every catchment from its donors (evaluation)
        self.heads = len(self.GROUPS) if groups else (avg_heads or 1)
        gid = torch.zeros(len(PARAMS), dtype=torch.long)
        if groups:
            for g, idx in enumerate(self.GROUPS.values()):
                gid[idx] = g
        self.register_buffer("gid", gid, persistent=False)         # parameter -> head
        self.enc = nn.Sequential(nn.Linear(x_all.shape[1] + (x_extra.shape[1] if x_extra is not None else 0) + (f_hidden if (f_all is not None or f_seq is not None) else 0),
                                           hidden), nn.Tanh(),
                                 nn.Linear(hidden, emb * self.heads), nn.Tanh())
        self.log_scale = nn.Parameter(torch.zeros(() if self.heads == 1 else (self.heads,)))
        self.score = score
        if score == "gat":                                         # GATv2 pair score (replaces enc / log_scale use)
            self.g1 = nn.Linear(x_all.shape[1], hidden * self.heads)
            self.g2 = nn.Linear(x_all.shape[1], hidden * self.heads, bias=False)
            self.ga = nn.Parameter(torch.randn(self.heads, hidden) / hidden ** 0.5)
        else:
            assert score in ("dot", "diffnn", "dotnn"), score
        if score in ("diffnn", "dotnn"):                           # pair network on [|e_i - e_j|, e_i * e_j], per head
            ph = 32
            self.p1 = nn.Parameter(torch.randn(self.heads, 2 * emb, ph) / (2 * emb) ** 0.5)
            self.pb = nn.Parameter(torch.zeros(self.heads, ph))
            self.p2 = nn.Parameter(torch.randn(self.heads, ph) / ph ** 0.5 if score == "diffnn"
                                   else torch.zeros(self.heads, ph))   # dotnn: starts as the plain dot product
        self.D = None
        if transfer:
            self.D = nn.Linear(x_all.shape[1], len(PARAMS), bias=False)
            nn.init.zeros_(self.D.weight)
        self.sharpen, self.topk = 1.0, 0
        self.corr = None
        if correct:
            self.corr = nn.Sequential(nn.Linear(x_all.shape[1], hidden), nn.Tanh(), nn.Linear(hidden, len(PARAMS)))
            nn.init.zeros_(self.corr[-1].weight); nn.init.zeros_(self.corr[-1].bias)
        self.register_buffer("lo", torch.tensor([RANGES[p][0] for p in PARAMS]))
        self.register_buffer("hi", torch.tensor([RANGES[p][1] for p in PARAMS]))
        self.step = torch.compile(hbv_step) if compile_step else hbv_step

    def train(self, mode: bool = True):
        self._pcache = None                                        # the evaluation profile belongs to one set of weights
        return super().train(mode)

    def set_window(self, c0: int, c1: int, first: bool):
        """Training: the days [c0, c1) of the chunk now being simulated. On a new chunk the LSTM state reached at the
        end of the previous one becomes the start state (zero on the first chunk of an epoch)."""
        if self.p_lstm is None or (c0, c1) == self.window:
            return
        if first:
            self.h_prev.zero_(); self.c_prev.zero_()
        else:
            self.h_prev.copy_(self.h_next); self.c_prev.copy_(self.c_next)
        self.window = (c0, c1)

    def weather_state(self) -> torch.Tensor:
        """[N, f_hidden] LSTM output on the last day, for every node."""
        xs = self.x_all
        if self.training and self.window is not None:
            c0, c1 = self.window
            x = torch.cat([self.f_seq[:, c0:c1].float(), xs[:, None, :].expand(-1, c1 - c0, -1)], dim=-1)
            out, (h, c) = self.p_lstm(x, (self.h_prev[None].contiguous(), self.c_prev[None].contiguous()))
            self.h_next.copy_(h[0].detach()); self.c_next.copy_(c[0].detach())
            return out[:, -1]
        if self._pcache is None:                                   # evaluation: the whole record, once
            last = []
            with torch.no_grad():
                for i in range(0, len(xs), 128):
                    f = self.f_seq[i:i + 128].float()
                    x = torch.cat([f, xs[i:i + 128, None, :].expand(-1, f.shape[1], -1)], dim=-1)
                    last.append(self.p_lstm(x)[0][:, -1])
            self._pcache = torch.cat(last)
        return self._pcache

    def resample_hidden(self, seed: int):
        g = torch.Generator().manual_seed(seed)
        k = int(round(self.hide * len(self.donors)))
        h = torch.zeros(len(self.donors), dtype=torch.bool)
        h[torch.randperm(len(self.donors), generator=g)[:k]] = True
        self.hidden_now.copy_(h)
        if self.members:                                           # flow averaging: the epoch's member donors
            with torch.no_grad():
                self.member_idx = self.head_weights().topk(self.members, -1).indices   # [H, N, k]

    def scores(self) -> torch.Tensor:
        """[H, N, K] donor scores before the softmax. 'dot': scale * e_i . e_j / sqrt(d), a similarity of two
        embeddings. 'gat' (GATv2, Brody et al. 2022): a_h . LeakyReLU(W1 x_i + W2 x_j), a small network on the
        pair, so the ranking of donors can depend on the receiver."""
        if self.score == "gat":
            hi = self.g1(self.x_all).view(len(self.x_all), self.heads, -1)                 # [N, H, h]
            hj = self.g2(self.x_all[self.donors]).view(len(self.donors), self.heads, -1)   # [K, H, h]
            z = nn.functional.leaky_relu(hi[:, None] + hj[None], 0.2)                    # [N, K, H, h]
            return torch.einsum("nkhd,hd->hnk", z, self.ga)
        x = self.x_all
        if self.x_extra is not None:
            x = torch.cat([x, self.x_extra], dim=-1)
        if self.f_lstm is not None:                                # weather summary of every node joins its attributes
            x = torch.cat([x, self.f_lstm(self.f_all)[0].mean(1)], dim=-1)
        if self.p_lstm is not None and self.lstm_profile:          # the LSTM gives the profile itself
            e = self.weather_state().view(len(self.x_all), self.heads, self.emb_dim).transpose(0, 1)
        else:
            if self.p_lstm is not None:                            # day-by-day LSTM, output of the last day
                x = torch.cat([x, self.weather_state()], dim=-1)
            e = self.enc(x).view(len(self.x_all), self.heads, self.emb_dim).transpose(0, 1)   # [H, N, d]
        scale = torch.exp(self.log_scale).reshape(-1, 1, 1)
        if self.scale_cap:                                         # limit how sharp the weights can get
            scale = scale.clamp(max=self.scale_cap)
        if self.score == "diffnn":                                 # a neural pair score built on similarity
            return scale * self.pair_net(e)
        s = scale * e @ e[:, self.donors].transpose(1, 2) / self.emb_dim ** 0.5
        if self.score == "dotnn":                                  # dot product + a learned nonlinear correction
            s = s + scale * self.pair_net(e)
        return s

    def pair_net(self, e: torch.Tensor) -> torch.Tensor:
        """[H, N, K] = p2 . tanh(p1 [|e_i - e_j|, e_i * e_j] + b): symmetric in i and j, no term of the donor alone."""
        ed = e[:, self.donors]                                      # [H, K, d]
        f = torch.cat([(e[:, :, None] - ed[:, None]).abs(), e[:, :, None] * ed[:, None]], -1)   # [H, N, K, 2d]
        z = torch.tanh(torch.einsum("hnkf,hfp->hnkp", f, self.p1) + self.pb[:, None, None])
        return torch.einsum("hnkp,hp->hnk", z, self.p2)

    def head_weights(self) -> torch.Tensor:
        """[H, N, K] donor weights of every catchment, one matrix per head (H = 1 without groups)."""
        s = self.scores() * self.sharpen
        s = s.masked_fill(self.mask, float("-inf"))
        if self.topk:
            kth = s.topk(self.topk, -1).values[..., -1:]
            s = s.masked_fill(s < kth, float("-inf"))
        w = torch.softmax(s, -1)
        if getattr(self, "hard", False):                           # one donor only, straight-through gradient
            one = torch.zeros_like(w).scatter_(-1, w.argmax(-1, keepdim=True), 1.0)
            w = one + (w - w.detach())
        if self.avg_heads:                                         # several similarity aspects, one weight per donor:
            w = w.mean(0, keepdim=True)                            # the donor still lends its whole parameter set
        return w

    def weights(self) -> torch.Tensor:
        """[N, K] donor weights (the mean over heads when there are several)."""
        return self.head_weights().mean(0)

    def mix(self, own: torch.Tensor) -> torch.Tensor:
        """[N, 14] unit-space parameters every catchment gets from its donors (plus transfer / correction, if on)."""
        w = self.head_weights()[self.gid]                          # [14, N, K]: the weights each parameter uses
        if self.D is None:
            m = torch.einsum("pnk,kp->np", w, own)
        else:
            xd = self.D(self.x_all)                                # [N, 14]
            lg = torch.logit(own.clamp(1e-6, 1 - 1e-6))
            adj = torch.sigmoid(lg[None] + xd[:, None] - xd[self.donors][None])   # [N, K, 14]
            m = torch.einsum("pnk,nkp->np", w, adj)
        if self.corr is not None:
            m = torch.sigmoid(torch.logit(m.clamp(1e-5, 1 - 1e-5)) + self.corr(self.x_all))
        if self.pnet is not None:                                  # blend: lambda * own guess + (1 - lambda) * donors
            lam = self.lambdas()[self.pgid]                        # [14]
            m = lam * torch.sigmoid(self.pnet(self.x_all)) + (1 - lam) * m
        return m

    def lambdas(self) -> torch.Tensor:
        """[4] share of the attribute network per process (snow, soil, response, routing); 1 - share = neighbours."""
        return torch.sigmoid(self.lam_logit)

    def uses_own(self) -> torch.Tensor:
        """[N] True where a catchment runs on its own fitted parameters (visible donors)."""
        pos = self.donor_pos
        use_own = (pos >= 0) & ~torch.tensor(self.force_mix, device=pos.device)
        if self.training:
            use_own = use_own & ~self.hidden_now[pos.clamp(min=0)]
        return use_own

    def member_parameters(self, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Flow averaging: unit parameters [B, k, 14] of the k members of each row, and member weights [B, k]."""
        k = self.members
        own = torch.sigmoid(self.theta * self.param_scale)        # [K, 14]
        w = self.head_weights()[:, rows]                           # [H, B, K]
        if self.training and self.member_idx is not None:          # donors fixed for the epoch: members keep
            idx = self.member_idx[:, rows]                         # their own stores from chunk to chunk
            val = w.gather(-1, idx)
        else:
            val, idx = w.topk(k, -1)                               # [H, B, k]
        val = val / val.sum(-1, keepdim=True)
        ip = idx[self.gid]                                         # [14, B, k]: donor of member m for parameter p
        pars = own[ip, torch.arange(len(PARAMS), device=own.device)[:, None, None]].permute(1, 2, 0)   # [B, k, 14]
        mw = val.mean(0)                                           # [B, k]
        use_own = self.uses_own()[rows]
        if use_own.any():
            mine = own[self.donor_pos[rows].clamp(min=0)]          # [B, 14]
            pars = torch.where(use_own[:, None, None], mine[:, None].expand_as(pars), pars)
            one = torch.zeros_like(mw); one[:, 0] = 1.0
            mw = torch.where(use_own[:, None], one, mw)
        return pars, mw

    def forward(self, batch: dict, state: dict | None = None) -> dict:
        if not self.members:
            return super().forward(batch, state)
        p, t, pet = batch["p"], batch["t"], batch["pet"]
        B, L = p.shape
        k = self.members
        rows = batch["rows"] if "rows" in batch else batch["basin"]
        u, mw = self.member_parameters(rows)
        z = (self.lo + (self.hi - self.lo) * u).reshape(B * k, -1)
        kp = {n: z[:, i] for i, n in enumerate(PARAMS)}
        rep = lambda x: x.repeat_interleave(k, 0)
        s = ({n: v.reshape(B * k) for n, v in state.items()} if state is not None else
             {n: torch.full((B * k,), v, device=p.device, dtype=p.dtype) for n, v in INITIAL.items()})
        P, T, E = rep(p), rep(t), rep(pet)
        stores, fluxes = {n: [] for n in STORES}, None
        for i in range(L):
            s, f = self.step(P[:, i], T[:, i], E[:, i], s, kp)
            for n in STORES:
                stores[n].append(s[n])
            if fluxes is None:
                fluxes = {n: [] for n in f}
            for n, v in f.items():
                fluxes[n].append(v)
        avg = lambda x: (mw[:, :, None] * x.reshape(B, k, -1)).sum(1)     # weighted mean over members -> [B, L]
        q_members = route(torch.stack(fluxes["q"], 1), kp["MAXBAS"])      # each member routed with its own MAXBAS
        q_routed = avg(q_members)
        stores = {n: avg(torch.stack(v, 1)) for n, v in stores.items()}
        fluxes = {n: avg(torch.stack(v, 1)) for n, v in fluxes.items()}
        return {"y_hat": q_routed[:, -1], "q_routed": q_routed, "stores": stores, "fluxes": fluxes,
                "state": {n: v.reshape(B, k) for n, v in s.items()},
                "params": {n: (mw * z[:, i].reshape(B, k)).sum(1) for i, n in enumerate(PARAMS)}, "mw": mw}

    def unit_parameters(self) -> torch.Tensor:
        """[N, 14] parameters in unit space: own for visible donors, the mix for everyone else."""
        own = torch.sigmoid(self.theta * self.param_scale)        # [K, 14]
        mix = self.mix(own)                                        # [N, 14]
        pos = self.donor_pos
        use_own = self.uses_own()
        own_full = torch.zeros_like(mix)
        own_full[use_own] = own[pos[use_own]]
        return torch.where(use_own[:, None], own_full, mix)

    def parameters_for(self, batch: dict) -> dict:
        rows = batch["rows"] if "rows" in batch else batch["basin"]
        z = self.lo + (self.hi - self.lo) * self.unit_parameters()[rows]
        return {p: z[:, i] for i, p in enumerate(PARAMS)}

    def basin_parameters(self, x_s: torch.Tensor) -> dict:
        with torch.no_grad():
            rows = torch.cdist(x_s.float(), self.x_all).argmin(1)
            z = self.lo + (self.hi - self.lo) * self.unit_parameters()[rows]
            return {p: z[:, i].cpu().numpy() for i, p in enumerate(PARAMS)}

    @torch.no_grad()
    def attention(self) -> list[torch.Tensor]:
        """One weight matrix per head (attention_layer1..H: snow, soil, response, routing with groups)."""
        return list(self.head_weights())

    @torch.no_grad()
    def mixed_parameters(self) -> torch.Tensor:
        """[N, 14] physical parameters every catchment would get from its donors alone (also the gauged ones)."""
        own = torch.sigmoid(self.theta * self.param_scale)
        return self.lo + (self.hi - self.lo) * self.mix(own)


class GraphHBV(RegionalHBV):
    """net: 'attn' (dot-product attention, transformer style) or 'gat' (GATv2).
    blocked: optional extra [N, K] bool mask of forbidden edges (e.g. all but the k nearest donors)."""
    name = "graph_hbv"

    def __init__(self, x_all: torch.Tensor, donors, hidden: int = 64, heads: int = 4, layers: int = 2,
                 net: str = "attn", blocked: torch.Tensor | None = None, compile_step: bool = False):
        nn.Module.__init__(self)
        self.pnet = NETS[net](x_all, donors, hidden, heads, layers)
        if blocked is not None:
            self.pnet.mask |= blocked.to(self.pnet.mask.device)
        self.step = torch.compile(hbv_step) if compile_step else hbv_step

    @staticmethod
    def _rows(batch):
        return batch["rows"] if "rows" in batch else batch["basin"]

    def parameters_for(self, batch: dict) -> dict:
        z = self.pnet()[self._rows(batch)]
        return {p: z[:, i] for i, p in enumerate(PARAMS)}

    def basin_parameters(self, x_s: torch.Tensor) -> dict:
        """Parameters for the nodes whose attributes are x_s (the trainer passes attributes, not rows)."""
        with torch.no_grad():
            rows = torch.cdist(x_s.float(), self.pnet.x_all).argmin(1)
            z = self.pnet()[rows]
            return {p: z[:, i].cpu().numpy() for i, p in enumerate(PARAMS)}

    @torch.no_grad()
    def attention(self) -> list[torch.Tensor]:
        """Head-averaged attention weights per layer, [N, K] each; columns follow self.pnet.donors."""
        return self.pnet.embed(return_attention=True)[1]
