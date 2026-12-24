"""BP + learned prior offsets with messages kept ("learned PriorTilt"), plan Track B2.

Schedule:  T0 plain BP iterations  ->  R rounds of Tr iterations; before every round a
module looks at the BP state of the frames that have not converged and sets an
additive offset o_v on every bit's prior (offsets *replace* the previous round's),
while the check-to-bit messages are kept (no restart). With o = 0 the decoder is
plain BP(T0 + R Tr) exactly: the head is zero-initialised.

Differences to the earlier hybrids (BP-GNN / SGT / PGNN / DAT, all restart BP every 10
iterations) and the reasons (Research_Plan/BP_GNN_LATENCY_RESEARCH_PLAN.md):
* long first run (T0 ~ 20): 5x10 restarts lost on 5G n >= 512 (F2);
* messages kept, short rounds (Tr ~ 5): PriorTilt / Relay-BP keep BP state;
* trained only on frames still failing after T0 (PriorTilt's training pool);
* cheap module (d = 24): one local bipartite layer + protograph pooling (bits ->
  base-graph columns, checks -> base-graph rows, one coarse layer on the base graph,
  a global mean/max readout, broadcast back) instead of attention; on 5G the pooling
  is an index-add, so its cost does not grow with the lifting size.

Features per bit (relative to its current decision s = sign(L)): |L|, s*llr, s*min L and
s*max L over the last round (negative min = it flipped), number of sign flips in the
round, fraction of its checks unsatisfied, s*current offset, base-graph column embedding.

``PriorTiltHand`` is the non-learned baseline (Ye & Delfosse 2026, adapted to AWGN):
eligible bits (s*min L < theta, or flipped) get a random-sign offset scaled by
max(|min L|, |max L|) over the round; its four parameters are tuned by a small search.
"""

import math

import torch
from torch import nn

FEATS = 7


def _mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


class GraphCtx:
    """Index tensors the modules need, built once from lh.mp.PaddedGraph."""

    def __init__(self, pg):
        g = pg.g
        self.pg, self.n, self.m = pg, pg.n, pg.m
        dev = pg.bits.device
        self.col = g.vn_type                                       # bit -> base column
        self.row = g.cn_type[pg.order]                             # sorted check -> base row
        self.ncol, self.nrow = int(self.col.max()) + 1, int(self.row.max()) + 1
        self.col_cnt = torch.bincount(self.col, minlength=self.ncol).clamp_min(1).float()
        self.row_cnt = torch.bincount(self.row, minlength=self.nrow).clamp_min(1).float()
        A = torch.zeros(self.nrow, self.ncol, device=dev)
        A[g.cn_type[g.e_c], g.vn_type[g.e_v]] = 1.0
        self.A = A / A.sum(1, keepdim=True).clamp_min(1)           # row-normalised base adjacency
        self.At = A.t() / A.t().sum(1, keepdim=True).clamp_min(1)
        self.deg = torch.bincount(g.e_v, minlength=self.n).clamp_min(1).float()
        self.bits_flat = pg.bits.reshape(-1)
        self.maskf = pg.mask.float()

    def unsat(self, L):
        """-> per check [B, m] (sorted order) and per-bit fraction of unsatisfied checks [B, n]."""
        u = self.pg.syndrome(L)
        per = (u[:, :, None] * self.maskf).reshape(u.shape[0], -1)
        cnt = L.new_zeros(L.shape[0], self.n + 1).index_add_(1, self.bits_flat, per.to(L.dtype))
        return u, cnt[:, :self.n] / self.deg.to(L.dtype)


class OffsetNet(nn.Module):
    def __init__(self, ctx_dims, d=24, pool=True, n_copies=0):
        super().__init__()
        ncol, nrow = ctx_dims
        self.d, self.pool, self.n_copies = d, pool, n_copies
        if n_copies:  # K-parallel diversity (lh/parallel.py): one learned embedding per copy
            self.copy_emb = nn.Embedding(n_copies, d)
        self.col_emb = nn.Embedding(ncol, 8)
        self.inp = nn.Linear(FEATS + 8, d)
        self.chk = _mlp(d + 1, d, d)
        self.upd = _mlp(2 * d, d, d)
        if pool:
            self.coarse = _mlp(2 * d + 1, d, d)
            self.glob = _mlp(2 * d, d, d)
            self.bcast = nn.Linear(2 * d, d)
        self.head = nn.Linear(d, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, ctx, L, llr, lmin, lmax, flips, offset, rounds_len, copy=None, c2v=None):
        s, x = self.embed(ctx, L, llr, lmin, lmax, flips, offset, rounds_len, copy=copy)
        return s * self.head(x).squeeze(-1).to(s.dtype)

    def embed(self, ctx, L, llr, lmin, lmax, flips, offset, rounds_len, copy=None):
        """-> (decision signs s [B, n], per-bit hidden features x [B, n, d])."""
        n = ctx.n
        Ln = L[:, :n]
        s = torch.where(Ln < 0, -torch.ones_like(Ln), torch.ones_like(Ln))
        u, ufrac = ctx.unsat(L)
        f = torch.stack([torch.tanh(Ln.abs() / 8), (s * llr / 8).clamp(-4, 4), torch.tanh(s * lmin / 8),
                         torch.tanh(s * lmax / 8), flips / rounds_len, ufrac, (s * offset / 8).clamp(-4, 4)], -1)
        x = self.inp(torch.cat([f.float(), self.col_emb(ctx.col).expand(f.shape[0], -1, -1)], -1))
        B, d = x.shape[0], self.d
        if self.n_copies and copy is not None:
            x = x + self.copy_emb(copy % self.n_copies)[:, None, :]
        # local bipartite layer: bits -> checks (padded mean) -> bits
        xp = torch.nn.functional.pad(x, (0, 0, 0, 1))
        hc = (xp[:, ctx.pg.bits] * ctx.maskf[None, :, :, None]).sum(2) / ctx.maskf.sum(1)[None, :, None]
        hc = self.chk(torch.cat([hc, u[..., None].float()], -1))                      # [B, m, d]
        hb = x.new_zeros(B, n + 1, d).index_add_(1, ctx.bits_flat,
                                                 (hc[:, :, None, :] * ctx.maskf[None, :, :, None]).reshape(B, -1, d))
        x = x + self.upd(torch.cat([x, hb[:, :n] / ctx.deg[None, :, None]], -1))
        if self.pool:  # protograph pooling -> coarse layer -> global readout -> unpool
            cp = x.new_zeros(B, ctx.ncol, d).index_add_(1, ctx.col, x) / ctx.col_cnt[None, :, None]
            rp = x.new_zeros(B, ctx.nrow, d).index_add_(1, ctx.row, hc) / ctx.row_cnt[None, :, None]
            ru = x.new_zeros(B, ctx.nrow).index_add_(1, ctx.row, u.float()) / ctx.row_cnt[None]
            col_in = torch.cat([cp, torch.einsum("cr,brd->bcd", ctx.At, rp),
                                torch.einsum("cr,br->bc", ctx.At, ru)[..., None]], -1)
            cc = cp + self.coarse(col_in)                                           # [B, ncol, d]
            gl = self.glob(torch.cat([cc.mean(1), cc.amax(1)], -1))                 # [B, d]
            x = x + self.bcast(torch.cat([cc[:, ctx.col], gl[:, None].expand(-1, n, -1)], -1))
        return s, x


class OffsetNetV2(nn.Module):
    """OffsetNet with message-level features and edge-gated attention (recent-paper tricks).

    * per-bit message features (as SGT tokens): fraction of the bit's check messages whose sign
      disagrees with its decision s, and mean s * tanh(c2v / 2);
    * checks attend over their bits (softmax over the padded check row, CrossMPT / DAT-style
      cross attention), the BP edge messages tanh(v2c/2), tanh(c2v/2) enter the score as edge
      features;
    * bits aggregate their checks with a learned state-dependent gate (NSF edge gating) instead
      of a plain mean;
    * two such local layers (d = 32), then the protograph pooling / global readout of OffsetNet.
    Zero-initialised head: untrained = plain BP.
    """

    FEATS2 = FEATS + 2

    def __init__(self, ctx_dims, d=32, pool=True, n_copies=0, layers=2, heads=2):
        super().__init__()
        ncol, nrow = ctx_dims
        self.d, self.pool, self.n_copies, self.heads = d, pool, n_copies, heads
        if n_copies:
            self.copy_emb = nn.Embedding(n_copies, d)
        self.col_emb = nn.Embedding(ncol, 8)
        self.inp = nn.Linear(self.FEATS2 + 8, d)
        self.layers = nn.ModuleList()
        for _ in range(layers):
            self.layers.append(nn.ModuleDict(dict(
                ln=nn.LayerNorm(d), q=nn.Linear(d + 1, d), k=nn.Linear(d, d), v=nn.Linear(d, d),
                e=nn.Linear(2, heads), chk=_mlp(d + 1, d, d), gate=nn.Linear(2 * d + 2, 1), upd=_mlp(2 * d, 2 * d, d))))
        if pool:
            self.coarse = _mlp(2 * d + 1, d, d)
            self.glob = _mlp(2 * d, d, d)
            self.bcast = nn.Linear(2 * d, d)
        self.head = nn.Linear(d, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, ctx, L, llr, lmin, lmax, flips, offset, rounds_len, copy=None, c2v=None):
        n, pg = ctx.n, ctx.pg
        Ln = L[:, :n]
        B = Ln.shape[0]
        s = torch.where(Ln < 0, -torch.ones_like(Ln), torch.ones_like(Ln))
        u, ufrac = ctx.unsat(L)
        mask = ctx.maskf                                                       # [m, dc]
        C = torch.cat(list(c2v), 1).float()                                    # [B, m, dc] padded c2v
        sp = torch.nn.functional.pad(s, (0, 1))[:, pg.bits]                    # sign of the bit on each edge
        V = (L[:, pg.bits].float() - C)                                        # extrinsic v2c
        tc, tv = torch.tanh((C / 2).clamp(-15, 15)), torch.tanh((V / 2).clamp(-15, 15))
        dis = ((C * sp < 0).float() * mask).reshape(B, -1)
        sup = (tc * sp * mask).reshape(B, -1)
        dis = Ln.new_zeros(B, n + 1).float().index_add_(1, ctx.bits_flat, dis)[:, :n] / ctx.deg
        sup = Ln.new_zeros(B, n + 1).float().index_add_(1, ctx.bits_flat, sup)[:, :n] / ctx.deg
        f = torch.stack([torch.tanh(Ln.abs() / 8), (s * llr / 8).clamp(-4, 4), torch.tanh(s * lmin / 8),
                         torch.tanh(s * lmax / 8), flips / rounds_len, ufrac, (s * offset / 8).clamp(-4, 4),
                         dis, sup], -1).float()
        x = self.inp(torch.cat([f, self.col_emb(ctx.col).expand(B, -1, -1)], -1))
        if self.n_copies and copy is not None:
            x = x + self.copy_emb(copy % self.n_copies)[:, None, :]
        d, h = self.d, self.heads
        ef = torch.stack([tv, tc], -1)                                         # [B, m, dc, 2] edge features
        uu = u.float()[..., None]
        neg = (1.0 - mask)[None, :, :, None] * -1e4
        for ly in self.layers:
            xn = ly["ln"](x)
            xp = torch.nn.functional.pad(xn, (0, 0, 0, 1))[:, pg.bits]         # [B, m, dc, d]
            mean = (xp * mask[None, :, :, None]).sum(2) / mask.sum(1)[None, :, None]
            q = ly["q"](torch.cat([mean, uu], -1)).view(B, -1, 1, h, d // h)   # check query
            kk = ly["k"](xp).view(B, -1, xp.shape[2], h, d // h)
            vv = ly["v"](xp).view(B, -1, xp.shape[2], h, d // h)
            sc = (q * kk).sum(-1) / math.sqrt(d // h) + ly["e"](ef) + neg     # [B, m, dc, h]
            a = torch.softmax(sc, 2)
            hc = (a[..., None] * vv).sum(2).reshape(B, -1, d)                  # [B, m, d]
            hc = ly["chk"](torch.cat([hc, uu], -1))
            he = hc[:, :, None, :].expand(-1, -1, xp.shape[2], -1)            # check state on every edge
            g = torch.sigmoid(ly["gate"](torch.cat([xp, he, ef], -1))) * mask[None, :, :, None]
            agg = x.new_zeros(B, n + 1, d).index_add_(1, ctx.bits_flat, (g * he).reshape(B, -1, d))
            gs = x.new_zeros(B, n + 1, 1).index_add_(1, ctx.bits_flat, g.reshape(B, -1, 1))
            x = x + ly["upd"](torch.cat([xn, agg[:, :n] / gs[:, :n].clamp_min(1e-3)], -1))
        if self.pool:
            cp = x.new_zeros(B, ctx.ncol, d).index_add_(1, ctx.col, x) / ctx.col_cnt[None, :, None]
            rp = x.new_zeros(B, ctx.nrow, d).index_add_(1, ctx.row, hc) / ctx.row_cnt[None, :, None]
            ru = x.new_zeros(B, ctx.nrow).index_add_(1, ctx.row, u.float()) / ctx.row_cnt[None]
            col_in = torch.cat([cp, torch.einsum("cr,brd->bcd", ctx.At, rp),
                                torch.einsum("cr,br->bc", ctx.At, ru)[..., None]], -1)
            cc = cp + self.coarse(col_in)
            gl = self.glob(torch.cat([cc.mean(1), cc.amax(1)], -1))
            x = x + self.bcast(torch.cat([cc[:, ctx.col], gl[:, None].expand(-1, n, -1)], -1))
        return s * self.head(x).squeeze(-1).to(Ln.dtype)


class Hybrid(nn.Module):
    """dec (lh.mp.MPDecoder, frozen) + OffsetNet; schedule (T0, R, Tr); keep=True keeps messages."""

    def __init__(self, dec, T0=20, R=4, Tr=5, d=24, pool=True, keep_msgs=True, n_copies=0, version=1):
        super().__init__()
        self.dec = dec
        for p in dec.parameters():
            p.requires_grad_(False)
        self.ctx = GraphCtx(dec.pg)
        net = OffsetNet if version == 1 else OffsetNetV2
        self.net = net((self.ctx.ncol, self.ctx.nrow), d=d, pool=pool, n_copies=n_copies)
        self.T0, self.R, self.Tr, self.keep_msgs = T0, R, Tr, keep_msgs
        self.cfg = dict(T0=T0, R=R, Tr=Tr, d=d, pool=pool, keep_msgs=keep_msgs, n_copies=n_copies, version=version)

    def apply_offset(self, L, c2v, llr, o_new, o_old):
        n = self.ctx.n
        if self.keep_msgs:
            return L + torch.nn.functional.pad(o_new - o_old, (0, 1)), c2v
        return self.dec.pg.init_state(llr + o_new)                                 # restart variant

    def rounds(self, llr, L, c2v, stats, R=None, copy=None, plain_copy0=False):
        """Differentiable rounds from a BP state at T0 (training). stats = (lmin, lmax, flips) over the
        last Tr plain iterations (bp_state_after). Returns L[:, :n] per iteration."""
        n, Tr = self.ctx.n, self.Tr
        offset = torch.zeros_like(llr)
        lmin, lmax, flips = stats
        outs = []
        for r in range(R or self.R):
            o = self.net(self.ctx, L, llr, lmin, lmax, flips, offset, float(Tr), copy=copy, c2v=c2v)
            if plain_copy0 and copy is not None:
                o = o * (copy != 0).to(o.dtype)[:, None]
            L, c2v = self.apply_offset(L, c2v, llr, o, offset)
            offset = o
            Ln = L[:, :n]
            lmin, lmax, flips, hard = Ln, Ln, torch.zeros_like(llr), Ln < 0
            for t in range(Tr):
                L, c2v = self.dec.iterate(L, c2v, self.T0 + r * Tr + t)
                Ln = L[:, :n]
                lmin, lmax = torch.minimum(lmin, Ln), torch.maximum(lmax, Ln)
                h = Ln < 0
                flips = flips + (h != hard).to(flips.dtype)
                hard = h
                outs.append(Ln)
        return outs

    # ---------------------------------------------------------------- inference
    def runner(self, check_every=5, dtype=torch.float32, R=None):
        from .engine import Runner
        R = R or self.R
        r = Runner(self.dec, self.T0 + R * self.Tr, check_every=min(check_every, self.Tr), dtype=dtype,
                   hooks=_hooks(self, R))
        r.stats_from = self.T0 - self.Tr   # no per-iteration statistics before they are needed
        return r

    def _hook(self, runner, st):
        aux, n = st["aux"], self.ctx.n
        keep = (~st["done"]).to(st["L"].dtype)[:, None]
        o = self.net(self.ctx, st["L"], st["prior"], aux["lmin"], aux["lmax"], aux["flips"], aux["offset"],
                     float(self.Tr), c2v=st["c2v"]) * keep
        if self.keep_msgs:
            st["L"][:, :n].add_(o - aux["offset"])
        else:
            nL, nc = self.dec.pg.init_state(st["prior"] + o)
            st["L"].copy_(torch.where(keep.bool(), nL, st["L"]))
            for x, y in zip(st["c2v"], nc):
                x.copy_(torch.where(keep.bool()[:, :, None], y, x))
        aux["offset"].copy_(o)
        _reset_stats(st)


def _hooks(obj, R):
    """Module call before rounds 0..R-1; round statistics are reset Tr iterations before the
    first call, so the first call sees the last Tr plain iterations (as in training)."""
    assert obj.T0 >= obj.Tr, "T0 must be >= Tr"
    h = {obj.T0 - obj.Tr: lambda runner, st: _reset_stats(st, offsets=True)}
    h.update({obj.T0 + r * obj.Tr: obj._hook for r in range(R)})
    return h


def _reset_stats(st, offsets=False):
    aux, Ln = st["aux"], st["L"][:, :st["prior"].shape[1]]
    if offsets:
        aux["offset"].zero_()
    aux["lmin"].copy_(Ln)
    aux["lmax"].copy_(Ln)
    aux["flips"].zero_()
    aux["hard"].copy_(Ln < 0)
    if "hard8" in aux:
        aux["hard8"].copy_(Ln < 0)


class PriorTiltHand:
    """Non-learned sparse random-sign prior offsets with messages kept (baseline)."""

    def __init__(self, dec, T0=20, R=4, Tr=5, theta=2.0, pi=0.3, c1=0.5, c2=1.0):
        self.dec, self.T0, self.R, self.Tr = dec, T0, R, Tr
        self.p = dict(theta=theta, pi=pi, c1=c1, c2=c2)

    def offsets(self, L, lmin, lmax, flips):
        Ln = L[:, :lmin.shape[1]]
        s = torch.where(Ln < 0, -torch.ones_like(Ln), torch.ones_like(Ln))
        elig = ((s * lmin) < self.p["theta"]) | (flips > 0)
        mag = torch.maximum(lmin.abs(), lmax.abs())
        r = torch.rand_like(Ln)
        o = torch.where(r < self.p["pi"], self.p["c1"] * mag, -self.p["c2"] * mag)
        return torch.where(elig, s * o, torch.zeros_like(o))

    def runner(self, check_every=5, dtype=torch.float32, R=None):
        from .engine import Runner
        R = R or self.R
        r = Runner(self.dec, self.T0 + R * self.Tr, check_every=min(check_every, self.Tr), dtype=dtype,
                   hooks=_hooks(self, R))
        r.stats_from = self.T0 - self.Tr   # no per-iteration statistics before they are needed
        return r

    def _hook(self, runner, st):
        aux, n = st["aux"], st["prior"].shape[1]
        keep = (~st["done"]).to(st["L"].dtype)[:, None]
        o = self.offsets(st["L"], aux["lmin"], aux["lmax"], aux["flips"]) * keep
        st["L"][:, :n].add_(o - aux["offset"])
        aux["offset"].copy_(o)
        _reset_stats(st)


# ---------------------------------------------------------------- training data
@torch.no_grad()
def bp_state_after(dec, llr, T0, Tr):
    """Plain BP(T0) with early-stop freezing. Returns (L, c2v, converged mask, stats), stats =
    (min L, max L, sign flips) over the last Tr iterations (what the first module call sees)."""
    n = llr.shape[1]
    L, c2v = dec.pg.init_state(llr)
    done = torch.zeros(llr.shape[0], dtype=torch.bool, device=llr.device)
    lmin = lmax = L[:, :n]
    flips = torch.zeros_like(llr)
    hard = L[:, :n] < 0
    for t in range(T0):
        if t == T0 - Tr:
            lmin = lmax = L[:, :n]
            flips = torch.zeros_like(llr)
            hard = L[:, :n] < 0
        L, c2v = dec.iterate(L, c2v, t, (~done).to(L.dtype))
        Ln = L[:, :n]
        lmin, lmax = torch.minimum(lmin, Ln), torch.maximum(lmax, Ln)
        h = Ln < 0
        flips = flips + (h != hard).to(flips.dtype)
        hard = h
        done |= (dec.pg.syndrome(L) == 0).all(1)
    return L, c2v, done, (lmin, lmax, flips)


class FailurePool:
    """Frames still unconverged after T0 plain iterations, with their BP state."""

    def __init__(self, dec, code, band, T0, Tr, size, batch):
        self.dec, self.code, self.band, self.T0, self.Tr = dec, code, band, T0, Tr
        self.size, self.batch = size, batch
        self.data = None
        self.seen = self.kept = 0

    @torch.no_grad()
    def fill(self, frac=1.0, max_batches=200):
        want = int(self.size * frac)
        got, tries = [], 0
        while sum(x[0].shape[0] for x in got) < want and tries < max_batches:
            c, llr = self.code.sample(self.batch, self.band)
            L, c2v, done, stats = bp_state_after(self.dec, llr, self.T0, self.Tr)
            bad = ~done
            self.seen += c.shape[0]
            self.kept += int(bad.sum())
            if bad.any():
                got.append([x[bad] for x in [c, llr, L, *stats, *c2v]])
            tries += 1
        if not got:
            return 0
        new = [torch.cat([g[i] for g in got])[:want] for i in range(len(got[0]))]
        if self.data is None or new[0].shape[0] >= self.size:
            self.data = new
        else:  # replace the oldest part
            k = new[0].shape[0]
            self.data = [torch.cat([a[k:], b]) for a, b in zip(self.data, new)]
        return new[0].shape[0]

    def sample(self, b):
        """-> (codeword, llr, L, (lmin, lmax, flips), c2v list)."""
        N = self.data[0].shape[0]
        idx = torch.randint(0, N, (b,), device=self.data[0].device)
        x = [t[idx] for t in self.data]
        return x[0], x[1], x[2], tuple(x[3:6]), x[6:]
