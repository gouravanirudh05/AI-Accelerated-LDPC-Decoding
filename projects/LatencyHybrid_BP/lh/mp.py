"""Message-passing core: padded check tables, layered groups, check-node rules.

State of one decode (B frames):
  L    [B, n+1]  a-posteriori LLR, column n is a zero pad slot
  c2v  list of [B, C_g, dc] check-to-bit messages, one tensor per layer group g
Checks are reordered so that every group is a contiguous block of rows; inside a
group the update is flooding, groups run one after the other (G = 1: flooding,
G = number of base-graph rows: row-layered decoding). One iteration for group g:

  v   = L[:, bits_g] - c2v_g          (extrinsic bit-to-check messages)
  new = check_rule(v)
  L  += scatter_sum(new - c2v_g)      (L = prior + sum of all c2v at every point)
  c2v_g = new

With G = 1 this is exactly common.bp (flooding sum-product / normalised min-sum).
Converged frames are frozen by zeroing their update (``keep``), so the same code
runs masked early stopping on a GPU without changing shapes.

Rules: "spa" (sum-product), "nms" (alpha * min-sum), "noms" (learned protograph
offset min-sum: c2v = sign * relu(scale[t, e] * min - offset[t, e]), one scale
and offset per base-graph edge type e and iteration t; Dai et al. 2021 weight
sharing + offset, Kwak et al. style training in lh/train.py).
"""

import torch
from torch import nn


class PaddedGraph:
    def __init__(self, g, groups=1):
        n, m, E = g.n, g.m, g.num_edges
        dev = g.e_v.device
        e_c, e_v = g.e_c, g.e_v
        rows = g.cn_type
        R = int(rows.max()) + 1
        G = R if groups in ("all", None, 0) else min(int(groups), R)
        gid = (rows * G) // R                       # contiguous base rows per group
        order = torch.argsort(gid * m + torch.arange(m, device=dev))
        rank = torch.empty_like(order)
        rank[order] = torch.arange(m, device=dev)
        cnt = torch.bincount(e_c, minlength=m)
        dc = int(cnt.max())
        start = torch.cumsum(cnt, 0) - cnt
        pos = torch.arange(E, device=dev) - start[e_c]
        r = rank[e_c]
        self.bits = torch.full((m, dc), n, dtype=torch.long, device=dev)
        self.edges = torch.full((m, dc), E, dtype=torch.long, device=dev)
        self.etype = torch.full((m, dc), int(g.edge_type.max()) + 1, dtype=torch.long, device=dev)
        self.bits[r, pos] = e_v
        self.edges[r, pos] = torch.arange(E, device=dev)
        self.etype[r, pos] = g.edge_type
        self.mask = self.bits < n
        gsorted = gid[order]
        bounds = torch.searchsorted(gsorted, torch.arange(G + 1, device=dev)).tolist()
        self.slices = [(bounds[i], bounds[i + 1]) for i in range(G) if bounds[i + 1] > bounds[i]]
        self.G, self.n, self.m, self.E, self.dc = len(self.slices), n, m, E, dc
        self.num_types = int(g.edge_type.max()) + 1
        self.order = order                          # sorted check -> original check id
        self.g = g
        # per-group views (contiguous slices, no copies)
        self.gbits = [self.bits[a:b] for a, b in self.slices]
        self.gmask = [self.mask[a:b] for a, b in self.slices]
        self.getype = [self.etype[a:b] for a, b in self.slices]
        self.gflat = [t.reshape(-1) for t in self.gbits]

    def syndrome(self, L):
        """L [B, n+1] -> [B, m] unsatisfied checks (0/1), checks in sorted order."""
        hard = (L < 0).to(L.dtype)
        hard[:, self.n] = 0
        return torch.remainder(hard[:, self.bits].sum(-1), 2.0)

    def init_state(self, prior):
        B = prior.shape[0]
        L = torch.nn.functional.pad(prior, (0, 1))
        c2v = [prior.new_zeros(B, b - a, self.dc) for a, b in self.slices]
        return L, c2v

    def edge_messages(self, c2v):
        """Group tensors -> [B, E] c2v in the Tanner graph's edge order."""
        B = c2v[0].shape[0]
        out = c2v[0].new_zeros(B, self.E + 1)
        out[:, self.edges.reshape(-1)] = torch.cat(c2v, 1).reshape(B, -1)
        return out[:, :self.E]


def _sign_extrinsic(v, mask):
    neg = ((v < 0) & mask).to(v.dtype)
    n_other = neg.sum(-1, keepdim=True) - neg
    return 1.0 - 2.0 * torch.remainder(n_other, 2.0)


def cn_spa(v, mask, eps=1e-7):
    t = torch.tanh((v / 2.0).clamp(-15, 15))
    t = torch.where(mask, t, torch.ones_like(t))
    logm = torch.log(t.abs().clamp_min(1e-12))
    s = logm.sum(-1, keepdim=True) - logm
    p = (_sign_extrinsic(v, mask) * torch.exp(s)).clamp(-1 + eps, 1 - eps)
    return torch.where(mask, 2.0 * torch.atanh(p), torch.zeros_like(p))


def min_extrinsic(v, mask):
    """Magnitude of the min-sum check message: min over the other inputs."""
    big = 3.0e4
    a = torch.where(mask, v.abs(), torch.full_like(v, big))
    min1, arg = a.min(-1, keepdim=True)
    min2 = a.scatter(-1, arg, torch.full_like(min1, big)).min(-1, keepdim=True).values
    is1 = torch.arange(a.shape[-1], device=a.device) == arg
    return torch.where(is1, min2, min1)


class MPDecoder(nn.Module):
    """Flooding / layered BP with a fixed or learned check rule (inference + training)."""

    def __init__(self, g, rule="spa", groups=1, alpha=0.75, t_learn=20, clip=None, init_scale=0.8):
        super().__init__()
        assert rule in ("spa", "nms", "noms", "nspa")
        self.pg = PaddedGraph(g, groups)
        self.rule, self.alpha, self.t_learn = rule, alpha, t_learn
        self.clip = clip if clip is not None else (None if rule in ("spa", "nspa") else 64.0)
        self.groups_arg = groups
        if rule == "nspa":   # neural SPA: learned weight per (iteration, base-graph edge type) on every c2v message
            T = self.pg.num_types + 1
            self.weight = nn.Parameter(torch.ones(t_learn, T))
        if rule == "noms":
            T = self.pg.num_types + 1                      # last type = padding
            self.scale = nn.Parameter(torch.full((t_learn, T), float(init_scale)))
            self.offset = nn.Parameter(torch.zeros(t_learn, T))

    def config(self):
        return dict(rule=self.rule, groups=self.groups_arg, alpha=self.alpha, t_learn=self.t_learn,
                    clip=self.clip)

    def cn(self, v, gi, t):
        mask = self.pg.gmask[gi]
        if self.rule == "spa":
            return cn_spa(v, mask)
        if self.rule == "nspa":
            w = self.weight[min(t, self.t_learn - 1)][self.pg.getype[gi]].to(v.dtype)
            return cn_spa(v, mask, eps=1e-6 if self.training else 1e-7) * w
        mag = min_extrinsic(v, mask)
        if self.rule == "nms":
            mag = self.alpha * mag
        else:
            ti = min(t, self.t_learn - 1)
            et = self.pg.getype[gi]
            mag = torch.relu(self.scale[ti][et].to(v.dtype) * mag - self.offset[ti][et].to(v.dtype))
        out = _sign_extrinsic(v, mask) * mag
        return torch.where(mask, out, torch.zeros_like(out))

    def iterate(self, L, c2v, t, keep=None):
        """One iteration over all groups. keep: [B] float (1 = update, 0 = frozen) or None.
        Returns new (L, c2v); differentiable (out-of-place)."""
        c2v = list(c2v)
        for gi in range(self.pg.G):
            v = L[:, self.pg.gbits[gi]] - c2v[gi]
            if self.clip is not None:
                v = v.clamp(-self.clip, self.clip)
            new = self.cn(v, gi, t)
            delta = new - c2v[gi]
            if keep is not None:
                delta = delta * keep[:, None, None]
            c2v[gi] = c2v[gi] + delta
            L = L.index_add(1, self.pg.gflat[gi], delta.reshape(delta.shape[0], -1))
        return L, c2v

    def unroll(self, prior, iters):
        """Differentiable decode for training: list of L[:, :n] after every iteration."""
        L, c2v = self.pg.init_state(prior)
        outs = []
        for t in range(iters):
            L, c2v = self.iterate(L, c2v, t)
            outs.append(L[:, :self.pg.n])
        return outs
