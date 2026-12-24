"""Sparse graph transformer (SparseGT_BP's SparseGTBPDecoder.refine, the user's trained checkpoints) as copy
proposals inside the K-copy ensemble (lh.parallel.KRunner / lh.fastb1.FastHybridB1).

Rows are frame-major with stride K (row r = frame r // K, copy r % K); copy 0 stays plain BP (plain_copy0).
* sgt_mixed_offsets(model, g, K, n_sgt, sigma): copies 1..n_sgt get the SGT's correction of the prior (one refine
  call on those rows only), the other copies Gaussian noise sigma * rms(llr) (lh.parallel.gauss_offsets).
  n_sgt = K - 1 with K = 2 is "copy 0 + one SGT copy".
* sparse_gauss_offsets(sigma, frac): untrained version of the SGT's top-k idea -- noise only on the frac least
  confident bits (smallest |L|) of every row.

The SGT sees the BP state of its rows: L (bit marginals), edge messages c2v (layered groups -> Tanner edge order),
v2c = L[e_v] - c2v, and prior = llr + current offset; it returns a new prior, and the offset is new - llr.
"""

import torch


def sgt_mixed_offsets(model, dec, K, n_sgt=1, sigma=0.3):
    pg = dec.pg
    g = pg.g

    def fn(runner, st):
        pr = st["prior"]
        S, n = pr.shape
        rms = pr.float().pow(2).mean(1, keepdim=True).sqrt()
        o = sigma * rms * torch.randn_like(pr.float())
        if n_sgt > 0:
            c2v_e = pg.edge_messages(st["c2v"])
            L = st["L"][:, :n]
            for c in range(1, 1 + n_sgt):
                rows = slice(c, S, K)
                Lr = L[rows].float()
                ce = c2v_e[rows].float()
                v2c = Lr[:, g.e_v] - ce
                llr = pr[rows].float()
                prior = llr + st["aux"]["offset"][rows].float()
                new = model.refine_chunked(llr, prior, Lr, v2c, ce, g)
                o[rows] = new - llr
        return o.to(pr.dtype)
    return fn


def sparse_gauss_offsets(sigma=1.0, frac=0.1):
    def fn(runner, st):
        pr = st["prior"]
        S, n = pr.shape
        L = st["L"][:, :n].float()
        k = max(1, int(round(frac * n)))
        idx = torch.topk(L.abs(), k, dim=1, largest=False).indices
        rms = pr.float().pow(2).mean(1, keepdim=True).sqrt()
        o = torch.zeros_like(pr.float())
        o.scatter_(1, idx, sigma * rms * torch.randn(S, k, device=pr.device))
        return o.to(pr.dtype)
    return fn
