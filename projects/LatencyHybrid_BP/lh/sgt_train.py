"""Exp 30: fine-tune the user's sparse GT (BP-SGT checkpoint) as the single learned copy of the K = 2 ensemble.

Training mirrors inference (lh.sgt_offsets.sgt_mixed_offsets inside FastHybridB1, K = 2, pert_rounds = 2):
layered SPA, state after T0 = front + Tr plain iterations with messages kept; for R rounds the SGT reads the copy's
BP state and its new prior minus llr becomes the copy's offset (added to L), Tr layered iterations per round; then the
offset is removed and Tc plain iterations continue. Copy 0 is plain BP and does not need training, so only the SGT
copy is unrolled. Loss: BCE of the bit marginals averaged over the Tc continuation iterations.

Frames: only those copy 0 fails -- still wrong after `cap` plain iterations -- so the SGT learns on frames where the
plain decoder needs help (Exp 27: copy 0 alone solved 20-60% of plain failure-pool frames).
"""

import math
import time

import torch
import torch.nn.functional as F

from .hybrid import bp_state_after


class Copy0FailPool:
    """States at T0 of frames still wrong after `cap` plain layered iterations."""

    def __init__(self, dec, code, band, T0, Tr, cap, size=2048, batch=512):
        self.dec, self.code, self.band, self.T0, self.Tr, self.cap = dec, code, band, T0, Tr, cap
        self.size, self.batch = size, batch
        self.data = None
        self.seen = self.kept = 0

    @torch.no_grad()
    def fill(self, frac=1.0, max_batches=200):
        want = int(self.size * frac)
        got, tries, n = [], 0, self.dec.pg.n
        while sum(x[0].shape[0] for x in got) < want and tries < max_batches:
            c, llr = self.code.sample(self.batch, self.band)
            L, c2v, done, _ = bp_state_after(self.dec, llr, self.T0, self.Tr)
            self.seen += c.shape[0]
            tries += 1
            u = ~done                                   # continue only the frames unconverged at T0
            if not u.any():
                continue
            c, llr, L, c2v = c[u], llr[u], L[u], [x[u] for x in c2v]
            Lc, cc = L, c2v
            dn = torch.zeros(c.shape[0], dtype=torch.bool, device=c.device)
            for t in range(self.T0, self.cap):
                Lc, cc = self.dec.iterate(Lc, cc, t, (~dn).to(Lc.dtype))
                dn |= (self.dec.pg.syndrome(Lc) == 0).all(1)
            bad = ((Lc[:, :n] < 0).to(c.dtype) != c).any(1)
            self.kept += int(bad.sum())
            if bad.any():
                got.append([x[bad] for x in [c, llr, L, *c2v]])
        if not got:
            return 0
        new = [torch.cat([g[i] for g in got])[:want] for i in range(len(got[0]))]
        if self.data is None or new[0].shape[0] >= self.size:
            self.data = new
        else:
            k = new[0].shape[0]
            self.data = [torch.cat([a[k:], b]) for a, b in zip(self.data, new)]
        return new[0].shape[0]

    def sample(self, b):
        N = self.data[0].shape[0]
        idx = torch.randint(0, N, (b,), device=self.data[0].device)
        x = [t[idx] for t in self.data]
        return x[0], x[1], x[2], x[3:]


def sgt_offset(model, dec, llr, L, c2v, old):
    """The SGT's offset for one copy state (differentiable in the SGT's parameters)."""
    pg = dec.pg
    g = pg.g
    n = pg.n
    ce = pg.edge_messages(c2v)
    Ln = L[:, :n]
    v2c = Ln[:, g.e_v] - ce
    new = model.refine(llr, llr + old, Ln, v2c, ce, g)
    return new - llr


def train_sgt_k2(model, dec, pool, T0, Tr, R=2, Tc=6, minutes=30.0, batch=32, lr=3e-4, log=print, quick=False):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    t0, step, hist = time.time(), 0, []
    budget = minutes * 60.0
    pool.fill(1.0, max_batches=10 if quick else 400)
    if pool.data is None:
        log("    copy-0 failure pool empty; SGT left as loaded")
        return dict(steps=0, minutes=0.0, history=[])
    log(f"    copy-0 failure pool: {pool.data[0].shape[0]} frames; rate {pool.kept / max(1, pool.seen):.2e} "
        f"(wrong after {pool.cap} plain iterations); R = {R}, Tr = {Tr}, Tc = {Tc}, k = {model.num_selected(dec.pg.n)}")
    n = dec.pg.n
    pad = lambda x: F.pad(x, (0, 1))  # noqa: E731
    while True:
        el = time.time() - t0
        if el > budget or (quick and step >= 3):
            break
        for gr in opt.param_groups:
            gr["lr"] = lr * 0.5 * (1 + math.cos(math.pi * min(1.0, el / budget)))
        if step and step % 300 == 0:
            pool.fill(0.25, max_batches=2 if quick else 100)
        c, llr, L, c2v = pool.sample(batch)
        model.train()
        old = torch.zeros_like(llr)
        for r in range(R):
            o = sgt_offset(model, dec, llr, L, c2v, old)
            L = L + pad(o - old)
            old = o
            for t in range(Tr):
                L, c2v = dec.iterate(L, c2v, T0 + r * Tr + t)
        L = L - pad(old)
        loss = 0.0
        for t in range(Tc):
            L, c2v = dec.iterate(L, c2v, T0 + R * Tr + t)
            loss = loss + F.binary_cross_entropy_with_logits(-L[:, :n], c)
        loss = loss / Tc
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        step += 1
        if step % 200 == 0 or step == 1:
            with torch.no_grad():
                okf = float(((L[:, :n] < 0).to(c.dtype) == c).all(1).float().mean())
                om = float(old.abs().mean() / llr.abs().mean())
            hist.append(dict(step=step, sec=round(el, 1), loss=float(loss), copy_correct=okf, offset_rel=om))
            log(f"    step {step:6d}  {el / 60:5.1f} min  loss {float(loss):.4f}  SGT copy correct after "
                f"{R * Tr + Tc} it {okf:.3f}  |offset|/|llr| {om:.3f}")
    model.eval()
    return dict(steps=step, minutes=(time.time() - t0) / 60, history=hist, pool_rate=pool.kept / max(1, pool.seen))
