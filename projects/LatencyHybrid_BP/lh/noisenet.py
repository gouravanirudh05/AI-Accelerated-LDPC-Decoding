"""Learned noise proposal for the noise-aided K-copy ensemble (exp27).

The untrained baseline (lh.parallel.gauss_offsets) adds sigma0 * rms(llr) * N(0, 1) to the prior of copies 1..K-1
for the perturbation rounds. NoiseNet replaces the constant sigma0 by a per-bit scale and adds a per-bit mean, both
predicted ONCE per frame (from the plain copy 0's stalled BP state) and shared by all K copies, which keep their own
random draws:

    o_k = rms(llr) * (sigma0 * exp(a) * eps_k + s * b),   eps_k ~ N(0, I),   s = sign of copy 0's decisions

with the heads a, b zero-initialised, so the untrained NoiseNet is exactly the sigma0 baseline. Training (train_noise):
best-of-K (winner-takes-all) on the BCE of the best perturbed copy after the perturbation rounds, the clearing of the
offsets and a short plain continuation -- the quantity the ML selection rewards.
"""

import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hybrid import OffsetNet


class NoiseNet(nn.Module):
    def __init__(self, ctx, d=24, pool=True, sigma0=0.3):
        super().__init__()
        self.ctx, self.sigma0 = ctx, sigma0
        self.body = OffsetNet((ctx.ncol, ctx.nrow), d=d, pool=pool, n_copies=0)
        self.body.head = None                               # unused
        self.ha = nn.Linear(d, 1)                           # log-scale head
        self.hb = nn.Linear(d, 1)                           # mean head (in units of rms(llr), sign-relative)
        for h in (self.ha, self.hb):
            nn.init.zeros_(h.weight)
            nn.init.zeros_(h.bias)

    def params(self, L, llr, lmin, lmax, flips, rounds_len):
        """Per frame: (scale [B, n] in units of rms(llr), mean [B, n] in units of rms(llr), signed)."""
        s, x = self.body.embed(self.ctx, L, llr, lmin, lmax, flips, torch.zeros_like(llr), rounds_len)
        a = self.ha(x).squeeze(-1).clamp(-3.0, 2.0)
        b = self.hb(x).squeeze(-1).clamp(-3.0, 3.0)
        return self.sigma0 * torch.exp(a).to(llr.dtype), (s * b).to(llr.dtype)


def noise_offsets(net, K, Tr):
    """offset_fn for lh.parallel.KRunner / FastHybridB1: one NoiseNet call per frame (the copy-0 rows, rows are
    frame-major with stride K, padding rows sit in whole padding frames), fresh noise for every row."""
    def fn(runner, st):
        S, n = st["L"].shape[0], st["prior"].shape[1]
        aux = st["aux"]
        i0 = slice(0, S, K)
        prior = st["prior"]
        sc, mu = net.params(st["L"][i0], prior[i0], aux["lmin"][i0], aux["lmax"][i0], aux["flips"][i0], float(Tr))
        rms = prior.float().pow(2).mean(1, keepdim=True).sqrt()
        eps = torch.randn_like(prior.float())
        o = rms * (sc.repeat_interleave(K, 0).float() * eps + mu.repeat_interleave(K, 0).float())
        return o.to(prior.dtype)
    return fn


def train_noise(net, dec, pool, K, T0, Tr, R=2, Tc=6, minutes=20.0, batch=32, lr=1e-3, log=print, quick=False):
    """Best-of-K training of NoiseNet from pool states at T0 (lh.hybrid.FailurePool(T0, Tr))."""
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    t0, step, hist = time.time(), 0, []
    budget = minutes * 60.0
    pool.fill(1.0, max_batches=20 if quick else 400)
    if pool.data is None:
        log("    failure pool empty; NoiseNet left untrained")
        return dict(steps=0, minutes=0.0, history=[])
    log(f"    failure pool: {pool.data[0].shape[0]} frames; failure rate after {pool.T0} iterations "
        f"{pool.kept / max(1, pool.seen):.2e}; K = {K}, R = {R}, Tr = {Tr}, Tc = {Tc}")
    n = dec.pg.n
    rep = lambda x: x.repeat_interleave(K, 0)            # noqa: E731
    pad = lambda x: F.pad(x, (0, 1))                     # noqa: E731
    while True:
        el = time.time() - t0
        if el > budget or (quick and step >= 3):
            break
        for gr in opt.param_groups:
            gr["lr"] = lr * 0.5 * (1 + math.cos(math.pi * min(1.0, el / budget)))
        if step and step % 100 == 0:
            pool.fill(0.25, max_batches=2 if quick else 100)
        c, llr, L, stats, c2v = pool.sample(batch)
        B = c.shape[0]
        mask = (torch.arange(B * K, device=c.device) % K != 0).to(llr.dtype)[:, None]
        rms = rep(llr.pow(2).mean(1, keepdim=True).sqrt())
        Lr, cr = rep(L), [rep(x) for x in c2v]
        lmin, lmax, flips = stats
        L0 = L
        old = torch.zeros(B * K, n, device=c.device, dtype=llr.dtype)
        net.train()
        for r in range(R):
            sc, mu = net.params(L0, llr, lmin, lmax, flips, float(Tr))
            o = rms * (rep(sc) * torch.randn_like(old) + rep(mu)) * mask
            Lr = Lr + pad(o - old)
            old = o
            Ln0 = Lr[0::K, :n].detach()
            lmin, lmax, flips, hard = Ln0, Ln0, torch.zeros_like(llr), Ln0 < 0
            for t in range(Tr):
                Lr, cr = dec.iterate(Lr, cr, T0 + r * Tr + t)
                Ln0 = Lr[0::K, :n].detach()                 # copy 0 (plain): the state the next call sees
                lmin, lmax = torch.minimum(lmin, Ln0), torch.maximum(lmax, Ln0)
                h = Ln0 < 0
                flips = flips + (h != hard).to(flips.dtype)
                hard = h
            L0 = Lr[0::K].detach()
        Lr = Lr - pad(old)
        for t in range(Tc):
            Lr, cr = dec.iterate(Lr, cr, T0 + R * Tr + t)
        per = F.binary_cross_entropy_with_logits(-Lr[:, :n], rep(c), reduction="none").mean(1).view(B, K)
        loss = per[:, 1:].min(1).values.mean()            # best perturbed copy (winner takes all)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        step += 1
        if step % 200 == 0 or step == 1:
            with torch.no_grad():
                sc_m = float(sc.mean() / net.sigma0)
                mu_m = float(mu.abs().mean())
                ok = ((Lr[:, :n] < 0).float() == rep(c)).all(1).view(B, K)
            hist.append(dict(step=step, sec=round(el, 1), loss=loss.item(), scale_rel=sc_m, mean_abs=mu_m,
                             any_copy_correct=float(ok[:, 1:].any(1).float().mean()),
                             copy0_correct=float(ok[:, 0].float().mean())))
            log(f"    step {step:6d}  {el / 60:5.1f} min  loss {loss.item():.4f}  scale/sigma0 {sc_m:.3f}  "
                f"|mean| {mu_m:.3f}  frames with a correct perturbed copy {hist[-1]['any_copy_correct']:.3f} "
                f"(copy 0 {hist[-1]['copy0_correct']:.3f})")
    net.eval()
    return dict(steps=step, minutes=(time.time() - t0) / 60, history=hist, pool_fail_rate=pool.kept / max(1, pool.seen))
