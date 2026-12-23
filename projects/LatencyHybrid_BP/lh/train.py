"""Training of the learned protograph offset min-sum (rule "noms").

Recipe (Nachmani multi-loss + Dai et al. protograph sharing + Kwak et al. boosting):
* unroll ``iters`` iterations, loss = mean over iterations of BCE(L_t, codeword);
  every iteration is supervised equally, so the decoder is rewarded for being
  right early, which is what lowers the mean number of iterations under early stopping;
* Eb/N0 uniform in the code's training band;
* boosting: a fraction ``hard_frac`` of every batch is frames that the current
  decoder still fails after ``iters`` iterations (mined online, refreshed every
  ``mine_every`` steps), so the error-floor frames keep a gradient;
* Adam, cosine learning-rate decay over the time budget, gradient clipping 1.0
  (Wang et al. report gradient explosions in neural min-sum training).
"""

import math
import time

import torch
import torch.nn.functional as F


def bce_multi(outs, c):
    return torch.stack([F.binary_cross_entropy_with_logits(-o, c) for o in outs]).mean()


@torch.no_grad()
def mine_failures(dec, code, band, iters, want, batch, max_batches=40):
    lo, hi = band
    got_c, got_l, tried = [], [], 0
    while sum(x.shape[0] for x in got_c) < want and tried < max_batches:
        c, llr = code.sample(batch, (lo, hi))
        L = dec.unroll(llr, iters)[-1]
        bad = ((L < 0).float() != c).any(1)
        if bad.any():
            got_c.append(c[bad])
            got_l.append(llr[bad])
        tried += 1
    if not got_c:
        return None
    return torch.cat(got_c)[:want], torch.cat(got_l)[:want]


def train_noms(dec, code, band, minutes=15.0, iters=20, batch=256, lr=3e-3, hard_frac=0.25,
               mine_every=200, log=print, quick=False):
    opt = torch.optim.Adam(dec.parameters(), lr=lr)
    t0, step, hist = time.time(), 0, []
    budget = minutes * 60.0
    pool = None
    while True:
        el = time.time() - t0
        if el > budget or (quick and step >= 3):
            break
        for gr in opt.param_groups:
            gr["lr"] = lr * 0.5 * (1 + math.cos(math.pi * min(1.0, el / budget)))
        if hard_frac > 0 and step % mine_every == 0:
            pool = mine_failures(dec, code, band, iters, want=batch * 4, batch=batch * 4,
                                 max_batches=2 if quick else 40)
        nh = int(batch * hard_frac) if pool is not None else 0
        c, llr = code.sample(batch - nh, band)
        if nh:
            idx = torch.randint(0, pool[0].shape[0], (nh,), device=c.device)
            c, llr = torch.cat([c, pool[0][idx]]), torch.cat([llr, pool[1][idx]])
        loss = bce_multi(dec.unroll(llr, iters), c)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dec.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 200 == 0 or step == 1:
            hist.append(dict(step=step, sec=round(el, 1), loss=loss.item()))
            log(f"    step {step:6d}  {el / 60:5.1f} min  loss {loss.item():.4f}  "
                f"pool {0 if pool is None else pool[0].shape[0]}")
    return dict(steps=step, minutes=(time.time() - t0) / 60, history=hist)


def train_hybrid(hyb, pool, minutes=15.0, batch=128, lr=1e-3, refill_every=100, log=print, quick=False):
    """Train the OffsetNet of lh.hybrid.Hybrid on frames that BP(T0) fails (FailurePool).
    Loss: mean BCE over every iteration of the R rounds (rewards converging in early rounds)."""
    params = [p for p in hyb.net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    t0, step, hist = time.time(), 0, []
    budget = minutes * 60.0
    pool.fill(1.0, max_batches=20 if quick else 400)
    if pool.data is None:
        log("    failure pool empty: BP(T0) never failed in the band; OffsetNet left untrained (= plain BP)")
        hyb.net.eval()
        return dict(steps=0, minutes=0.0, history=[], pool_fail_rate=0.0)
    log(f"    failure pool: {pool.data[0].shape[0]} frames; BP({pool.T0}) failure rate in band "
        f"{pool.kept / max(1, pool.seen):.2e}")
    while True:
        el = time.time() - t0
        if el > budget or (quick and step >= 3):
            break
        for gr in opt.param_groups:
            gr["lr"] = lr * 0.5 * (1 + math.cos(math.pi * min(1.0, el / budget)))
        if step and step % refill_every == 0:
            pool.fill(0.25, max_batches=2 if quick else 100)
        c, llr, L, stats, c2v = pool.sample(batch)
        hyb.net.train()
        loss = bce_multi(hyb.rounds(llr, L, c2v, stats), c)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        step += 1
        if step % 200 == 0 or step == 1:
            hist.append(dict(step=step, sec=round(el, 1), loss=loss.item()))
            log(f"    step {step:6d}  {el / 60:5.1f} min  loss {loss.item():.4f}")
    hyb.net.eval()
    return dict(steps=step, minutes=(time.time() - t0) / 60, history=hist,
                pool_fail_rate=pool.kept / max(1, pool.seen))


def train_kway(hyb, pool, K, minutes=15.0, batch=32, lr=1e-3, avg_w=0.1, refill_every=100, log=print,
               quick=False):
    """Best-of-K training of a copy-conditioned OffsetNet (Krieg et al. 2026 best-member objective):
    every pool frame is expanded into K copies (copy 0 = plain BP continuation, no offset); the loss of a
    frame is the loss of its best copy, plus avg_w x the mean over copies so that no copy is left untrained."""
    params = [p for p in hyb.net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    t0, step, hist = time.time(), 0, []
    budget = minutes * 60.0
    pool.fill(1.0, max_batches=20 if quick else 400)
    if pool.data is None:
        log("    failure pool empty; OffsetNet left untrained")
        hyb.net.eval()
        return dict(steps=0, minutes=0.0, history=[], pool_fail_rate=0.0)
    log(f"    failure pool: {pool.data[0].shape[0]} frames; BP({pool.T0}) failure rate in band "
        f"{pool.kept / max(1, pool.seen):.2e}; K = {K}")
    rep = lambda x: x.repeat_interleave(K, 0)
    while True:
        el = time.time() - t0
        if el > budget or (quick and step >= 3):
            break
        for gr in opt.param_groups:
            gr["lr"] = lr * 0.5 * (1 + math.cos(math.pi * min(1.0, el / budget)))
        if step and step % refill_every == 0:
            pool.fill(0.25, max_batches=2 if quick else 100)
        c, llr, L, stats, c2v = pool.sample(batch)
        copy = torch.arange(batch * K, device=c.device) % K
        hyb.net.train()
        outs = hyb.rounds(rep(llr), rep(L), [rep(x) for x in c2v], tuple(rep(s) for s in stats),
                          copy=copy, plain_copy0=True)
        cc = rep(c)
        per = torch.stack([F.binary_cross_entropy_with_logits(-o, cc, reduction="none").mean(1)
                           for o in outs]).mean(0).view(batch, K)
        loss = per.min(1).values.mean() + avg_w * per.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        step += 1
        if step % 200 == 0 or step == 1:
            best = per.argmin(1)
            hist.append(dict(step=step, sec=round(el, 1), loss=loss.item(),
                             best_copy_hist=torch.bincount(best, minlength=K).tolist()))
            log(f"    step {step:6d}  {el / 60:5.1f} min  loss {loss.item():.4f}  best-copy histogram "
                f"{torch.bincount(best, minlength=K).tolist()}")
    hyb.net.eval()
    return dict(steps=step, minutes=(time.time() - t0) / 60, history=hist,
                pool_fail_rate=pool.kept / max(1, pool.seen))


@torch.no_grad()
def _state_after(dec, llr, T1):
    """Neural / plain layered BP for T1 iterations from the channel prior (no early stop needed: only frames
    still unconverged at T1 are kept). -> (L, c2v, converged)."""
    L, c2v = dec.pg.init_state(llr)
    for t in range(T1):
        L, c2v = dec.iterate(L, c2v, t)
    return L, c2v, (dec.pg.syndrome(L) == 0).all(1)


def train_boost_stage2(dec, code, band, T1, T2, minutes=10.0, batch=128, lr=1e-2, pool_size=8192, refresh_every=300,
                       log=print, quick=False):
    """Kwak et al. (arXiv 2310.07194) boosting for a neural layered SPA (rule "nspa", t_learn >= T1 + T2):
    the weights of iterations < T1 (stage 1, already trained) are frozen; the weights of iterations
    T1 .. T1 + T2 - 1 (the post decoder, which continues the same message passing with messages kept) are
    trained ONLY on frames that stage 1 leaves unconverged after T1 iterations, with the multi-iteration BCE
    loss. Iterations >= T1 + T2 reuse the last weight row (as in the kernels)."""
    assert dec.rule == "nspa" and dec.t_learn >= T1 + T2
    mask = torch.zeros_like(dec.weight)
    mask[T1:] = 1.0
    hk = dec.weight.register_hook(lambda gr: gr * mask)
    opt = torch.optim.Adam([dec.weight], lr=lr)
    lo, hi = band
    mband = (lo - 0.5, hi)

    def mine(want):
        got, tries = [], 0
        while sum(x[0].shape[0] for x in got) < want and tries < (2 if quick else 400):
            c, llr = code.sample(batch * 8, mband)
            L, c2v, done = _state_after(dec, llr, T1)
            bad = ~done
            if bad.any():
                got.append([x[bad] for x in [c, llr, L, *c2v]])
            tries += 1
        if not got:
            return None
        return [torch.cat([g[i] for g in got])[:want] for i in range(len(got[0]))]

    t0, step, hist, pool = time.time(), 0, [], None
    budget = minutes * 60.0
    try:
        while True:
            el = time.time() - t0
            if el > budget or (quick and step >= 3):
                break
            for gr in opt.param_groups:
                gr["lr"] = lr * 0.5 * (1 + math.cos(math.pi * min(1.0, el / budget)))
            if step % refresh_every == 0:
                pool = mine(pool_size if not quick else 64)
                if pool is None:
                    log("    boost stage 2: no stage-1 failures found")
                    break
            idx = torch.randint(0, pool[0].shape[0], (batch,), device=pool[0].device)
            x = [t[idx] for t in pool]
            c, L, c2v = x[0], x[2], list(x[3:])
            outs = []
            for t in range(T1, T1 + T2):
                L, c2v = dec.iterate(L, c2v, t)
                outs.append(L[:, :dec.pg.n])
            loss = bce_multi(outs, c)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([dec.weight], 1.0)
            opt.step()
            step += 1
            if step % 200 == 0 or step == 1:
                hist.append(dict(step=step, sec=round(el, 1), loss=loss.item()))
                log(f"    boost step {step:6d}  {el / 60:5.1f} min  loss {loss.item():.4f}  pool {pool[0].shape[0]}")
    finally:
        hk.remove()
    return dict(steps=step, minutes=(time.time() - t0) / 60, history=hist,
                pool_frames=0 if pool is None else int(pool[0].shape[0]))
