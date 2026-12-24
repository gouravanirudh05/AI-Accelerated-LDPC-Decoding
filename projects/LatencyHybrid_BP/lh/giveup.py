"""Per-frame give-up decision after the front (exp31).

Frames still unsolved after the front (12 layered iterations) go to the K-copy tail. At low Eb/N0 many of them fail
anyway and spend the whole cap (~99 iterations x K copies), which sets the mean and p99 B = 1 latency. A scorer reads
the front state of such a frame and gives up (returns the front decision, a sure frame error since its syndrome is
non-zero) when its score exceeds a threshold. Three scorers on the same frames:

  RuleScorer   unsatisfied-check fraction (the classical stopping-rule feature), no training
  MLPScorer    small MLP on N_STATS frame statistics (syndrome, |L| quantiles, sign flips, message agreement)
  SGTScorer    the user's sparse graph transformer (warm start from its checkpoint): bit-token embeddings of the
               top-k least reliable bits -> mean / max pooled readout (+ the same statistics) -> logit

Label: 1 = the decoder (K-copy ensemble, or plain BP) still fails on the frame. Everything here works on the front's
raw outputs: llr [B, n], L [B, n(+1)], C (front layout; ``slices`` cut it into the layered groups that
``pg.edge_messages`` maps to Tanner-edge order).
"""

import copy
import math
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

N_STATS = 10


def edge_c2v(pg, slices, C):
    return pg.edge_messages([C[:, a:b] for a, b in slices])


def frame_stats(llr, L, c2v_e, g):
    """[B, N_STATS] frame statistics of the front state (all differentiable-free, cheap)."""
    n, m = g.n, g.m
    L = L[:, :n].float()
    llr = llr.float()
    c2v_e = c2v_e.float()
    B = L.shape[0]
    hard = (L < 0).float()
    unsat = torch.zeros(B, m, device=L.device).index_add_(1, g.e_c, hard[:, g.e_v]).remainder_(2)
    s_e = torch.where(L < 0, -1.0, 1.0)[:, g.e_v]
    touch = torch.zeros(B, n, device=L.device).index_add_(1, g.e_v, unsat[:, g.e_c]) > 0
    a = L.abs()
    srt = a.sort(1).values                               # (no host tensors: capturable in a CUDA graph)
    q = (srt[:, int(0.1 * n)], srt[:, n // 2])
    f = torch.stack([
        unsat.mean(1),                                   # syndrome weight (fraction)
        torch.log1p(a.mean(1)),
        torch.log1p(q[0]),
        torch.log1p(q[1]),
        ((L < 0) != (llr < 0)).float().mean(1),           # bits flipped against the channel
        llr.abs().mean(1) / 4.0,                         # channel quality proxy
        touch.float().mean(1),                           # bits next to an unsatisfied check
        (c2v_e * s_e < 0).float().mean(1),               # edge messages disagreeing with the decision
        (torch.tanh((c2v_e / 2).clamp(-15, 15)) * s_e).mean(1),
        (a < 1.0).float().mean(1),
    ], 1)
    return f


class RuleScorer:
    """score = unsatisfied-check fraction (larger -> give up)."""
    name = "rule: syndrome weight"

    def __init__(self, g):
        self.g = g

    def __call__(self, llr, L, c2v_e, stats=None):
        if stats is not None:
            return stats[:, 0]
        n, m, g = self.g.n, self.g.m, self.g
        hard = (L[:, :n] < 0).float()
        unsat = torch.zeros(hard.shape[0], m, device=L.device).index_add_(1, g.e_c, hard[:, g.e_v]).remainder_(2)
        return unsat.mean(1)


class _Norm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.register_buffer("mu", torch.zeros(d))
        self.register_buffer("sd", torch.ones(d))

    def fit(self, x):
        self.mu.copy_(x.mean(0))
        self.sd.copy_(x.std(0).clamp_min(1e-4))

    def forward(self, x):
        return (x - self.mu) / self.sd


class MLPScorer(nn.Module):
    name = "MLP on frame statistics"

    def __init__(self, h=64):
        super().__init__()
        self.norm = _Norm(N_STATS)
        self.net = nn.Sequential(nn.Linear(N_STATS, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 1))

    def forward(self, llr, L, c2v_e, stats):
        return self.net(self.norm(stats)).squeeze(-1)


def sgt_embed(m, llr, prior, L, v2c, c2v, g):
    """SparseGTBPDecoder.refine up to the final bit-token embeddings [B, k, d] (same code path, no head)."""
    mod = sys.modules[type(m).__module__]
    B, n = L.shape
    k = m.num_selected(n)
    s_all = mod._sign(L)
    hard = (L < 0).to(L.dtype)
    unsat = g.syndrome(hard)
    deg = g.vn_deg
    n_unsat = mod.scatter_sum(unsat[:, g.e_c], g.e_v, n)
    s_e = s_all[:, g.e_v]
    disagree = mod.scatter_sum((c2v * s_e < 0).to(L.dtype), g.e_v, n) / deg
    support = mod.scatter_sum(torch.tanh((c2v / 2).clamp(-15, 15)) * s_e, g.e_v, n) / deg
    with torch.no_grad():
        score = L.abs() if m.select == "llr" else L.abs() / (1.0 + n_unsat)
        idx = torch.topk(score, k, dim=1, largest=False, sorted=True).indices
    s = s_all.gather(1, idx)
    rel = lambda x: (x.gather(1, idx) * s / mod.LLR_SCALE).clamp(-mod.LLR_CLIP, mod.LLR_CLIP)
    dk = deg[idx]
    nu = n_unsat.gather(1, idx)
    rank = torch.arange(k, device=L.device, dtype=L.dtype).expand(B, k) / k
    syn_w = unsat.mean(1, keepdim=True).expand(B, k)
    f = torch.stack([rel(L), rel(llr), rel(prior), nu / dk, nu / 4.0, disagree.gather(1, idx),
                     support.gather(1, idx), syn_w, rank], -1)
    x = m.inp(f) + m.vn_emb(g.vn_type[idx])
    bias = None
    if m.struct_bias or m.attn == "local":
        Hk = mod._graph_cache(g)[idx]
        shared = torch.bmm(Hk, Hk.transpose(1, 2))
        bias = x.new_zeros(B, k, k, m.heads)
        if m.struct_bias:
            sh_u = torch.bmm(Hk * unsat[:, None, :], Hk.transpose(1, 2))
            pair = shared.clamp(max=mod.MAX_PAIR) * (mod.MAX_PAIR + 1) + sh_u.clamp(max=mod.MAX_PAIR)
            bias = m.pair_bias(pair.long())
        if m.attn == "local":
            bias = bias.masked_fill((shared == 0)[..., None], float("-inf"))
        bias = bias.permute(0, 3, 1, 2)
    if m.eec:
        x = m.eec_layers(x, L, unsat, idx, g)
    else:
        for blk in m.blocks:
            x = blk(x, bias)
        x = m.ln(x)
    return x


class SGTScorer(nn.Module):
    """The user's sparse GT encoder (copied, trainable) + mean / max token pooling + frame statistics -> logit."""
    name = "sparse GT readout"

    def __init__(self, sgt, g, k_frac=0.1, h=64):
        super().__init__()
        self.g = g
        self.sgt = copy.deepcopy(sgt)
        self.sgt.k_frac = k_frac
        self.sgt.train()
        for p in self.sgt.parameters():
            p.requires_grad_(True)
        d = self.sgt.ln.normalized_shape[0]
        self.norm = _Norm(N_STATS)
        self.read = nn.Sequential(nn.Linear(2 * d + N_STATS, h), nn.GELU(), nn.Linear(h, 1))

    def forward(self, llr, L, c2v_e, stats):
        g = self.g
        n = g.n
        Lr = L[:, :n].float()
        ce = c2v_e.float()
        x = sgt_embed(self.sgt, llr.float(), llr.float(), Lr, Lr[:, g.e_v] - ce, ce, g)
        z = torch.cat([x.mean(1), x.amax(1), self.norm(stats)], 1)
        return self.read(z).squeeze(-1)


def make_score_fn(scorer, g, pg, slices):
    """(llr, L, C_front_layout) -> score [B] (no grad), for the decoder gate."""
    def fn(llr, L, C):
        with torch.no_grad():
            ce = edge_c2v(pg, slices, C)
            st = frame_stats(llr, L, ce, g)
            return scorer(llr, L, ce, st)
    return fn


# ------------------------------------------------------------------------------------------------ data
def front_state(ref, llr):
    """(L [B, n], conv bool [B], C) of a PersistentHybrid's front, cloned (lean fronts reuse their buffers)."""
    n = llr.shape[1]
    if ref.lean:
        res = ref.front(llr, return_state="raw")
        L, used, conv, C = res[:4]
        conv = conv != 0
    else:
        L, used, conv, C = ref.front(llr, return_state=True)
    return L[:, :n].clone(), conv.clone().bool(), C.clone()


def collect(code, ref, decoders, ebnos, n_frames, batch, seed, keep=False, scorers=None, pg=None, slices=None,
            max_keep=None, min_err=0, max_frames=None):
    """Run ``decoders`` (name -> callable llr -> (L, used)) on the same frames. Returns per point bookkeeping:
    frames, non-tail errors per decoder, and for tail frames (unsolved after the front): labels y[name] (decoder
    fails), optionally the front states (keep=True) and scores (scorers: name -> callable(llr, L, c2v_e, stats)).
    ebnos: list; each batch draws one Eb/N0 from it (training band) unless a single value is given.
    Stops at n_frames, or (min_err > 0) once every decoder has >= min_err errors, capped at max_frames."""
    g = code.graph
    out = dict(frames=0, nontail_err={k: 0 for k in decoders}, y={k: [] for k in decoders}, ebno=[],
               scores={k: [] for k in (scorers or {})}, states=dict(llr=[], L=[], C=[]))
    i = 0
    cap = max_frames or n_frames
    while True:
        tot = {k: out["nontail_err"][k] + sum(int(t.sum()) for t in out["y"][k]) for k in decoders}
        if min_err > 0:
            if (min(tot.values()) >= min_err and out["frames"] >= n_frames) or out["frames"] >= cap:
                break
        elif out["frames"] >= n_frames:
            break
        if keep and max_keep is not None and sum(x.shape[0] for x in out["states"]["llr"]) >= max_keep:
            break                                        # training collection: enough stored tail frames
        torch.manual_seed(seed + i)
        e = ebnos[i % len(ebnos)] if len(ebnos) > 1 else ebnos[0]
        c, llr = code.sample(batch, e)
        L0, conv, C0 = front_state(ref, llr)
        tail = ~conv
        for k, dfn in decoders.items():
            L, _ = dfn(llr)
            err = ((L[:, :g.n] < 0).float() != c).any(1)
            out["nontail_err"][k] += int((err & conv).sum())
            out["y"][k].append(err[tail].cpu())
        rows = torch.nonzero(tail).squeeze(1)
        out["ebno"].append(torch.full((rows.numel(),), float(e)))
        if rows.numel():
            if scorers:
                acc = {k: [] for k in scorers}
                for j in range(0, rows.numel(), 512):           # chunks: the SGT's structural bias is [B, k, m]
                    r = rows[j:j + 512]
                    ce = edge_c2v(pg, slices, C0[r])
                    st = frame_stats(llr[r], L0[r], ce, g)
                    with torch.no_grad():
                        for k, s in scorers.items():
                            acc[k].append(s(llr[r], L0[r], ce, st).float().cpu())
                for k in scorers:
                    out["scores"][k].append(torch.cat(acc[k]))
            if keep and (max_keep is None or sum(x.shape[0] for x in out["states"]["llr"]) < max_keep):
                out["states"]["llr"].append(llr[rows].half())
                out["states"]["L"].append(L0[rows].half())
                out["states"]["C"].append(C0[rows].half())
        out["frames"] += batch
        i += 1
    out["y"] = {k: torch.cat(v) if v else torch.zeros(0, dtype=torch.bool) for k, v in out["y"].items()}
    out["ebno"] = torch.cat(out["ebno"]) if out["ebno"] else torch.zeros(0)
    out["scores"] = {k: torch.cat(v) if v else torch.zeros(0) for k, v in out["scores"].items()}
    if keep:
        out["states"] = {k: torch.cat(v) for k, v in out["states"].items()}
    return out


def auc(score, y):
    """Rank AUC of score for label y (1 = fail)."""
    y = y.bool()
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    r = torch.empty(score.numel())
    r[score.argsort()] = torch.arange(1, score.numel() + 1, dtype=torch.float)
    return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def threshold_for(score, y, allowed):
    """Give up when score > thr; thr chosen so that at most ``allowed`` non-failing tail frames are given up."""
    neg = score[~y.bool()].sort(descending=True).values
    if neg.numel() == 0:
        return -math.inf
    if allowed >= neg.numel():
        return -math.inf
    return float(neg[allowed])


def giveup_fer(rec, dec, score, thr):
    """FER of decoder ``dec`` with give-up (score > thr) on the tail frames of record ``rec``."""
    y = rec["y"][dec].bool()
    give = score > thr
    errs = rec["nontail_err"][dec] + int((y & ~give).sum()) + int(give.sum())
    return dict(fer=errs / rec["frames"], errors=errs, given_up=int(give.sum()),
                false_giveups=int((give & ~y).sum()), caught=int((give & y).sum()), fails_in_tail=int(y.sum()))


def mcnemar(a, b):
    """Exact two-sided binomial test on discordant counts."""
    n, k = a + b, min(a, b)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


# ------------------------------------------------------------------------------------------------ training
def train_scorer(model, data, y, g, pg, slices, minutes, batch, lr, log=None, val_frac=0.1, max_steps=None):
    """BCE training of an MLP / SGT scorer on stored tail-frame states. Returns history with validation AUC."""
    N = y.numel()
    nv = max(1, int(N * val_frac))
    perm = torch.randperm(N, generator=torch.Generator().manual_seed(0))
    tr, va = perm[nv:], perm[:nv]
    dev = data["llr"].device
    yd = y.float().to(dev)

    def feats(ix):
        llr, L, C = data["llr"][ix].float(), data["L"][ix].float(), data["C"][ix].float()
        ce = edge_c2v(pg, slices, C)
        return llr, L, ce, frame_stats(llr, L, ce, g)

    with torch.no_grad():   # statistics normalisation from the training split
        st = torch.cat([feats(tr[j:j + 2048])[3] for j in range(0, min(tr.numel(), 16384), 2048)])
        model.norm.fit(st)
    pos = float(yd[tr.to(dev)].mean())
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    t0, step, hist = time.time(), 0, []
    total = minutes * 60

    def val_auc():
        model.eval()
        s = []
        with torch.no_grad():
            for j in range(0, va.numel(), batch):
                ix = va[j:j + batch]
                s.append(model(*feats(ix)).float().cpu())
        model.train()
        return auc(torch.cat(s), y[va])

    while time.time() - t0 < total and (max_steps is None or step < max_steps):
        frac = (time.time() - t0) / total
        for gr in opt.param_groups:
            gr["lr"] = lr * 0.5 * (1 + math.cos(math.pi * min(1.0, frac)))
        ix = tr[torch.randint(0, tr.numel(), (batch,))]
        logit = model(*feats(ix))
        loss = F.binary_cross_entropy_with_logits(logit, yd[ix.to(dev)])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if step == 1 or step % 300 == 0:
            a = val_auc()
            hist.append(dict(step=step, sec=round(time.time() - t0, 1), loss=float(loss), val_auc=a))
            if log:
                log(f"      step {step:6d} {(time.time() - t0) / 60:6.1f} min  loss {float(loss):.4f}  val AUC {a:.4f}")
    a = val_auc()
    hist.append(dict(step=step, sec=round(time.time() - t0, 1), loss=float("nan"), val_auc=a))
    model.eval()
    return dict(steps=step, minutes=(time.time() - t0) / 60, history=hist, val_auc=a, pos_rate=pos,
                n_train=int(tr.numel()), n_val=int(nv))
