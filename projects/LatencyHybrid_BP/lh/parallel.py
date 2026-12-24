"""K-parallel diversity at B = 1 (plan Track C): use the idle GPU width instead of more depth.

Schedule: T0 plain BP iterations on the batch (with per-block compaction, as Runner).
Frames still unsolved at T0 are expanded into K rows ("copies") of one bigger batch;
then R rounds of Tr iterations, BP messages kept; before every round each copy k gets
its own prior offset (copy 0 gets none = plain BP continuation, so the decoder can only
gain over BP on a frame, apart from a different valid codeword being found).
A frame stops as soon as ANY of its copies satisfies all checks (group-any inside the
captured graph, no host sync per iteration). Output per frame: the lowest-index copy that
converged, else the copy with the fewest unsatisfied checks.

Offset functions (``offset_fn(runner, st) -> [S, n]``):
* hand: PriorTilt random-sign offsets; every row draws its own random numbers;
* learned: OffsetNet with a copy embedding (lh.hybrid, n_copies = K), trained with a
  best-of-K loss (lh.train.train_kway) so that the copies become complementary.

At B = 1 a T4 is launch-bound (exp1: latency flat in n from 256 to 1408), so K copies cost
about the same wall time as one, while they explore K different perturbations.
"""

import torch

from .engine import Runner
from .hybrid import _reset_stats


class KRunner(Runner):
    def __init__(self, dec, T0, R, Tr, K, offset_fn, check_every=5, dtype=torch.float32, plain_copy0=None,
                 select="first", pert_rounds=None, warm=None, round_kernel=None):
        """select="first": a frame stops when any copy converges, that copy is the output (exp3-exp8).
        select="ml": during the first ``pert_rounds`` rounds (perturbation phase) a frame stops early only
        when its plain copy 0 converges; at the end of the perturbation phase and afterwards any converged
        copy stops it; offsets are removed after the perturbation phase (all copies continue as plain BP,
        messages kept); output = the converged copy with the largest channel correlation sum(llr * sign(L))
        (most likely codeword among the candidates), else the copy with the fewest unsatisfied checks."""
        self.T0, self.R, self.Tr, self.K, self.offset_fn = T0, R, Tr, K, offset_fn
        # warm (exp19): lh.regkernel.WarmTail -- with select="ml", every iteration after the perturbation phase runs
        # in one warm-started launch with a device-side "any copy converged" stop (no host syncs)
        self.warm = warm if select == "ml" else None
        # round_kernel (exp20): lh.regkernel.RoundKernel -- each block (Tr iterations + round statistics + stopping
        # rule) in one register-resident launch instead of one launch per iteration
        self.round_kernel = round_kernel
        self.plain_copy0 = (K > 1) if plain_copy0 is None else plain_copy0
        assert select in ("first", "ml")
        self.select = select
        self.pert = R if (pert_rounds is None or select == "first") else min(pert_rounds, R)
        self.pert_end = T0 + self.pert * Tr
        hooks = {T0 - Tr: (lambda runner, st: _reset_stats(st, offsets=True))}
        hooks.update({T0 + r * Tr: (KRunner._round_hook if r < self.pert else KRunner._clear_hook) for r in range(R)})
        super().__init__(dec, T0 + R * Tr, check_every=min(check_every, Tr), dtype=dtype, hooks=hooks)
        self._bufsB = {}
        self.stats_from = T0 - Tr

    # ------------------------------------------------------------- state
    def _aux_alloc(self, S, dev):
        a = super()._aux_alloc(S, dev)
        a.update(copy=torch.zeros(S, dtype=torch.long, device=dev),
                 grp=torch.arange(S, device=dev),
                 stop=torch.zeros(S, dtype=torch.bool, device=dev))
        return a

    def release(self):
        super().release()
        self._bufsB.clear()

    keep_offsets = False      # exp25: keep the last offsets for the rest of the tail (no clearing)
    diag = None               # exp25: dict of host-side counters filled by the batched path (ml select)

    def _clear_hook(self, st):
        """After the perturbation phase: remove the offsets (rows still running only)."""
        if self.keep_offsets:
            return
        aux, n = st["aux"], self.pg.n
        keep = (~(aux["stop"] | st["done"])).to(st["L"].dtype)[:, None]
        st["L"][:, :n].sub_(aux["offset"] * keep)
        aux["offset"].mul_(1 - keep)

    def _round_hook(self, st):
        aux, n = st["aux"], self.pg.n
        keep = (~(aux["stop"] | st["done"])).to(st["L"].dtype)[:, None]
        o = self.offset_fn(self, st).to(st["L"].dtype) * keep
        if self.plain_copy0:
            o = o * (aux["copy"] != 0).to(o.dtype)[:, None]
        st["L"][:, :n].add_((o - aux["offset"]) * keep)
        aux["offset"].copy_(torch.where(keep.bool(), o, aux["offset"]))
        _reset_stats(st)

    def _block(self, st, a, b):
        dec, pg, aux = self.dec, self.pg, st["aux"]
        if a in self.hooks:
            self.hooks[a](self, st)
        if self.round_kernel is not None and not self.round_kernel.emulate:
            grouped = a >= self.T0
            any_from = 0 if self.select == "first" else self.pert_end - 1
            self.round_kernel(st, a, b, grouped, self.K, any_from, self.stats_from)
            return
        L, c2v = st["L"], st["c2v"]
        grouped = a >= self.T0                   # copies exist only after T0
        if grouped:
            frozen = lambda: aux["stop"] | st["done"]      # a converged copy is frozen at its codeword
        else:
            frozen = lambda: st["done"]
        fast = hasattr(dec, "iterate_inplace")
        for t in range(a, b):
            act = ~frozen()
            if fast:
                ok = dec.iterate_inplace(st, t, act, t >= self.stats_from)
            else:
                nL, nc = dec.iterate(L, c2v, t, act.to(self.dtype))
                L.copy_(nL)
                for x, y in zip(c2v, nc):
                    x.copy_(y)
                if t >= self.stats_from:
                    Ln = L[:, :pg.n]
                    aux["lmin"].copy_(torch.minimum(aux["lmin"], Ln))
                    aux["lmax"].copy_(torch.maximum(aux["lmax"], Ln))
                    h = Ln < 0
                    aux["flips"].add_((h != aux["hard"]).to(self.dtype))
                    aux["hard"].copy_(h)
                ok = (pg.syndrome(L) == 0).all(1)
            st["used"].add_(act.long())
            ok = ok & act
            st["done"].logical_or_(ok)
            if grouped:
                z = torch.zeros_like(aux["grp"])
                if self.select == "first" or t >= self.pert_end - 1:
                    g = z.scatter_reduce(0, aux["grp"], st["done"].long(), "amax")
                else:                                         # perturbation phase: only copy 0 stops a frame
                    g = z.scatter_reduce(0, aux["grp"], (st["done"] & (aux["copy"] == 0)).long(), "amax")
                aux["stop"].logical_or_(g[aux["grp"]].bool())

    # ------------------------------------------------------------- decode
    @torch.no_grad()
    def __call__(self, llr, state=None):
        """state (optional): dict(L [B, n], c2v [list of group tensors], used [B]) to continue a BP run
        (lh.fused.FusedHybrid); llr stays the channel prior."""
        B, dev, n, K = llr.shape[0], llr.device, self.pg.n, self.K
        self.stats["calls"] += 1
        S = self._bucket(B) if self.graph else B
        st = self._buf(S, dev)
        full_L = torch.nn.functional.pad(llr.float(), (0, 1))
        full_used = torch.zeros(B, dtype=torch.long, device=dev)
        ids = torch.arange(B, device=dev)
        self._init(st, llr, B)
        if state is not None:
            st["L"][:B, :n].copy_(state["L"])
            for t, c in zip(st["c2v"], state["c2v"]):
                t[:B].copy_(c)
            st["used"][:B].copy_(state["used"])
            full_L[:, :n].copy_(state["L"])
            full_used.copy_(state["used"])
        nb = B
        phaseA = [(a, b) for a, b in self.blocks if a < self.T0]
        phaseB = [(a, b) for a, b in self.blocks if a >= self.T0]
        for bi, (a, b) in enumerate(phaseA):
            self._run_block(st, S, a, b)
            act = torch.nonzero(~st["done"][:nb]).squeeze(1)
            self.stats["host_syncs"] += 1
            na = act.numel()
            if na == 0:
                break
            if self.compact and bi < len(phaseA) - 1 and self._bucket(na) < S:
                full_L.index_copy_(0, ids, st["L"][:nb].float())
                full_used.index_copy_(0, ids, st["used"][:nb])
                S2 = self._bucket(na)
                st2 = self._buf(S2, dev)
                self._copy_rows(st2, st, act, na)
                ids, st, S, nb = ids[act], st2, S2, na
                act = torch.arange(na, device=dev)
        full_L.index_copy_(0, ids, st["L"][:nb].float())
        full_used.index_copy_(0, ids, st["used"][:nb])
        if not phaseA:
            act = torch.arange(nb, device=dev)
        F = act.numel()                          # active rows from the last check (no extra sync)
        if F == 0 or not phaseB:
            return full_L[:, :n], full_used
        # ---- expand the F unsolved frames into F*K rows (frame-major)
        FK = F * K
        S2 = self._bucket(FK) if self.graph else FK
        if S2 not in self._bufsB:
            self._bufsB[S2] = self._alloc(S2, dev)
        st2 = self._bufsB[S2]
        self._copy_rows(st2, st, act.repeat_interleave(K), FK)
        r = torch.arange(S2, device=dev)
        aux = st2["aux"]
        aux["copy"].copy_(r % K)
        aux["grp"].copy_(torch.where(r < FK, r // K, r))
        aux["stop"].copy_(st2["done"])
        fids = ids[act]
        for bi, (a, b) in enumerate(phaseB):
            if self.warm is not None and a >= self.pert_end:
                self._clear_hook(st2)                      # the hook of block a (offsets off), then one launch
                self.warm(st2, FK, K, self.T0 + self.R * self.Tr - a)
                break
            self._run_block(st2, S2, a, b)
            if bi < len(phaseB) - 1:
                self.stats["host_syncs"] += 1
                if bool(aux["stop"][:FK].all()):
                    break
        # ---- pick one copy per frame
        done = st2["done"][:FK].view(F, K)
        unsat = self.pg.syndrome(st2["L"][:FK]).sum(1).view(F, K).float()
        if self.select == "ml":
            Lk = st2["L"][:FK, :n].float()
            corr = (st2["prior"][:FK].float() * torch.where(Lk < 0, -1.0, 1.0)).sum(1).view(F, K)
            key = torch.where(done, -corr, 1e9 + unsat)
        else:
            key = torch.where(done, torch.arange(K, device=dev, dtype=torch.float32).expand(F, K), K + unsat)
        if self.diag is not None and self.select == "ml":
            hard = (st2["L"][:FK, :n] < 0).view(F, K, n)
            same0 = (hard == hard[:, :1]).all(2)                                  # [F, K] same codeword as copy 0
            pert_conv = done[:, 1:]
            d = self.diag
            d["tail_frames"] = d.get("tail_frames", 0) + F
            d["copy0_conv"] = d.get("copy0_conv", 0) + int(done[:, 0].sum())
            d["any_pert_conv"] = d.get("any_pert_conv", 0) + int(pert_conv.any(1).sum())
            d["pert_conv_new_cw"] = d.get("pert_conv_new_cw", 0) + int(
                (pert_conv & ~(same0[:, 1:] & done[:, :1])).any(1).sum())          # converged to a cw copy 0 lacks
            d["chosen_not0"] = d.get("chosen_not0", 0) + int((key.argmin(1) != 0).sum())
            cw = torch.where(done[..., None], hard, torch.zeros_like(hard))
            nd = torch.zeros(F, device=dev)
            for k in range(K):     # distinct converged codewords per frame
                newk = done[:, k] & ~((cw[:, :k] == cw[:, k:k + 1]).all(2) & done[:, :k]).any(1)
                nd += newk.float()
            d["distinct_cw_sum"] = d.get("distinct_cw_sum", 0) + float(nd.sum())
        rows = torch.arange(F, device=dev) * K + key.argmin(1)
        full_L.index_copy_(0, fids, st2["L"][rows].float())
        full_used.index_copy_(0, fids, st2["used"][rows])
        return full_L[:, :n], full_used


def hand_offsets(pt):
    """offset_fn from a lh.hybrid.PriorTiltHand (parameters only)."""
    def fn(runner, st):
        aux = st["aux"]
        return pt.offsets(st["L"], aux["lmin"], aux["lmax"], aux["flips"])
    return fn


def diag_offsets(fn, K, dev):
    """Wrap an offset_fn: device-side (CUDA-graph safe) sums per copy of mean(o^2), mean(prior^2), live rows."""
    acc = torch.zeros(3, K, device=dev)

    def g(runner, st):
        o = fn(runner, st)
        aux = st["aux"]
        S = o.shape[0]
        real = aux["grp"] == torch.arange(S, device=o.device) // K        # padding rows have grp = row index
        live = ((~(aux["stop"] | st["done"])) & real).float()
        c = aux["copy"] % K
        acc[0].index_add_(0, c, o.float().pow(2).mean(1) * live)
        acc[1].index_add_(0, c, st["prior"].float().pow(2).mean(1) * live)
        acc[2].index_add_(0, c, live)
        return o
    g.acc = acc
    return g


def gauss_offsets(sigma):
    """offset_fn: untrained noisy-prior ensemble. Every row gets sigma * rms(llr) * N(0, 1) on every bit
    (copy 0 stays plain through plain_copy0). Baseline for the learned module (exp24)."""
    def fn(runner, st):
        pr = st["prior"]
        rms = pr.float().pow(2).mean(1, keepdim=True).sqrt()
        return (sigma * rms * torch.randn_like(pr.float())).to(pr.dtype)
    return fn


def gauss_shared_offsets(sigma, K):
    """exp28: like gauss_offsets, but all K rows of a frame get the SAME draw (rows are frame-major with stride K), so the
    perturbed copies are identical to each other. Tests whether diversity among copies matters."""
    def fn(runner, st):
        pr = st["prior"]
        S = pr.shape[0]
        p0 = pr[0:S:K].float()                       # copy-0 row of every frame (all copies share the channel llr)
        rms = p0.pow(2).mean(1, keepdim=True).sqrt()
        return (sigma * rms * torch.randn_like(p0)).repeat_interleave(K, 0).to(pr.dtype)
    return fn


def learned_offsets(hyb, chunk=None):
    """offset_fn from a lh.hybrid.Hybrid whose OffsetNet has n_copies > 0. chunk: rows per module call
    (bounds the memory of OffsetNetV2's [rows, m, dc, d] tensors on long codes)."""
    def one(st, a, b):
        aux = st["aux"]
        return hyb.net(hyb.ctx, st["L"][a:b], st["prior"][a:b], aux["lmin"][a:b], aux["lmax"][a:b],
                       aux["flips"][a:b], aux["offset"][a:b], float(hyb.Tr), copy=aux["copy"][a:b],
                       c2v=[c[a:b] for c in st["c2v"]])

    def fn(runner, st):
        S = st["L"].shape[0]
        if not chunk or S <= chunk:
            return one(st, 0, S)
        return torch.cat([one(st, i, min(S, i + chunk)) for i in range(0, S, chunk)])
    return fn
