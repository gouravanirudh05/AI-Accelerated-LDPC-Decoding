"""Persistent BP: ONE kernel launch per decode, one Triton program per codeword (plan items 2 + 3).

lh.fused.FusedBP needs 2 launches per iteration and a host round trip every few iterations. Here the
whole decode of a codeword runs inside one program: it loops over iterations, runs every check of the
code (tile = one base-graph row = Z checks x dc, so every bit appears at most once per tile), checks the
syndrome after each iteration on the device and exits when it is satisfied (early stop without any
host sync). The B codewords of a batch are B independent programs.

Schedules (checks in lh.mp.PaddedGraph order; tile t = base row t):
  layered=True   row-layered SPA: for each tile, v = L - c_old, c_new = SPA(v), L = v + c_new
                 (= lh.mp.MPDecoder(groups="all") exactly);
  layered=False  flooding SPA in two passes per iteration: pass 1 computes every tile's new messages from
                 the old L (stored in C2), pass 2 applies L += c_new - c_old tile by tile (= common.bp).
Semantics as common.bp.bp_decode: the channel decision is never checked; a frame stops at the first
iteration whose hard decision satisfies all checks (used = that iteration), else runs ``iters``.

Every tile ends with tl.debug_barrier() (__syncthreads), so the next tile of the same program reads the
updated L. Requires max tile (Z x dc) <= 8192 elements (true for the 5G codes used here).
"""

import math

import torch

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:  # noqa: BLE001
    HAVE_TRITON = False


if HAVE_TRITON:
    @triton.jit
    def _spa(v, valid):
        negv = ((v < 0) & valid).to(tl.int32)
        nneg = tl.sum(negv, 1)[:, None]
        sign = 1.0 - 2.0 * ((nneg - negv) % 2).to(tl.float32)
        x = tl.minimum(tl.maximum(v, -30.0), 30.0)
        t = 2.0 * tl.sigmoid(x) - 1.0                                  # tanh(v / 2)
        t = tl.where(valid, t, 1.0)
        logm = tl.log(tl.maximum(tl.abs(t), 1e-12))
        s = tl.sum(logm, 1)[:, None] - logm
        p = sign * tl.exp(s)
        p = tl.minimum(tl.maximum(p, -1.0 + 1e-7), 1.0 - 1e-7)
        return tl.where(valid, tl.log((1.0 + p) / (1.0 - p)), 0.0)      # 2 atanh(p)

    @triton.jit
    def _k_persistent(L, C, C2, used, conv_out, bits, tstart, tcount, n, m, NT, maxit, ET, W, TL, NTY,
                      DC: tl.constexpr, BC: tl.constexpr, BD: tl.constexpr, LAYERED: tl.constexpr,
                      WEIGHTED: tl.constexpr):
        b = tl.program_id(0)
        offc = tl.arange(0, BC)[:, None]
        offd = tl.arange(0, BD)[None, :]
        zero = tl.sum(tl.zeros([BC], dtype=tl.int32), 0)                # int32 scalar (loop-carried types)
        it = zero
        conv = zero
        while (it < maxit) & (conv == 0):
            if LAYERED:
                for t in range(NT):
                    s0 = tl.load(tstart + t)
                    cnt = tl.load(tcount + t)
                    rows = s0 + offc
                    msk = (offc < cnt) & (offd < DC)
                    bit = tl.load(bits + rows * DC + offd, mask=msk, other=n)
                    valid = msk & (bit < n)
                    Lv = tl.load(L + b * n + bit, mask=valid, other=0.0)
                    cp = C + (b * m + rows) * DC + offd
                    cv = tl.where(it > 0, tl.load(cp, mask=valid, other=0.0), 0.0)   # C starts at 0: no memset
                    v = Lv - cv
                    new = _spa(v, valid)
                    if WEIGHTED:   # neural SPA: weight per (iteration, base-graph edge type)
                        et = tl.load(ET + rows * DC + offd, mask=valid, other=0)
                        new = new * tl.load(W + tl.minimum(it, TL - 1) * NTY + et, mask=valid, other=1.0)
                    tl.store(cp, new, mask=valid)
                    tl.store(L + b * n + bit, v + new, mask=valid)
                    tl.debug_barrier()
            else:
                for t in range(NT):                                    # pass 1: new messages from old L
                    s0 = tl.load(tstart + t)
                    cnt = tl.load(tcount + t)
                    rows = s0 + offc
                    msk = (offc < cnt) & (offd < DC)
                    bit = tl.load(bits + rows * DC + offd, mask=msk, other=n)
                    valid = msk & (bit < n)
                    Lv = tl.load(L + b * n + bit, mask=valid, other=0.0)
                    cv = tl.where(it > 0, tl.load(C + (b * m + rows) * DC + offd, mask=valid, other=0.0), 0.0)
                    new = _spa(Lv - cv, valid)
                    if WEIGHTED:
                        et = tl.load(ET + rows * DC + offd, mask=valid, other=0)
                        new = new * tl.load(W + tl.minimum(it, TL - 1) * NTY + et, mask=valid, other=1.0)
                    tl.store(C2 + (b * m + rows) * DC + offd, new, mask=valid)
                tl.debug_barrier()
                for t in range(NT):                                    # pass 2: L += c_new - c_old
                    s0 = tl.load(tstart + t)
                    cnt = tl.load(tcount + t)
                    rows = s0 + offc
                    msk = (offc < cnt) & (offd < DC)
                    bit = tl.load(bits + rows * DC + offd, mask=msk, other=n)
                    valid = msk & (bit < n)
                    cp = C + (b * m + rows) * DC + offd
                    cv = tl.where(it > 0, tl.load(cp, mask=valid, other=0.0), 0.0)
                    new = tl.load(C2 + (b * m + rows) * DC + offd, mask=valid, other=0.0)
                    Lv = tl.load(L + b * n + bit, mask=valid, other=0.0)
                    tl.store(L + b * n + bit, Lv + new - cv, mask=valid)
                    tl.store(cp, new, mask=valid)
                    tl.debug_barrier()
            it += 1
            unsat = zero
            for t in range(NT):                                        # syndrome of the new decision
                s0 = tl.load(tstart + t)
                cnt = tl.load(tcount + t)
                rows = s0 + offc
                msk = (offc < cnt) & (offd < DC)
                bit = tl.load(bits + rows * DC + offd, mask=msk, other=n)
                valid = msk & (bit < n)
                Lv = tl.load(L + b * n + bit, mask=valid, other=0.0)
                par = tl.sum(((Lv < 0) & valid).to(tl.int32), 1) % 2
                unsat += tl.sum(par, 0)
            conv = (unsat == 0).to(tl.int32)
        tl.store(used + b, it)
        tl.store(conv_out + b, conv)


class PersistentBP:
    """SPA BP(iters), early stopping on the device, one launch per decode. g: TannerGraph (5G code)."""

    def __init__(self, g, iters, layered=True, num_warps=4, emulate=False, reuse=False, weights_dec=None):
        # num_warps: threads per codeword program (4 = 128 threads); more warps parallelise each tile
        from .mp import MPDecoder
        self.dec = MPDecoder(g, "spa", groups="all")          # tiles = base rows (also the emulation)
        pg = self.dec.pg
        self.pg, self.iters, self.layered = pg, iters, layered
        self.n, self.m, self.dc = pg.n, pg.m, pg.dc
        self.bits32 = pg.bits.to(torch.int32).contiguous()
        dev = pg.bits.device
        self.tstart = torch.tensor([a for a, _ in pg.slices], dtype=torch.int32, device=dev)
        self.tcount = torch.tensor([b - a for a, b in pg.slices], dtype=torch.int32, device=dev)
        self.BC = 1 << max(1, math.ceil(math.log2(int(self.tcount.max()))))
        self.BD = 1 << max(1, math.ceil(math.log2(self.dc)))
        assert self.BC * self.BD <= 8192, "tile too large for one program"
        self.num_warps = num_warps
        self.emulate = emulate or not HAVE_TRITON or dev.type != "cuda"
        self.stats = dict(calls=0)
        # reuse=True: buffers are kept per batch size (no allocation / memset per decode); the returned tensors are
        # then views of those buffers and are overwritten by the next call with the same batch size.
        self.reuse, self._bufs = reuse, {}
        # weights_dec: a trained lh.mp.MPDecoder(rule="nspa", groups="all") -> neural layered SPA in the kernel
        self.wdec = weights_dec
        if weights_dec is not None:
            assert weights_dec.rule == "nspa" and torch.equal(weights_dec.pg.bits, pg.bits)
            self.W = weights_dec.weight.detach().float().contiguous()
            self.ET = pg.etype.to(torch.int32).contiguous()
            self.TL, self.NTY = self.W.shape
        else:
            self.W = torch.ones(1, device=dev)
            self.ET = torch.zeros(1, dtype=torch.int32, device=dev)
            self.TL, self.NTY = 1, 1

    def release(self):
        pass

    @torch.no_grad()
    def __call__(self, llr, return_state=False):
        """-> (L [B, n], used [B]); with return_state also (converged [B] bool, C [B, m, dc])."""
        self.stats["calls"] += 1
        if self.emulate:   # same algorithm with PyTorch ops (CPU tests), including the returned state
            dec = self.wdec if self.wdec is not None else (self.dec if self.layered else _flood(self))
            L, c2v = dec.pg.init_state(llr.float())
            done = torch.zeros(llr.shape[0], dtype=torch.bool, device=llr.device)
            used = torch.zeros(llr.shape[0], dtype=torch.long, device=llr.device)
            for t in range(self.iters):
                keep = ~done
                L, c2v = dec.iterate(L, c2v, t, keep.to(L.dtype))
                used += keep.long()
                done |= (dec.pg.syndrome(L) == 0).all(1)
                if bool(done.all()):
                    break
            if not return_state:
                return L[:, :self.n], used
            return L[:, :self.n], used, done, torch.cat(c2v, 1)
        B = llr.shape[0]
        if self.reuse:
            if B not in self._bufs:
                C0 = torch.empty(B, self.m, self.dc, device=llr.device)
                self._bufs[B] = dict(L=torch.empty(B, self.n, device=llr.device), C=C0,
                                     C2=torch.empty_like(C0) if not self.layered else C0,
                                     used=torch.empty(B, dtype=torch.int32, device=llr.device),
                                     conv=torch.empty(B, dtype=torch.int32, device=llr.device))
            bf = self._bufs[B]
            L, C, C2, used, conv = bf["L"], bf["C"], bf["C2"], bf["used"], bf["conv"]
            L.copy_(llr)
        else:
            L = llr.float().contiguous().clone()
            C = torch.empty(B, self.m, self.dc, device=llr.device)          # zero-initialised by the kernel
            C2 = torch.empty_like(C) if not self.layered else C
            used = torch.empty(B, dtype=torch.int32, device=llr.device)
            conv = torch.empty(B, dtype=torch.int32, device=llr.device)
        _k_persistent[(B,)](L, C, C2, used, conv, self.bits32, self.tstart, self.tcount, self.n, self.m,
                            len(self.pg.slices), self.iters, self.ET, self.W, self.TL, self.NTY,
                            DC=self.dc, BC=self.BC, BD=self.BD, LAYERED=self.layered,
                            WEIGHTED=self.wdec is not None, num_warps=self.num_warps)
        if return_state == "raw":            # int32 used / conv, no conversion kernels (PersistentHybrid fast check)
            return L, used, conv, C
        if return_state:
            return L, used.long(), conv.bool(), C
        return L, used.long()


def _flood(p):
    from .mp import MPDecoder
    if not hasattr(p, "_flood_dec"):
        p._flood_dec = MPDecoder(p.pg.g, "spa", groups=1)
    return p._flood_dec


class PersistentHybrid:
    """PersistentBP (one launch) for the first ``front_iters`` iterations, then the unsolved frames continue in
    lh.parallel.KRunner (flooding SPA: Tr plain iterations, R rounds of Tr with K copies and learned offsets,
    messages kept). With a flooding front and front_iters = T0 - Tr this is the schedule the module was trained
    on (KRunner(T0, R, Tr, K)); a layered front (about half the iterations for the same convergence) is an
    untrained-distribution variant. Check-message layouts of the two schedules are identical for 5G codes
    (checks are already ordered by base row), so the state is handed over without conversion."""

    def __init__(self, g, dec, front_iters, R, Tr, K, offset_fn, layered_front=False, select="ml",
                 pert_rounds=None, emulate=False, front_warps=4, fused_tail=False, tail_warps=16, lean=False,
                 front=None, warm_tail=False, warm_warps=16, round_kernel=False):
        """lean=True (exp14): front buffers reused, no memsets, and one 1-byte device->host read
        (conv.all()) to decide whether any frame needs the tail; the row list is built only then.
        front (exp16): a ready front object with the PersistentBP raw interface, e.g. lh.regkernel.RegBP or
        lh.regkernel.GraphedFront (which also returns the all-converged flag computed on the device)."""
        from .parallel import KRunner
        self.lean = (lean or front is not None) and not emulate
        self.front = front if front is not None else PersistentBP(
            g, front_iters, layered=layered_front, num_warps=front_warps, emulate=emulate, reuse=self.lean,
            weights_dec=dec if getattr(dec, "rule", "") == "nspa" else None)
        if fused_tail:   # tail iterations as one Triton launch each (layered decoder only)
            dec = LayeredFusedDecoder(dec, num_warps=tail_warps, emulate=emulate)
        self.slices = dec.pg.slices                         # flooding tail: one slice; layered tail: base rows
        assert torch.equal(self.front.pg.bits, dec.pg.bits), "check orders differ"
        warm = None
        if warm_tail:   # exp19: plain continuation of the tail in one warm-started register-resident launch
            from .regkernel import WarmTail
            base = dec.dec if isinstance(dec, LayeredFusedDecoder) else dec
            warm = WarmTail(base.pg, num_warps=warm_warps, emulate=emulate, dec=base)
        rk = None
        if round_kernel:   # exp20: each tail block (Tr iterations + statistics) in one register-resident launch
            from .regkernel import RoundKernel
            base = dec.dec if isinstance(dec, LayeredFusedDecoder) else dec
            rk = RoundKernel(base.pg, num_warps=warm_warps, emulate=emulate)
        self.tail = KRunner(dec, Tr, R, Tr, K, offset_fn, check_every=Tr, select=select, pert_rounds=pert_rounds,
                            warm=warm, round_kernel=rk)
        self.stats = dict(calls=0, tail_frames=0)
        self.gate = None        # exp31: callable(llr, L, C) -> bool [rows] "give up"; given-up rows keep the front output

    def release(self):
        self.tail.release()

    @torch.no_grad()
    def __call__(self, llr):
        self.stats["calls"] += 1
        if self.lean:
            res = self.front(llr, return_state="raw")
            L, used, conv, C = res[:4]
            allc = bool(res[4]) if len(res) > 4 else bool(conv.all())
            if allc:                                        # one 1-byte read; no extra kernels when all converged
                return L, used
            rows = torch.nonzero(conv == 0).squeeze(1)
            used = used.long()
        else:
            L, used, conv, C = self.front(llr, return_state=True)
            rows = torch.nonzero(~conv).squeeze(1)          # the only host sync of a decode that converges
            if rows.numel() == 0:
                return L, used
        if self.gate is not None:                           # exp31: per-frame give-up decision on the front state
            give = self.gate(llr[rows], L[rows], C[rows])
            self.stats["given_up"] = self.stats.get("given_up", 0) + int(give.sum())
            rows = rows[~give]
            if rows.numel() == 0:
                return L, used
        self.stats["tail_frames"] += rows.numel()
        Cr = C[rows]
        L2, used2 = self.tail(llr[rows], state=dict(L=L[rows], c2v=[Cr[:, a:b] for a, b in self.slices],
                                                    used=used[rows]))
        L[rows] = L2
        used[rows] = used2
        return L, used


# ----------------------------------------------------------------------------------------------------------
# One layered iteration for a whole batch of rows in ONE launch (used inside lh.engine.Runner / KRunner blocks,
# e.g. the tail of the layered hybrid): layered SPA pass over all tiles, syndrome, round statistics.

if HAVE_TRITON:
    @triton.jit
    def _k_layered_iter(L, C, keep, ok, lmin, lmax, flips, hard, bits, tstart, tcount, n, LS, m, NT, ET, W, WROW, NTY,
                        DC: tl.constexpr, BC: tl.constexpr, BD: tl.constexpr, BN: tl.constexpr, STATS: tl.constexpr,
                        WEIGHTED: tl.constexpr):
        b = tl.program_id(0)
        if tl.load(keep + b) != 0:
            offc = tl.arange(0, BC)[:, None]
            offd = tl.arange(0, BD)[None, :]
            for t in range(NT):
                s0 = tl.load(tstart + t)
                cnt = tl.load(tcount + t)
                rows = s0 + offc
                msk = (offc < cnt) & (offd < DC)
                bit = tl.load(bits + rows * DC + offd, mask=msk, other=n)
                valid = msk & (bit < n)
                Lv = tl.load(L + b * LS + bit, mask=valid, other=0.0)
                cp = C + (b * m + rows) * DC + offd
                cv = tl.load(cp, mask=valid, other=0.0)
                v = Lv - cv
                new = _spa(v, valid)
                if WEIGHTED:
                    et = tl.load(ET + rows * DC + offd, mask=valid, other=0)
                    new = new * tl.load(W + WROW * NTY + et, mask=valid, other=1.0)
                tl.store(cp, new, mask=valid)
                tl.store(L + b * LS + bit, v + new, mask=valid)
                tl.debug_barrier()
            unsat = tl.sum(tl.zeros([BC], dtype=tl.int32), 0)
            for t in range(NT):
                s0 = tl.load(tstart + t)
                cnt = tl.load(tcount + t)
                rows = s0 + offc
                msk = (offc < cnt) & (offd < DC)
                bit = tl.load(bits + rows * DC + offd, mask=msk, other=n)
                valid = msk & (bit < n)
                Lv = tl.load(L + b * LS + bit, mask=valid, other=0.0)
                unsat += tl.sum(tl.sum(((Lv < 0) & valid).to(tl.int32), 1) % 2, 0)
            tl.store(ok + b, (unsat == 0).to(tl.int8))
            if STATS:
                for s in range(0, n, BN):
                    offs = s + tl.arange(0, BN)
                    mk = offs < n
                    Lv = tl.load(L + b * LS + offs, mask=mk, other=0.0)
                    lo = tl.load(lmin + b * n + offs, mask=mk, other=0.0)
                    hi = tl.load(lmax + b * n + offs, mask=mk, other=0.0)
                    tl.store(lmin + b * n + offs, tl.minimum(lo, Lv), mask=mk)
                    tl.store(lmax + b * n + offs, tl.maximum(hi, Lv), mask=mk)
                    h = (Lv < 0).to(tl.int8)
                    ho = tl.load(hard + b * n + offs, mask=mk, other=0)
                    fl = tl.load(flips + b * n + offs, mask=mk, other=0.0)
                    tl.store(flips + b * n + offs, fl + (h != ho).to(tl.float32), mask=mk)
                    tl.store(hard + b * n + offs, h, mask=mk)
        else:
            tl.store(ok + b, 0)


class LayeredFusedDecoder:
    """Drop-in for lh.mp.MPDecoder(groups="all") inside lh.engine.Runner / lh.parallel.KRunner: same pg, same
    differentiable ``iterate`` (training), plus ``iterate_inplace`` = one Triton launch per iteration for all rows
    (layered SPA + syndrome + round statistics). ``emulate=True`` runs the same step with PyTorch ops."""

    def __init__(self, dec, num_warps=16, emulate=False):
        assert dec.rule in ("spa", "nspa") and dec.pg.G > 1, "layered (neural) SPA decoder expected"
        self.dec, self.pg, self.rule = dec, dec.pg, dec.rule
        pg = dec.pg
        dev = pg.bits.device
        self.bits32 = pg.bits.to(torch.int32).contiguous()
        self.tstart = torch.tensor([a for a, _ in pg.slices], dtype=torch.int32, device=dev)
        self.tcount = torch.tensor([b - a for a, b in pg.slices], dtype=torch.int32, device=dev)
        self.BC = 1 << max(1, math.ceil(math.log2(int(self.tcount.max()))))
        self.BD = 1 << max(1, math.ceil(math.log2(pg.dc)))
        self.num_warps = num_warps
        self.emulate = emulate or not HAVE_TRITON or dev.type != "cuda"
        if dec.rule == "nspa":
            self.W = dec.weight.detach().float().contiguous()
            self.ET = pg.etype.to(torch.int32).contiguous()
            self.TL, self.NTY = self.W.shape
        else:
            self.W, self.ET = torch.ones(1, device=dev), torch.zeros(1, dtype=torch.int32, device=dev)
            self.TL, self.NTY = 1, 1

    def parameters(self):
        return self.dec.parameters()

    def iterate(self, L, c2v, t, keep=None):
        return self.dec.iterate(L, c2v, t, keep)

    def iterate_inplace(self, st, t, keep, stats):
        """st: Runner state (L [S, n+1], C base [S, m, dc] behind st["c2v"], aux stats). keep: [S] bool.
        Updates st in place; returns ok [S] bool (all checks satisfied after this iteration, kept rows only)."""
        pg, aux, S = self.pg, st["aux"], st["L"].shape[0]
        if self.emulate:
            kf = keep.to(st["L"].dtype)
            nL, nc = self.dec.iterate(st["L"], st["c2v"], t, kf)
            st["L"].copy_(nL)
            for x, y in zip(st["c2v"], nc):
                x.copy_(y)
            if stats and aux:
                Ln = st["L"][:, :pg.n]
                aux["lmin"].copy_(torch.where(keep[:, None], torch.minimum(aux["lmin"], Ln), aux["lmin"]))
                aux["lmax"].copy_(torch.where(keep[:, None], torch.maximum(aux["lmax"], Ln), aux["lmax"]))
                h = Ln < 0
                aux["flips"].add_(((h != aux["hard"]) & keep[:, None]).to(aux["flips"].dtype))
                aux["hard"].copy_(torch.where(keep[:, None], h, aux["hard"]))
            return (pg.syndrome(st["L"]) == 0).all(1) & keep
        ok = torch.empty(S, dtype=torch.int8, device=st["L"].device)
        k8 = keep.to(torch.int8)
        dummy = st["L"]
        _k_layered_iter[(S,)](st["L"], st["C"], k8, ok,
                              aux["lmin"] if stats else dummy, aux["lmax"] if stats else dummy,
                              aux["flips"] if stats else dummy, aux["hard8"] if stats else k8,
                              self.bits32, self.tstart, self.tcount, pg.n, pg.n + 1, pg.m, len(pg.slices),
                              self.ET, self.W, min(t, self.TL - 1), self.NTY,
                              DC=pg.dc, BC=self.BC, BD=self.BD, BN=256, STATS=bool(stats),
                              WEIGHTED=self.rule == "nspa", num_warps=self.num_warps)
        if stats:
            aux["hard"].copy_(aux["hard8"].bool())
        return ok.bool()
