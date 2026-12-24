"""Fused BP: one SPA / min-sum flooding iteration in TWO GPU kernels (Triton), plan item 1.

At B = 1 the T4 is launch-bound: lh.engine.Runner issues ~40 small kernels per iteration
(~0.15-0.2 ms per iteration on 5G 1408, exp1). Here one iteration is:

  K1 (one program per frame x check): reads the check's bits' a-posteriori LLR L and its old
     check-to-bit messages C; (a) adds the parity of the current hard decisions of its bits to
     the frame's unsatisfied-check counter U (= syndrome of L_t, the result of the previous
     iteration); (b) computes the new extrinsic messages (SPA or alpha * min-sum), stores them in
     C and atomically adds (new - old) into a per-bit accumulator D.
  K2 (one program per frame x bit block): if U == 0 the frame's previous result L_t already
     satisfies all checks -> mark it done and drop D (frozen at L_t, used = t, as
     common.bp.bp_decode); otherwise L += D (= prior + sum of the new messages) and used += 1.

A block of ``check_every`` iterations ends with a syndrome-only K1/K2 pair, then the host reads
the done flags once (and compacts the batch to a power-of-two bucket, as lh.engine.Runner).
Every block is captured as a CUDA graph per bucket size.

``emulate=True`` runs the same algorithm with PyTorch ops (CPU-testable, same semantics; used
by tests/test_mp.py to validate the algorithm, and on the GPU to validate the Triton kernels).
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
    def _k_check(L, C, D, U, done, bits, n, m, DC: tl.constexpr, BLOCK: tl.constexpr, RULE: tl.constexpr,
                 UPDATE: tl.constexpr, alpha):
        pid = tl.program_id(0)
        b = pid // m
        c = pid % m
        if tl.load(done + b) == 0:
            offs = tl.arange(0, BLOCK)
            inrow = offs < DC
            bit = tl.load(bits + c * DC + offs, mask=inrow, other=n)
            valid = inrow & (bit < n)
            Lv = tl.load(L + b * n + bit, mask=valid, other=0.0)
            par = tl.sum(((Lv < 0) & valid).to(tl.int32), 0) % 2
            tl.atomic_add(U + b, par)
            if UPDATE:
                cbase = (b * m + c) * DC
                cv = tl.load(C + cbase + offs, mask=valid, other=0.0)
                v = Lv - cv
                negv = ((v < 0) & valid).to(tl.int32)
                nneg = tl.sum(negv, 0)
                sign = 1.0 - 2.0 * ((nneg - negv) % 2).to(tl.float32)
                if RULE == 0:   # sum-product
                    x = tl.minimum(tl.maximum(v * 0.5, -15.0), 15.0)
                    t = 2.0 * tl.sigmoid(2.0 * x) - 1.0                     # tanh(v / 2)
                    t = tl.where(valid, t, 1.0)
                    logm = tl.log(tl.maximum(tl.abs(t), 1e-12))
                    s = tl.sum(logm, 0) - logm
                    p = sign * tl.exp(s)
                    p = tl.minimum(tl.maximum(p, -1.0 + 1e-7), 1.0 - 1e-7)
                    new = tl.log((1.0 + p) / (1.0 - p))                     # 2 atanh(p)
                else:           # alpha * min-sum
                    a = tl.where(valid, tl.abs(v), 3.0e4)
                    min1 = tl.min(a, 0)
                    arg = tl.argmin(a, 0)
                    a2 = tl.where(offs == arg, 3.0e4, a)
                    min2 = tl.min(a2, 0)
                    mag = tl.where(offs == arg, min2, min1)
                    new = alpha * sign * mag
                new = tl.where(valid, new, 0.0)
                tl.store(C + cbase + offs, new, mask=valid)
                tl.atomic_add(D + b * n + bit, new - cv, mask=valid)

    @triton.jit
    def _k_bit(L, D, U, Unext, done, used, n, NB, BLOCK: tl.constexpr, APPLY: tl.constexpr,
               NOCHECK: tl.constexpr):
        pid = tl.program_id(0)
        b = pid // NB
        blk = pid % NB
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        msk = offs < n
        if tl.load(done + b) == 0:
            u = tl.load(U + b)
            conv = (u == 0) & (NOCHECK == 0)
            if conv:
                tl.store(D + b * n + offs, tl.zeros([BLOCK], dtype=tl.float32), mask=msk)
                if blk == 0:
                    tl.store(done + b, 1)
            else:
                if APPLY:
                    dl = tl.load(D + b * n + offs, mask=msk, other=0.0)
                    lv = tl.load(L + b * n + offs, mask=msk, other=0.0)
                    tl.store(L + b * n + offs, lv + dl, mask=msk)
                    tl.store(D + b * n + offs, tl.zeros([BLOCK], dtype=tl.float32), mask=msk)
                    if blk == 0:
                        tl.store(used + b, tl.load(used + b) + 1)
            if blk == 0:
                tl.store(Unext + b, 0)


class FusedBP:
    """Flooding BP(iters) with early stopping, two kernels per iteration. g: TannerGraph."""

    def __init__(self, g, iters, check_every=5, rule="spa", alpha=0.75, graph=True, emulate=False):
        from .mp import PaddedGraph
        self.pg = PaddedGraph(g, groups=1)
        # flooding: checks in their original order is fine; use the sorted tables of PaddedGraph
        self.bits32 = self.pg.bits.to(torch.int32).contiguous()
        self.n, self.m, self.dc = self.pg.n, self.pg.m, self.pg.dc
        self.iters, self.K = iters, max(1, min(check_every, iters))
        self.rule, self.alpha = rule, float(alpha)
        self.emulate = emulate or not HAVE_TRITON or self.pg.bits.device.type != "cuda"
        self.graph = graph and not self.emulate
        self.BLOCK = 1 << max(1, math.ceil(math.log2(self.dc)))
        self.BB = 256
        self.NB = math.ceil(self.n / self.BB)
        self.blocks = [(a, min(a + self.K, iters)) for a in range(0, iters, self.K)]
        self._graphs, self._bufs, self._pool = {}, {}, None
        self.stats = dict(calls=0, host_syncs=0)

    # ---------------------------------------------------------------- state
    def _alloc(self, S, dev):
        f = lambda *s: torch.zeros(*s, device=dev, dtype=torch.float32)
        i = lambda *s: torch.zeros(*s, device=dev, dtype=torch.int32)
        return dict(L=f(S, self.n), C=f(S, self.m, self.dc), D=f(S, self.n), U=i(2, S), done=i(S), used=i(S))

    def _buf(self, S, dev):
        if not self.graph:
            return self._alloc(S, dev)
        if S not in self._bufs:
            self._bufs[S] = self._alloc(S, dev)
        return self._bufs[S]

    def release(self):
        self._graphs.clear()
        self._bufs.clear()
        self._pool = None

    # ---------------------------------------------------------------- one iteration
    def _k1(self, st, ui, update):
        S = st["done"].shape[0]
        if self.emulate:
            return self._k1_emul(st, ui, update)
        _k_check[(S * self.m,)](st["L"], st["C"], st["D"], st["U"][ui], st["done"], self.bits32, self.n, self.m,
                                DC=self.dc, BLOCK=self.BLOCK, RULE=0 if self.rule == "spa" else 1,
                                UPDATE=update, alpha=self.alpha)

    def _k2(self, st, ui, apply, nocheck=False):
        S = st["done"].shape[0]
        if self.emulate:
            return self._k2_emul(st, ui, apply, nocheck)
        _k_bit[(S * self.NB,)](st["L"], st["D"], st["U"][ui], st["U"][1 - ui], st["done"], st["used"], self.n,
                               self.NB, BLOCK=self.BB, APPLY=apply, NOCHECK=1 if nocheck else 0)

    def _k1_emul(self, st, ui, update):
        from .mp import cn_spa, min_extrinsic, _sign_extrinsic
        act = st["done"] == 0
        mask = self.pg.mask
        Lp = torch.nn.functional.pad(st["L"], (0, 1))[:, self.pg.bits]            # [S, m, dc]
        par = torch.remainder(((Lp < 0) & mask).sum(-1), 2).sum(1).to(torch.int32)
        st["U"][ui] += torch.where(act, par, torch.zeros_like(par))
        if update:
            v = Lp - st["C"]
            if self.rule == "spa":
                new = cn_spa(v, mask)
            else:
                new = torch.where(mask, self.alpha * _sign_extrinsic(v, mask) * min_extrinsic(v, mask), torch.zeros_like(v))
            new = torch.where(act[:, None, None], new, st["C"])
            delta = (new - st["C"]).reshape(new.shape[0], -1)
            st["C"].copy_(new)
            Dp = torch.nn.functional.pad(st["D"], (0, 1)).index_add_(1, self.pg.bits.reshape(-1), delta)
            st["D"].copy_(Dp[:, :self.n])

    def _k2_emul(self, st, ui, apply, nocheck=False):
        act = st["done"] == 0
        conv = act & (st["U"][ui] == 0) & (not nocheck)
        go = act & ~conv
        if apply:
            st["L"].copy_(torch.where(go[:, None], st["L"] + st["D"], st["L"]))
            st["used"] += go.to(torch.int32)
        st["D"].copy_(torch.where(act[:, None], torch.zeros_like(st["D"]), st["D"]))
        st["done"].copy_(torch.where(conv, torch.ones_like(st["done"]), st["done"]))
        st["U"][1 - ui].copy_(torch.where(act, torch.zeros_like(st["U"][1 - ui]), st["U"][1 - ui]))

    def _block(self, st, a, b):
        """Iterations a..b-1 (U ping-pong by iteration parity), then a syndrome-only check of L_b."""
        for t in range(a, b):
            ui = t % 2
            self._k1(st, ui, True)
            self._k2(st, ui, True, nocheck=(t == 0))   # the channel decision itself is never checked
        ui = b % 2
        self._k1(st, ui, False)
        self._k2(st, ui, False)

    def _run(self, st, S, a, b):
        if not self.graph:
            return self._block(st, a, b)
        key = (S, a, b)
        if key not in self._graphs:
            if self._pool is None:
                self._pool = torch.cuda.graph_pool_handle()
            snap = {k: v.clone() for k, v in st.items()}
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                self._block(st, a, b)
            torch.cuda.current_stream().wait_stream(s)
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr, pool=self._pool):
                self._block(st, a, b)
            for k in st:
                st[k].copy_(snap[k])
            self._graphs[key] = gr
        self._graphs[key].replay()

    @staticmethod
    def _bucket(nb):
        return 1 << max(0, math.ceil(math.log2(nb)))

    @torch.no_grad()
    def __call__(self, llr, return_state=False, lazy=False):
        """-> (L [B, n], used [B]); with return_state also (done [B] bool, C [B, m, dc] check messages in
        lh.mp.PaddedGraph(groups=1) order, i.e. the c2v state lh.engine / lh.parallel use)."""
        B, dev = llr.shape[0], llr.device
        self.stats["calls"] += 1
        S = self._bucket(B) if self.graph else B
        st = self._buf(S, dev)
        st["L"][:B].copy_(llr.float())
        if B < S:
            st["L"][B:].zero_()
        st["C"].zero_()
        st["D"].zero_()
        st["U"].zero_()
        st["used"].zero_()
        st["done"].zero_()
        if B < S:
            st["done"][B:] = 1
        full_L = llr.float().clone()
        full_used = torch.zeros(B, dtype=torch.long, device=dev)
        full_done = torch.zeros(B, dtype=torch.int32, device=dev) if return_state else None
        full_C = torch.zeros(B, self.m, self.dc, device=dev) if return_state else None
        ids = torch.arange(B, device=dev)
        nb = B
        self._na, self._last = 0, None
        for bi, (a, b) in enumerate(self.blocks):
            self._run(st, S, a, b)
            last = bi == len(self.blocks) - 1
            if last and not lazy:
                break
            act = torch.nonzero(st["done"][:nb] == 0).squeeze(1)
            self.stats["host_syncs"] += 1
            na = act.numel()
            if na == 0 or last:
                # lazy: remember where the unsolved frames' state lives (no copy unless a wrapper asks)
                self._na, self._last = na, (st, ids, nb, act)
                break
            if (self._bucket(na) < S) if self.graph else (na < nb):
                full_L.index_copy_(0, ids, st["L"][:nb])
                full_used.index_copy_(0, ids, st["used"][:nb].long())
                if return_state:
                    full_done.index_copy_(0, ids, st["done"][:nb])
                    full_C.index_copy_(0, ids, st["C"][:nb])
                S2 = self._bucket(na) if self.graph else na
                st2 = self._buf(S2, dev)
                for k in ("L", "C", "D", "done", "used"):
                    torch.index_select(st[k], 0, act, out=st2[k][:na])
                st2["U"][:, :na].copy_(st["U"][:, act])
                if na < S2:
                    st2["done"][na:] = 1
                ids, st, S, nb = ids[act], st2, S2, na
        full_L.index_copy_(0, ids, st["L"][:nb])
        full_used.index_copy_(0, ids, st["used"][:nb].long())
        if return_state:
            full_done.index_copy_(0, ids, st["done"][:nb])
            full_C.index_copy_(0, ids, st["C"][:nb])
            return full_L, full_used, full_done.bool(), full_C
        return full_L, full_used


class FusedHybrid:
    """Fused BP for the first T0 - Tr iterations (where almost every frame converges), then the frames
    still unsolved continue in lh.parallel.KRunner: Tr plain iterations (round statistics), then R rounds
    of Tr iterations with K copies and learned prior offsets, BP messages kept throughout. Total cap
    T0 + R Tr, identical schedule to KRunner(T0, R, Tr, K); with zero offsets identical to BP(T0 + R Tr)."""

    def __init__(self, g, dec, T0, R, Tr, K, offset_fn, check_every=10, emulate=False, select="first",
                 pert_rounds=None):
        from .parallel import KRunner
        assert T0 > Tr and dec.pg.G == 1
        self.fused = FusedBP(g, T0 - Tr, check_every=check_every, emulate=emulate)
        self.tail = KRunner(dec, Tr, R, Tr, K, offset_fn, check_every=Tr, select=select, pert_rounds=pert_rounds)
        self.n = g.n
        self.stats = dict(calls=0, tail_frames=0)

    def release(self):
        self.fused.release()
        self.tail.release()

    @torch.no_grad()
    def __call__(self, llr):
        self.stats["calls"] += 1
        L, used = self.fused(llr, lazy=True)
        if self.fused._na == 0:            # every frame converged in the fused part: no extra work at all
            return L, used
        st, ids, nb, act = self.fused._last
        rows = ids[act]
        C = st["C"][act]
        self.stats["tail_frames"] += rows.numel()
        L2, used2 = self.tail(llr[rows], state=dict(L=L[rows], c2v=[C], used=used[rows]))
        L[rows] = L2
        used[rows] = used2
        return L, used


class FusedSGT:
    """BP-SGT (trained SparseGTBPDecoder, restart schedule) with every BP run done by FusedBP:
    fused BP(T) -> SGT refine on the unsolved frames -> fused BP(T) from the new prior (c2v = 0) -> ..."""

    def __init__(self, g, model, stages, T, check_every=10, emulate=False):
        from .mp import PaddedGraph
        self.g, self.model, self.stages, self.T = g, model, stages, T
        self.fused = FusedBP(g, T, check_every=check_every, emulate=emulate)
        self.pg = self.fused.pg

    def release(self):
        self.fused.release()

    @torch.no_grad()
    def __call__(self, llr):
        g, pg = self.g, self.pg
        B = llr.shape[0]
        out = llr.float().clone()
        used = torch.zeros(B, dtype=torch.long, device=llr.device)
        ids = torch.arange(B, device=llr.device)
        x, prior = llr.float(), llr.float()
        for s in range(self.stages + 1):
            L, u = self.fused(prior, lazy=s < self.stages)
            out[ids] = L
            used[ids] += u
            if s == self.stages or self.fused._na == 0:
                break
            st, fids, nb, act = self.fused._last
            keep = fids[act]
            C = st["C"][act]
            ids, x, prior, L = ids[keep], x[keep], prior[keep], L[keep]
            c2v = pg.edge_messages([C])
            v2c = L[:, g.e_v] - c2v
            prior = self.model.refine_chunked(x, prior, L, v2c, c2v, g)
        return out, used
