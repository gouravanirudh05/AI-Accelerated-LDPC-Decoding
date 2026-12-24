"""Inference engine for one BP run (or a schedule of runs with a module between them).

Differences to FastDAT_BP/fastdat/engine.py:
* **Compaction after every block** of ``check_every`` iterations, not only at stage
  boundaries. The active frames are gathered into a power-of-two bucket, so large
  batches stop paying for converged frames after at most ``check_every`` iterations
  (FastDAT lost 3-4x throughput at B = 1024 by computing masked frames until the end
  of a 10-iteration run). One device -> host read per block, as in FastDAT.
* The block may start with a **hook** (module call) that edits the state in place,
  e.g. a prior offset with messages kept (lh/hybrid.py). Hooks run at given iteration
  indices of the schedule, so a "run" is just a list of blocks.
* Works for flooding and layered decoders, fp32 or fp16 state.

Semantics as common.bp.bp_decode: a frame is frozen at the first iteration whose hard
decision satisfies all checks; output = its LLR at that iteration; ``used`` = number of
iterations it ran.
"""

import math

import torch


class Runner:
    def __init__(self, dec, iters, check_every=5, graph=True, compact=True, dtype=torch.float32,
                 hooks=None):
        """dec: lh.mp.MPDecoder. hooks: {iteration index: fn(state) -> None} run before
        that iteration (in place, inside the captured graph)."""
        self.dec, self.pg, self.iters = dec, dec.pg, iters
        self.blk = max(1, min(check_every or iters, iters))
        self.dtype, self.compact = dtype, compact
        self.hooks = hooks or {}
        dev = self.pg.bits.device
        self.graph = graph and dev.type == "cuda"
        # blocks: split at every K iterations and at every hook position
        cuts = sorted(set(list(range(0, iters, self.blk)) + [h for h in self.hooks if 0 < h < iters]))
        self.blocks = [(a, b) for a, b in zip(cuts, cuts[1:] + [iters])]
        self._graphs, self._bufs, self._pool = {}, {}, None
        self.stats = dict(calls=0, host_syncs=0)
        self.stats_from = 0   # first iteration whose round statistics a hook needs (set by lh.hybrid)

    # ------------------------------------------------------------- state
    def _alloc(self, S, dev):
        pg = self.pg
        z = lambda *s: torch.zeros(*s, device=dev, dtype=self.dtype)
        C = z(S, pg.m, pg.dc)          # one contiguous buffer; the per-group c2v tensors are views into it
        return dict(prior=z(S, pg.n), L=z(S, pg.n + 1), C=C, c2v=[C[:, a:b] for a, b in pg.slices],
                    used=torch.zeros(S, dtype=torch.long, device=dev),
                    done=torch.zeros(S, dtype=torch.bool, device=dev),
                    aux=self._aux_alloc(S, dev))

    def _aux_alloc(self, S, dev):
        """Extra per-frame state needed by hooks (statistics over the last round)."""
        n = self.pg.n
        return dict(hard8=torch.zeros(S, n, device=dev, dtype=torch.int8),
                    lmin=torch.zeros(S, n, device=dev, dtype=self.dtype),
                    lmax=torch.zeros(S, n, device=dev, dtype=self.dtype),
                    flips=torch.zeros(S, n, device=dev, dtype=self.dtype),
                    hard=torch.zeros(S, n, device=dev, dtype=torch.bool),
                    offset=torch.zeros(S, n, device=dev, dtype=self.dtype)) if self.hooks else {}

    def _buf(self, S, dev):
        if not self.graph:
            return self._alloc(S, dev)
        if S not in self._bufs:
            self._bufs[S] = self._alloc(S, dev)
        return self._bufs[S]

    @staticmethod
    def _tensors(st):
        yield "prior", st["prior"]
        yield "L", st["L"]
        yield "C", st["C"]                 # covers every c2v view
        yield "used", st["used"]
        yield "done", st["done"]
        for k, t in st["aux"].items():
            yield f"aux_{k}", t

    def _copy_rows(self, dst, src, sel, nb):
        """dst[:nb] = src[sel]; padding rows copy row 0 of dst and are marked done."""
        S = dst["done"].shape[0]
        for (_, d), (_, s) in zip(self._tensors(dst), self._tensors(src)):
            torch.index_select(s, 0, sel, out=d[:nb])
            if nb < S:
                d[nb:].copy_(d[:1].expand_as(d[nb:]))
        if nb < S:
            dst["done"][nb:] = True

    # ------------------------------------------------------------- one block
    def _block(self, st, a, b):
        dec, pg = self.dec, self.pg
        if a in self.hooks:
            self.hooks[a](self, st)
        L, c2v = st["L"], st["c2v"]
        aux = st["aux"]
        fast = hasattr(dec, "iterate_inplace")   # one-launch iteration (lh.persistent.LayeredFusedDecoder)
        for t in range(a, b):
            act = ~st["done"]
            if fast:
                ok = dec.iterate_inplace(st, t, act, bool(aux) and t >= self.stats_from)
            else:
                nL, nc = dec.iterate(L, c2v, t, act.to(self.dtype))
                L.copy_(nL)
                for x, y in zip(c2v, nc):
                    x.copy_(y)
                if aux and t >= self.stats_from:
                    Ln = L[:, :pg.n]
                    aux["lmin"].copy_(torch.minimum(aux["lmin"], Ln))
                    aux["lmax"].copy_(torch.maximum(aux["lmax"], Ln))
                    h = Ln < 0
                    aux["flips"].add_((h != aux["hard"]).to(self.dtype))
                    aux["hard"].copy_(h)
                ok = (pg.syndrome(L) == 0).all(1)
            st["used"].add_(act.long())
            st["done"].logical_or_(ok & act)

    def _graph(self, st, S, a, b):
        key = (S, a, b)
        if key not in self._graphs:
            if self._pool is None:
                self._pool = torch.cuda.graph_pool_handle()
            snap = [t.clone() for _, t in self._tensors(st)]
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                self._block(st, a, b)
            torch.cuda.current_stream().wait_stream(s)
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr, pool=self._pool):
                self._block(st, a, b)
            for (_, t), v in zip(self._tensors(st), snap):
                t.copy_(v)
            self._graphs[key] = gr
        return self._graphs[key]

    def _run_block(self, st, S, a, b):
        if self.graph:
            self._graph(st, S, a, b).replay()
        else:
            self._block(st, a, b)

    def release(self):
        self._graphs.clear()
        self._bufs.clear()
        self._pool = None

    def _bucket(self, nb):
        return 1 << max(0, math.ceil(math.log2(nb)))

    # ------------------------------------------------------------- decode
    @torch.no_grad()
    def __call__(self, llr):
        """llr [B, n] -> (final LLR [B, n] fp32, iterations used [B])."""
        B, dev = llr.shape[0], llr.device
        self.stats["calls"] += 1
        S = self._bucket(B) if self.graph else B
        st = self._buf(S, dev)
        full_L = torch.nn.functional.pad(llr.float(), (0, 1))
        full_used = torch.zeros(B, dtype=torch.long, device=dev)
        ids = torch.arange(B, device=dev)
        self._init(st, llr, B)
        nb = B
        for bi, (a, b) in enumerate(self.blocks):
            self._run_block(st, S, a, b)
            if bi == len(self.blocks) - 1:
                break
            # one device -> host read per block
            act = torch.nonzero(~st["done"][:nb]).squeeze(1)
            self.stats["host_syncs"] += 1
            na = act.numel()
            if na == 0:
                break
            if self.compact and self._bucket(na) < S:
                full_L.index_copy_(0, ids, st["L"][:nb].float())
                full_used.index_copy_(0, ids, st["used"][:nb])
                S2 = self._bucket(na)
                st2 = self._buf(S2, dev)
                self._copy_rows(st2, st, act, na)
                ids, st, S, nb = ids[act], st2, S2, na
        full_L.index_copy_(0, ids, st["L"][:nb].float())
        full_used.index_copy_(0, ids, st["used"][:nb])
        return full_L[:, :self.pg.n], full_used

    def _init(self, st, llr, B):
        S = st["done"].shape[0]
        x = llr.to(self.dtype)
        st["prior"][:B].copy_(x)
        st["L"][:B, :self.pg.n].copy_(x)
        st["L"][:, self.pg.n] = 0
        for t in st["c2v"]:
            t.zero_()
        st["used"].zero_()
        st["done"].zero_()
        if B < S:
            st["prior"][B:].copy_(x[:1].expand(S - B, -1))
            st["L"][B:].copy_(st["L"][:1].expand(S - B, -1))
            st["done"][B:] = True
        # hook state (round statistics, offsets) is reset by a hook inside the captured graph
        # (lh.hybrid._hooks), so a decode that ends before the first hook pays nothing for it
