"""B = 1 latency path of the layered LatencyHybrid with every host-side step pre-recorded in CUDA graphs (exp22).

Exp 21 profiled tail frames at B = 1: of ~4-5 ms per tail frame about 2 ms was host-side PyTorch work (state hand-off,
expansion into K copies, buffer copies, host checks, the ml selection), ~0.55 ms per module call, ~1 ms iterations.
At B = 1 the tail always holds exactly one frame (F = 1, K rows), so every step has a static shape and can be
captured once:

  front   graphed RegBP (``front_iters`` layered iterations, one launch) -> all-converged flag (1-byte read)
  G_A     hand-off: K copies of (prior, L, C, used) into a static K-row KRunner state, stats reset (the T0 - Tr hook),
          then the Tr plain iterations (lh.regkernel.RoundKernel; the K rows are identical, so this equals phase A on
          the frame) -> stop flag
  G_r     learned round r < pert_rounds: module offsets (KRunner._round_hook) + Tr iterations (RoundKernel, grouped:
          copy 0 stops the frame, any copy from the last perturbation iteration on) -> stop flag
  G_end   offsets removed (KRunner._clear_hook) + the warm-started continuation (lh.regkernel.WarmTail) + selection
  G_sel   selection only (frame stopped early): the converged copy with the largest channel correlation, else the
          copy with the fewest unsatisfied checks (KRunner select="ml")
Host work per tail frame: one graph replay and one 1-byte read per stage. Same decoder as
PersistentHybrid(..., warm_tail=True, round_kernel=True) at B = 1; batches fall back to that object.
``compile_module``: the module is wrapped in torch.compile (fewer kernels inside its graph); falls back to eager.
"""

import torch

from .persistent import LayeredFusedDecoder, PersistentHybrid
from .regkernel import GraphedFront, RegBP


class FastHybridB1:
    def __init__(self, g, dec, front_iters, R, Tr, K, offset_fn, example, pert_rounds=4, warps=16,
                 compile_module=None, log=None, keep_offsets=False):
        self.ref = PersistentHybrid(g, dec, front_iters, R, Tr, K, offset_fn, layered_front=True, select="ml",
                                    pert_rounds=pert_rounds, fused_tail=True, lean=True,
                                    front=RegBP(g, front_iters, num_warps=warps), warm_tail=True, warm_warps=warps,
                                    round_kernel=True)
        self.tail = self.ref.tail                      # KRunner (T0 = Tr, R rounds) with round kernel + warm tail
        self.tail.keep_offsets = keep_offsets
        self.K, self.Tr, self.R = K, Tr, R
        self.pg = self.tail.pg
        self.stats = dict(calls=0, tail_frames=0)
        if compile_module is not None:                 # (module, attribute holder) -> torch.compile, eager fallback
            holder, attr = compile_module
            try:
                setattr(holder, attr, torch.compile(getattr(holder, attr), dynamic=False))
            except Exception as e:  # noqa: BLE001
                if log:
                    log(f"    torch.compile failed, eager module: {type(e).__name__}: {str(e)[:200]}")
        self.front = GraphedFront(RegBP(g, front_iters, num_warps=warps), example[:1])
        self._build(example[:1])
        self.gate_graph = None   # exp31: set_gate() -> one graph replay + 1-byte read decides "give up" after the front

    def set_gate(self, score_fn, thr, log=None):
        """exp31: give up on a frame unsolved after the front when score_fn(llr, L, C) > thr (copy-0 front output
        returned). score_fn runs on the front graph's static outputs, captured once; eager fallback if capture fails.
        The same rule goes to the batched fallback (self.ref.gate)."""
        dev = self.inp["llr"].device
        self.gate_thr = torch.full((1,), float(thr), device=dev)
        self.gate_flag = torch.zeros(1, dtype=torch.bool, device=dev)
        i = self.inp

        def f():
            self.gate_flag.copy_((score_fn(i["llr"], i["L"], i["C"]).float().view(-1)[:1] > self.gate_thr))
        self.gate_fn = f
        self.gate_graph = None
        try:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    f()
            torch.cuda.current_stream().wait_stream(s)
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                f()
            torch.cuda.synchronize()
            self.gate_graph = gr
        except Exception as e:  # noqa: BLE001
            torch.cuda.synchronize()
            if log:
                log(f"    gate capture failed, eager gate: {type(e).__name__}: {str(e)[:200]}")
        self.ref.gate = lambda llr, L, C: score_fn(llr, L, C).float().view(-1) > float(thr)
        self.gate_on = True
        return self

    def release(self):
        self.ref.release()

    # ------------------------------------------------------------------ graphs
    def _build(self, ex):
        tl, K, n, dev = self.tail, self.K, self.pg.n, ex.device
        self.st = st = tl._alloc(K, dev)
        aux = st["aux"]
        # inputs = the front graph's static tensors (its input LLR buffer and its outputs): no copies at decode time
        fL, fused, _, fC, _ = self.front.gr.out
        self.inp = dict(llr=self.front.gr.x, L=fL, C=fC, used=fused)
        self.out_L = torch.zeros(1, n, device=dev)
        self.out_used = torch.zeros(1, dtype=torch.long, device=dev)
        self.flag = torch.zeros(1, dtype=torch.bool, device=dev)
        T0, Tr = tl.T0, tl.Tr
        rounds = [T0 + r * Tr for r in range(tl.pert)]

        def g_a():
            i = self.inp
            st["prior"].copy_(i["llr"].expand(K, n))
            st["L"][:, :n].copy_(i["L"].expand(K, n))
            st["L"][:, n] = 0
            st["C"].copy_(i["C"].expand(K, -1, -1))
            st["used"].copy_(i["used"].long().expand(K))
            st["done"].zero_()
            aux["copy"].copy_(torch.arange(K, device=dev))
            aux["grp"].zero_()
            aux["stop"].zero_()
            from .hybrid import _reset_stats
            _reset_stats(st, offsets=True)                               # hook at T0 - Tr
            tl.round_kernel(st, 0, T0, False, K, 0, tl.stats_from)       # phase A (rows identical)
            aux["stop"].copy_(st["done"])
            self.flag.copy_(aux["stop"][:1])

        def g_round(a):
            def f():
                tl._round_hook(st)
                tl.round_kernel(st, a, a + Tr, True, K, tl.pert_end - 1, tl.stats_from)
                self.flag.copy_(aux["stop"].all().view(1))
            return f

        def select():
            done = st["done"].view(1, K)
            unsat = self.pg.syndrome(st["L"]).sum(1).view(1, K).float()
            Lk = st["L"][:, :n]
            corr = (st["prior"] * torch.where(Lk < 0, -1.0, 1.0)).sum(1).view(1, K)
            key = torch.where(done, -corr, 1e9 + unsat)
            j = key.argmin(1)
            self.out_L.copy_(st["L"].index_select(0, j)[:, :n])
            self.out_used.copy_(st["used"].index_select(0, j))

        def g_end():
            a = tl.pert_end
            if tl.pert < tl.R:
                tl._clear_hook(st)
                tl.warm(st, K, K, tl.T0 + tl.R * Tr - a)
            select()

        self.g_a = self._capture(g_a)
        self.g_rounds = [self._capture(g_round(a)) for a in rounds]
        self.g_end = self._capture(g_end)
        self.g_sel = self._capture(select)

    def _capture(self, fn):
        snap = {k: v.clone() for k, v in self.tail._tensors(self.st)}
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(s)
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            fn()
        for k, v in self.tail._tensors(self.st):
            v.copy_(snap[k])
        torch.cuda.synchronize()
        return gr

    # ------------------------------------------------------------------ decode
    @torch.no_grad()
    def __call__(self, llr):
        if llr.shape[0] != 1:
            return self.ref(llr)
        self.stats["calls"] += 1
        L, used, conv, C, allc = self.front(llr)
        if bool(allc):
            return L, used
        if getattr(self, "gate_on", False):
            if self.gate_graph is not None:
                self.gate_graph.replay()
            else:
                self.gate_fn()
            if bool(self.gate_flag):
                self.stats["given_up"] = self.stats.get("given_up", 0) + 1
                return L, used
        self.stats["tail_frames"] += 1
        self.g_a.replay()
        if not bool(self.flag):
            for gr in self.g_rounds:
                gr.replay()
                if bool(self.flag):
                    break
            else:
                self.g_end.replay()
                return self.out_L, self.out_used
        self.g_sel.replay()
        return self.out_L, self.out_used
