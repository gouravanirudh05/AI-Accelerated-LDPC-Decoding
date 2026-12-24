"""Register-resident persistent layered SPA and CUDA-graph launch (exp16).

lh.persistent.PersistentBP runs a whole decode in one program per codeword, but every tile of every iteration
reloads its bit indices from global memory (a dependent load in front of the L gather) and reads / writes its
check messages in global memory, and the syndrome is a second full pass over all tiles. Exp 14 also shows a
fixed cost of about 0.05-0.09 ms per B = 1 decode outside the kernel (Python, Triton launcher, small copies).

RegBP generates one Triton kernel per code (the tile list is unrolled at code-generation time):
  * bit indices, edge types and check messages of every tile stay in registers for the whole decode
    (each tile has its own power-of-two shape, so short extension rows do not pay for the longest row);
    only L (a gather by bit index) lives in global memory (L1/L2 resident);
  * the LLR -> L copy is done inside the kernel (no extra launch); messages start at zero in registers;
  * syndrome "pass": after each iteration, an unrolled straight-line pass over the tiles (independent loads,
    no barriers) -- same stopping rule as PersistentBP, so decisions and iteration counts must be identical;
    syndrome "inline": parities are taken at visit time inside the layered pass and a frame stops when an
    iteration had all parities satisfied AND no hard-decision flip (then visit-time signs are the final signs,
    so the output still satisfies every check); saves the extra pass, may stop one iteration later;
  * check messages are written to global memory only at exit, and only if requested (hybrid hand-off).

GraphedB1 replays any B = 1 decode through a CUDA graph (one graph launch instead of Python + Triton launches).
"""

import importlib.util
import math
import os
import sys
import tempfile
import hashlib

import torch

from .persistent import HAVE_TRITON

if HAVE_TRITON:
    import triton  # noqa: F401


def _p2(x):
    return 1 << max(1, math.ceil(math.log2(max(1, int(x)))))


def tile_shapes(pg):
    """[(s0, cnt, deg, BC, BD)] for every tile (= base row) of a layered PaddedGraph."""
    out = []
    for a, b in pg.slices:
        deg = int(pg.mask[a:b].sum(1).max())
        out.append((a, b - a, deg, _p2(b - a), _p2(deg)))
    return out


def _gen_source(kname, tiles, inline, weighted, store_c):
    T = len(tiles)
    L = []
    w = L.append
    w("import triton")
    w("import triton.language as tl")
    w("from lh.persistent import _spa")
    w("")
    w("")
    w("@triton.jit")
    w(f"def {kname}(LLR, L, Cout, out, bits, ET, W, n, m, maxit, TL, NTY, DC: tl.constexpr, NB: tl.constexpr):")
    w("    b = tl.program_id(0)")
    w("    bL = b * n")
    w("    for i0 in range(0, n, NB):                       # LLR -> L inside the kernel")
    w("        o = i0 + tl.arange(0, NB)")
    w("        tl.store(L + bL + o, tl.load(LLR + bL + o, mask=o < n, other=0.0), mask=o < n)")
    for t, (s0, cnt, deg, BC, BD) in enumerate(tiles):
        w(f"    oc{t} = tl.arange(0, {BC})[:, None]")
        w(f"    od{t} = tl.arange(0, {BD})[None, :]")
        w(f"    bit{t} = tl.load(bits + ({s0} + oc{t}) * DC + od{t}, mask=(oc{t} < {cnt}) & (od{t} < {deg}), other=n)")
        w(f"    ok{t} = bit{t} < n")
        w(f"    c{t} = tl.zeros([{BC}, {BD}], dtype=tl.float32)")
        if weighted:
            w(f"    et{t} = tl.load(ET + ({s0} + oc{t}) * DC + od{t}, mask=ok{t}, other=0)")
    w("    tl.debug_barrier()")
    w("    zero = tl.sum(tl.zeros([2], dtype=tl.int32), 0)")
    w("    it = zero")
    w("    conv = zero")
    w("    while (it < maxit) & (conv == 0):")
    w("        unsat = zero")
    if inline:
        w("        flips = zero")
    if weighted:
        w("        wrow = tl.minimum(it, TL - 1) * NTY")
    for t, (s0, cnt, deg, BC, BD) in enumerate(tiles):
        w(f"        Lv = tl.load(L + bL + bit{t}, mask=ok{t}, other=0.0)")
        w(f"        v = Lv - c{t}")
        w(f"        nw = _spa(v, ok{t})")
        if weighted:
            w(f"        nw = nw * tl.load(W + wrow + et{t}, mask=ok{t}, other=1.0)")
        w(f"        c{t} = nw")
        w("        Ln = v + nw")
        if inline:
            w(f"        unsat += tl.sum(tl.sum(((Lv < 0) & ok{t}).to(tl.int32), 1) % 2, 0)")
            w(f"        flips += tl.sum(tl.sum((((Ln < 0) != (Lv < 0)) & ok{t}).to(tl.int32), 1), 0)")
        w(f"        tl.store(L + bL + bit{t}, Ln, mask=ok{t})")
        w("        tl.debug_barrier()")
    w("        it += 1")
    if inline:
        w("        conv = ((unsat == 0) & (flips == 0)).to(tl.int32)")
    else:
        for t in range(T):
            w(f"        Ls{t} = tl.load(L + bL + bit{t}, mask=ok{t}, other=0.0)")
        for t in range(T):
            w(f"        unsat += tl.sum(tl.sum(((Ls{t} < 0) & ok{t}).to(tl.int32), 1) % 2, 0)")
        w("        conv = (unsat == 0).to(tl.int32)")
    w("    tl.store(out + 2 * b, it)")
    w("    tl.store(out + 2 * b + 1, conv)")
    if store_c:
        for t, (s0, cnt, deg, BC, BD) in enumerate(tiles):
            w(f"    tl.store(Cout + (b * m + {s0} + oc{t}) * DC + od{t}, c{t}, mask=ok{t})")
    return "\n".join(L) + "\n"


_CACHE = {}


def _kernel(tiles, inline, weighted, store_c):
    key = (tuple(tiles), inline, weighted, store_c)
    if key in _CACHE:
        return _CACHE[key]
    h = hashlib.sha1(repr(key).encode()).hexdigest()[:12]
    kname = f"_k_reg_{h}"
    src = _gen_source(kname, tiles, inline, weighted, store_c)
    d = os.path.join(tempfile.gettempdir(), "lh_regkernels")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{kname}.py")
    with open(path, "w") as f:                        # Triton needs a real source file (inspect.getsource)
        f.write(src)
    spec = importlib.util.spec_from_file_location(kname, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[kname] = mod
    spec.loader.exec_module(mod)
    _CACHE[key] = getattr(mod, kname)
    return _CACHE[key]


class RegBP:
    """Layered SPA BP(iters), register-resident, one launch per decode. Interface as lh.persistent.PersistentBP
    (buffers are always reused per batch size: returned tensors are overwritten by the next call)."""

    def __init__(self, g, iters, num_warps=16, inline=False, weights_dec=None, store_c=True, emulate=False):
        from .mp import MPDecoder
        self.dec = MPDecoder(g, "spa", groups="all")
        pg = self.dec.pg
        self.pg, self.iters, self.layered = pg, iters, True
        self.n, self.m, self.dc = pg.n, pg.m, pg.dc
        self.tiles = tile_shapes(pg)
        self.bits32 = pg.bits.to(torch.int32).contiguous()
        dev = pg.bits.device
        self.num_warps, self.inline, self.store_c = num_warps, inline, store_c
        self.emulate = emulate or not HAVE_TRITON or dev.type != "cuda"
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
        self.NB = min(1024, _p2(self.n))
        self._bufs = {}
        self.stats = dict(calls=0)
        self.kern = None if self.emulate else _kernel(self.tiles, inline, weights_dec is not None, store_c)

    def release(self):
        pass

    def _emulate(self, llr):
        dec = self.wdec if self.wdec is not None else self.dec
        L, c2v = dec.pg.init_state(llr.float())
        B = llr.shape[0]
        done = torch.zeros(B, dtype=torch.bool, device=llr.device)
        used = torch.zeros(B, dtype=torch.long, device=llr.device)
        for t in range(self.iters):
            keep = ~done
            hard0 = L[:, :self.n] < 0
            L, c2v = dec.iterate(L, c2v, t, keep.to(L.dtype))
            used += keep.long()
            ok = (dec.pg.syndrome(L) == 0).all(1)
            if self.inline:   # also no hard-decision flip in this iteration (visit-time parities = final ones)
                ok &= ((L[:, :self.n] < 0) == hard0).all(1)
            done |= ok
            if bool(done.all()):
                break
        return L[:, :self.n].contiguous(), used, done, torch.cat(c2v, 1)

    @torch.no_grad()
    def __call__(self, llr, return_state=False):
        self.stats["calls"] += 1
        if self.emulate:
            L, used, done, C = self._emulate(llr)
            if return_state == "raw":
                return L, used.int(), done.int(), C
            if return_state:
                return L, used, done, C
            return L, used
        B = llr.shape[0]
        if B not in self._bufs:
            self._bufs[B] = dict(L=torch.empty(B, self.n, device=llr.device),
                                 C=torch.empty(B, self.m, self.dc, device=llr.device) if self.store_c
                                 else torch.empty(1, device=llr.device),
                                 out=torch.empty(B, 2, dtype=torch.int32, device=llr.device))
        bf = self._bufs[B]
        x = llr if (llr.dtype == torch.float32 and llr.is_contiguous()) else llr.float().contiguous()
        self.kern[(B,)](x, bf["L"], bf["C"], bf["out"], self.bits32, self.ET, self.W, self.n, self.m, self.iters,
                        self.TL, self.NTY, DC=self.dc, NB=self.NB, num_warps=self.num_warps)
        used, conv = bf["out"][:, 0], bf["out"][:, 1]
        if return_state == "raw":
            return bf["L"], used, conv, bf["C"]
        if return_state:
            return bf["L"], used.long(), conv.bool(), bf["C"]
        return bf["L"], used.long()


class GraphedB1:
    """CUDA-graph replay of ``fn(x, *args)`` for a fixed input shape (B = 1 latency path). Other shapes fall back
    to the eager call. Outputs are static tensors (overwritten by the next replay)."""

    def __init__(self, fn, example, *args, extra=None):
        self.fn, self.args = fn, args
        self.x = example.detach().clone().float().contiguous()
        if self.x.device.type != "cuda":
            self.g = None
            return
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self._run()
        torch.cuda.current_stream().wait_stream(s)
        self.g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g):
            self.out = self._run(extra)
        torch.cuda.synchronize()

    def _run(self, extra=None):
        out = self.fn(self.x, *self.args)
        if extra is not None:
            out = tuple(out) + (extra(out),)
        return out

    def __call__(self, x, *args):
        if self.g is None or x.shape != self.x.shape:
            return self.fn(x, *(args or self.args))
        self.x.copy_(x)
        self.g.replay()
        return self.out


class GraphedBP:
    """B = 1 decode of a PersistentBP / RegBP through a CUDA graph; batches run eagerly (FER, throughput)."""

    def __init__(self, bp, example):
        self.bp, self.stats = bp, bp.stats
        self.gr = GraphedB1(lambda x: bp(x), example[:1])

    def release(self):
        pass

    def __call__(self, llr):
        if llr.shape[0] == 1:
            return self.gr(llr)
        return self.bp(llr)


class GraphedFront:
    """Front of lh.persistent.PersistentHybrid through a CUDA graph at B = 1: returns (L, used, conv, C, all_conv)
    where all_conv is computed inside the graph (one 1-element read decides whether the tail is needed)."""

    def __init__(self, bp, example):
        self.bp = bp
        self.pg, self.n = bp.pg, bp.n
        self.gr = GraphedB1(lambda x: bp(x, return_state="raw"), example[:1], extra=lambda o: o[2].min())

    def __call__(self, llr, return_state="raw"):
        assert return_state == "raw"
        if llr.shape[0] == 1 and self.gr.g is not None:
            return self.gr(llr)
        return self.bp(llr, return_state="raw")


# ----------------------------------------------------------------------------------------------------------
# Warm-started grouped continuation (exp19): the plain-BP part of the K-copy tail in ONE launch.

def _gen_source_warm(kname, tiles):
    T = len(tiles)
    L = []
    w = L.append
    w("import triton")
    w("import triton.language as tl")
    w("from lh.persistent import _spa")
    w("")
    w("")
    w("@triton.jit")
    w(f"def {kname}(L, C, act, grp, used_out, conv_out, bits, n, LS, m, maxit, K, DC: tl.constexpr):")
    w("    r = tl.program_id(0)")
    w("    f = r // K")
    w("    a = tl.load(act + r).to(tl.int32)")
    w("    zero = tl.sum(tl.zeros([2], dtype=tl.int32), 0)")
    w("    it = zero")
    w("    conv = zero")
    w("    if a != 0:")
    w("        bL = r * LS")
    for t, (s0, cnt, deg, BC, BD) in enumerate(tiles):
        w(f"        oc{t} = tl.arange(0, {BC})[:, None]")
        w(f"        od{t} = tl.arange(0, {BD})[None, :]")
        w(f"        bit{t} = tl.load(bits + ({s0} + oc{t}) * DC + od{t}, mask=(oc{t} < {cnt}) & (od{t} < {deg}), other=n)")
        w(f"        ok{t} = bit{t} < n")
        w(f"        c{t} = tl.load(C + (r * m + {s0} + oc{t}) * DC + od{t}, mask=ok{t}, other=0.0)")
    w("        stop = zero")
    w("        while (it < maxit) & (conv == 0) & (stop == 0):")
    for t in range(T):
        w(f"            Lv = tl.load(L + bL + bit{t}, mask=ok{t}, other=0.0)")
        w(f"            v = Lv - c{t}")
        w(f"            nw = _spa(v, ok{t})")
        w(f"            c{t} = nw")
        w(f"            tl.store(L + bL + bit{t}, v + nw, mask=ok{t})")
        w("            tl.debug_barrier()")
    w("            it += 1")
    w("            unsat = zero")
    for t in range(T):
        w(f"            Ls{t} = tl.load(L + bL + bit{t}, mask=ok{t}, other=0.0)")
    for t in range(T):
        w(f"            unsat += tl.sum(tl.sum(((Ls{t} < 0) & ok{t}).to(tl.int32), 1) % 2, 0)")
    w("            conv = (unsat == 0).to(tl.int32)")
    w("            if conv != 0:")
    w("                tl.atomic_xchg(grp + f, 1)")
    w("            stop = tl.atomic_max(grp + f, 0)                # read the frame flag (any copy converged)")
    for t, (s0, cnt, deg, BC, BD) in enumerate(tiles):
        w(f"        tl.store(C + (r * m + {s0} + oc{t}) * DC + od{t}, c{t}, mask=ok{t})")
    w("    tl.store(used_out + r, it)")
    w("    tl.store(conv_out + r, conv)")
    return "\n".join(L) + "\n"


def _load_generated(kname, src):
    d = os.path.join(tempfile.gettempdir(), "lh_regkernels")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{kname}.py")
    with open(path, "w") as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location(kname, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[kname] = mod
    spec.loader.exec_module(mod)
    return getattr(mod, kname)


class WarmTail:
    """Continuation of lh.parallel.KRunner after its perturbation phase (plain layered SPA on all copies, messages
    kept, offsets removed): every row runs in one program of one launch, warm-started from the runner state
    (L [S, n+1], C [S, m, dc]); a row stops when its own copy satisfies all checks or when any copy of the same
    frame has (device-side flag per frame, rows are frame-major with K copies). Same stopping rule as KRunner
    select="ml" after the perturbation phase, without host syncs and with the register-resident kernel."""

    def __init__(self, pg, num_warps=16, emulate=False, dec=None):
        self.pg, self.num_warps = pg, num_warps
        self.dec = dec                                      # MPDecoder(groups="all") for the emulated path
        self.emulate = emulate or not HAVE_TRITON or pg.bits.device.type != "cuda"
        self.tiles = tile_shapes(pg)
        self.bits32 = pg.bits.to(torch.int32).contiguous()
        self.kern = None
        if not self.emulate:
            key = ("warm", tuple(self.tiles))
            if key not in _CACHE:
                h = hashlib.sha1(repr(key).encode()).hexdigest()[:12]
                _CACHE[key] = _load_generated(f"_k_warm_{h}", _gen_source_warm(f"_k_warm_{h}", self.tiles))
            self.kern = _CACHE[key]

    def __call__(self, st, rows, K, iters):
        """Runs up to ``iters`` iterations on rows [0, rows) of the runner state st (frame-major, K copies);
        inactive rows: st["done"] or st["aux"]["stop"]. Updates st["L"], st["C"], st["used"], st["done"]."""
        if iters <= 0:
            return
        pg = self.pg
        act = ~(st["done"][:rows] | st["aux"]["stop"][:rows])
        if self.emulate:
            dec = self.dec
            done = st["done"][:rows].clone()
            stop = st["aux"]["stop"][:rows].clone()
            grp = torch.arange(rows, device=act.device) // K
            for t in range(iters):
                a = ~(done | stop)
                if not bool(a.any()):
                    break
                L, c2v = st["L"][:rows], [c[:rows] for c in st["c2v"]]
                nL, nc = dec.iterate(L, c2v, 1000, a.to(L.dtype))
                st["L"][:rows].copy_(nL)
                for x, y in zip(c2v, nc):
                    x.copy_(y)
                st["used"][:rows] += a.long()
                ok = (pg.syndrome(st["L"][:rows]) == 0).all(1) & a
                done |= ok
                fs = torch.zeros(rows // K + 1, dtype=torch.long, device=act.device).scatter_reduce(
                    0, grp, done.long(), "amax")
                stop |= fs[grp].bool()
            st["done"][:rows] = done
            st["aux"]["stop"][:rows] = stop
            return
        dev = act.device
        grp = torch.zeros(rows // K + 1, dtype=torch.int32, device=dev)
        used = torch.empty(rows, dtype=torch.int32, device=dev)
        conv = torch.empty(rows, dtype=torch.int32, device=dev)
        self.kern[(rows,)](st["L"], st["C"], act.to(torch.int8), grp, used, conv, self.bits32, pg.n, pg.n + 1, pg.m,
                           iters, K, DC=pg.dc, num_warps=self.num_warps)
        st["used"][:rows] += used.long()
        st["done"][:rows] |= conv.bool()


# ----------------------------------------------------------------------------------------------------------
# One block of the K-copy tail in ONE launch (exp20): the Tr iterations of a learned round (or of the plain run before
# the first round), with the round statistics the module needs and the KRunner stopping rule, register-resident.

def _gen_source_round(kname, tiles):
    T = len(tiles)
    L = []
    w = L.append
    w("import triton")
    w("import triton.language as tl")
    w("from lh.persistent import _spa")
    w("")
    w("")
    w("@triton.jit")
    w(f"def {kname}(L, C, act, flag, anyd, cpy, used_out, conv_out, lmin, lmax, flips, hard, bits, n, LS, m, iters, K, t0,")
    w("        any_from, stats_from, DC: tl.constexpr, BN: tl.constexpr):")
    w("    r = tl.program_id(0)")
    w("    f = r // K")
    w("    a = tl.load(act + r).to(tl.int32)")
    w("    iscopy0 = (tl.load(cpy + r).to(tl.int32) == 0).to(tl.int32)   # (c0 .. cT are check messages)")
    w("    zero = tl.sum(tl.zeros([2], dtype=tl.int32), 0)")
    w("    it = zero")
    w("    conv = zero")
    w("    if a != 0:")
    w("        bL = r * LS")
    w("        bn = r * n")
    for t, (s0, cnt, deg, BC, BD) in enumerate(tiles):
        w(f"        oc{t} = tl.arange(0, {BC})[:, None]")
        w(f"        od{t} = tl.arange(0, {BD})[None, :]")
        w(f"        bit{t} = tl.load(bits + ({s0} + oc{t}) * DC + od{t}, mask=(oc{t} < {cnt}) & (od{t} < {deg}), other=n)")
        w(f"        ok{t} = bit{t} < n")
        w(f"        c{t} = tl.load(C + (r * m + {s0} + oc{t}) * DC + od{t}, mask=ok{t}, other=0.0)")
    w("        stop = zero")
    w("        while (it < iters) & (conv == 0) & (stop == 0):")
    for t in range(T):
        w(f"            Lv = tl.load(L + bL + bit{t}, mask=ok{t}, other=0.0)")
        w(f"            v = Lv - c{t}")
        w(f"            nw = _spa(v, ok{t})")
        w(f"            c{t} = nw")
        w(f"            tl.store(L + bL + bit{t}, v + nw, mask=ok{t})")
        w("            tl.debug_barrier()")
    w("            t = t0 + it")
    w("            it += 1")
    w("            if t >= stats_from:                            # round statistics (lh.hybrid features)")
    w("                for s in range(0, n, BN):")
    w("                    o = s + tl.arange(0, BN)")
    w("                    mk = o < n")
    w("                    Lx = tl.load(L + bL + o, mask=mk, other=0.0)")
    w("                    tl.store(lmin + bn + o, tl.minimum(tl.load(lmin + bn + o, mask=mk, other=0.0), Lx), mask=mk)")
    w("                    tl.store(lmax + bn + o, tl.maximum(tl.load(lmax + bn + o, mask=mk, other=0.0), Lx), mask=mk)")
    w("                    h = (Lx < 0).to(tl.int8)")
    w("                    ho = tl.load(hard + bn + o, mask=mk, other=0)")
    w("                    fl = tl.load(flips + bn + o, mask=mk, other=0.0)")
    w("                    tl.store(flips + bn + o, fl + (h != ho).to(tl.float32), mask=mk)")
    w("                    tl.store(hard + bn + o, h, mask=mk)")
    w("                tl.debug_barrier()")
    w("            unsat = zero")
    for t in range(T):
        w(f"            Ls{t} = tl.load(L + bL + bit{t}, mask=ok{t}, other=0.0)")
    for t in range(T):
        w(f"            unsat += tl.sum(tl.sum(((Ls{t} < 0) & ok{t}).to(tl.int32), 1) % 2, 0)")
    w("            conv = (unsat == 0).to(tl.int32)")
    w("            late = (t >= any_from).to(tl.int32)")
    w("            setf = conv * tl.maximum(iscopy0, late)         # copy 0, or any copy from any_from on")
    w("            if setf != 0:")
    w("                tl.atomic_xchg(flag + f, 1)")
    w("            stop = tl.atomic_max(flag + f, 0)")
    w("            stop = tl.maximum(stop, late * tl.load(anyd + f))  # a copy converged earlier also stops it")
    for t, (s0, cnt, deg, BC, BD) in enumerate(tiles):
        w(f"        tl.store(C + (r * m + {s0} + oc{t}) * DC + od{t}, c{t}, mask=ok{t})")
    w("    tl.store(used_out + r, it)")
    w("    tl.store(conv_out + r, conv)")
    return "\n".join(L) + "\n"


class RoundKernel:
    """Runs a whole block [a, b) of lh.parallel.KRunner (hook already applied) in one launch: per row, layered SPA
    iterations with messages kept, the round statistics (lmin / lmax / flips / hard) from ``stats_from`` on, and the
    KRunner stopping rule -- grouped (K copies per frame, frame-major): a converged copy is frozen at its codeword;
    the frame stops when copy 0 converges, or any copy at iteration >= ``any_from``; ungrouped: each row is its own
    frame. Rows inactive at the start (done / stopped) are untouched. Graph-capturable (no host syncs)."""

    def __init__(self, pg, num_warps=16, emulate=False):
        self.pg, self.num_warps = pg, num_warps
        self.emulate = emulate or not HAVE_TRITON or pg.bits.device.type != "cuda"
        self.tiles = tile_shapes(pg)
        self.bits32 = pg.bits.to(torch.int32).contiguous()
        self.kern = None
        if not self.emulate:
            key = ("round", tuple(self.tiles))
            if key not in _CACHE:
                h = hashlib.sha1(repr(key).encode()).hexdigest()[:12]
                _CACHE[key] = _load_generated(f"_k_round_{h}", _gen_source_round(f"_k_round_{h}", self.tiles))
            self.kern = _CACHE[key]

    def __call__(self, st, a, b, grouped, K, any_from, stats_from):
        pg, aux = self.pg, st["aux"]
        S = st["L"].shape[0]
        dev = st["L"].device
        frozen = (aux["stop"] | st["done"]) if grouped else st["done"]
        act = (~frozen).to(torch.int8)
        Kk = K if grouped else 1
        grp = torch.arange(S, device=dev) // Kk
        nf = (S + Kk - 1) // Kk
        flag = torch.zeros(nf, dtype=torch.int32, device=dev)
        anyd = torch.zeros(nf, dtype=torch.int32, device=dev)
        if grouped:
            flag.scatter_reduce_(0, grp, aux["stop"].int(), "amax")
            anyd.scatter_reduce_(0, grp, st["done"].int(), "amax")
        cpy = aux["copy"] if grouped else torch.zeros(S, dtype=torch.long, device=dev)
        used = torch.empty(S, dtype=torch.int32, device=dev)
        conv = torch.empty(S, dtype=torch.int32, device=dev)
        stats = bool(aux) and "lmin" in aux
        dummyf = st["L"]
        self.kern[(S,)](st["L"], st["C"], act, flag, anyd, cpy.to(torch.int8), used, conv,
                        aux["lmin"] if stats else dummyf, aux["lmax"] if stats else dummyf,
                        aux["flips"] if stats else dummyf, aux["hard8"] if stats else act,
                        self.bits32, pg.n, pg.n + 1, pg.m, b - a, Kk, a, any_from if grouped else 0,
                        stats_from if stats else 1 << 30, DC=pg.dc, BN=256, num_warps=self.num_warps)
        st["used"].add_(used.long())
        st["done"].logical_or_(conv.bool())
        if grouped:
            fs = flag.clone()
            if b - 1 >= any_from:                         # end of the block at/after the "any copy" iteration
                fs.scatter_reduce_(0, grp, st["done"].int(), "amax")
            aux["stop"].logical_or_(fs[grp].bool())
        if stats:
            aux["hard"].copy_(aux["hard8"].bool())
