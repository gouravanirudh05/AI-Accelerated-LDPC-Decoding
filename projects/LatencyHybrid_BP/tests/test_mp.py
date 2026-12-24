"""CPU checks of lh.mp / lh.engine against common.bp (run before every Kaggle push).

1. flooding SPA (G = 1) inside Runner == common.bp.bp_decode(mode="spa"): same
   iteration counts and hard decisions, LLRs equal up to float summation order;
2. flooding NMS == bp_decode(mode="nms") (message clip disabled, as in common.bp);
3. learned "noms" with scale = alpha, offset = 0 == NMS;
4. layered (G = all rows) decodes with fewer mean iterations than flooding;
5. compaction on/off and check_every give identical results;
6. unroll() is differentiable and its last output equals a fixed-iteration Runner.
"""

import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import lh  # noqa: E402,F401
from lh.codes import load  # noqa: E402
from lh.engine import Runner  # noqa: E402
from lh.mp import MPDecoder  # noqa: E402
from common.bp import bp_decode  # noqa: E402


def check(name, cond, msg=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({msg})" if msg else ""), flush=True)
    return bool(cond)


def main():
    torch.manual_seed(0)
    ok = True
    for cname, ebno in (("5G_BG2_k128_n256", 2.5), ("5G_BG1_k528_n704", 3.25)):
        code = load(cname)
        g = code.graph
        _, llr = code.sample(64, ebno)
        print(f"== {cname}: n={g.n} m={g.m} E={g.num_edges}")
        ref, ref_used = bp_decode(llr, g, 30, mode="spa")
        spa = MPDecoder(g, "spa", groups=1)
        out, used = Runner(spa, 30, check_every=5, graph=False)(llr)
        ok &= check("spa flooding == bp_decode", torch.equal(used, ref_used) and
                    torch.equal(out < 0, ref < 0), f"max |dL| {float((out - ref).abs().max()):.2e}")
        refn, refn_used = bp_decode(llr, g, 30, mode="nms", alpha=0.75)
        nms = MPDecoder(g, "nms", groups=1, alpha=0.75, clip=1e9)
        outn, usedn = Runner(nms, 30, check_every=5, graph=False)(llr)
        conv = refn_used < 30   # frames that converged: must match exactly; oscillating ones may differ
        nd = int(((outn < 0) != (refn < 0)).any(1).sum())
        ok &= check("nms flooding == bp_decode(nms) on converged frames",
                    torch.equal(usedn[conv], refn_used[conv]) and torch.equal(outn[conv] < 0, refn[conv] < 0)
                    and nd <= 2, f"{nd} non-converged frames with other bits")
        lrn = MPDecoder(g, "noms", groups=1, init_scale=0.75, clip=1e9)
        outl, usedl = Runner(lrn, 30, check_every=5, graph=False)(llr)
        ok &= check("noms(scale=.75, offset=0) == nms", torch.equal(usedl, usedn) and
                    float((outl - outn).abs().max()) < 1e-4)
        lay = MPDecoder(g, "spa", groups="all")
        outy, usedy = Runner(lay, 30, check_every=5, graph=False)(llr)
        print(f"   layer groups: {lay.pg.G}, dc {lay.pg.dc}")
        ok &= check("layered SPA needs fewer iterations", usedy.float().mean() < used.float().mean(),
                    f"{float(usedy.float().mean()):.2f} vs {float(used.float().mean()):.2f}")
        a = Runner(spa, 30, check_every=1, graph=False, compact=True)(llr)
        b = Runner(spa, 30, check_every=7, graph=False, compact=False)(llr)
        ok &= check("compaction / check_every invariant", torch.equal(a[1], b[1]) and
                    float((a[0] - b[0]).abs().max()) < 1e-4)
        lrn2 = MPDecoder(g, "noms", groups=2)
        llr2 = llr.clone().requires_grad_(False)
        outs = lrn2.unroll(llr2[:8], 6)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(-outs[-1], torch.zeros_like(outs[-1]))
        loss.backward()
        ok &= check("unroll differentiable", lrn2.scale.grad is not None and torch.isfinite(lrn2.scale.grad).all())
        fixed = Runner(lrn2, 6, check_every=6, graph=False, compact=False)
        o6, u6 = fixed(llr[:8])
        never = u6 == 6
        ok &= check("unroll == Runner on frames that never stop early",
                    float((o6[never] - outs[-1].detach()[never]).abs().max()) < 1e-3 if never.any() else True)
        fp16 = Runner(MPDecoder(g, "nms", groups=1, alpha=0.75), 30, check_every=5, graph=False,
                      dtype=torch.float16)
        try:
            o16, u16 = fp16(llr)
            diff = int(((o16 < 0) != (outn < 0)).any(1).sum())
            check("fp16 nms runs (CPU)", True, f"{diff} frames with other decisions than fp32")
        except RuntimeError as ex:  # some CPU builds lack fp16 kernels
            print(f"SKIP fp16 on CPU: {ex}")
    ok &= test_hybrid()
    ok &= test_parallel()
    ok &= test_fused()
    ok &= test_fused_hybrid()
    ok &= test_ml_select()
    ok &= test_persistent()
    ok &= test_layered_hybrid()
    ok &= test_fused_tail()
    ok &= test_neural_spa()
    ok &= test_sgt_port()
    ok &= test_v2()
    ok &= test_regkernel()
    print("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


def test_hybrid():
    from lh.hybrid import FailurePool, Hybrid, PriorTiltHand
    from lh.train import bce_multi
    torch.manual_seed(1)
    ok = True
    code = load("5G_BG2_k128_n256")
    g = code.graph
    _, llr = code.sample(48, 2.0)
    dec = MPDecoder(g, "spa", groups=1)
    ref, ref_used = Runner(dec, 20, check_every=5, graph=False)(llr)
    for keep in (True,):
        h = Hybrid(dec, T0=8, R=3, Tr=4, d=8, pool=True, keep_msgs=keep)
        out, used = h.runner(check_every=5)(llr)
        ok &= check("untrained PT hybrid (messages kept) == BP(T0 + R Tr)",
                    torch.equal(used, ref_used) and float((out - ref).abs().max()) < 1e-4)
    with torch.no_grad():
        h.net.head.weight.normal_(0, 0.5)
        h.net.head.bias.fill_(0.3)
    out2, used2 = h.runner(check_every=5)(llr)
    ok &= check("trained-like PT hybrid changes decoding", not torch.equal(out2, out),
                f"mean iters {float(used2.float().mean()):.2f} vs {float(used.float().mean()):.2f}")
    hr = Hybrid(dec, T0=8, R=3, Tr=4, d=8, pool=False, keep_msgs=False)
    o3, u3 = hr.runner(check_every=5)(llr)
    ok &= check("restart / local variant runs", torch.isfinite(o3).all())
    pt = PriorTiltHand(dec, T0=8, R=3, Tr=4)
    o4, u4 = pt.runner(check_every=5)(llr)
    ok &= check("hand PriorTilt runs", torch.isfinite(o4).all())
    pool = FailurePool(dec, code, (1.0, 2.0), 8, 4, size=64, batch=64)
    pool.fill(1.0, max_batches=3)
    c, x, L, stats, c2v = pool.sample(16)
    outs = h.rounds(x, L, c2v, stats)
    loss = bce_multi(outs, c)
    loss.backward()
    grads = [p.grad for p in h.net.parameters() if p.grad is not None]
    ok &= check("hybrid rounds differentiable", len(grads) > 0 and all(torch.isfinite(q).all() for q in grads),
                f"pool {pool.data[0].shape[0]} frames, loss {loss.item():.3f}")
    # Runner hook path == differentiable rounds path on frames that never stop
    with torch.no_grad():
        Lr, cr, done, st0 = __import__("lh.hybrid", fromlist=["x"]).bp_state_after(dec, x, 8, 4)
        last = h.rounds(x, Lr, cr, st0)[-1]
        o5, u5 = h.runner(check_every=5)(x)
        never = (u5 == 20) & ~done
        if never.any():
            ok &= check("hook path == rounds path", float((o5[never] - last[never]).abs().max()) < 1e-3)
    return ok


def test_parallel():
    from lh.hybrid import FailurePool, Hybrid, PriorTiltHand
    from lh.parallel import KRunner, hand_offsets, learned_offsets
    from lh.train import train_kway
    torch.manual_seed(2)
    ok = True
    code = load("5G_BG2_k128_n256")
    g = code.graph
    c, llr = code.sample(48, 1.75)
    dec = MPDecoder(g, "spa", groups=1)
    ref, ref_used = Runner(dec, 20, check_every=5, graph=False)(llr)
    zero = lambda runner, st: torch.zeros_like(st["prior"])
    out, used = KRunner(dec, 8, 3, 4, 4, zero, check_every=5)(llr)
    ok &= check("KRunner K=4 with zero offsets == BP(T0 + R Tr)",
                torch.equal(used, ref_used) and float((out - ref).abs().max()) < 1e-4)
    pt = PriorTiltHand(dec, 8, 3, 4, theta=3.0, pi=0.3, c1=1.0, c2=1.5)
    o2, u2 = KRunner(dec, 8, 3, 4, 8, hand_offsets(pt), check_every=5)(llr)
    sat = lambda L: (g.syndrome((L < 0).float()) == 0).all(1)
    ok &= check("KRunner K=8 keeps every frame BP solves", bool((sat(o2) | ~sat(ref)).all()),
                f"solved: BP {int(sat(ref).sum())}, K=8 hand {int(sat(o2).sum())}, frame errors BP "
                f"{int(((ref < 0).float() != c).any(1).sum())}, K=8 {int(((o2 < 0).float() != c).any(1).sum())}")
    hyb = Hybrid(dec, 8, 3, 4, d=8, pool=True, n_copies=4)
    pool = FailurePool(dec, code, (1.0, 2.0), 8, 4, size=64, batch=64)
    info = train_kway(hyb, pool, 4, minutes=0.02, batch=8, quick=True, log=lambda *a: None)
    o3, u3 = KRunner(dec, 8, 3, 4, 4, learned_offsets(hyb), check_every=5)(llr)
    ok &= check("best-of-K training + learned KRunner run", info["steps"] > 0 and torch.isfinite(o3).all(),
                f"{info['steps']} steps")
    return ok


def test_fused():
    from lh.fused import FusedBP
    ok = True
    for cname, ebno in (("5G_BG2_k128_n256", 2.0), ("5G_BG1_k528_n704", 3.25)):
        code = load(cname)
        g = code.graph
        torch.manual_seed(5)
        _, llr = code.sample(64, ebno)
        ref, ref_used = bp_decode(llr, g, 30, mode="spa")
        out, used = FusedBP(g, 30, check_every=5, emulate=True)(llr)
        conv = ref_used < 30
        nd = int(((out < 0) != (ref < 0)).any(1).sum())
        ok &= check(f"fused SPA algorithm (emulated) == bp_decode [{cname}]",
                    torch.equal(used[conv], ref_used[conv]) and torch.equal(out[conv] < 0, ref[conv] < 0) and nd <= 2,
                    f"{int(conv.sum())}/64 converged, {nd} frames with other bits")
        refn, refn_used = bp_decode(llr, g, 30, mode="nms", alpha=0.75)
        outn, usedn = FusedBP(g, 30, check_every=7, rule="nms", emulate=True)(llr)
        conv = refn_used < 30
        nd = int(((outn < 0) != (refn < 0)).any(1).sum())
        ok &= check(f"fused NMS algorithm (emulated) == bp_decode(nms) [{cname}]",
                    torch.equal(usedn[conv], refn_used[conv]) and torch.equal(outn[conv] < 0, refn[conv] < 0) and nd <= 2,
                    f"{nd} frames with other bits")
    return ok


def test_fused_hybrid():
    from lh.fused import FusedHybrid, FusedSGT
    from lh.hybrid import Hybrid
    from lh.parallel import learned_offsets
    torch.manual_seed(6)
    ok = True
    code = load("5G_BG2_k128_n256")
    g = code.graph
    _, llr = code.sample(64, 1.75)
    dec = MPDecoder(g, "spa", groups=1)
    ref, ref_used = bp_decode(llr, g, 20, mode="spa")
    zero = lambda runner, st: torch.zeros_like(st["prior"])
    out, used = FusedHybrid(g, dec, 8, 3, 4, 2, zero, check_every=10, emulate=True)(llr)
    conv = ref_used < 20
    nd = int(((out < 0) != (ref < 0)).any(1).sum())
    ok &= check("FusedHybrid (zero offsets) == BP(T0 + R Tr)",
                torch.equal(used[conv], ref_used[conv]) and torch.equal(out[conv] < 0, ref[conv] < 0) and nd <= 2,
                f"{int(conv.sum())}/64 converged, {nd} frames with other bits")
    hyb = Hybrid(dec, 8, 3, 4, d=8, pool=True, n_copies=2, version=2)
    with torch.no_grad():
        hyb.net.head.weight.normal_(0, 0.5)
    o2, u2 = FusedHybrid(g, dec, 8, 3, 4, 2, learned_offsets(hyb), check_every=10, emulate=True)(llr)
    from lh.parallel import KRunner
    o3, u3 = KRunner(dec, 8, 3, 4, 2, learned_offsets(hyb), check_every=4)(llr)
    nd = int(((o2 < 0) != (o3 < 0)).any(1).sum())
    ok &= check("FusedHybrid == KRunner (same learned offsets)", nd <= 2 and torch.equal(u2, u3),
                f"{nd} frames with other bits")
    from lh.sgt_port import load_sgt
    code7 = load("5G_BG1_k528_n704")
    m = load_sgt(code7.name, "cpu")
    if m is None:
        print("SKIP FusedSGT: no checkpoint mounted")
        return ok
    torch.manual_seed(8)
    _, l7 = code7.sample(32, 3.0)
    r7, ru7 = m.decode(l7, code7.graph)
    f7, fu7 = FusedSGT(code7.graph, m, m.stages, m.bp_iters, emulate=True)(l7)
    conv = ru7 < (m.stages + 1) * m.bp_iters
    nd = int(((f7 < 0) != (r7 < 0)).any(1).sum())
    ok &= check("FusedSGT == SparseGTBPDecoder.decode", torch.equal(fu7[conv], ru7[conv]) and nd <= 2,
                f"{int(conv.sum())}/32 converged, {nd} frames with other bits")
    return ok


def test_ml_select():
    from lh.hybrid import Hybrid, PriorTiltHand
    from lh.parallel import KRunner, hand_offsets, learned_offsets
    torch.manual_seed(9)
    ok = True
    code = load("5G_BG2_k128_n256")
    g = code.graph
    c, llr = code.sample(64, 1.75)
    dec = MPDecoder(g, "spa", groups=1)
    ref, ref_used = Runner(dec, 40, check_every=5, graph=False)(llr)
    zero = lambda runner, st: torch.zeros_like(st["prior"])
    out, used = KRunner(dec, 8, 8, 4, 4, zero, check_every=4, select="ml", pert_rounds=3)(llr)
    ok &= check("ml selection, zero offsets == BP(T0 + R Tr)",
                torch.equal(used, ref_used) and float((out - ref).abs().max()) < 1e-4)
    pt = PriorTiltHand(dec, 8, 8, 4, theta=3.0, pi=0.3, c1=1.0, c2=1.5)
    o2, u2 = KRunner(dec, 8, 8, 4, 4, hand_offsets(pt), check_every=4, select="ml", pert_rounds=3)(llr)
    sat = lambda L: (g.syndrome((L < 0).float()) == 0).all(1)
    ok &= check("ml selection keeps every frame BP solves", bool((sat(o2) | ~sat(ref)).all()),
                f"errors BP {int(((ref < 0).float() != c).any(1).sum())}, ml {int(((o2 < 0).float() != c).any(1).sum())}")
    hyb = Hybrid(dec, 8, 8, 4, d=8, pool=True, n_copies=4, version=2)
    with torch.no_grad():
        hyb.net.head.weight.normal_(0, 0.5)
    a, ua = KRunner(dec, 8, 8, 4, 4, learned_offsets(hyb), check_every=4, select="ml", pert_rounds=3)(llr)
    b, ub = KRunner(dec, 8, 8, 4, 4, learned_offsets(hyb, chunk=8), check_every=4, select="ml", pert_rounds=3)(llr)
    ok &= check("chunked v2 module == unchunked", torch.equal(ua, ub) and float((a - b).abs().max()) < 1e-3)
    return ok


def test_persistent():
    from lh.persistent import PersistentBP
    torch.manual_seed(10)
    code = load("5G_BG1_k528_n704")
    g = code.graph
    _, llr = code.sample(48, 3.25)
    ref, ref_used = bp_decode(llr, g, 30, mode="spa")
    out, used = PersistentBP(g, 30, layered=False, emulate=True)(llr)
    conv = ref_used < 30
    nd = int(((out < 0) != (ref < 0)).any(1).sum())
    ok = check("persistent flooding (emulated path) == bp_decode",
               torch.equal(used[conv], ref_used[conv]) and torch.equal(out[conv] < 0, ref[conv] < 0) and nd <= 2)
    o2, u2 = PersistentBP(g, 15, layered=True, emulate=True)(llr)
    ok &= check("persistent layered (emulated path) runs, fewer iterations",
                float(u2.float().mean()) < float(used.float().mean()),
                f"{float(u2.float().mean()):.2f} vs {float(used.float().mean()):.2f}")
    return ok


def test_layered_hybrid():
    from lh.hybrid import FailurePool, Hybrid
    from lh.parallel import KRunner, learned_offsets
    from lh.train import train_kway
    torch.manual_seed(11)
    code = load("5G_BG2_k128_n256")
    g = code.graph
    _, llr = code.sample(48, 1.5)
    lay = MPDecoder(g, "spa", groups="all")
    ref, ref_used = Runner(lay, 25, check_every=5, graph=False)(llr)
    zero = lambda runner, st: torch.zeros_like(st["prior"])
    out, used = KRunner(lay, 10, 5, 3, 4, zero, check_every=3, select="ml", pert_rounds=4)(llr)
    ok = check("layered KRunner (zero offsets) == layered BP(25)",
               torch.equal(used, ref_used) and float((out - ref).abs().max()) < 1e-4)
    hyb = Hybrid(lay, 10, 4, 3, d=16, pool=True, n_copies=4, version=2)
    pool = FailurePool(lay, code, (1.0, 2.0), 10, 3, size=64, batch=64)
    info = train_kway(hyb, pool, 4, minutes=0.02, batch=8, quick=True, log=lambda *a: None)
    o2, u2 = KRunner(lay, 10, 5, 3, 4, learned_offsets(hyb, chunk=16), check_every=3, select="ml", pert_rounds=4)(llr)
    ok &= check("layered LH (v2) trains and runs", info["steps"] > 0 and torch.isfinite(o2).all())
    from lh.persistent import PersistentHybrid
    o3, u3 = PersistentHybrid(g, lay, 7, 5, 3, 4, zero, layered_front=True, select="ml", pert_rounds=4,
                              emulate=True)(llr)
    ok &= check("PersistentHybrid layered (zero offsets, emulated front) == layered BP(25)",
                torch.equal(u3, ref_used) and float((o3 - ref).abs().max()) < 1e-3)
    o4, u4 = PersistentHybrid(g, lay, 7, 5, 3, 4, learned_offsets(hyb, chunk=16), layered_front=True,
                              select="ml", pert_rounds=4, emulate=True)(llr)
    nd = int(((o4 < 0) != (o2 < 0)).any(1).sum())
    ok &= check("PersistentHybrid layered == KRunner layered (same learned offsets)",
                torch.equal(u4, u2) and nd <= 2, f"{nd} frames with other bits")
    flo = MPDecoder(g, "spa", groups=1)
    rf, ruf = Runner(flo, 40, check_every=5, graph=False)(llr)
    o5, u5 = PersistentHybrid(g, flo, 15, 4, 5, 4, zero, layered_front=False, select="ml", pert_rounds=4,
                              emulate=True)(llr)
    ok &= check("PersistentHybrid flooding (zero offsets) == BP(40)", torch.equal(u5, ruf) and
                float((o5 - rf).abs().max()) < 1e-3)
    return ok


def test_fused_tail():
    from lh.hybrid import Hybrid
    from lh.parallel import KRunner, learned_offsets
    from lh.persistent import LayeredFusedDecoder, PersistentHybrid
    torch.manual_seed(12)
    code = load("5G_BG2_k128_n256")
    g = code.graph
    _, llr = code.sample(48, 1.5)
    lay = MPDecoder(g, "spa", groups="all")
    fast = LayeredFusedDecoder(lay, emulate=True)
    r0, u0 = Runner(lay, 20, check_every=5, graph=False)(llr)
    r1, u1 = Runner(fast, 20, check_every=5, graph=False)(llr)
    ok = check("Runner with one-launch layered step (emulated) == Runner layered",
               torch.equal(u0, u1) and float((r0 - r1).abs().max()) < 1e-4)
    hyb = Hybrid(lay, 10, 4, 3, d=16, pool=True, n_copies=4, version=2)
    with torch.no_grad():
        hyb.net.head.weight.normal_(0, 0.5)
    a, ua = KRunner(lay, 10, 5, 3, 4, learned_offsets(hyb, 16), check_every=3, select="ml", pert_rounds=4)(llr)
    b, ub = KRunner(fast, 10, 5, 3, 4, learned_offsets(hyb, 16), check_every=3, select="ml", pert_rounds=4)(llr)
    nd = int(((a < 0) != (b < 0)).any(1).sum())
    ok &= check("KRunner with one-launch layered step (emulated) == KRunner layered",
                torch.equal(ua, ub) and nd <= 1, f"{nd} frames with other bits")
    c, uc = PersistentHybrid(g, lay, 7, 5, 3, 4, learned_offsets(hyb, 16), layered_front=True, select="ml",
                             pert_rounds=4, emulate=True, front_warps=16, fused_tail=True)(llr)
    nd = int(((a < 0) != (c < 0)).any(1).sum())
    ok &= check("PersistentHybrid fused tail (emulated) == KRunner layered", torch.equal(ua, uc) and nd <= 1,
                f"{nd} frames with other bits")
    return ok


def test_neural_spa():
    from lh.persistent import LayeredFusedDecoder, PersistentBP
    from lh.train import train_noms
    torch.manual_seed(13)
    code = load("5G_BG2_k128_n256")
    g = code.graph
    _, llr = code.sample(48, 1.75)
    lay = MPDecoder(g, "spa", groups="all")
    nsp = MPDecoder(g, "nspa", groups="all", t_learn=10).eval()
    r0, u0 = Runner(lay, 25, check_every=5, graph=False)(llr)
    r1, u1 = Runner(nsp, 25, check_every=5, graph=False)(llr)
    ok = check("neural SPA (weights = 1) == layered SPA", torch.equal(u0, u1) and float((r0 - r1).abs().max()) < 1e-4)
    p1, q1 = PersistentBP(g, 25, True, emulate=True, weights_dec=nsp)(llr)
    ok &= check("PersistentBP neural (emulated, weights = 1) == layered SPA", torch.equal(q1, u0))
    nsp.train()
    info = train_noms(nsp, code, (1.0, 3.0), minutes=0.02, iters=6, batch=16, lr=1e-2, quick=True,
                      log=lambda *a: None)
    nsp.eval()
    moved = float((nsp.weight - 1).abs().max())
    r2, u2 = Runner(nsp, 25, check_every=5, graph=False)(llr)
    r3, u3 = Runner(LayeredFusedDecoder(nsp, emulate=True), 25, check_every=5, graph=False)(llr)
    p4, q4 = PersistentBP(g, 25, True, emulate=True, weights_dec=nsp)(llr)
    ok &= check("trained neural SPA: Runner == one-launch step == persistent (emulated)",
                info["steps"] > 0 and moved > 0 and torch.equal(u2, u3) and torch.equal(u2, q4)
                and float((r2 - r3).abs().max()) < 1e-4, f"max |w - 1| {moved:.3f}")
    return ok


def test_sgt_port():
    from lh.sgt_port import load_sgt, sgt_runner
    code = load("5G_BG1_k528_n704")
    g = code.graph
    m = load_sgt(code.name, "cpu")
    if m is None:
        print("SKIP sgt port: no checkpoint mounted")
        return True
    torch.manual_seed(3)
    _, llr = code.sample(32, 3.0)
    with torch.no_grad():
        ref, ref_used = m.decode(llr, g)
    dec = MPDecoder(g, "spa", groups=1)
    out, used = sgt_runner(m, dec, m.stages, m.bp_iters, check_every=5)(llr)
    conv = ref_used < (m.stages + 1) * m.bp_iters
    nd = int(((out < 0) != (ref < 0)).any(1).sum())
    return check("SGT inside lh engine == SparseGTBPDecoder.decode",
                 torch.equal(used[conv], ref_used[conv]) and torch.equal(out[conv] < 0, ref[conv] < 0) and nd <= 2,
                 f"{int(conv.sum())}/32 converged, {nd} frames with other bits, mean iters {float(used.float().mean()):.1f}"
                 f" vs {float(ref_used.float().mean()):.1f}")


def test_v2():
    from lh.hybrid import FailurePool, Hybrid
    from lh.parallel import KRunner, learned_offsets
    from lh.train import train_kway
    torch.manual_seed(4)
    code = load("5G_BG2_k128_n256")
    g = code.graph
    _, llr = code.sample(32, 1.75)
    dec = MPDecoder(g, "spa", groups=1)
    ref, ref_used = Runner(dec, 20, check_every=5, graph=False)(llr)
    hyb = Hybrid(dec, 8, 3, 4, d=16, pool=True, n_copies=2, version=2)
    o0, u0 = KRunner(dec, 8, 3, 4, 2, learned_offsets(hyb), check_every=5)(llr)
    ok = check("untrained v2 K=2 == BP", torch.equal(u0, ref_used) and float((o0 - ref).abs().max()) < 1e-4)
    pool = FailurePool(dec, code, (1.0, 2.0), 8, 4, size=64, batch=64)
    info = train_kway(hyb, pool, 2, minutes=0.02, batch=8, quick=True, log=lambda *a: None)
    o1, u1 = KRunner(dec, 8, 3, 4, 2, learned_offsets(hyb), check_every=5)(llr)
    ok &= check("v2 trains and runs", info["steps"] > 0 and torch.isfinite(o1).all(), f"{info['steps']} steps")
    return ok


def test_regkernel():
    """exp16: RegBP (register-resident persistent layered SPA): emulated path == PersistentBP layered; the
    generated Triton source compiles to Python; inline stopping keeps valid decisions; PersistentHybrid with a
    RegBP front == default front."""
    import ast
    from lh.persistent import PersistentBP, PersistentHybrid
    from lh.regkernel import RegBP, _gen_source, tile_shapes
    torch.manual_seed(12)
    ok = True
    for cname in ("5G_BG2_k128_n256", "5G_BG1_k528_n704"):
        code = load(cname)
        g = code.graph
        _, llr = code.sample(48, 2.0)
        a, ua = PersistentBP(g, 20, layered=True, emulate=True)(llr)
        rb = RegBP(g, 20, emulate=True)
        b, ub = rb(llr)
        ok &= check(f"RegBP pass (emulated) == PersistentBP layered [{cname}]",
                    torch.equal(ua, ub) and torch.equal(a < 0, b < 0))
        c, uc = RegBP(g, 20, inline=True, emulate=True)(llr)
        pg = rb.pg
        Lp = torch.nn.functional.pad(c, (0, 1))
        sat_c = (pg.syndrome(Lp) == 0).all(1)
        ok &= check(f"RegBP inline: stopped frames satisfy all checks, never earlier [{cname}]",
                    bool(sat_c[uc < 20].all()) and bool((uc >= ub).all()),
                    f"mean it {float(uc.float().mean()):.2f} vs {float(ub.float().mean()):.2f}")
        tiles = tile_shapes(pg)
        for inl in (False, True):
            for wt in (False, True):
                ast.parse(_gen_source("_k_test", tiles, inl, wt, True))
        ok &= check(f"RegBP generated sources parse ({len(tiles)} tiles, shapes "
                    f"{sorted(set((t[3], t[4]) for t in tiles))}) [{cname}]", True)
    code = load("5G_BG2_k128_n256")
    g = code.graph
    _, llr = code.sample(48, 1.5)
    lay = MPDecoder(g, "spa", groups="all")
    zero = lambda runner, st: torch.zeros_like(st["prior"])
    o1, u1 = PersistentHybrid(g, lay, 7, 5, 3, 4, zero, layered_front=True, select="ml", pert_rounds=4,
                              emulate=True)(llr)
    o2, u2 = PersistentHybrid(g, lay, 7, 5, 3, 4, zero, layered_front=True, select="ml", pert_rounds=4,
                              emulate=True, front=RegBP(g, 7, emulate=True))(llr)
    ok &= check("PersistentHybrid with RegBP front == default front (emulated)",
                torch.equal(u1, u2) and torch.equal(o1 < 0, o2 < 0))
    det = lambda runner, st: (0.7 * st["aux"]["copy"].to(st["L"].dtype)[:, None]
                              * torch.sign(st["L"][:, :runner.pg.n]) * (st["L"][:, :runner.pg.n].abs() < 2))
    _, llr2 = code.sample(64, 1.0)
    o3, u3 = PersistentHybrid(g, lay, 7, 8, 3, 4, det, layered_front=True, select="ml", pert_rounds=2,
                              emulate=True)(llr2)
    o4, u4 = PersistentHybrid(g, lay, 7, 8, 3, 4, det, layered_front=True, select="ml", pert_rounds=2,
                              emulate=True, warm_tail=True)(llr2)
    nd = int(((o3 < 0) != (o4 < 0)).any(1).sum())
    ok &= check("warm-started grouped tail (emulated) == KRunner tail", torch.equal(u3, u4) and nd == 0,
                f"{nd} frames with other bits, mean it {float(u3.float().mean()):.2f}")
    from lh.train import train_boost_stage2, train_noms
    nd = MPDecoder(g, "nspa", groups="all", t_learn=8)
    train_noms(nd, code, (1.0, 2.0), minutes=0.02, iters=4, batch=16, quick=True, log=lambda *a: None)
    w0 = nd.weight.detach().clone()
    info = train_boost_stage2(nd, code, (1.0, 2.0), 4, 4, minutes=0.02, batch=8, quick=True, log=lambda *a: None)
    ok &= check("boosted neural SPA: stage-1 weights frozen, stage-2 weights trained",
                torch.equal(nd.weight[:4], w0[:4]) and not torch.equal(nd.weight[4:], w0[4:]),
                f"{info['steps']} steps, pool {info['pool_frames']}")
    # regression (exp25): Runner's block size used to overwrite KRunner.K (copies = check_every)
    from lh.parallel import KRunner, gauss_offsets
    code = load("5G_BG2_k128_n256")
    dec = MPDecoder(code.graph, "spa", groups="all")
    for K in (4, 16):
        kr = KRunner(dec, 3, 4, 3, K, gauss_offsets(0.3), check_every=3, select="ml", pert_rounds=2)
        torch.manual_seed(2)
        _, llr = code.sample(64, 1.0)
        kr.diag = {}
        L, used = kr(llr)
        ok &= check(f"KRunner keeps K = {K} copies (block size {kr.blk})", kr.K == K and kr.blk == 3,
                    f"K {kr.K}, tail frames {kr.diag.get('tail_frames')}")
    # exp28: sigma = 0 with K = 16 must give exactly the K = 1 decoder; a shared draw gives identical perturbed copies
    from lh.parallel import gauss_shared_offsets
    torch.manual_seed(5)
    _, llr = code.sample(64, 1.0)
    L1, u1 = KRunner(dec, 3, 4, 3, 1, gauss_offsets(0.0), check_every=3, select="ml", pert_rounds=2)(llr)
    L16, u16 = KRunner(dec, 3, 4, 3, 16, gauss_offsets(0.0), check_every=3, select="ml", pert_rounds=2)(llr)
    nd = int(((L1 < 0) != (L16 < 0)).any(1).sum())
    ok &= check("gauss sigma 0, K = 16 == K = 1 (same decisions and iterations)", nd == 0 and torch.equal(u1, u16),
                f"{nd} frames with other bits")
    st = dict(prior=torch.randn(8, 20).repeat_interleave(4, 0))
    o = gauss_shared_offsets(0.3, 4)(None, st).view(8, 4, 20)
    ok &= check("shared draw: all copies of a frame get the same offsets", bool((o == o[:, :1]).all()), "")
    # exp29: SGT as copy proposal (zero-init head -> SGT copy offset = current offset = 0; noise copies non-zero);
    # sparse Gauss touches exactly k bits per row; a full KRunner decode with the SGT copy runs
    import sys as _sys
    _sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                     "SparseGT_BP"))
    from sgt.sgt_decoder import SparseGTBPDecoder
    from lh.sgt_offsets import sgt_mixed_offsets, sparse_gauss_offsets
    gg = dec.pg.g
    sm = SparseGTBPDecoder(int(gg.vn_type.max()) + 1, d=16, heads=2, hidden=32, k_frac=0.1)
    torch.manual_seed(4)
    _, llr = code.sample(4, 1.0)
    Kc = 4
    pr = llr.repeat_interleave(Kc, 0)
    stt = dict(prior=pr, L=torch.nn.functional.pad(pr + 0.5 * torch.randn_like(pr), (0, 1)),
               c2v=[torch.randn_like(t) for t in dec.pg.init_state(pr)[1]], aux=dict(offset=torch.zeros_like(pr)))
    oo = sgt_mixed_offsets(sm, dec, Kc, 1, 0.3)(None, stt).view(4, Kc, -1)
    ok &= check("SGT copy proposal: zero-init SGT copy offset 0, noise copies non-zero",
                float(oo[:, 1].abs().max()) == 0.0 and float(oo[:, 2:].abs().min(-1).values.max()) >= 0
                and float(oo[:, 2:].abs().sum()) > 0, "")
    os_ = sparse_gauss_offsets(1.0, 0.1)(None, stt)
    kk = max(1, int(round(0.1 * pr.shape[1])))
    ok &= check("sparse Gauss: k non-zero offsets per row", bool(((os_ != 0).sum(1) <= kk).all()) and
                bool(((os_ != 0).sum(1) > 0).all()), f"k {kk}")
    kr = KRunner(dec, 3, 4, 3, 4, sgt_mixed_offsets(sm, dec, 4, 1, 0.3), check_every=3, select="ml", pert_rounds=2)
    torch.manual_seed(6)
    _, llr = code.sample(32, 1.0)
    L4, u4 = kr(llr)
    ok &= check("KRunner decode with an SGT copy runs", L4.shape[0] == 32, f"mean it {float(u4.float().mean()):.2f}")
    # exp30: SGT fine-tuning inside the K = 2 decoder runs and changes the SGT head
    from lh.sgt_train import Copy0FailPool, train_sgt_k2
    sm.k_frac = 0.1
    for p_ in sm.parameters():
        p_.requires_grad_(True)
    h0 = sm.head.weight.detach().clone()
    cp = Copy0FailPool(dec, code, (0.0, 0.5), 6, 3, 14, size=16, batch=64)
    info = train_sgt_k2(sm, dec, cp, 6, 3, R=2, Tc=2, minutes=0.05, batch=4, lr=1e-2, log=lambda *a: None, quick=True)
    ok &= check("SGT K = 2 fine-tuning runs and moves the head", info["steps"] > 0 and not torch.equal(h0, sm.head.weight),
                f"{info['steps']} steps, pool rate {info.get('pool_rate', 0):.2f}")
    # exp27: untrained NoiseNet == gauss sigma0 offsets (same RNG draws); NoiseNet trains
    from lh.hybrid import FailurePool, GraphCtx
    from lh.noisenet import NoiseNet, noise_offsets, train_noise
    net = NoiseNet(GraphCtx(dec.pg), d=8, sigma0=0.3)
    torch.manual_seed(3)
    _, llr = code.sample(8, 1.0)
    st = dict(L=torch.nn.functional.pad(llr, (0, 1)), prior=llr,
              aux=dict(lmin=llr, lmax=llr, flips=torch.zeros_like(llr)))
    torch.manual_seed(7)
    o1 = noise_offsets(net, 4, 3)(None, st)
    torch.manual_seed(7)
    o2 = gauss_offsets(0.3)(None, st)
    ok &= check("untrained NoiseNet offsets == gauss 0.3 offsets", torch.allclose(o1, o2, atol=1e-6),
                f"max diff {float((o1 - o2).abs().max()):.2e}")
    pool = FailurePool(dec, code, (0.5, 1.5), 6, 3, size=32, batch=64)
    info = train_noise(net, dec, pool, 4, 6, 3, R=2, Tc=2, minutes=0.05, batch=4, log=lambda *a: None, quick=True)
    w = net.ha.weight.abs().sum() + net.hb.weight.abs().sum()
    ok &= check("NoiseNet trains (heads leave zero)", info["steps"] > 0 and float(w) > 0, f"{info['steps']} steps")
    # exp31: per-frame give-up gate after the front
    from lh.giveup import (MLPScorer, RuleScorer, SGTScorer, collect, front_state, giveup_fer, make_score_fn,
                           train_scorer)
    code = load("5G_BG2_k128_n256")
    g = code.graph
    lay = MPDecoder(g, "spa", groups="all")
    mkh = lambda K, R, o: PersistentHybrid(g, lay, 12, R, 3, K, o, layered_front=True, select="ml", pert_rounds=2,
                                           emulate=True, front=RegBP(g, 12, emulate=True), warm_tail=True)
    torch.manual_seed(11)
    c, llr = code.sample(48, 1.25)
    h1 = mkh(4, 6, gauss_offsets(0.3))
    torch.manual_seed(1)
    o1, u1 = h1(llr)
    h2 = mkh(4, 6, gauss_offsets(0.3))
    h2.gate = lambda x, L, C: torch.zeros(x.shape[0], dtype=torch.bool)
    torch.manual_seed(1)
    o2, u2 = h2(llr)
    ok &= check("give-up gate that never fires == no gate", torch.equal(o1, o2) and torch.equal(u1, u2), "")
    h3 = mkh(4, 6, gauss_offsets(0.3))
    h3.gate = lambda x, L, C: torch.ones(x.shape[0], dtype=torch.bool)
    L0, conv, C0 = front_state(h3, llr)
    o3, u3 = h3(llr)
    ok &= check("give-up gate that always fires returns the front output, no tail frames",
                torch.equal(o3[:, :g.n], L0) and h3.stats["tail_frames"] == 0
                and h3.stats["given_up"] == int((~conv).sum()), f"{int((~conv).sum())} given up")
    rule, mlp = RuleScorer(g), MLPScorer()
    sgs = SGTScorer(sm, g, k_frac=0.1)
    fns = {k: make_score_fn(v, g, lay.pg, h3.slices) for k, v in (("rule", rule), ("mlp", mlp), ("sgt", sgs))}
    sc = {k: f(llr, L0, C0) for k, f in fns.items()}
    ok &= check("give-up scorers: one finite score per frame",
                all(v.shape == (48,) and bool(torch.isfinite(v).all()) for v in sc.values()), "")
    k1 = mkh(1, 10, gauss_offsets(0.0))
    rec = collect(code, h1, {"ens": h1, "k1": k1}, [1.25], 64, 32, seed=3, keep=True,
                  scorers={"rule": rule}, pg=lay.pg, slices=h1.slices)
    errs = 0
    for i in range(2):
        torch.manual_seed(3 + i)
        cc, xx = code.sample(32, 1.25)
        errs += int(((h1(xx)[0][:, :g.n] < 0).float() != cc).any(1).sum())
    pinf = giveup_fer(rec, "ens", rec["scores"]["rule"], float("inf"))
    pall = giveup_fer(rec, "ens", rec["scores"]["rule"], -float("inf"))
    nt = rec["y"]["ens"].numel()
    ok &= check("give-up bookkeeping: no give-up == direct decode; all given up == non-tail errors + tail",
                pinf["errors"] == errs and pall["errors"] == rec["nontail_err"]["ens"] + nt
                and rec["states"]["llr"].shape[0] == nt == rec["scores"]["rule"].numel(),
                f"{errs} errors, {nt} tail frames")
    thr = float(rec["scores"]["rule"].median()) if nt else 0.0
    pred = giveup_fer(rec, "k1", rec["scores"]["rule"], thr)
    k1.gate = lambda x, L, C: fns["rule"](x, L, C) > thr
    e2 = 0
    for i in range(2):
        torch.manual_seed(3 + i)
        cc, xx = code.sample(32, 1.25)
        e2 += int(((k1(xx)[0][:, :g.n] < 0).float() != cc).any(1).sum())
    ok &= check("gated plain BP (K = 1, rule) errors == offline give-up bookkeeping", e2 == pred["errors"],
                f"{e2} vs {pred['errors']}, given up {pred['given_up']}")
    y = rec["y"]["ens"]
    hm = train_scorer(mlp, rec["states"], y, g, lay.pg, h1.slices, 0.01, 16, 1e-2, max_steps=3)
    r0 = sgs.read[0].weight.detach().clone()
    hs = train_scorer(sgs, rec["states"], y, g, lay.pg, h1.slices, 0.05, 8, 1e-2, max_steps=3)
    ok &= check("give-up scorers train (MLP, SGT readout moves)", hm["steps"] == 3 and hs["steps"] == 3
                and not torch.equal(r0, sgs.read[0].weight), "")
    return ok


if __name__ == "__main__":
    main()

