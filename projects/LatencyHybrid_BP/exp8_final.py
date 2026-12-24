"""Experiment 8: final head-to-head with the fused Triton BP (lh/fused.py) under EVERY decoder.

Rows per code (same frames, one T4 session, COMPARISON.md Eb/N0 points):
  Fused BP(50), Fused BP(200)
  SGT 5x10 / 5x40 + fused BP   trained BP-SGT refine between fused BP runs (restart schedule, = SGT.decode)
  LH v1 / v2 + fused BP        fused BP for T0 - Tr = 15 iterations, unsolved frames continue in KRunner:
                               5 plain iterations + R rounds of 5, K = 4 copies (trained with best-of-4),
                               messages kept; cap 50 (R = 6) and 200 (R = 36).
Exp6 docstring follows (training and evaluation code shared).

Experiment 6: head-to-head against the trained BP-SGT (sparse graph transformer) checkpoints.

One process, one T4, the same frames for every row, at the Eb/N0 points of
SparseGT_BP/results/final_comparison/COMPARISON.md (so the SGT rows also check that the published
SGT numbers reproduce). Rows per code:

  BP(50), BP(200)                    flooding SPA in lh.engine
  SGT 5x10 / 5x40 original           SparseGTBPDecoder.decode (the published decoder)
  SGT 5x10 / 5x40 fast               the same SGT refine inside lh.engine (CUDA graphs, masked early
                                     stop), for a fair latency comparison
  LH v1 / v2 (cap 50, cap 200)       ours: 20 plain SPA iterations, then rounds of 5 with BP messages
                                     kept; K = 2 copies (copy 0 plain BP, copy 1 learned prior offsets,
                                     best-of-K training). v1 = exp4 module (8.5k params); v2 = message
                                     features + edge-gated attention + gated aggregation (lh.hybrid.
                                     OffsetNetV2). The same weights run 6 rounds (cap 50) and 36 rounds
                                     (cap 200), matching SGT 5x10 and 5x40 in total BP iterations.

Usage: python exp6_vs_sgt.py [--codes ...] [--minutes-v1 15] [--minutes-v2 25]
"""

import argparse
import gc
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lh  # noqa: E402,F401
from lh.codes import CODES, load  # noqa: E402
from lh.engine import Runner  # noqa: E402
from lh.hybrid import FailurePool, Hybrid  # noqa: E402
from lh.mp import MPDecoder  # noqa: E402
from lh.parallel import KRunner, learned_offsets  # noqa: E402
from lh.sgt_port import load_sgt  # noqa: E402
from lh.fused import FusedBP, FusedHybrid, FusedSGT  # noqa: E402
from lh.persistent import PersistentBP, PersistentHybrid  # noqa: E402
from lh.train import train_kway, train_noms  # noqa: E402
from exp1_pareto import Original, error_rates, plot, report_md, time_b1, time_batch  # noqa: E402

SGT_POINTS = {"5G_BG1_k528_n704": (3.5, 3.75), "5G_BG1_k1056_n1408": (2.75, 3.0), "5G_BG2_k128_n256": (3.0, 3.5)}
# published (COMPARISON.md) FER at those points, for the reproduction check
PUBLISHED = {"5G_BG1_k528_n704": {"BP(50)": (8.46e-4, 1.68e-4), "SGT 5x10": (1.80e-3, 3.14e-4), "SGT 5x40": (6.55e-4, 8.10e-5)},
             "5G_BG1_k1056_n1408": {"BP(50)": (1.02e-2, 1.04e-3), "SGT 5x10": (2.24e-2, 2.26e-3), "SGT 5x40": (6.10e-3, 4.24e-4)},
             "5G_BG2_k128_n256": {"BP(50)": (1.20e-3, 1.08e-4), "SGT 5x10": (1.51e-3, 1.30e-4), "SGT 5x40": (4.17e-4, 3.55e-5)}}


class Orig:
    def __init__(self, m, g):
        self.m, self.g = m, g

    def __call__(self, llr):
        return self.m.decode(llr, self.g)

    def release(self):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", default="5G_BG1_k528_n704,5G_BG1_k1056_n1408,5G_BG2_k128_n256")
    ap.add_argument("--minutes-v1", type=float, default=20.0)
    ap.add_argument("--minutes-v2", type=float, default=25.0)
    ap.add_argument("--T0", type=int, default=20)
    ap.add_argument("--R", type=int, default=4, help="rounds during training")
    ap.add_argument("--Tr", type=int, default=5)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--emulate", action="store_true", help="PyTorch emulation of the fused kernels (CPU)")
    ap.add_argument("--select", default="first", choices=["first", "ml"])
    ap.add_argument("--pert-rounds", type=int, default=None, help="perturbation rounds with --select ml")
    ap.add_argument("--chunk", type=int, default=None, help="rows per module call (v2 memory)")
    ap.add_argument("--load-dir", default=None, help="load trained LH models (<code>_lh_v<ver>.pt) instead of training")
    ap.add_argument("--front", default="fused", choices=["fused", "persistent", "persistent-layered"],
                    help="BP engine for the BP rows and the LH front (exp12: persistent kernels)")
    ap.add_argument("--layered-front-iters", type=int, default=8)
    ap.add_argument("--no-sgt", action="store_true")
    ap.add_argument("--layered-lh", action="store_true",
                    help="exp12: LH trained and run on row-layered SPA (persistent layered front + layered tail)")
    ap.add_argument("--caps-rounds", default="6,36", help="rounds R evaluated per LH model (cap = front + Tr + R Tr)")
    ap.add_argument("--warps", default="4", help="num_warps values for the persistent BP rows")
    ap.add_argument("--front-warps", type=int, default=4, help="num_warps of the persistent LH front")
    ap.add_argument("--fused-tail", action="store_true", help="LH tail iterations as one Triton launch each")
    ap.add_argument("--ref-tail-row", action="store_true",
                    help="also run the LH v1 row with the exp12 path (4-warp front, PyTorch tail) for comparison")
    ap.add_argument("--validate", action="store_true", help="compare fast vs exp12 LH path on frames before timing")
    ap.add_argument("--lean", action="store_true", help="exp14: reused front buffers, no memsets, cheap check")
    ap.add_argument("--base-rule", default="spa", choices=["spa", "nspa"],
                    help="exp15: nspa = neural layered SPA (learned weight per iteration and base edge) as the BP")
    ap.add_argument("--base-minutes", type=float, default=15.0)
    ap.add_argument("--base-iters", type=int, default=10, help="unrolled layered iterations for the neural BP")
    ap.add_argument("--versions", default="1,2", help="LH module versions to train / load")
    ap.add_argument("--baseline-rows", action="store_true",
                    help="add the original BP(50) and original SGT 5x10 decoders (latency baselines, fewer frames)")
    ap.add_argument("--baseline-frames", type=int, default=131072)
    ap.add_argument("--check-every", type=int, default=5)
    ap.add_argument("--fer-frames", type=int, default=1048576)
    ap.add_argument("--fer-frames-lo", type=int, default=262144)
    ap.add_argument("--b1-frames", type=int, default=1000)
    ap.add_argument("--batches", default="64,1024,4096")
    ap.add_argument("--skip-orig", action="store_true", help="skip the slow original SGT decode rows")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.quick:
        args.minutes_v1 = args.minutes_v2 = 0.05
        args.base_minutes = 0.05
        args.baseline_frames = 64
        args.emulate = True
        args.fer_frames, args.fer_frames_lo, args.b1_frames, args.batches = 128, 64, 4, "16"
    batches = [int(b) for b in args.batches.split(",")]
    out = args.out or (("/kaggle/working/results/" + os.environ.get("LH_EXP", "exp8")) if os.path.isdir("/kaggle/working")
                       else os.path.join(HERE, "results", "exp8_local"))
    os.makedirs(os.path.join(out, "models"), exist_ok=True)
    logf = open(os.path.join(out, "log.txt"), "a")

    def log(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    log(f"device {dev} | torch {torch.__version__}" + (f" | {torch.cuda.get_device_name(0)}" if dev.type == "cuda" else ""))
    log(f"args {vars(args)}")
    T0, R, Tr, K, ce = args.T0, args.R, args.Tr, args.K, args.check_every
    allres, parts = {}, ["# Experiment 8: ours vs trained BP-SGT, all on the fused Triton BP, one T4 session, same frames", "",
                         "SGT rows use the final BP-SGT checkpoints (k = 0.5 n, restart every 10 or 40 "
                         "iterations). Ours: fused SPA for 15 iterations, unsolved frames continue: 5 plain "
                         "iterations + rounds of 5 with messages kept, K = 4 copies (copy 0 plain BP). All BP is the "
                         "fused Triton kernel. Equal total BP iterations: cap 50 vs SGT 5x10 / BP(50), cap 200 vs "
                         "SGT 5x40 / BP(200).", ""]
    for name in args.codes.split(","):
        spec = CODES[name]
        code = load(name, dev)
        g = code.graph
        lo, op = SGT_POINTS[name]
        log(f"\n=== {name}: n={g.n} m={g.m} E={g.num_edges} | eval {lo}, {op} dB (COMPARISON.md points) ===")
        res = dict(ebnos=[lo, op], ebno_op=op, models={}, rows={}, published=PUBLISHED[name])
        dec = MPDecoder(g, "spa", groups="all" if args.layered_lh else 1).to(dev)
        spa_layered = dec
        if args.base_rule == "nspa":
            assert args.layered_lh, "--base-rule nspa needs --layered-lh"
            dec = MPDecoder(g, "nspa", groups="all", t_learn=args.base_iters).to(dev)
            import glob as _g
            hit = sorted(_g.glob(os.path.join(args.load_dir, "**", f"{name}_nspa_layered.pt"), recursive=True)) \
                if args.load_dir else []
            if hit:
                dec.load_state_dict(torch.load(hit[0], map_location=dev)["state_dict"])
                log(f"  neural layered SPA: loaded {hit[0]}")
            else:
                log(f"  training neural layered SPA: {dec.weight.numel()} weights, {args.base_iters} unrolled "
                    f"iterations, {args.base_minutes} min")
                binfo = train_noms(dec, code, spec["band"], minutes=args.base_minutes, iters=args.base_iters,
                                   batch=128 if g.n <= 800 else 64, lr=1e-2, log=log, quick=args.quick)
                torch.save(dict(config=dec.config(), state_dict=dec.state_dict(), code=name, train=binfo),
                           os.path.join(out, "models", f"{name}_nspa_layered.pt"))
                res["models"]["neural layered SPA"] = dict(params=dec.weight.numel(), steps=binfo["steps"],
                                                           minutes=binfo["minutes"])
            dec.eval()
            for p in dec.parameters():
                p.requires_grad_(False)
            w = dec.weight.detach()
            log(f"  neural SPA weights: mean {float(w.mean()):.3f}, min {float(w.min()):.3f}, max {float(w.max()):.3f}")
        sgt = load_sgt(name, dev)
        log(f"  SGT checkpoint: {getattr(sgt, 'trained_from', None)}")
        nets = {}
        vers = [int(v) for v in args.versions.split(",")]
        for ver, mins, d in [x for x in ((1, args.minutes_v1, 24), (2, args.minutes_v2, 32)) if x[0] in vers]:
            hyb = Hybrid(dec, T0, R, Tr, d=d, pool=True, keep_msgs=True, n_copies=K, version=ver).to(dev)
            npar = sum(p.numel() for p in hyb.net.parameters())
            import glob as _g
            hit = sorted(_g.glob(os.path.join(args.load_dir, "**", f"{name}_lh_v{ver}.pt"), recursive=True)) \
                if args.load_dir else []
            if hit:
                stt = torch.load(hit[0], map_location=dev)
                hyb.net.load_state_dict(stt["state_dict"])
                for p in hyb.net.parameters():
                    p.requires_grad_(False)
                hyb.net.eval()
                res["models"][f"LH v{ver}"] = dict(params=npar, loaded=hit[0], steps=stt["train"]["steps"],
                                                   minutes=stt["train"]["minutes"])
                nets[ver] = hyb
                log(f"  LH v{ver}: loaded {hit[0]}")
                continue
            log(f"  training LH v{ver}: {npar} params, {mins} min")
            pool = FailurePool(dec, code, (spec["band"][0] - 0.5, spec["band"][1]), T0, Tr,
                               size=8192 if g.n <= 800 else 4096, batch=4096 if dev.type == "cuda" else 64)
            bsz = (128 if g.n <= 800 else 64) if ver == 1 else (64 if g.n <= 800 else 32)
            info = train_kway(hyb, pool, K, minutes=mins, batch=bsz, log=log, quick=args.quick)
            for p in hyb.net.parameters():
                p.requires_grad_(False)
            torch.save(dict(cfg=hyb.cfg, state_dict=hyb.net.state_dict(), code=name, train=info),
                       os.path.join(out, "models", f"{name}_lh_v{ver}.pt"))
            res["models"][f"LH v{ver}"] = dict(params=npar, steps=info["steps"], minutes=info["minutes"])
            nets[ver] = hyb
            del pool
            gc.collect()
        em, ce2 = args.emulate, 10
        if args.front == "fused":
            rows = [("Fused BP(50)", "BP fused", 50, 4096, lambda: FusedBP(g, 50, ce2, emulate=em)),
                    ("Fused BP(200)", "BP fused", 200, 4096, lambda: FusedBP(g, 200, ce2, emulate=em))]
        else:
            rows = [("Fused BP(50)", "BP fused", 50, 4096, lambda: FusedBP(g, 50, ce2, emulate=em)),
                    ("Fused BP(200)", "BP fused", 200, 4096, lambda: FusedBP(g, 200, ce2, emulate=em))]
            if not args.layered_lh:
                rows.append(("Persistent flood BP(50)", "BP persistent", 50, 4096,
                             lambda: PersistentBP(g, 50, False, emulate=em)))
            for w in [int(x) for x in args.warps.split(",")]:
                for T in (25, 100):
                    rows.append((f"Persistent layered BP({T}) warps={w}", f"BP persistent layered w{w}", T, 4096,
                                 (lambda T=T, w=w: PersistentBP(g, T, True, num_warps=w, emulate=em))))
                    if args.lean:
                        rows.append((f"Persistent layered BP({T}) warps={w} reused buffers", f"BP persistent reuse w{w}",
                                     T, 4096, (lambda T=T, w=w: PersistentBP(g, T, True, num_warps=w, emulate=em,
                                                                            reuse=True))))
        if sgt is not None and not args.no_sgt:
            for S, T in ((4, 10), (4, 40)):
                rows.append((f"SGT {S + 1}x{T} + fused BP", "SGT fused", (S + 1) * T, 1024 if g.n > 800 else 2048,
                             (lambda m=sgt, S=S, T=T: FusedSGT(g, m, S, T, check_every=ce2, emulate=em))))
        for ver, hyb in nets.items():
            for Rr in [int(x) for x in args.caps_rounds.split(",")]:
                if args.front == "fused":
                    rows.append((f"LH v{ver} K={K} + fused BP ({T0}+{Rr}x{Tr})", f"LH v{ver} fused", T0 + Rr * Tr, 4096,
                                 (lambda h=hyb, Rr=Rr: FusedHybrid(g, dec, T0, Rr, Tr, K, learned_offsets(h, args.chunk),
                                                                   check_every=ce2, emulate=em, select=args.select,
                                                                   pert_rounds=args.pert_rounds))))
                else:
                    layered = args.front == "persistent-layered"
                    fi = args.layered_front_iters if layered else T0 - Tr
                    rows.append((f"LH v{ver} K={K} + persistent {'layered ' if layered else ''}front ({fi}+{Tr}+{Rr}x{Tr})",
                                 f"LH v{ver} persistent", fi + Tr + Rr * Tr, 4096,
                                 (lambda h=hyb, Rr=Rr, fi=fi, layered=layered: PersistentHybrid(
                                     g, dec, fi, Rr, Tr, K, learned_offsets(h, args.chunk), layered_front=layered,
                                     select=args.select, pert_rounds=args.pert_rounds, emulate=em,
                                     front_warps=args.front_warps, fused_tail=args.fused_tail, lean=args.lean))))
                    if args.lean and ver == 1:   # the same row on the exp13 path, for a same-session comparison
                        rows.append((f"LH v1 exp13 path ({fi}+{Tr}+{Rr}x{Tr})", "LH v1 exp13 path", fi + Tr + Rr * Tr, 4096,
                                     (lambda h=hyb, Rr=Rr, fi=fi, layered=layered: PersistentHybrid(
                                         g, dec, fi, Rr, Tr, K, learned_offsets(h, args.chunk), layered_front=layered,
                                         select=args.select, pert_rounds=args.pert_rounds, emulate=em,
                                         front_warps=args.front_warps, fused_tail=args.fused_tail))))
                    if args.ref_tail_row and ver == 1 and Rr == min(int(x) for x in args.caps_rounds.split(",")):
                        rows.append((f"LH v1 exp12 path (4-warp front, PyTorch tail) ({fi}+{Tr}+{Rr}x{Tr})",
                                     "LH v1 exp12 path", fi + Tr + Rr * Tr, 4096,
                                     (lambda h=hyb, Rr=Rr, fi=fi, layered=layered: PersistentHybrid(
                                         g, dec, fi, Rr, Tr, K, learned_offsets(h, args.chunk), layered_front=layered,
                                         select=args.select, pert_rounds=args.pert_rounds, emulate=em))))
        if args.validate and args.fused_tail and 1 in nets and dev.type == "cuda":
            from exp7_fused import compare
            fi = args.layered_front_iters
            Rr = min(int(x) for x in args.caps_rounds.split(","))
            mk = lambda fw, ft, ln=False: PersistentHybrid(g, dec, fi, Rr, Tr, K, learned_offsets(nets[1], args.chunk),
                                                          layered_front=True, select=args.select,
                                                          pert_rounds=args.pert_rounds, front_warps=fw, fused_tail=ft,
                                                          lean=ln)
            try:
                v = compare(mk(args.front_warps, True, args.lean), mk(4, False), code, lo, 16384, 1024)
                res["validation"] = {"LH fast path vs exp12 path": v}
                log(f"  validation LH fast path vs exp12 path: {v}")
            except Exception as ex:  # noqa: BLE001
                log(f"  validation failed: {type(ex).__name__}: {str(ex)[:300]}")
        torch.manual_seed(99)
        b1 = [code.sample(1, op)[1] for _ in range(args.b1_frames)]
        xb = {b: code.sample(b, op)[1] for b in batches}
        if args.baseline_rows:   # the starting point: original BP and the original BP-SGT decoder
            nb = args.baseline_frames
            rows.insert(0, ("BP(50) original (common.bp)", "baseline", 50, 4096, lambda: Original(g, 50),
                            dict(lo=nb // 2, op=nb)))
            if sgt is not None:
                rows.insert(1, ("SGT 5x10 original decoder", "baseline SGT", 50, 512 if g.n > 800 else 1024,
                                (lambda m=sgt: Orig(_with_sched(m, 4, 10), g)), dict(lo=nb // 2, op=nb)))
        if args.base_rule == "nspa":   # plain vs neural layered BP, same kernel, reused buffers
            for T in (25, 100):
                rows.append((f"Persistent layered SPA({T}) w16", "BP layered SPA", T, 4096,
                             (lambda T=T: PersistentBP(g, T, True, num_warps=16, emulate=em, reuse=True))))
                rows.append((f"Persistent neural layered SPA({T}) w16", "BP neural layered SPA", T, 4096,
                             (lambda T=T: PersistentBP(g, T, True, num_warps=16, emulate=em, reuse=True,
                                                       weights_dec=dec))))
        for label, fam, T, fb, make, *opt in rows:
            nfr = opt[0] if opt else dict(lo=args.fer_frames_lo, op=args.fer_frames)
            r = dict(family=fam, iters_cap=T, errors={})
            res["rows"][label] = r
            fn = None
            try:
                fn = make()
                fbat = fb if dev.type == "cuda" else 32
                for e, nf in ((lo, nfr["lo"]), (op, nfr["op"])):
                    r["errors"][f"{e:.2f}"] = error_rates(fn, code, e, nf, fbat, seed=int(e * 1000))
                r["fer_op"] = r["errors"][f"{op:.2f}"]["fer"]
                r["b1"] = time_b1(fn, b1, dev)
                r["tput"] = {}
                for b in batches:
                    try:
                        r["tput"][str(b)] = time_batch(fn, xb[b], dev)
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        log(f"    {label} B={b}: OOM")
                eo = r["errors"][f"{op:.2f}"]
                log(f"    {label:30s} FER {r['errors'][f'{lo:.2f}']['fer']:.2e} / {eo['fer']:.2e} "
                    f"({eo['frame_errors']} err) it {eo['mean_iters']:.2f} | B=1 {r['b1']['mean_ms']:.3f} ms "
                    f"p95 {r['b1']['p95_ms']:.3f} p99 {r['b1']['p99_ms']:.3f} | "
                    + "  ".join(f"B={b} {r['tput'].get(str(b), 0):,.0f}" for b in batches))
                fn.release()
            except Exception as ex:  # noqa: BLE001
                log(f"    {label}: {type(ex).__name__}: {str(ex)[:300]}")
                r["error"] = f"{type(ex).__name__}: {str(ex)[:300]}"
            del fn
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            allres[name] = res
            with open(os.path.join(out, "exp8_results.json"), "w") as f:
                json.dump(allres, f, indent=1)
        plot(res, os.path.join(out, f"pareto_{name}.png"), f"{name}, exp8 (number = iteration cap)")
        pub = "; ".join(f"{k}: {v[0]:.2e} / {v[1]:.2e}" for k, v in PUBLISHED[name].items())
        parts.append(report_md(name, res, batches) + f"\n\nPublished (COMPARISON.md) FER at {lo} / {op} dB: {pub}")
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write("\n\n".join(parts) + "\n")
        del nets, dec, sgt, b1, xb
        gc.collect()
    log("\n" + "\n\n".join(parts))
    log("done")


def _with_sched(m, S, T):
    """A shallow view of the SGT model with another schedule (same weights): 5x40 = 4 stages of 40."""
    import copy
    mm = copy.copy(m)
    mm.stages, mm.bp_iters = S, T
    return mm


if __name__ == "__main__":
    main()
