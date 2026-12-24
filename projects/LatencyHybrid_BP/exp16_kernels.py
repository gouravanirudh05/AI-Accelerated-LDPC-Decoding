"""Experiment 16: where does the remaining B = 1 latency go, and how much of it can the GPU path remove?

No training. Per code (COMPARISON.md Eb/N0 points), one T4 session, same frames for every row:
  overhead    fixed cost of one B = 1 decode outside the iterations: sync only, a 1-element copy, PersistentBP
              and RegBP with 0 iterations, eager and through a CUDA graph;
  per-iter    B = 1 cost per layered iteration (Eb/N0 = 0 dB, frames never converge): PersistentBP w16 vs
              RegBP (lh/regkernel.py: bit indices + check messages in registers) at 8 / 16 / 32 warps;
              the fastest RegBP warp count is used for the rows below;
  validation  16384 frames: RegBP (syndrome pass) vs PersistentBP -> must give identical decisions and iteration
              counts; RegBP inline syndrome vs PersistentBP (decisions, errors); B = 1 graph replay vs eager;
              LH with the graphed RegBP front vs the exp14 LH (decisions, errors);
  rows        layered SPA cap 100 / 25: PersistentBP w16 reused buffers (exp14), + CUDA graph, RegBP pass / inline,
              eager / graphed; LH v1 (exp12 model, cap 100 = 7 + 3 + 30 x 3, K = 4, ml selection) exp14 lean path
              vs graphed RegBP front. FER at both points, B = 1 mean / median / p95 / p99, throughput.

Usage: python exp16_kernels.py [--codes ...] [--load-dir /kaggle/input] [--quick]
"""

import argparse
import gc
import glob
import json
import os
import statistics
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lh  # noqa: E402,F401
from lh.codes import load  # noqa: E402
from lh.hybrid import Hybrid  # noqa: E402
from lh.mp import MPDecoder  # noqa: E402
from lh.parallel import learned_offsets  # noqa: E402
from lh.persistent import HAVE_TRITON, PersistentBP, PersistentHybrid  # noqa: E402
from lh.regkernel import GraphedBP, GraphedFront, RegBP  # noqa: E402
from exp1_pareto import error_rates, plot, report_md, sync, time_b1, time_batch  # noqa: E402
from exp7_fused import compare, per_iter_ms  # noqa: E402

POINTS = {"5G_BG1_k528_n704": (3.5, 3.75), "5G_BG1_k1056_n1408": (2.75, 3.0), "5G_BG2_k128_n256": (3.0, 3.5)}


def t_fixed(fn, xs, dev):
    for x in xs[:5]:
        fn(x)
    ts = []
    for x in xs:
        sync(dev)
        t0 = time.perf_counter()
        fn(x)
        sync(dev)
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts)


def b1_agree(fa, fb, code, ebno, frames, seed=777):
    """B = 1 decisions of two decoders (e.g. graph replay vs eager) on the same frames."""
    other = 0
    torch.manual_seed(seed)
    for _ in range(frames):
        _, llr = code.sample(1, ebno)
        a = (fa(llr)[0] < 0).clone()
        b = (fb(llr)[0] < 0)
        other += int((a != b).any())
    return dict(frames=frames, other_decisions=other)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", default="5G_BG1_k528_n704,5G_BG1_k1056_n1408,5G_BG2_k128_n256")
    ap.add_argument("--load-dir", default=None)
    ap.add_argument("--warps", default="8,16,32")
    ap.add_argument("--fer-frames", type=int, default=1048576)
    ap.add_argument("--fer-frames-lo", type=int, default=262144)
    ap.add_argument("--b1-frames", type=int, default=2000)
    ap.add_argument("--batches", default="64,1024,4096")
    ap.add_argument("--lh-fronts", default="7", help="exp17: front lengths of the graphed-RegBP LH (cap ~100)")
    ap.add_argument("--only-lh", action="store_true", help="exp17: skip overhead / per-iteration / validation and "
                    "the plain rows except one RegBP(100) + graph reference")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    em = dev.type != "cuda" or not HAVE_TRITON
    if args.quick:
        args.fer_frames, args.fer_frames_lo, args.b1_frames, args.batches = 128, 64, 4, "16"
    batches = [int(b) for b in args.batches.split(",")]
    out = args.out or (("/kaggle/working/results/" + os.environ.get("LH_EXP", "exp16")) if os.path.isdir("/kaggle/working")
                       else os.path.join(HERE, "results", "exp16_local"))
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "log.txt"), "a")

    def log(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    log(f"device {dev} | torch {torch.__version__} | triton {HAVE_TRITON}"
        + (f" | {torch.cuda.get_device_name(0)}" if dev.type == "cuda" else ""))
    allres = {}
    parts = ["# Experiment 16: fixed overhead, register-resident persistent kernel, CUDA-graph launch (T4, B = 1)",
             "", "All rows: layered SPA. RegBP = lh/regkernel.py (bit indices and check messages in registers, "
             "LLR copy inside the kernel); 'inline' = syndrome taken inside the layered pass (stop after an "
             "iteration with all checks satisfied and no hard-decision flip); 'graph' = B = 1 decode replayed "
             "through a CUDA graph. LH = exp12 layered LH v1 model (no retraining).", ""]
    for name in args.codes.split(","):
        code = load(name, dev)
        g = code.graph
        lo, op = POINTS[name]
        log(f"\n=== {name}: n={g.n} m={g.m} E={g.num_edges} | eval {lo}, {op} dB ===")
        res = dict(ebnos=[lo, op], ebno_op=op, models={}, rows={}, overhead={}, per_iter_us={}, validation={})
        torch.manual_seed(99)
        b1 = [code.sample(1, op)[1] for _ in range(args.b1_frames)]
        xb = {b: code.sample(b, op)[1] for b in batches}
        ex = b1[0]

        # ---------------- fixed overhead ----------------
        if dev.type == "cuda" and not args.only_lh:
            st = torch.empty_like(ex)
            res["overhead"]["sync only"] = t_fixed(lambda x: None, b1[:300], dev)
            res["overhead"]["copy 1 frame"] = t_fixed(lambda x: st.copy_(x), b1[:300], dev)
            for lab, mk in (("PersistentBP(0) w16 reuse", lambda: PersistentBP(g, 0, True, num_warps=16, reuse=True)),
                            ("RegBP(0) w16", lambda: RegBP(g, 0, num_warps=16))):
                bp = mk()
                res["overhead"][lab + " eager"] = t_fixed(lambda x: bp(x), b1[:300], dev)
                gb = GraphedBP(bp, ex)
                res["overhead"][lab + " graph"] = t_fixed(lambda x: gb(x), b1[:300], dev)
            log("  overhead (median ms): " + "; ".join(f"{k} {v:.4f}" for k, v in res["overhead"].items()))

        # ---------------- per-iteration cost and warp choice ----------------
        best_w = {"5G_BG1_k528_n704": 8, "5G_BG1_k1056_n1408": 32}.get(name, 16)   # exp16 choice
        if dev.type == "cuda" and not args.only_lh:
            res["per_iter_us"]["PersistentBP w16"] = 1e3 * per_iter_ms(PersistentBP(g, 50, True, num_warps=16,
                                                                                    reuse=True), code, dev, 50)
            cand = {}
            for w in [int(x) for x in args.warps.split(",")]:
                try:
                    cand[w] = 1e3 * per_iter_ms(RegBP(g, 50, num_warps=w), code, dev, 50)
                    res["per_iter_us"][f"RegBP w{w}"] = cand[w]
                    res["per_iter_us"][f"RegBP inline w{w}"] = 1e3 * per_iter_ms(RegBP(g, 50, num_warps=w, inline=True),
                                                                                code, dev, 50)
                except Exception as e:  # noqa: BLE001
                    log(f"  RegBP w{w}: {type(e).__name__}: {str(e)[:300]}")
            if cand:
                best_w = min(cand, key=cand.get)
            log("  per-iteration (us): " + "; ".join(f"{k} {v:.1f}" for k, v in res["per_iter_us"].items())
                + f" -> RegBP warps {best_w}")
        res["regbp_warps"] = best_w

        # ---------------- LH model (exp12, layered) ----------------
        dec = MPDecoder(g, "spa", groups="all").to(dev)
        hyb, K, Tr, fi, Rr = None, 4, 3, 7, 30
        hit = sorted(glob.glob(os.path.join(args.load_dir, "**", f"{name}_lh_v1.pt"), recursive=True)) \
            if args.load_dir else []
        if hit:
            hyb = Hybrid(dec, 10, 4, Tr, d=24, pool=True, keep_msgs=True, n_copies=K, version=1).to(dev)
            hyb.net.load_state_dict(torch.load(hit[0], map_location=dev)["state_dict"])
            hyb.net.eval()
            for p in hyb.net.parameters():
                p.requires_grad_(False)
            log(f"  LH v1: loaded {hit[0]}")
        else:
            log("  LH v1: no checkpoint found, LH rows skipped")

        def lh_exp14():
            return PersistentHybrid(g, dec, fi, Rr, Tr, K, learned_offsets(hyb, 512), layered_front=True, select="ml",
                                    pert_rounds=4, emulate=em, front_warps=16, fused_tail=True, lean=True)

        def lh_reg(inline, f=fi, R=Rr):
            front = RegBP(g, f, num_warps=best_w, inline=inline, emulate=em)
            if not em:
                front = GraphedFront(front, ex)
            return PersistentHybrid(g, dec, f, R, Tr, K, learned_offsets(hyb, 512), layered_front=True, select="ml",
                                    pert_rounds=4, emulate=em, fused_tail=True, lean=True, front=front)

        # ---------------- validation ----------------
        if dev.type == "cuda" and not args.only_lh:
            ref = PersistentBP(g, 100, True, num_warps=16, reuse=True)
            for lab, fb in (("RegBP pass vs PersistentBP", RegBP(g, 100, num_warps=best_w)),
                            ("RegBP inline vs PersistentBP", RegBP(g, 100, num_warps=best_w, inline=True))):
                try:
                    v = compare(fb, ref, code, lo, 16384, 1024)
                    res["validation"][lab] = v
                    log(f"  validation {lab}: {v}")
                except Exception as e:  # noqa: BLE001
                    log(f"  validation {lab}: {type(e).__name__}: {str(e)[:300]}")
            try:
                rb = RegBP(g, 100, num_warps=best_w)
                rb2 = RegBP(g, 100, num_warps=best_w)
                gb = GraphedBP(rb, ex)
                v = b1_agree(gb, rb2, code, lo, 500)
                res["validation"]["RegBP graph replay vs eager (B=1)"] = v
                log(f"  validation RegBP graph replay vs eager (B=1): {v}")
            except Exception as e:  # noqa: BLE001
                log(f"  validation graph: {type(e).__name__}: {str(e)[:300]}")
            if hyb is not None:
                try:
                    v = b1_agree(lh_reg(False), lh_exp14(), code, lo, 2000)
                    res["validation"]["LH graphed RegBP front vs exp14 LH (B=1)"] = v
                    log(f"  validation LH graphed RegBP front vs exp14 LH (B=1): {v}")
                    v = compare(lh_reg(False), lh_exp14(), code, lo, 16384, 1024)
                    res["validation"]["LH RegBP front vs exp14 LH (batched)"] = v
                    log(f"  validation LH RegBP front vs exp14 LH (batched): {v}")
                except Exception as e:  # noqa: BLE001
                    log(f"  validation LH: {type(e).__name__}: {str(e)[:300]}")

        # ---------------- rows ----------------
        w = best_w
        rows = []
        for T in (100, 25):
            rows += [
                (f"Persistent layered BP({T}) w16 reused [exp14]", "PersistentBP", T,
                 lambda T=T: PersistentBP(g, T, True, num_warps=16, reuse=True, emulate=em)),
                (f"Persistent layered BP({T}) w16 reused + graph", "PersistentBP graph", T,
                 lambda T=T: GraphedBP(PersistentBP(g, T, True, num_warps=16, reuse=True, emulate=em), ex)),
                (f"RegBP({T}) w{w} pass", "RegBP", T, lambda T=T: RegBP(g, T, num_warps=w, emulate=em)),
                (f"RegBP({T}) w{w} inline", "RegBP inline", T,
                 lambda T=T: RegBP(g, T, num_warps=w, inline=True, emulate=em)),
                (f"RegBP({T}) w{w} pass + graph", "RegBP graph", T,
                 lambda T=T: GraphedBP(RegBP(g, T, num_warps=w, emulate=em), ex)),
                (f"RegBP({T}) w{w} inline + graph", "RegBP inline graph", T,
                 lambda T=T: GraphedBP(RegBP(g, T, num_warps=w, inline=True, emulate=em), ex)),
            ]
        if args.only_lh:
            rows = [(f"RegBP({T}) w{w} pass + graph", "RegBP graph", T,
                     lambda T=T: GraphedBP(RegBP(g, T, num_warps=w, emulate=em), ex)) for T in (100, 25)]
            if hyb is not None:
                for f in [int(x) for x in args.lh_fronts.split(",")]:
                    R = max(1, round((100 - f - Tr) / Tr))
                    rows.append((f"LH v1 front {f} + graphed RegBP, cap {f + Tr + R * Tr} ({f}+{Tr}+{R}x{Tr})",
                                 f"LH front {f}", f + Tr + R * Tr, lambda f=f, R=R: lh_reg(False, f, R)))
        elif hyb is not None:
            cap = fi + Tr + Rr * Tr
            rows += [(f"LH v1 cap {cap} exp14 lean path", "LH exp14", cap, lh_exp14),
                     (f"LH v1 cap {cap} + graphed RegBP front (pass)", "LH RegBP graph", cap, lambda: lh_reg(False)),
                     (f"LH v1 cap {cap} + graphed RegBP front (inline)", "LH RegBP inline graph", cap,
                      lambda: lh_reg(True))]
        for label, fam, T, make in rows:
            r = dict(family=fam, iters_cap=T, errors={})
            res["rows"][label] = r
            fn = None
            try:
                fn = make()
                fbat = 4096 if dev.type == "cuda" else 32
                for e, nf in ((lo, args.fer_frames_lo), (op, args.fer_frames)):
                    r["errors"][f"{e:.2f}"] = error_rates(fn, code, e, nf, fbat, seed=int(e * 1000))
                r["fer_op"] = r["errors"][f"{op:.2f}"]["fer"]
                r["b1"] = time_b1(fn, b1, dev)
                r["tput"] = {}
                for b in batches:
                    try:
                        r["tput"][str(b)] = time_batch(fn, xb[b], dev)
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                eo = r["errors"][f"{op:.2f}"]
                log(f"    {label:52s} FER {r['errors'][f'{lo:.2f}']['fer']:.2e} / {eo['fer']:.2e} "
                    f"({eo['frame_errors']} err) it {eo['mean_iters']:.2f} | B=1 {r['b1']['mean_ms']:.3f} ms "
                    f"med {r['b1']['median_ms']:.3f} p95 {r['b1']['p95_ms']:.3f} p99 {r['b1']['p99_ms']:.3f} | "
                    + "  ".join(f"B={b} {r['tput'].get(str(b), 0):,.0f}" for b in batches))
                fn.release()
            except Exception as e:  # noqa: BLE001
                log(f"    {label}: {type(e).__name__}: {str(e)[:300]}")
                r["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            del fn
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            allres[name] = res
            with open(os.path.join(out, "exp16_results.json"), "w") as f:
                json.dump(allres, f, indent=1)
        plot(res, os.path.join(out, f"pareto_{name}.png"), f"{name}, exp16 (number = iteration cap)")
        ov = "; ".join(f"{k}: {v:.4f} ms" for k, v in res["overhead"].items())
        pi = "; ".join(f"{k}: {v:.1f} us" for k, v in res["per_iter_us"].items())
        va = "; ".join(f"{k}: {v}" for k, v in res["validation"].items())
        parts.append(report_md(name, res, batches) + f"\n\nFixed overhead (median): {ov}\n\nPer-iteration cost at B=1: "
                     f"{pi} (RegBP rows use {best_w} warps)\n\nValidation: {va}")
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write("\n\n".join(parts) + "\n")
        del dec, hyb, b1, xb
        gc.collect()
    log("\n" + "\n\n".join(parts))
    log("done")


if __name__ == "__main__":
    main()
