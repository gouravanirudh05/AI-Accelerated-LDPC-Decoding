"""Experiment 18: FER curves and latency-vs-Eb/N0 for the final decoder against the strongest baselines (no training).

Per code, one T4 session, five Eb/N0 points, the same frames for every decoder at a point:
  Fused BP(200)                 flooding SPA, cap 200 (fused Triton kernel)
  Layered BP(25) / (200)        row-layered SPA on the register-resident kernel + CUDA graph (exp16), cap 25 / 200
  BP-SGT 5x40 + fused BP        the trained BP-SGT checkpoints (best-FER SGT schedule), fused BP under it
  LH v1, front 12, cap ~100     exp17 default: layered RegBP front (12 iterations, one CUDA-graph launch), then
                                3 plain + 28 rounds of 3 with K = 4 copies (exp12 model), ml selection
  LH v1, front 12, cap ~200     the same model with more rounds
FER: frames until >= --min-errors frame errors or --max-frames (per decoder and point); B = 1 mean / p99 latency at
every point (--b1-frames frames). Usage: python exp18_curves.py --load-dir /kaggle/input [--quick]
"""

import argparse
import gc
import glob
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lh  # noqa: E402,F401
from lh.codes import load  # noqa: E402
from lh.fused import FusedBP, FusedSGT  # noqa: E402
from lh.hybrid import Hybrid  # noqa: E402
from lh.mp import MPDecoder  # noqa: E402
from lh.parallel import diag_offsets, gauss_offsets, hand_offsets, learned_offsets  # noqa: E402
from lh.persistent import HAVE_TRITON, PersistentHybrid  # noqa: E402
from lh.regkernel import GraphedBP, GraphedFront, RegBP  # noqa: E402
from lh.sgt_port import load_sgt  # noqa: E402
from exp1_pareto import time_b1, time_batch  # noqa: E402

GRID = {"5G_BG1_k528_n704": [3.0, 3.25, 3.5, 3.75, 4.0],
        "5G_BG1_k1056_n1408": [2.5, 2.75, 3.0, 3.25, 3.5],
        "5G_BG2_k128_n256": [2.5, 3.0, 3.5, 4.0, 4.5]}
ABL_GRID = {"5G_BG1_k528_n704": [3.25, 3.5], "5G_BG1_k1056_n1408": [2.75, 3.0], "5G_BG2_k128_n256": [2.5, 3.0]}
WARPS = {"5G_BG1_k528_n704": 8, "5G_BG1_k1056_n1408": 32, "5G_BG2_k128_n256": 16}


def fer_until(fn, code, ebno, min_err, max_frames, batch, seed):
    errs, frames, iters, i, idx = 0, 0, 0.0, 0, []
    cls = dict(ml_certified=0, wrong_cw_lower_corr=0, no_codeword=0)
    gph = code.graph
    while errs < min_err and frames < max_frames:
        b = min(batch, max_frames - frames)
        torch.manual_seed(seed + i)
        c, llr = code.sample(b, ebno)
        L, used = fn(llr)
        e = ((L < 0).float() != c).any(1)
        errs += int(e.sum())
        idx += (torch.nonzero(e).squeeze(1) + frames).tolist()    # frame indices in error (paired tests)
        if e.any():   # classify each frame error: (a) ML-certified, (b) wrong codeword below the truth, (c) no codeword
            Le, ce, xe = L[e], c[e], llr[e].float()
            hard = (Le < 0).float()
            syn = torch.zeros(hard.shape[0], gph.m, device=hard.device).index_add_(
                1, gph.e_c, hard[:, gph.e_v]).remainder_(2).sum(1)
            cw = syn == 0
            corr_out = (xe * (1 - 2 * hard)).sum(1)
            corr_true = (xe * (1 - 2 * ce.float())).sum(1)
            cls["ml_certified"] += int((cw & (corr_out >= corr_true)).sum())
            cls["wrong_cw_lower_corr"] += int((cw & (corr_out < corr_true)).sum())
            cls["no_codeword"] += int((~cw).sum())
        iters += float(used.float().sum())
        frames += b
        i += 1
    return dict(fer=errs / frames, frame_errors=errs, frames=frames, mean_iters=iters / frames, err_idx=idx, err_class=cls)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", default="5G_BG1_k528_n704,5G_BG1_k1056_n1408,5G_BG2_k128_n256")
    ap.add_argument("--load-dir", default=None)
    ap.add_argument("--min-errors", type=int, default=100)
    ap.add_argument("--max-frames", type=int, default=4194304)
    ap.add_argument("--max-frames-slow", type=int, default=1048576, help="cap for the SGT rows")
    ap.add_argument("--b1-frames", type=int, default=1000)
    ap.add_argument("--no-sgt", action="store_true")
    ap.add_argument("--warm", action="store_true", help="exp19: add LH rows with the warm-started grouped tail")
    ap.add_argument("--skip-baselines", action="store_true", help="exp19: only layered BP(200) and the LH rows")
    ap.add_argument("--round-kernel", action="store_true",
                    help="exp20: add LH rows whose tail blocks run in one register-resident launch (+ warm tail); "
                         "keeps only the warm-tail LH rows as reference")
    ap.add_argument("--fast-b1", action="store_true",
                    help="exp22: B = 1 path with every host-side tail step in CUDA graphs (lh/fastb1.py); its FER is "
                         "that of the exp20 decoder (batches run the same object), so only latency is measured")
    ap.add_argument("--pert-list", default=None,
                    help="exp23: learned-round counts to compare (e.g. 4,3,2,1), cap 100, graphed B = 1 tail; FER from "
                         "the batched path with the same round count")
    ap.add_argument("--ablate", action="store_true",
                    help="exp24: learned module vs untrained random perturbations (same decoder, 2 rounds), "
                         "K = 4 / 16, and cross-code (Z) transfer of the learned model; 2 Eb/N0 points per code")
    ap.add_argument("--ablate2", action="store_true",
                    help="exp25: noise-aided ensembles at their own best settings (offsets kept for the whole tail, "
                         "fixed or re-drawn every round; sigma .3/.6; K 4/16) + decoder diagnostics; batch 4096 for "
                         "every row so all rows see the same frames")
    ap.add_argument("--ksweep", action="store_true",
                    help="exp26: noise-aided ensemble scaling, K = 16 / 32 / 64, sigma .3 / .45, 2 cleared rounds; "
                         "plus K = 16 with 1 and 3 perturbation rounds")
    ap.add_argument("--noise-train", type=float, default=0.0,
                    help="exp27: train NoiseNet (learned per-bit noise scale/mean, one call per frame, init = gauss "
                         "sigma 0.3) for this many minutes per code at K = 16 and compare with gauss K = 16")
    ap.add_argument("--sigsweep", action="store_true",
                    help="exp28: Gaussian ensemble sigma sweep at K = 16 (0, 1e-3 ... 3) + K = 1 reference + one shared "
                         "draw for all copies; no training")
    ap.add_argument("--sgtmix", action="store_true",
                    help="exp29: the trained sparse GT (BP-SGT checkpoint) as copy proposals in the K-copy ensemble: "
                         "1 SGT copy + 15 Gauss vs 16 Gauss; copy 0 + SGT vs copy 0 + Gauss (K = 2); sparse Gauss "
                         "(noise only on the 10% least confident bits); no training")
    ap.add_argument("--sgt-train", type=float, default=0.0,
                    help="exp30: fine-tune the BP-SGT checkpoint as the single learned copy (K = 2) inside this decoder "
                         "for this many minutes per code, on frames copy 0 fails at the cap; compare with Gauss K = 2 "
                         "(equal compute) and Gauss K = 16 / 64 (equal B = 1 latency)")
    ap.add_argument("--sgt-kfrac", type=float, default=0.1, help="exp30: fraction of bits the SGT selects")
    ap.add_argument("--tput-all", action="store_true", help="measure B = 4096 throughput at every Eb/N0 point")
    ap.add_argument("--tput", action="store_true", help="also measure B = 4096 throughput at the last Eb/N0 point")
    ap.add_argument("--only", default=None, help="comma list of row-label prefixes to keep")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    em = dev.type != "cuda" or not HAVE_TRITON
    if args.quick:
        args.min_errors, args.max_frames, args.max_frames_slow, args.b1_frames = 2, 64, 64, 3
    out = args.out or (("/kaggle/working/results/" + ("exp30" if args.sgt_train else "exp29" if args.sgtmix else "exp28" if args.sigsweep else "exp27" if args.noise_train else "exp26" if args.ksweep else "exp25" if args.ablate2 else "exp24" if args.ablate else "exp23" if args.pert_list else "exp22" if args.fast_b1 else "exp20" if args.round_kernel else "exp19" if args.warm else "exp18")) if os.path.isdir("/kaggle/working")
                       else os.path.join(HERE, "results", "exp18_local"))
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "log.txt"), "a")

    def log(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    log(f"device {dev} | torch {torch.__version__} | triton {HAVE_TRITON}"
        + (f" | {torch.cuda.get_device_name(0)}" if dev.type == "cuda" else ""))
    allres, parts = {}, ["# Experiment 18: FER curves and B = 1 latency vs Eb/N0 (T4, one session per code)", "",
                         f"FER: frames until >= {args.min_errors} frame errors or {args.max_frames} frames "
                         f"({args.max_frames_slow} for the SGT rows); latency: B = 1 mean / p99 over "
                         f"{args.b1_frames} frames at every point.", ""]
    for name in args.codes.split(","):
        code = load(name, dev)
        g = code.graph
        grid = ABL_GRID[name] if (args.ablate or args.ablate2 or args.ksweep or args.noise_train or args.sigsweep or args.sgtmix or args.sgt_train) else GRID[name]
        w = WARPS[name]
        log(f"\n=== {name}: n={g.n} m={g.m} | Eb/N0 {grid} | RegBP warps {w} ===")
        res = dict(grid=grid, rows={})
        torch.manual_seed(5)
        ex = code.sample(1, grid[0])[1]
        dec = MPDecoder(g, "spa", groups="all").to(dev)
        hyb = None
        hit = sorted(glob.glob(os.path.join(args.load_dir, "**", f"{name}_lh_v1.pt"), recursive=True)) \
            if args.load_dir else []
        if hit:
            hyb = Hybrid(dec, 10, 4, 3, d=24, pool=True, keep_msgs=True, n_copies=4, version=1).to(dev)
            hyb.net.load_state_dict(torch.load(hit[0], map_location=dev)["state_dict"])
            hyb.net.eval()
            for p in hyb.net.parameters():
                p.requires_grad_(False)
            log(f"  LH v1: loaded {hit[0]}")
        sgt = None if args.no_sgt else load_sgt(name, dev)
        log(f"  SGT checkpoint: {getattr(sgt, 'trained_from', None) if sgt is not None else None}")

        def lh(cap, f=12, Tr=3, warm=False, rk=False):
            R = max(1, round((cap - f - Tr) / Tr))
            front = RegBP(g, f, num_warps=w, emulate=em)
            if not em:
                front = GraphedFront(front, ex)
            return PersistentHybrid(g, dec, f, R, Tr, 4, learned_offsets(hyb, 512), layered_front=True, select="ml",
                                    pert_rounds=4, emulate=em, fused_tail=True, lean=True, front=front,
                                    warm_tail=warm, warm_warps=w, round_kernel=rk)

        rows = [("Fused BP(200) flooding", 4096, False, lambda: FusedBP(g, 200, 10, emulate=em)),
                ("Layered BP(25)", 4096, False, lambda: GraphedBP(RegBP(g, 25, num_warps=w, emulate=em), ex)),
                ("Layered BP(200)", 4096, False, lambda: GraphedBP(RegBP(g, 200, num_warps=w, emulate=em), ex))]
        if sgt is not None:
            rows.append(("BP-SGT 5x40 + fused BP", 1024 if g.n > 800 else 2048, True,
                         lambda: FusedSGT(g, sgt, 4, 40, check_every=10, emulate=em)))
        if hyb is not None:
            rows += [("LatencyHybrid front 12, cap 100", 4096, False, lambda: lh(100)),
                     ("LatencyHybrid front 12, cap 200", 4096, False, lambda: lh(200))]
            if args.warm:
                rows += [("LatencyHybrid front 12, cap 100, warm tail", 4096, False, lambda: lh(100, warm=True)),
                         ("LatencyHybrid front 12, cap 200, warm tail", 4096, False, lambda: lh(200, warm=True))]
                if dev.type == "cuda" and not args.round_kernel:
                    from exp7_fused import compare
                    try:
                        v = compare(lh(100, warm=True), lh(100), code, grid[0], 16384, 1024)
                        res["validation_warm_vs_host_tail"] = v
                        log(f"  validation warm tail vs host tail (batched, {grid[0]} dB): {v}")
                    except Exception as ex_:  # noqa: BLE001
                        log(f"  validation failed: {type(ex_).__name__}: {str(ex_)[:300]}")
        if hyb is not None and args.round_kernel:
            rows += [("LatencyHybrid front 12, cap 100, warm tail + round kernel", 4096, False,
                      lambda: lh(100, warm=True, rk=True)),
                     ("LatencyHybrid front 12, cap 200, warm tail + round kernel", 4096, False,
                      lambda: lh(200, warm=True, rk=True))]
            if dev.type == "cuda":
                from exp7_fused import compare
                try:
                    v = compare(lh(100, warm=True, rk=True), lh(100, warm=True), code, grid[0], 16384, 1024)
                    res["validation_round_kernel_vs_warm"] = v
                    log(f"  validation round kernel vs per-iteration tail (batched, {grid[0]} dB): {v}")
                except Exception as ex_:  # noqa: BLE001
                    log(f"  validation failed: {type(ex_).__name__}: {str(ex_)[:4000]}")
                    raise SystemExit("round kernel failed; stopping before the long rows")
        if hyb is not None and args.fast_b1:
            from lh.fastb1 import FastHybridB1

            def fast(cap, comp=False, f=12, Tr=3):
                R = max(1, round((cap - f - Tr) / Tr))
                return FastHybridB1(g, dec, f, R, Tr, 4, learned_offsets(hyb, 512), ex, pert_rounds=4, warps=w,
                                    compile_module=(hyb, "net") if comp else None, log=log)
            rows += [("LatencyHybrid cap 100, B=1 graphed tail", 4096, False, lambda: fast(100), True),
                     ("LatencyHybrid cap 200, B=1 graphed tail", 4096, False, lambda: fast(200), True)]
            if dev.type == "cuda":
                try:
                    fa, fb_ = fast(100), lh(100, warm=True, rk=True)
                    torch.manual_seed(4321)
                    other = oit = tails = 0
                    for _ in range(3000):
                        _, x = code.sample(1, grid[0])
                        La, ua = fa(x)
                        La, ua = (La < 0).clone(), ua.clone()
                        Lb, ub = fb_(x)
                        other += int((La != (Lb < 0)).any())
                        oit += int((ua.view(-1) != ub.view(-1)).any())
                    tails = fa.stats["tail_frames"]
                    v = dict(frames=3000, tail_frames=tails, other_decisions=other, other_iters=oit)
                    res["validation_fast_b1"] = v
                    log(f"  validation B=1 graphed tail vs exp20 path (B=1, {grid[0]} dB): {v}")
                except Exception as ex_:  # noqa: BLE001
                    log(f"  validation failed: {type(ex_).__name__}: {str(ex_)[:4000]}")
                    raise SystemExit("fast B=1 path failed; stopping")
            rows.append(("LatencyHybrid cap 100, B=1 graphed tail, compiled module", 4096, False,
                         lambda: fast(100, True), True))
        if hyb is not None and args.pert_list:
            from lh.fastb1 import FastHybridB1
            rows = [r for r in rows if r[0] == "Layered BP(200)"]
            for pr in [int(x) for x in args.pert_list.split(",")]:
                rows.append((f"LatencyHybrid cap 100, {pr} learned round{'s' if pr > 1 else ''}, B=1 graphed tail",
                             4096, False,
                             lambda pr=pr: FastHybridB1(g, dec, 12, 28, 3, 4, learned_offsets(hyb, 512), ex,
                                                        pert_rounds=pr, warps=w)))
        if args.ablate:
            from lh.fastb1 import FastHybridB1
            from lh.hybrid import PriorTiltHand
            rows = [r for r in rows if r[0] == "Layered BP(200)"]

            if hyb is not None:
                rows.append(("Learned (GNN) K=4, 2 rounds", 4096, False,
                             lambda: FastHybridB1(g, dec, 12, 28, 3, 4, learned_offsets(hyb, 512), ex,
                                                  pert_rounds=2, warps=w)))
            tilt = lambda: hand_offsets(PriorTiltHand(dec, 12, 2, 3))   # noqa: E731  (theta 2, pi .3, c1 .5, c2 1)
            for lab, mk, K in [("Random tilt K=4, 2 rounds", tilt, 4),
                               ("Random gauss 0.3 K=4, 2 rounds", lambda: gauss_offsets(0.3), 4),
                               ("Random gauss 0.6 K=4, 2 rounds", lambda: gauss_offsets(0.6), 4),
                               ("Random tilt K=16, 2 rounds", tilt, 16),
                               ("Random gauss 0.3 K=16, 2 rounds", lambda: gauss_offsets(0.3), 16)]:
                rows.append((lab, 4096 if K == 4 else 1024, False,
                             lambda mk=mk, K=K: FastHybridB1(g, dec, 12, 28, 3, K, mk(), ex, pert_rounds=2,
                                                             warps=w)))
            other = {"5G_BG1_k528_n704": "5G_BG1_k1056_n1408", "5G_BG1_k1056_n1408": "5G_BG1_k528_n704"}.get(name)
            hit2 = sorted(glob.glob(os.path.join(args.load_dir, "**", f"{other}_lh_v1.pt"), recursive=True)) \
                if (other and args.load_dir) else []
            if hit2:
                try:
                    hx = Hybrid(dec, 10, 4, 3, d=24, pool=True, keep_msgs=True, n_copies=4, version=1).to(dev)
                    hx.net.load_state_dict(torch.load(hit2[0], map_location=dev)["state_dict"])
                    hx.net.eval()
                    for p_ in hx.net.parameters():
                        p_.requires_grad_(False)
                    log(f"  Z-transfer: loaded {other} model on {name}")
                    rows.append((f"Learned K=4, 2 rounds, model trained on {other.split('_')[-1]}", 4096, False,
                                 lambda hx=hx: FastHybridB1(g, dec, 12, 28, 3, 4, learned_offsets(hx, 512), ex,
                                                            pert_rounds=2, warps=w)))
                except Exception as e_:  # noqa: BLE001
                    log(f"  Z-transfer {other} -> {name} failed to load: {type(e_).__name__}: {str(e_)[:200]}")
        if args.skip_baselines and not args.pert_list and not args.ablate:
            rows = [r for r in rows if r[0] == "Layered BP(200)" or r[0].startswith("LatencyHybrid")]
        if args.round_kernel:
            rows = [r for r in rows if not r[0].startswith("LatencyHybrid") or "warm" in r[0] or "B=1" in r[0]]
        if args.fast_b1 and not args.pert_list:
            rows = [r for r in rows if "warm tail + round kernel" in r[0] or "B=1" in r[0] or r[0] == "Layered BP(200)"]
        diags = {}
        if args.ablate2:
            from lh.fastb1 import FastHybridB1
            rows = [r for r in rows if r[0] == "Layered BP(200)"]

            def mk(label, off, K, pr, keep):
                def f():
                    o = diag_offsets(off(), K, dev)
                    h = FastHybridB1(g, dec, 12, 28, 3, K, o, ex, pert_rounds=pr, warps=w, keep_offsets=keep)
                    h.ref.tail.diag = {}
                    diags[label] = (h, o)
                    return h
                return f
            if hyb is not None:
                rows.append(("Learned (GNN) K=4, 2 rounds, cleared", 4096, False,
                             mk("Learned (GNN) K=4, 2 rounds, cleared", lambda: learned_offsets(hyb, 512), 4, 2, False)))
            for sg in (0.3, 0.6):
                for K in (4, 16):
                    for mode, pr, keep in (("2 rounds, cleared", 2, False), ("fixed draw kept", 1, True),
                                           ("re-drawn every round", 28, False)):
                        lab = f"Gauss {sg} K={K}, {mode}"
                        rows.append((lab, 4096, False, mk(lab, lambda sg=sg: gauss_offsets(sg), K, pr, keep)))
        if args.noise_train:
            import copy as _copy
            from lh.codes import CODES
            from lh.fastb1 import FastHybridB1
            from lh.hybrid import FailurePool, GraphCtx
            from lh.noisenet import NoiseNet, noise_offsets, train_noise
            rows = [r for r in rows if r[0] == "Layered BP(200)"]
            spec = CODES[name]
            net = NoiseNet(GraphCtx(dec.pg), d=24, pool=True, sigma0=0.3).to(dev)
            net0 = _copy.deepcopy(net).eval()
            for p_ in net0.parameters():
                p_.requires_grad_(False)
            npar = sum(p_.numel() for p_ in net.parameters())
            log(f"  NoiseNet: {npar} params; training {args.noise_train} min at K = 16 (T0 15 = front 12 + 3, "
                f"2 rounds of 3, continuation 6)")
            pool = FailurePool(dec, code, (spec["band"][0] - 0.5, spec["band"][1]), 15, 3,
                               size=8192 if g.n <= 800 else 4096, batch=4096 if dev.type == "cuda" else 64)
            info = train_noise(net, dec, pool, 16, 15, 3, R=2, Tc=6, minutes=args.noise_train,
                               batch=32 if g.n <= 800 else 16, log=log, quick=args.quick)
            for p_ in net.parameters():
                p_.requires_grad_(False)
            os.makedirs(os.path.join(out, "models"), exist_ok=True)
            torch.save(dict(state_dict=net.state_dict(), code=name, train=info),
                       os.path.join(out, "models", f"{name}_noisenet.pt"))
            res["train"] = info

            def mk3(label, offf, K):
                def f():
                    o = diag_offsets(offf(), K, dev)
                    h = FastHybridB1(g, dec, 12, 28, 3, K, o, ex, pert_rounds=2, warps=w)
                    h.ref.tail.diag = {}
                    diags[label] = (h, o)
                    return h
                return f
            for lab, offf, K in [("Gauss 0.3 K=16 (baseline)", lambda: gauss_offsets(0.3), 16),
                                 ("NoiseNet untrained K=16 (= baseline)", lambda: noise_offsets(net0, 16, 3), 16),
                                 ("NoiseNet trained K=16", lambda: noise_offsets(net, 16, 3), 16),
                                 ("Gauss 0.3 K=4", lambda: gauss_offsets(0.3), 4),
                                 ("NoiseNet trained K=4", lambda: noise_offsets(net, 4, 3), 4)]:
                rows.append((lab, 4096, False, mk3(lab, offf, K)))
        if args.sgt_train:
            import copy as _copy
            from lh.codes import CODES
            from lh.fastb1 import FastHybridB1
            from lh.sgt_offsets import sgt_mixed_offsets
            from lh.sgt_train import Copy0FailPool, train_sgt_k2
            rows = [r for r in rows if r[0] == "Layered BP(200)"]
            spec = CODES[name]

            def mk6(label, offf, K):
                def f():
                    o = diag_offsets(offf(), K, dev)
                    h = FastHybridB1(g, dec, 12, 28, 3, K, o, ex, pert_rounds=2, warps=w)
                    h.ref.tail.diag = {}
                    diags[label] = (h, o)
                    return h
                return f
            rows.append(("K=1 (plain, same cap)", 4096, False, mk6("K=1 (plain, same cap)", lambda: gauss_offsets(0.0), 1)))
            rows.append(("Gauss 0.3 K=2 [equal compute]", 4096, False,
                         mk6("Gauss 0.3 K=2 [equal compute]", lambda: gauss_offsets(0.3), 2)))
            if sgt is not None:
                log(f"  SGT checkpoint k_frac {sgt.k_frac} -> {args.sgt_kfrac}; {sum(p_.numel() for p_ in sgt.parameters())} params")
                sgt.k_frac = args.sgt_kfrac
                for p_ in sgt.parameters():
                    p_.requires_grad_(False)
                sgt0 = _copy.deepcopy(sgt).eval()
                sgt1 = _copy.deepcopy(sgt)
                for p_ in sgt1.parameters():
                    p_.requires_grad_(True)
                pool = Copy0FailPool(dec, code, (spec["band"][0] - 0.5, spec["band"][1]), 15, 3, 99,
                                     size=4096 if g.n <= 800 else 2048, batch=4096 if dev.type == "cuda" else 64)
                info = train_sgt_k2(sgt1, dec, pool, 15, 3, R=2, Tc=6, minutes=args.sgt_train,
                                    batch=32 if g.n <= 800 else 16, log=log, quick=args.quick)
                for p_ in sgt1.parameters():
                    p_.requires_grad_(False)
                sgt1.eval()
                os.makedirs(os.path.join(out, "models"), exist_ok=True)
                torch.save(dict(state_dict=sgt1.state_dict(), kwargs_k_frac=args.sgt_kfrac, code=name, train=info),
                           os.path.join(out, "models", f"{name}_sgt_k2.pt"))
                res["train"] = info
                rows.append(("SGT checkpoint K=2 (copy 0 + SGT, not fine-tuned)", 4096, False,
                             mk6("SGT checkpoint K=2 (copy 0 + SGT, not fine-tuned)",
                                 lambda: sgt_mixed_offsets(sgt0, dec, 2, 1, 0.3), 2)))
                rows.append(("SGT fine-tuned K=2 (copy 0 + SGT) [gate]", 4096, False,
                             mk6("SGT fine-tuned K=2 (copy 0 + SGT) [gate]",
                                 lambda: sgt_mixed_offsets(sgt1, dec, 2, 1, 0.3), 2)))
            rows.append(("Gauss 0.3 K=16 [equal latency]", 4096, False,
                         mk6("Gauss 0.3 K=16 [equal latency]", lambda: gauss_offsets(0.3), 16)))
            rows.append(("Gauss 0.3 K=64 [equal latency]", 4096, False,
                         mk6("Gauss 0.3 K=64 [equal latency]", lambda: gauss_offsets(0.3), 64)))
        if args.ksweep:
            from lh.fastb1 import FastHybridB1
            rows = [r for r in rows if r[0] == "Layered BP(200)"]

            def mk2(label, sg, K, pr):
                def f():
                    o = diag_offsets(gauss_offsets(sg), K, dev)
                    h = FastHybridB1(g, dec, 12, 28, 3, K, o, ex, pert_rounds=pr, warps=w)
                    h.ref.tail.diag = {}
                    diags[label] = (h, o)
                    return h
                return f
            for sg in (0.3, 0.45):
                for K in (16, 32, 64):
                    lab = f"Gauss {sg} K={K}, 2 rounds, cleared"
                    rows.append((lab, 4096, False, mk2(lab, sg, K, 2)))
            for pr in (1, 3):
                lab = f"Gauss 0.3 K=16, {pr} round{'s' if pr > 1 else ''}, cleared"
                rows.append((lab, 4096, False, mk2(lab, 0.3, 16, pr)))
        if args.sigsweep:
            from lh.fastb1 import FastHybridB1
            from lh.parallel import gauss_shared_offsets
            rows = [r for r in rows if r[0] == "Layered BP(200)"]

            def mk4(label, offf, K):
                def f():
                    o = diag_offsets(offf(), K, dev)
                    h = FastHybridB1(g, dec, 12, 28, 3, K, o, ex, pert_rounds=2, warps=w)
                    h.ref.tail.diag = {}
                    diags[label] = (h, o)
                    return h
                return f
            rows.append(("K=1 (plain, same cap)", 4096, False, mk4("K=1 (plain, same cap)", lambda: gauss_offsets(0.0), 1)))
            for sg in (0.0, 1e-3, 1e-2, 0.03, 0.1, 0.3, 1.0, 3.0):
                lab = f"Gauss {sg:g} K=16"
                rows.append((lab, 4096, False, mk4(lab, lambda sg=sg: gauss_offsets(sg), 16)))
            lab = "Gauss 0.3 K=16, one draw shared by all copies"
            rows.append((lab, 4096, False, mk4(lab, lambda: gauss_shared_offsets(0.3, 16), 16)))
        if args.sgtmix:
            from lh.fastb1 import FastHybridB1
            from lh.sgt_offsets import sgt_mixed_offsets, sparse_gauss_offsets
            rows = [r for r in rows if r[0] == "Layered BP(200)"]

            def mk5(label, offf, K):
                def f():
                    o = diag_offsets(offf(), K, dev)
                    h = FastHybridB1(g, dec, 12, 28, 3, K, o, ex, pert_rounds=2, warps=w)
                    h.ref.tail.diag = {}
                    diags[label] = (h, o)
                    return h
                return f
            rows.append(("Gauss 0.3 K=16", 4096, False, mk5("Gauss 0.3 K=16", lambda: gauss_offsets(0.3), 16)))
            if sgt is not None:
                rows.append(("SGT copy + 14 Gauss, K=16", 4096, False,
                             mk5("SGT copy + 14 Gauss, K=16", lambda: sgt_mixed_offsets(sgt, dec, 16, 1, 0.3), 16)))
            rows.append(("Gauss 0.3 K=2", 4096, False, mk5("Gauss 0.3 K=2", lambda: gauss_offsets(0.3), 2)))
            if sgt is not None:
                rows.append(("SGT K=2 (copy 0 + SGT)", 4096, False,
                             mk5("SGT K=2 (copy 0 + SGT)", lambda: sgt_mixed_offsets(sgt, dec, 2, 1, 0.3), 2)))
            for sg in (1.0, 3.0):
                lab = f"Sparse Gauss {sg:g} on 10% least confident, K=16"
                rows.append((lab, 4096, False, mk5(lab, lambda sg=sg: sparse_gauss_offsets(sg, 0.1), 16)))
        if args.only:
            keep = [x.strip() for x in args.only.split(",")]
            rows = [r for r in rows if any(r[0].startswith(k) for k in keep)]
        log("  rows: " + "; ".join(r[0] for r in rows))
        for label, fb, slow, make, *lat_only in rows:
            r = res["rows"].setdefault(label, dict(points={}))
            fn = None
            try:
                fn = make()
                for e in grid:
                    if label in diags:     # start the diagnostics of this point from zero (B=1 replays also add)
                        diags[label][0].ref.tail.diag = {}
                        diags[label][1].acc.zero_()
                    if lat_only:   # FER = that of the batched fallback (another row); latency only
                        pt = dict(fer=float("nan"), frame_errors=0, frames=0, mean_iters=float("nan"))
                    else:
                        pt = fer_until(fn, code, e, args.min_errors, args.max_frames_slow if slow else args.max_frames,
                                       fb if dev.type == "cuda" else 16, seed=int(e * 1000) + 17)
                    torch.manual_seed(int(e * 100) + 3)
                    xs = [code.sample(1, e)[1] for _ in range(args.b1_frames)]
                    for x in xs[:50]:              # warm-up incl. tail frames (graphs, compilation)
                        fn(x)
                    if label in diags:     # decoder diagnostics from the batched FER run of this point
                        h, o = diags[label]
                        d = dict(h.ref.tail.diag)
                        a = o.acc.cpu()
                        d["offset_rms_over_llr_rms_per_copy"] = [float((a[0, k] / a[1, k].clamp_min(1e-9)).sqrt())
                                                                 for k in range(a.shape[1])]
                        pt["diag"] = d
                        log(f"    diag {label} {e:.2f} dB: {json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items() if k != 'offset_rms_over_llr_rms_per_copy'})} "
                            f"| offset rms/llr rms per copy {[round(x, 3) for x in d['offset_rms_over_llr_rms_per_copy']][:6]}")
                        h.ref.tail.diag = {}
                        o.acc.zero_()
                    pt["b1"] = time_b1(fn, xs, dev)
                    if (args.tput_all or (args.tput and e == grid[-1])) and dev.type == "cuda":
                        torch.manual_seed(99)
                        xb = code.sample(4096, e)[1]
                        pt["tput_cw_s_B4096"] = time_batch(fn, xb, dev)
                        log(f"    {label} throughput B=4096 @ {e:.2f} dB: {pt['tput_cw_s_B4096']:.0f} cw/s")
                    r["points"][f"{e:.2f}"] = pt
                    if "err_class" in pt:
                        log(f"    errors {label} {e:.2f} dB: {pt['err_class']}")
                    log(f"    {label:34s} {e:.2f} dB: FER {pt['fer']:.2e} ({pt['frame_errors']} / {pt['frames']}) "
                        f"it {pt['mean_iters']:.2f} | B=1 {pt['b1']['mean_ms']:.3f} ms p99 {pt['b1']['p99_ms']:.3f}")
                    allres[name] = res
                    with open(os.path.join(out, "exp18_results.json"), "w") as f:
                        json.dump(allres, f, indent=1)
                fn.release()
            except Exception as ex_:  # noqa: BLE001
                log(f"    {label}: {type(ex_).__name__}: {str(ex_)[:300]}")
                r["error"] = f"{type(ex_).__name__}: {str(ex_)[:300]}"
            del fn
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        hdr = "| decoder | " + " | ".join(f"{e} dB" for e in grid) + " |"
        tab = [f"## {name}", "", "FER (frame errors / frames):", "", hdr, "|" + "---|" * (len(grid) + 1)]
        lat = ["", "B = 1 mean / p99 ms:", "", hdr, "|" + "---|" * (len(grid) + 1)]
        for label, r in res["rows"].items():
            pts = r["points"]
            tab.append(f"| {label} | " + " | ".join(
                (f"{pts[k]['fer']:.2e} ({pts[k]['frame_errors']}/{pts[k]['frames']})" if k in pts else "-")
                for k in (f"{e:.2f}" for e in grid)) + " |")
            lat.append(f"| {label} | " + " | ".join(
                (f"{pts[k]['b1']['mean_ms']:.3f} / {pts[k]['b1']['p99_ms']:.3f}" if k in pts else "-")
                for k in (f"{e:.2f}" for e in grid)) + " |")
        parts.append("\n".join(tab + lat))
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write("\n\n".join(parts) + "\n")
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 2, figsize=(11, 4))
            for label, r in res["rows"].items():
                es = [e for e in grid if f"{e:.2f}" in r["points"]]
                if not es:
                    continue
                ax[0].semilogy(es, [max(r["points"][f"{e:.2f}"]["fer"], 1e-8) for e in es], "o-", label=label)
                ax[1].plot(es, [r["points"][f"{e:.2f}"]["b1"]["mean_ms"] for e in es], "o-", label=label)
            ax[0].set_xlabel("Eb/N0 (dB)"), ax[0].set_ylabel("FER"), ax[0].grid(True, which="both", alpha=.3)
            ax[1].set_xlabel("Eb/N0 (dB)"), ax[1].set_ylabel("B = 1 mean latency (ms)"), ax[1].grid(True, alpha=.3)
            ax[0].legend(fontsize=7)
            fig.suptitle(f"{name}: FER and B = 1 latency (T4)")
            fig.tight_layout()
            fig.savefig(os.path.join(out, f"curves_{name}.png"), dpi=130)
            plt.close(fig)
        except Exception as ex_:  # noqa: BLE001
            log(f"  plot failed: {ex_}")
        del dec, hyb, sgt
        gc.collect()
    log("\n" + "\n\n".join(parts))
    log("done")


if __name__ == "__main__":
    main()
