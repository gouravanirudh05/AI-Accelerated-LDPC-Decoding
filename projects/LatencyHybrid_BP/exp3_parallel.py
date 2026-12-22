"""Experiment 3: K-parallel diversity at B = 1 (width instead of depth), plan Track C.

Question: frames that BP has not solved after T0 iterations are expanded into K copies
with different prior perturbations, messages kept; the first copy that satisfies all
checks wins. Does that lower FER at (almost) the same measured latency, because a T4 at
B = 1 is launch-bound and K rows cost about as much as one?

Rows per code (one process, one GPU, same frames; base = flooding SPA, schedule T0 + R x Tr):
  BP spa (T0), (T0 + R Tr), (50)
  PT-hand K=1                hand PriorTilt (tuned on fresh frames), one copy = exp2's baseline
  PT-hand K=4 / 8 / 16       same parameters, K copies, copy 0 = plain BP
  PT-learned K=8             copy-conditioned OffsetNet (protograph pooling), best-of-K training
  PT-learned K=8 at K=4/16   same weights, fewer / more copies (copies wrap the embedding)

Usage: python exp3_parallel.py [--codes ...] [--minutes 15] [--K 8] [--T0 20 --R 4 --Tr 5]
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
from lh.hybrid import FailurePool, Hybrid, PriorTiltHand  # noqa: E402
from lh.parallel import KRunner, hand_offsets, learned_offsets  # noqa: E402
from lh.train import train_kway  # noqa: E402
from exp1_pareto import error_rates, plot, report_md, time_b1, time_batch  # noqa: E402
from exp2_hybrid import base_decoder, tune_hand  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", default="5G_BG1_k528_n704,5G_BG1_k1056_n1408,5G_BG2_k128_n256")
    ap.add_argument("--rule", default="spa", choices=["spa", "noms"])
    ap.add_argument("--groups", default="1")
    ap.add_argument("--base-dir", default="/kaggle/input")
    ap.add_argument("--base-minutes", type=float, default=12.0)
    ap.add_argument("--minutes", type=float, default=15.0)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--T0", type=int, default=20)
    ap.add_argument("--R", type=int, default=4)
    ap.add_argument("--Tr", type=int, default=5)
    ap.add_argument("--d", type=int, default=24)
    ap.add_argument("--check-every", type=int, default=5)
    ap.add_argument("--fer-frames", type=int, default=204800)
    ap.add_argument("--fer-frames-lo", type=int, default=40960)
    ap.add_argument("--tune-frames", type=int, default=40960)
    ap.add_argument("--b1-frames", type=int, default=300)
    ap.add_argument("--batches", default="64,1024,4096")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.quick:
        args.minutes, args.base_minutes = 0.05, 0.05
        args.fer_frames, args.fer_frames_lo, args.tune_frames, args.b1_frames, args.batches = 128, 64, 64, 4, "16"
    batches = [int(b) for b in args.batches.split(",")]
    out = args.out or ("/kaggle/working/results/exp3" if os.path.isdir("/kaggle/working")
                       else os.path.join(HERE, "results", "exp3_local"))
    os.makedirs(os.path.join(out, "models"), exist_ok=True)
    logf = open(os.path.join(out, "log.txt"), "a")

    def log(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    log(f"device {dev} | torch {torch.__version__}" + (f" | {torch.cuda.get_device_name(0)}" if dev.type == "cuda" else ""))
    log(f"args {vars(args)}")
    T0, R, Tr, K = args.T0, args.R, args.Tr, args.K
    sched = f"{T0}+{R}x{Tr}"
    ce = args.check_every
    allres, parts = {}, [f"# Experiment 3: K-parallel diversity at B = 1 (base {args.rule}, schedule {sched})", "",
                         "All rows early-stopping, one T4 session, same frames for every row. K rows per "
                         "unsolved frame after T0; copy 0 = plain BP; first converged copy wins.", ""]
    fer_batch = 4096 if dev.type == "cuda" else 64
    for name in args.codes.split(","):
        spec = CODES[name]
        code = load(name, dev)
        g = code.graph
        lo, op = spec["eval"]
        log(f"\n=== {name}: n={g.n} m={g.m} E={g.num_edges} | eval {lo}, {op} dB ===")
        res = dict(ebnos=[lo, op], ebno_op=op, models={}, rows={})
        dec = base_decoder(code, name, args, dev, log, out)
        hyb = Hybrid(dec, T0, R, Tr, d=args.d, pool=True, keep_msgs=True, n_copies=K).to(dev)
        npar = sum(p.numel() for p in hyb.net.parameters())
        log(f"  training PT-learned K={K}: {npar} params, {args.minutes} min")
        pool = FailurePool(dec, code, (spec["band"][0] - 0.5, spec["band"][1]), T0, Tr,
                           size=8192 if g.n <= 800 else 4096, batch=4096 if dev.type == "cuda" else 64)
        info = train_kway(hyb, pool, K, minutes=args.minutes, batch=64 if g.n <= 800 else 32, log=log,
                          quick=args.quick)
        for p in hyb.net.parameters():
            p.requires_grad_(False)
        torch.save(dict(cfg=hyb.cfg, state_dict=hyb.net.state_dict(), code=name, train=info),
                   os.path.join(out, "models", f"{name}_pt_k{K}.pt"))
        res["models"][f"PT learned K={K}"] = dict(params=npar, steps=info["steps"], minutes=info["minutes"])
        del pool
        gc.collect()
        hand = tune_hand(dec, code, args, lo, dev, log)
        res["hand_params"] = hand
        pt = PriorTiltHand(dec, T0, R, Tr, **hand)
        rows = [(f"BP {args.rule} ({T0})", "BP", T0, lambda: Runner(dec, T0, ce)),
                (f"BP {args.rule} ({T0 + R * Tr})", "BP", T0 + R * Tr, lambda: Runner(dec, T0 + R * Tr, ce)),
                (f"BP {args.rule} (50)", "BP", 50, lambda: Runner(dec, 50, ce))]
        for k in (1, 4, 8, 16):
            rows.append((f"PT-hand K={k} ({sched})", "PT-hand K", k,
                         (lambda k=k: KRunner(dec, T0, R, Tr, k, hand_offsets(pt), ce))))
        for k in (4, K, 16):
            rows.append((f"PT-learned(K{K}) K={k} ({sched})", f"PT-learned(K{K})", k,
                         (lambda k=k: KRunner(dec, T0, R, Tr, k, learned_offsets(hyb), ce))))
        torch.manual_seed(99)
        b1 = [code.sample(1, op)[1] for _ in range(args.b1_frames)]
        xb = {b: code.sample(b, op)[1] for b in batches}
        for label, fam, T, make in rows:
            r = dict(family=fam, iters_cap=T, errors={})
            res["rows"][label] = r
            fn = None
            try:
                fn = make()
                for e, nf in ((lo, args.fer_frames_lo), (op, args.fer_frames)):
                    r["errors"][f"{e:.2f}"] = error_rates(fn, code, e, nf, fer_batch, seed=int(e * 1000))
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
                log(f"    {label:34s} FER {r['errors'][f'{lo:.2f}']['fer']:.2e} / {eo['fer']:.2e} "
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
            with open(os.path.join(out, "exp3_results.json"), "w") as f:
                json.dump(allres, f, indent=1)
        plot(res, os.path.join(out, f"pareto_{name}.png"), f"{name}, exp3 (number = K or iteration cap)")
        parts.append(report_md(name, res, batches).replace("Learned models:", f"Hand PriorTilt {hand}. Learned models:"))
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write("\n\n".join(parts) + "\n")
        del hyb, dec, b1, xb
        gc.collect()
    log("\n" + "\n\n".join(parts))
    log("done")


if __name__ == "__main__":
    main()
