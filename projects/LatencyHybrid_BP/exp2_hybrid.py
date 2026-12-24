"""Experiment 2: BP + learned prior offsets with messages kept (learned PriorTilt) vs BP.

Question: with a long first BP run and message-retaining short rounds, does a learned
module lower FER at equal *measured* latency on 5G codes where every restart hybrid lost?

Per code, all in one process on one GPU:
  base BP                      the base decoder (--rule) with T0, T0 + R Tr and 50 iterations
  PriorTilt hand               non-learned sparse random-sign offsets, 4 parameters tuned on
                               fresh frames (small grid), messages kept
  PT-learned pooled            OffsetNet with protograph pooling, messages kept (main model)
  PT-learned pooled, R+2       same weights, two more rounds
  PT-learned local             ablation: no pooling (one local bipartite layer only)
  PT-learned pooled restart    ablation: offsets applied with a BP restart (as the old hybrids)
Same measurements as exp1 (FER at two Eb/N0 on seeded frames, B = 1 mean/median/p95/p99,
throughput at B = 64/1024/4096).

Base decoder: --rule spa (sum-product, as all earlier hybrids) or noms (learned protograph
offset min-sum; loaded from --base-dir = exp1 models if present, otherwise trained here).

Usage: python exp2_hybrid.py [--codes ...] [--rule spa|noms] [--minutes 15] [--T0 20 --R 4 --Tr 5]
"""

import argparse
import gc
import glob
import itertools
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
from lh.mp import MPDecoder  # noqa: E402
from lh.train import train_hybrid, train_noms  # noqa: E402
from exp1_pareto import error_rates, plot, report_md, time_b1, time_batch  # noqa: E402


def base_decoder(code, name, args, dev, log, out):
    g = code.graph
    if args.rule == "spa":
        return MPDecoder(g, "spa", groups=args.groups).to(dev)
    key = "noms_flood" if str(args.groups) == "1" else "noms_layered"
    hits = sorted(glob.glob(os.path.join(args.base_dir, "**", f"{name}_{key}.pt"), recursive=True)) \
        if args.base_dir else []
    if hits:
        st = torch.load(hits[0], map_location=dev)
        cfg = st["config"]
        dec = MPDecoder(g, cfg["rule"], groups=cfg["groups"], alpha=cfg["alpha"], t_learn=cfg["t_learn"],
                        clip=cfg["clip"]).to(dev)
        dec.load_state_dict(st["state_dict"])
        log(f"  base: loaded {hits[0]}")
    else:
        dec = MPDecoder(g, "noms", groups=args.groups, t_learn=20 if str(args.groups) == "1" else 10).to(dev)
        log(f"  base: training {key} ({args.base_minutes} min)")
        train_noms(dec, code, CODES[name]["band"], minutes=args.base_minutes, iters=dec.t_learn,
                   batch=256 if g.n <= 800 else 128, log=log, quick=args.quick)
        torch.save(dict(config=dec.config(), state_dict=dec.state_dict(), code=name),
                   os.path.join(out, "models", f"{name}_{key}.pt"))
    dec.eval()
    for p in dec.parameters():
        p.requires_grad_(False)
    return dec


def tune_hand(dec, code, args, ebno, dev, log):
    grid = list(itertools.product((1.0, 3.0), (0.2, 0.4), (0.5, 1.0), (0.5, 1.0, 1.5)))
    if args.quick:
        grid = grid[:2]
    best = None
    for th, pi, c1, c2 in grid:
        h = PriorTiltHand(dec, args.T0, args.R, args.Tr, theta=th, pi=pi, c1=c1, c2=c2)
        fn = h.runner(args.check_every)
        r = error_rates(fn, code, ebno, args.tune_frames, 4096 if dev.type == "cuda" else 64, seed=777)
        fn.release()
        if best is None or r["fer"] < best[0]:
            best = (r["fer"], dict(theta=th, pi=pi, c1=c1, c2=c2))
    log(f"  hand PriorTilt tuned on {args.tune_frames} frames at {ebno} dB: {best[1]} (FER {best[0]:.2e})")
    return best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", default="5G_BG1_k528_n704,5G_BG1_k1056_n1408,5G_BG2_k128_n256")
    ap.add_argument("--rule", default="spa", choices=["spa", "noms"])
    ap.add_argument("--groups", default="1", help="1 = flooding, all = row-layered base")
    ap.add_argument("--base-dir", default="/kaggle/input")
    ap.add_argument("--base-minutes", type=float, default=12.0)
    ap.add_argument("--minutes", type=float, default=15.0, help="training budget per OffsetNet")
    ap.add_argument("--T0", type=int, default=20)
    ap.add_argument("--R", type=int, default=4)
    ap.add_argument("--Tr", type=int, default=5)
    ap.add_argument("--d", type=int, default=24)
    ap.add_argument("--variants", default="pooled,local,restart")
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
    out = args.out or ("/kaggle/working/results/exp2" if os.path.isdir("/kaggle/working")
                       else os.path.join(HERE, "results", "exp2_local"))
    os.makedirs(os.path.join(out, "models"), exist_ok=True)
    logf = open(os.path.join(out, "log.txt"), "a")

    def log(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    log(f"device {dev} | torch {torch.__version__}" + (f" | {torch.cuda.get_device_name(0)}" if dev.type == "cuda" else ""))
    log(f"args {vars(args)}")
    T0, R, Tr = args.T0, args.R, args.Tr
    sched = f"{T0}+{R}x{Tr}"
    allres, parts = {}, [f"# Experiment 2: BP + learned prior offsets, messages kept (base {args.rule}, "
                         f"groups {args.groups}, schedule {sched})", "",
                         "All rows early-stopping, lh.engine.Runner, one T4 session, same frames for every row.", ""]
    fer_batch = 4096 if dev.type == "cuda" else 64
    for name in args.codes.split(","):
        spec = CODES[name]
        code = load(name, dev)
        g = code.graph
        lo, op = spec["eval"]
        log(f"\n=== {name}: n={g.n} m={g.m} E={g.num_edges} | eval {lo}, {op} dB ===")
        res = dict(ebnos=[lo, op], ebno_op=op, models={}, rows={})
        dec = base_decoder(code, name, args, dev, log, out)
        nets = {}
        for v in args.variants.split(","):
            hyb = Hybrid(dec, T0, R, Tr, d=args.d, pool=(v != "local"), keep_msgs=(v != "restart")).to(dev)
            npar = sum(p.numel() for p in hyb.net.parameters())
            log(f"  training PT-learned {v}: {npar} params, {args.minutes} min")
            pool = FailurePool(dec, code, (spec["band"][0] - 0.5, spec["band"][1]), T0, Tr,
                               size=8192 if g.n <= 800 else 4096,
                               batch=4096 if dev.type == "cuda" else 64)
            info = train_hybrid(hyb, pool, minutes=args.minutes, batch=128 if g.n <= 800 else 64, log=log,
                                quick=args.quick)
            for p in hyb.net.parameters():
                p.requires_grad_(False)
            torch.save(dict(cfg=hyb.cfg, state_dict=hyb.net.state_dict(), code=name, train=info),
                       os.path.join(out, "models", f"{name}_pt_{v}.pt"))
            res["models"][f"PT {v}"] = dict(params=npar, steps=info["steps"], minutes=info["minutes"])
            nets[v] = hyb
            del pool
            gc.collect()
        hand = tune_hand(dec, code, args, lo, dev, log)
        res["hand_params"] = hand
        f16 = torch.float16
        rows = [(f"BP {args.rule} ({T0})", "BP", T0, lambda: Runner(dec, T0, args.check_every)),
                (f"BP {args.rule} ({T0 + R * Tr})", "BP", T0 + R * Tr, lambda: Runner(dec, T0 + R * Tr, args.check_every)),
                (f"BP {args.rule} (50)", "BP", 50, lambda: Runner(dec, 50, args.check_every)),
                (f"PriorTilt hand ({sched})", "PriorTilt hand", T0 + R * Tr,
                 lambda: PriorTiltHand(dec, T0, R, Tr, **hand).runner(args.check_every))]
        for v, hyb in nets.items():
            rows.append((f"PT-learned {v} ({sched})", f"PT-learned {v}", T0 + R * Tr,
                         (lambda h=hyb: h.runner(args.check_every))))
        if "pooled" in nets:
            h = nets["pooled"]
            rows.append((f"PT-learned pooled ({T0}+{R + 2}x{Tr})", "PT-learned pooled", T0 + (R + 2) * Tr,
                         lambda: h.runner(args.check_every, R=R + 2)))
            if args.rule != "spa" and dev.type == "cuda":
                rows.append((f"PT-learned pooled fp16 ({sched})", "PT-learned pooled fp16", T0 + R * Tr,
                             lambda: h.runner(args.check_every, dtype=f16)))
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
                    f"p95 {r['b1']['p95_ms']:.3f} | " + "  ".join(f"B={b} {r['tput'].get(str(b), 0):,.0f}" for b in batches))
                fn.release()
            except Exception as ex:  # noqa: BLE001
                log(f"    {label}: {type(ex).__name__}: {str(ex)[:300]}")
                r["error"] = f"{type(ex).__name__}: {str(ex)[:300]}"
            del fn
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            allres[name] = res
            with open(os.path.join(out, "exp2_results.json"), "w") as f:
                json.dump(allres, f, indent=1)
        plot(res, os.path.join(out, f"pareto_{name}.png"), f"{name}, exp2")
        parts.append(report_md(name, res, batches).replace("Learned models:", f"Hand PriorTilt {hand}. Learned models:"))
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write("\n\n".join(parts) + "\n")
        del nets, dec, b1, xb
        gc.collect()
    log("\n" + "\n\n".join(parts))
    log("done")


if __name__ == "__main__":
    main()
