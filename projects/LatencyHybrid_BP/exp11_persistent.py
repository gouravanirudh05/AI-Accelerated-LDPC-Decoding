"""Experiment 11: persistent BP (one kernel launch per decode, early stop on the device) vs the fused engine.

Per code, one process on one T4:
  validation  16384 frames: persistent flooding vs lh.engine Runner flooding, persistent layered vs Runner
              layered (lh.mp.MPDecoder groups="all"): frames with other decisions, same frames in error, iterations;
  rows        BP(50) original, Fused SPA(50) check/10 (exp7 best), Persistent flood SPA(50),
              Runner layered SPA(25) (reference), Persistent layered SPA(15 / 25 / 50);
  metrics     FER at the two eval points (same frames), B = 1 mean / median / p95 / p99 over 1000 frames,
              throughput at B = 64 / 1024 / 4096, per-iteration cost at B = 1 (frames that never converge).

Usage: python exp11_persistent.py [--codes ...] [--quick]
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
from lh.fused import FusedBP  # noqa: E402
from lh.mp import MPDecoder  # noqa: E402
from lh.persistent import HAVE_TRITON, PersistentBP  # noqa: E402
from exp1_pareto import Original, error_rates, plot, report_md, time_b1, time_batch  # noqa: E402
from exp7_fused import compare, per_iter_ms  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", default="5G_BG1_k528_n704,5G_BG1_k1056_n1408,5G_BG2_k128_n256")
    ap.add_argument("--fer-frames", type=int, default=1048576)
    ap.add_argument("--fer-frames-lo", type=int, default=262144)
    ap.add_argument("--b1-frames", type=int, default=1000)
    ap.add_argument("--batches", default="64,1024,4096")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.quick:
        args.fer_frames, args.fer_frames_lo, args.b1_frames, args.batches = 128, 64, 4, "16"
    batches = [int(b) for b in args.batches.split(",")]
    out = args.out or ("/kaggle/working/results/exp11" if os.path.isdir("/kaggle/working")
                       else os.path.join(HERE, "results", "exp11_local"))
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "log.txt"), "a")

    def log(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    log(f"device {dev} | torch {torch.__version__} | triton {HAVE_TRITON}"
        + (f" | {torch.cuda.get_device_name(0)}" if dev.type == "cuda" else ""))
    allres, parts = {}, ["# Experiment 11: persistent BP (one launch per decode) vs fused engine (one T4 session)", ""]
    fb = 4096 if dev.type == "cuda" else 64
    for name in args.codes.split(","):
        code = load(name, dev)
        g = code.graph
        lo, op = CODES[name]["eval"]
        log(f"\n=== {name}: n={g.n} m={g.m} E={g.num_edges} | eval {lo}, {op} dB ===")
        res = dict(ebnos=[lo, op], ebno_op=op, models={}, rows={}, validation={})
        flood = MPDecoder(g, "spa", groups=1).to(dev)
        layer = MPDecoder(g, "spa", groups="all").to(dev)
        if dev.type == "cuda" and HAVE_TRITON:
            vf = 4096 if args.quick else 16384
            try:
                res["validation"]["persistent flood vs Runner flood"] = compare(
                    PersistentBP(g, 50, layered=False), Runner(flood, 50, 5), code, lo, vf, 1024)
                res["validation"]["persistent layered vs Runner layered"] = compare(
                    PersistentBP(g, 25, layered=True), Runner(layer, 25, 5), code, lo, vf, 1024)
            except Exception as ex:  # noqa: BLE001
                log(f"  validation failed: {type(ex).__name__}: {str(ex)[:400]}")
            for k, v in res["validation"].items():
                log(f"  validation {k}: {v}")
        rows = [("BP(50) original", "BP original", 50, lambda: Original(g, 50)),
                ("Fused SPA(50) check/10", "Fused flood", 50, lambda: FusedBP(g, 50, 10)),
                ("Persistent flood SPA(50)", "Persistent flood", 50, lambda: PersistentBP(g, 50, layered=False)),
                ("Runner layered SPA(25)", "Runner layered", 25, lambda: Runner(layer, 25, 5))]
        for T in (15, 25, 50):
            rows.append((f"Persistent layered SPA({T})", "Persistent layered", T,
                         (lambda T=T: PersistentBP(g, T, layered=True))))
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
                    r["errors"][f"{e:.2f}"] = error_rates(fn, code, e, nf, fb, seed=int(e * 1000))
                r["fer_op"] = r["errors"][f"{op:.2f}"]["fer"]
                r["b1"] = time_b1(fn, b1, dev)
                r["per_iter_ms_b1"] = per_iter_ms(fn, code, dev, T, n=10 if args.quick else 50)
                r["tput"] = {}
                for b in batches:
                    try:
                        r["tput"][str(b)] = time_batch(fn, xb[b], dev)
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        log(f"    {label} B={b}: OOM")
                eo = r["errors"][f"{op:.2f}"]
                log(f"    {label:28s} FER {r['errors'][f'{lo:.2f}']['fer']:.2e} / {eo['fer']:.2e} ({eo['frame_errors']} err) "
                    f"it {eo['mean_iters']:.2f} | B=1 {r['b1']['mean_ms']:.3f} ms p95 {r['b1']['p95_ms']:.3f} "
                    f"p99 {r['b1']['p99_ms']:.3f} | per-iter {r['per_iter_ms_b1'] * 1e3:.1f} us | "
                    + "  ".join(f"B={b} {r['tput'].get(str(b), 0):,.0f}" for b in batches))
                fn.release()
            except Exception as ex:  # noqa: BLE001
                log(f"    {label}: {type(ex).__name__}: {str(ex)[:400]}")
                r["error"] = f"{type(ex).__name__}: {str(ex)[:400]}"
            del fn
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            allres[name] = res
            with open(os.path.join(out, "exp11_results.json"), "w") as f:
                json.dump(allres, f, indent=1)
        plot(res, os.path.join(out, f"pareto_{name}.png"), f"{name}, exp11 (number = iteration cap)")
        md = report_md(name, res, batches)
        md += "\n\nPer-iteration latency at B=1 (frames that never converge): " + "; ".join(
            f"{k}: {v['per_iter_ms_b1'] * 1e3:.1f} us" for k, v in res["rows"].items() if "per_iter_ms_b1" in v)
        md += "\n\nValidation: " + "; ".join(f"{k}: {v}" for k, v in res["validation"].items())
        parts.append(md)
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write("\n\n".join(parts) + "\n")
    log("\n" + "\n\n".join(parts))
    log("done")


if __name__ == "__main__":
    main()
