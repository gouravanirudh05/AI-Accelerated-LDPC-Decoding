"""Experiment 1: FER-vs-latency Pareto front of BP variants on a T4 (one process, one GPU).

Question: how low can GPU latency go at BP(50)'s FER *without* a module between BP
runs? The answer is the bar every BP + GNN hybrid has to clear (plan Track A).

Rows (all early-stopping, run by lh.engine.Runner unless marked "original"):
  BP(50) original     common.bp.bp_decode, the decoder of every earlier table
  SPA flood (T)       sum-product, flooding, T in {10, 20, 30, 50}
  SPA layered (T)     sum-product, row-layered (one group per base-graph row)
  NMS flood (T)       normalised min-sum alpha = 0.75
  NOMS flood (T)      learned protograph offset min-sum (scale/offset per base edge and
                      iteration), trained here, fp32 and fp16
  NOMS layered (T)    the same, row-layered, trained here, fp32 and fp16

Per row: FER/BER/mean iterations at the code's two eval Eb/N0 points (same frames for
every row: seeded per batch), B = 1 latency (mean, median, p95 over distinct frames at
the operating point), throughput at B = 64 / 1024 / 4096.

Usage: python exp1_pareto.py [--codes ...] [--minutes 12] [--quick] [--out DIR]
"""

import argparse
import gc
import json
import os
import statistics
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lh  # noqa: E402,F401
from lh.codes import CODES, load  # noqa: E402
from lh.engine import Runner  # noqa: E402
from lh.mp import MPDecoder  # noqa: E402
from lh.train import train_noms  # noqa: E402
from common.bp import bp_decode  # noqa: E402


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


class Original:
    """common.bp.bp_decode wrapped like a Runner."""

    def __init__(self, g, iters):
        self.g, self.iters = g, iters

    def __call__(self, llr):
        return bp_decode(llr, self.g, self.iters)

    def release(self):
        pass


def rows_for(code, dev, models, args):
    g = code.graph
    f32, f16 = torch.float32, torch.float16
    spa_f = MPDecoder(g, "spa", groups=1).to(dev)
    spa_l = MPDecoder(g, "spa", groups="all").to(dev)
    nms_f = MPDecoder(g, "nms", groups=1, alpha=0.75).to(dev)
    R = []
    R.append(("BP(50) original", "BP original", 50, lambda: Original(g, 50)))
    for T in (10, 20, 30, 50):
        R.append((f"SPA flood ({T})", "SPA flood", T, (lambda T=T: Runner(spa_f, T, args.check_every))))
    for T in (5, 10, 15, 25):
        R.append((f"SPA layered ({T})", "SPA layered", T, (lambda T=T: Runner(spa_l, T, args.check_every))))
    for T in (20, 50):
        R.append((f"NMS flood ({T})", "NMS flood", T, (lambda T=T: Runner(nms_f, T, args.check_every))))
    nf, nl = models.get("noms_flood"), models.get("noms_layered")
    if nf is not None:
        for T in (10, 15, 20, 30):
            R.append((f"NOMS flood ({T})", "NOMS flood fp32", T, (lambda T=T: Runner(nf, T, args.check_every))))
        if dev.type == "cuda":
            for T in (10, 20):
                R.append((f"NOMS flood fp16 ({T})", "NOMS flood fp16", T,
                          (lambda T=T: Runner(nf, T, args.check_every, dtype=f16))))
    if nl is not None:
        for T in (5, 8, 10, 15):
            R.append((f"NOMS layered ({T})", "NOMS layered fp32", T, (lambda T=T: Runner(nl, T, args.check_every))))
        if dev.type == "cuda":
            for T in (5, 10):
                R.append((f"NOMS layered fp16 ({T})", "NOMS layered fp16", T,
                          (lambda T=T: Runner(nl, T, args.check_every, dtype=f16))))
    if args.quick:
        keep = {"BP(50) original", "SPA flood (10)", "SPA layered (5)", "NOMS flood (10)", "NOMS layered (5)"}
        R = [r for r in R if r[0] in keep]
    return R


def error_rates(fn, code, ebno, frames, batch, seed):
    errs, bit_err, iters, n = 0, 0.0, 0.0, 0
    i = 0
    while n < frames:
        b = min(batch, frames - n)
        torch.manual_seed(seed + i)
        c, llr = code.sample(b, ebno)
        L, used = fn(llr)
        err = (L < 0).float() != c
        errs += int(err.any(1).sum())
        bit_err += float(err[:, code.info_pos].float().mean(1).sum())
        iters += float(used.float().sum())
        n += b
        i += 1
    return dict(fer=errs / n, ber=bit_err / n, mean_iters=iters / n, frame_errors=errs, frames=n)


def time_b1(fn, llrs, dev, warm=5):
    for x in llrs[:warm]:
        fn(x)
    ts = []
    for x in llrs:
        sync(dev)
        t0 = time.perf_counter()
        fn(x)
        sync(dev)
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    return dict(mean_ms=statistics.fmean(ts), median_ms=statistics.median(ts),
                p95_ms=ts[min(len(ts) - 1, int(0.95 * len(ts)))], p99_ms=ts[min(len(ts) - 1, int(0.99 * len(ts)))])


def time_batch(fn, x, dev, reps=10, max_s=4.0):
    fn(x)
    fn(x)
    ts, t_end = [], time.perf_counter() + max_s
    for _ in range(reps):
        sync(dev)
        t0 = time.perf_counter()
        fn(x)
        sync(dev)
        ts.append(time.perf_counter() - t0)
        if time.perf_counter() > t_end:
            break
    return x.shape[0] / statistics.median(ts)


def plot(res, path, title):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fams = {}
    for name, r in res["rows"].items():
        if "b1" in r and r.get("fer_op") is not None:
            fams.setdefault(r["family"], []).append((r["b1"]["mean_ms"], r["b1"]["p95_ms"], max(r["fer_op"], 1e-7),
                                                     r["iters_cap"]))
    for fam, pts in sorted(fams.items()):
        pts.sort(key=lambda p: p[3])
        for ax, k in ((axes[0], 0), (axes[1], 1)):
            ax.plot([p[k] for p in pts], [p[2] for p in pts], "o-", label=fam, ms=4)
            for p in pts:
                ax.annotate(str(p[3]), (p[k], p[2]), fontsize=6, xytext=(2, 2), textcoords="offset points")
    for ax, lab in ((axes[0], "B=1 mean latency [ms]"), (axes[1], "B=1 p95 latency [ms]")):
        ax.set_yscale("log")
        ax.set_xlabel(lab)
        ax.set_ylabel(f"FER @ {res['ebno_op']} dB")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.suptitle(title + " (number = iteration cap)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def report_md(name, res, batches):
    lo, op = res["ebnos"]
    L = [f"## {name}", "", f"Eval Eb/N0 {lo} and {op} dB; B=1 latency and throughput at {op} dB. "
         f"Learned models: " + "; ".join(f"{k}: {v['params']} params, trained {v['minutes']:.1f} min "
                                          f"({v['steps']} steps)" for k, v in res["models"].items()), "",
         f"![pareto](pareto_{name}.png)", ""]
    cols = ["decoder", f"FER @{lo}", f"FER @{op}", f"frame errors @{op}", f"mean iters @{op}",
            "B=1 mean ms", "B=1 median", "B=1 p95", "B=1 p99"] + [f"B={b} cw/s" for b in batches]
    L += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for d, r in res["rows"].items():
        e = r.get("errors", {})
        el, eo = e.get(f"{lo:.2f}"), e.get(f"{op:.2f}")
        b1 = r.get("b1", {})
        cells = [d, f"{el['fer']:.2e}" if el else "-", f"{eo['fer']:.2e}" if eo else "-",
                 str(eo["frame_errors"]) if eo else "-", f"{eo['mean_iters']:.2f}" if eo else "-"]
        cells += [f"{b1[k]:.3f}" if k in b1 else "-" for k in ("mean_ms", "median_ms", "p95_ms", "p99_ms")]
        cells += [f"{r.get('tput', {}).get(str(b), float('nan')):,.0f}" for b in batches]
        L.append("| " + " | ".join(cells) + " |")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", default=",".join(CODES))
    ap.add_argument("--minutes", type=float, default=12.0, help="training budget per learned model")
    ap.add_argument("--check-every", type=int, default=5)
    ap.add_argument("--fer-frames", type=int, default=204800, help="frames at the operating point")
    ap.add_argument("--fer-frames-lo", type=int, default=40960)
    ap.add_argument("--b1-frames", type=int, default=300)
    ap.add_argument("--batches", default="64,1024,4096")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.quick:
        args.minutes, args.fer_frames, args.fer_frames_lo, args.b1_frames, args.batches = 0.05, 256, 128, 6, "16"
    batches = [int(b) for b in args.batches.split(",")]
    out = args.out or ("/kaggle/working/results/exp1" if os.path.isdir("/kaggle/working")
                       else os.path.join(HERE, "results", "exp1_local"))
    os.makedirs(os.path.join(out, "models"), exist_ok=True)
    logf = open(os.path.join(out, "log.txt"), "a")

    def log(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    log(f"device {dev} | torch {torch.__version__}" + (f" | {torch.cuda.get_device_name(0)}" if dev.type == "cuda" else ""))
    log(f"args {vars(args)}")
    allres, parts = {}, ["# Experiment 1: FER vs GPU latency of BP variants (one T4 session)", "",
                         "All rows early-stopping. Runner rows: masked early stop, host check + batch "
                         f"compaction every {args.check_every} iterations, CUDA graph per block. "
                         "Same frames for every row (seeded).", ""]
    fer_batch = 4096 if dev.type == "cuda" else 64
    for name in args.codes.split(","):
        spec = CODES[name]
        code = load(name, dev)
        g = code.graph
        lo, op = spec["eval"]
        log(f"\n=== {name}: n={g.n} m={g.m} E={g.num_edges} | eval {lo}, {op} dB ===")
        res = dict(ebnos=[lo, op], ebno_op=op, models={}, rows={})
        models = {}
        for key, groups, iters in (("noms_flood", 1, 20), ("noms_layered", "all", 10)):
            dec = MPDecoder(g, "noms", groups=groups, t_learn=iters).to(dev)
            log(f"  training {key}: groups {dec.pg.G}, {sum(p.numel() for p in dec.parameters())} params, "
                f"{iters} unrolled iterations, {args.minutes} min")
            batch = 256 if g.n <= 800 else 128
            info = train_noms(dec, code, spec["band"], minutes=args.minutes, iters=iters, batch=batch, log=log,
                              quick=args.quick)
            dec.eval()
            for p in dec.parameters():
                p.requires_grad_(False)
            torch.save(dict(config=dec.config(), state_dict=dec.state_dict(), code=name, train=info),
                       os.path.join(out, "models", f"{name}_{key}.pt"))
            res["models"][key] = dict(params=sum(p.numel() for p in dec.parameters()), steps=info["steps"],
                                      minutes=info["minutes"])
            models[key] = dec
        torch.manual_seed(99)
        b1 = [code.sample(1, op)[1] for _ in range(args.b1_frames)]
        xb = {b: code.sample(b, op)[1] for b in batches}
        for label, fam, T, make in rows_for(code, dev, models, args):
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
                if isinstance(fn, Runner):
                    r["host_syncs_per_call"] = fn.stats["host_syncs"] / max(1, fn.stats["calls"])
                    r["graphs"] = len(fn._graphs)
                eo = r["errors"][f"{op:.2f}"]
                log(f"    {label:24s} FER {r['errors'][f'{lo:.2f}']['fer']:.2e} / {eo['fer']:.2e} "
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
            with open(os.path.join(out, "exp1_results.json"), "w") as f:
                json.dump(allres, f, indent=1)
        plot(res, os.path.join(out, f"pareto_{name}.png"), name)
        parts.append(report_md(name, res, batches))
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write("\n\n".join(parts) + "\n")
        del models, b1, xb
        gc.collect()
    log("\n" + "\n\n".join(parts))
    log("done")


if __name__ == "__main__":
    main()
