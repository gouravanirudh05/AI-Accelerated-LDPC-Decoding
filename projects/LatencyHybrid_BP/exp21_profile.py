"""Experiment 21: where does a tail frame's time go? (profiling, no training)

Decoder: exp20 LatencyHybrid (front 12 in one graphed RegBP launch, K = 4 tail with the one-launch round kernel and
the warm-started continuation, cap 100). At B = 1, frames are drawn at the lowest grid Eb/N0 and at the operating
point; only frames that enter the tail (front not converged) are profiled. Every stage is timed with a device sync
before and after (adds a few us per stage, the same for every stage):
  front           graphed RegBP front (12 iterations)
  tail blocks     each KRunner block (CUDA-graph replay): phase A (3 plain iterations + stats) and the 4 learned
                  rounds (module call inside the graph + 3 iterations in one launch); listed per block start
  warm            the warm-started plain continuation (one launch)
  tail other      tail total minus blocks and warm: row expansion, host checks, ml selection, buffer copies
  outside         decode total minus front and tail (PersistentHybrid hand-off)
Also: the module (OffsetNet v1) alone on a 4-row state, eager and in a CUDA graph; the round kernel alone.
Usage: python exp21_profile.py --load-dir /kaggle/input [--frames 300]
"""

import argparse
import glob
import json
import os
import statistics
import sys
import time
from collections import defaultdict

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lh  # noqa: E402,F401
from lh.codes import load  # noqa: E402
from lh.hybrid import Hybrid  # noqa: E402
from lh.mp import MPDecoder  # noqa: E402
from lh.parallel import learned_offsets  # noqa: E402
from lh.persistent import PersistentHybrid  # noqa: E402
from lh.regkernel import GraphedFront, RegBP  # noqa: E402

POINTS = {"5G_BG1_k528_n704": (3.0, 3.75), "5G_BG1_k1056_n1408": (2.5, 3.0), "5G_BG2_k128_n256": (2.5, 3.5)}
WARPS = {"5G_BG1_k528_n704": 8, "5G_BG1_k1056_n1408": 32, "5G_BG2_k128_n256": 16}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", default="5G_BG1_k528_n704,5G_BG1_k1056_n1408,5G_BG2_k128_n256")
    ap.add_argument("--load-dir", default=None)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--max-draw", type=int, default=60000)
    args = ap.parse_args()
    dev = torch.device("cuda")
    out = "/kaggle/working/results/exp21" if os.path.isdir("/kaggle/working") else os.path.join(HERE, "results", "exp21_local")
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "log.txt"), "a")

    def log(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    allres = {}
    for name in args.codes.split(","):
        code = load(name, dev)
        g = code.graph
        w = WARPS[name]
        dec = MPDecoder(g, "spa", groups="all").to(dev)
        hyb = Hybrid(dec, 10, 4, 3, d=24, pool=True, keep_msgs=True, n_copies=4, version=1).to(dev)
        hit = sorted(glob.glob(os.path.join(args.load_dir, "**", f"{name}_lh_v1.pt"), recursive=True))
        hyb.net.load_state_dict(torch.load(hit[0], map_location=dev)["state_dict"])
        hyb.net.eval()
        for p in hyb.net.parameters():
            p.requires_grad_(False)
        torch.manual_seed(1)
        ex = code.sample(1, POINTS[name][0])[1]
        front = GraphedFront(RegBP(g, 12, num_warps=w), ex)
        lhd = PersistentHybrid(g, dec, 12, 28, 3, 4, learned_offsets(hyb, 512), layered_front=True, select="ml",
                               pert_rounds=4, fused_tail=True, lean=True, front=front, warm_tail=True, warm_warps=w,
                               round_kernel=True)
        tail = lhd.tail
        T = defaultdict(float)
        cnt = defaultdict(int)

        def timed(key, fn):
            def run(*a, **k):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                r = fn(*a, **k)
                torch.cuda.synchronize()
                T[key] += (time.perf_counter() - t0) * 1e3
                cnt[key] += 1
                return r
            return run

        orig_block, orig_warm, orig_tail, orig_front = tail._run_block, tail.warm.__call__, tail.__call__, front.__call__
        tail._run_block = lambda st, S, a, b: timed(f"block {a}-{b}", orig_block)(st, S, a, b)
        tail.warm = type("W", (), {"__call__": staticmethod(timed("warm", orig_warm)), "emulate": False})()
        lhd.tail = type("TT", (), {"__call__": staticmethod(timed("tail total", orig_tail))})()
        lhd.front = type("FF", (), {"__call__": staticmethod(timed("front", orig_front)), "pg": front.pg})()
        res = dict(points={})
        for e in POINTS[name]:
            # warm-up (graphs, compilation)
            for _ in range(20):
                lhd(code.sample(1, e)[1])
            T.clear()
            cnt.clear()
            got, drawn, tot, iters = 0, 0, [], []
            torch.manual_seed(int(e * 100))
            while got < args.frames and drawn < args.max_draw:
                _, x = code.sample(1, e)
                drawn += 1
                before = cnt["tail total"]
                Tb = dict(T)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                L, used = lhd(x)
                torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) * 1e3
                if cnt["tail total"] == before:     # converged in the front: discard its front time
                    for k in list(T):
                        T[k] = Tb.get(k, 0.0)
                    cnt["front"] -= 1
                    continue
                got += 1
                tot.append(dt)
                iters.append(int(used.view(-1)[0]))
            n = max(1, got)
            blocks = {k: T[k] / n for k in T if k.startswith("block")}
            bsum = sum(T[k] for k in T if k.startswith("block")) / n
            r = dict(drawn=drawn, tail_frames=got, tail_fraction=got / max(1, drawn),
                     decode_mean_ms=statistics.fmean(tot) if tot else 0, decode_p99_ms=sorted(tot)[int(0.99 * (len(tot) - 1))] if tot else 0,
                     mean_iters=statistics.fmean(iters) if iters else 0,
                     front_ms=T["front"] / n, tail_total_ms=T["tail total"] / n, blocks_ms=bsum,
                     blocks=blocks, block_calls={k: cnt[k] / n for k in cnt if k.startswith("block")},
                     warm_ms=T["warm"] / n, warm_calls=cnt["warm"] / n)
            r["tail_other_ms"] = r["tail_total_ms"] - r["blocks_ms"] - r["warm_ms"]
            r["outside_ms"] = r["decode_mean_ms"] - r["front_ms"] - r["tail_total_ms"]
            res["points"][f"{e:.2f}"] = r
            log(f"{name} {e:.2f} dB: {got} tail frames of {drawn} ({100 * r['tail_fraction']:.2f} %), decode {r['decode_mean_ms']:.3f} ms "
                f"(p99 {r['decode_p99_ms']:.3f}), it {r['mean_iters']:.1f} | front {r['front_ms']:.3f} | tail {r['tail_total_ms']:.3f} = "
                f"blocks {r['blocks_ms']:.3f} + warm {r['warm_ms']:.3f} ({r['warm_calls']:.2f} calls) + other {r['tail_other_ms']:.3f} "
                f"| outside {r['outside_ms']:.3f}")
            log("   blocks: " + "; ".join(f"{k}: {v:.3f} ms ({r['block_calls'][k]:.2f})" for k, v in sorted(blocks.items(),
                                                                                                  key=lambda kv: int(kv[0].split()[1].split('-')[0]))))
        # module alone on a 4-row state
        st = tail._bufsB[min(tail._bufsB)] if hasattr(tail, "_bufsB") and tail._bufsB else None
        if st is not None:
            fn = learned_offsets(hyb, 512)
            for _ in range(5):
                fn(tail, st)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(50):
                fn(tail, st)
            torch.cuda.synchronize()
            res["module_eager_ms"] = (time.perf_counter() - t0) * 1e3 / 50
            log(f"   module alone (eager, {st['L'].shape[0]} rows): {res['module_eager_ms']:.3f} ms")
        allres[name] = res
        with open(os.path.join(out, "exp21_results.json"), "w") as f:
            json.dump(allres, f, indent=1)
    log("done")


if __name__ == "__main__":
    main()
