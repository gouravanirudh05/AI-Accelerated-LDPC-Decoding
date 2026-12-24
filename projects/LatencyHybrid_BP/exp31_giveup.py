"""Experiment 31: the sparse GT as a per-frame give-up decision after the front (low Eb/N0, where failing frames
set the latency).

Decoder: K = 16 noise-copy ensemble (Gauss 0.3, 2 cleared rounds, front 12 / T0 15 / rounds of 3, cap 99, ML
selection; the Exp 26-30 decoder). A frame unsolved after the 12-iteration front is scored; if score > thr the
decoder gives up (front decision returned: a sure frame error) instead of running the K-copy tail. Scorers, all on
the same frames:
  rule  unsatisfied-check fraction (no training)
  mlp   2-layer MLP on 10 frame statistics
  sgt   the user's sparse GT checkpoint (warm start) -> mean / max token pooling + the same statistics -> logit
Training labels: 1 = the K = 16 ensemble still fails on the frame (training band around the two test points).
Thresholds: calibrated on a validation set per point so that the give-up adds 2 / 5 / 10 % to the FER; FER is then
measured on a separate test set (exact: a given-up frame is an error, every other frame keeps its decoder outcome).
References: plain layered BP with the same front and give-up hook (K = 1, cap 201) with the rule; BP(200) (no hook).
Pre-registered gate: results/EXPERIMENT_LOG.md (Exp 31).
"""

import argparse
import gc
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import lh  # noqa: E402,F401
from lh.codes import load  # noqa: E402
from lh.giveup import (MLPScorer, RuleScorer, SGTScorer, auc, collect, giveup_fer, make_score_fn,  # noqa: E402
                       mcnemar, threshold_for, train_scorer)
from lh.mp import MPDecoder  # noqa: E402
from lh.parallel import gauss_offsets  # noqa: E402
from lh.persistent import HAVE_TRITON, PersistentHybrid  # noqa: E402
from lh.regkernel import GraphedBP, RegBP  # noqa: E402
from lh.sgt_port import load_sgt  # noqa: E402
from exp1_pareto import time_b1  # noqa: E402

GRID31 = {"5G_BG1_k528_n704": [2.75, 3.0], "5G_BG1_k1056_n1408": [2.375, 2.5], "5G_BG2_k128_n256": [2.0, 2.25]}
WARPS = {"5G_BG1_k528_n704": 8, "5G_BG1_k1056_n1408": 32, "5G_BG2_k128_n256": 16}
METHODS = ("rule", "mlp", "sgt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", default="5G_BG1_k528_n704,5G_BG1_k1056_n1408,5G_BG2_k128_n256")
    ap.add_argument("--train-tail", type=int, default=30000, help="stored tail frames for training (1408: 2/3)")
    ap.add_argument("--mlp-minutes", type=float, default=2.0)
    ap.add_argument("--sgt-minutes", type=float, default=20.0)
    ap.add_argument("--k-frac", type=float, default=0.1)
    ap.add_argument("--val-min-err", type=int, default=600)
    ap.add_argument("--val-frames", type=int, default=65536)
    ap.add_argument("--test-min-err", type=int, default=1500)
    ap.add_argument("--test-frames", type=int, default=131072)
    ap.add_argument("--max-frames", type=int, default=2097152)
    ap.add_argument("--b1-frames", type=int, default=2000)
    ap.add_argument("--targets", default="0.02,0.05,0.10")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    em = dev.type != "cuda" or not HAVE_TRITON
    targets = [float(t) for t in args.targets.split(",")]
    if args.quick:
        args.codes = "5G_BG2_k128_n256"
        args.train_tail, args.mlp_minutes, args.sgt_minutes = 96, 0.02, 0.03
        args.val_min_err, args.val_frames, args.test_min_err, args.test_frames = 0, 128, 0, 128
        args.b1_frames = 6
    out = args.out or ("/kaggle/working/results/exp31" if os.path.isdir("/kaggle/working")
                       else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "exp31"))
    os.makedirs(os.path.join(out, "models"), exist_ok=True)
    logf = open(os.path.join(out, "log.txt"), "a")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    log(f"device {dev} | torch {torch.__version__} | triton {HAVE_TRITON}"
        + (f" | {torch.cuda.get_device_name(0)}" if dev.type == "cuda" else ""))
    allres = {}
    parts = ["# Experiment 31: sparse GT as a per-frame give-up decision (low Eb/N0)", ""]
    for name in args.codes.split(","):
        t_code = time.time()
        code = load(name, dev)
        g = code.graph
        w = WARPS[name]
        grid = GRID31[name] if not args.quick else [1.0, 1.25]
        log(f"\n=== {name}: n={g.n} m={g.m} | Eb/N0 {grid} | warps {w} ===")
        torch.manual_seed(5)
        ex = code.sample(1, grid[0])[1]
        dec = MPDecoder(g, "spa", groups="all").to(dev)
        batch = 4096 if not em else 32
        if g.n > 1000 and not em:
            batch = 2048

        def mk(K, R, offf):
            if em:
                return PersistentHybrid(g, dec, 12, R, 3, K, offf, layered_front=True, select="ml", pert_rounds=2,
                                        emulate=True, front=RegBP(g, 12, emulate=True), warm_tail=True)
            from lh.fastb1 import FastHybridB1
            return FastHybridB1(g, dec, 12, R, 3, K, offf, ex, pert_rounds=2, warps=w)

        ens = mk(16, 28, gauss_offsets(0.3))          # cap 12 + 3 + 3 * 28 = 99
        k1 = mk(1, 62, gauss_offsets(0.0))            # plain layered BP through the same front, cap 201
        ref = ens if em else ens.ref
        slices, pg = ref.slices, dec.pg
        bp200 = RegBP(g, 200, emulate=True) if em else GraphedBP(RegBP(g, 200, num_warps=w), ex)
        res = dict(grid=grid, points={})

        # ---------------------------------------------------------------- scorers
        sgt = None if args.quick else load_sgt(name, dev)
        if sgt is None:
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "SparseGT_BP"))
            from sgt.sgt_decoder import SparseGTBPDecoder
            sgt = SparseGTBPDecoder(int(g.vn_type.max()) + 1, d=16, heads=2, hidden=32, k_frac=0.1).to(dev)
            log("  SGT: no checkpoint found -> small random SGT (smoke run only)")
        else:
            log(f"  SGT checkpoint: {sgt.trained_from}")
        rule = RuleScorer(g)
        mlp = MLPScorer().to(dev)
        sgts = SGTScorer(sgt, g, k_frac=args.k_frac).to(dev)
        log(f"  scorer params: MLP {sum(p.numel() for p in mlp.parameters())}, "
            f"SGT readout {sum(p.numel() for p in sgts.parameters())} (k = {args.k_frac})")

        # ---------------------------------------------------------------- training data (K = 16 labels)
        band = [grid[0] - 0.25, grid[0], grid[1], grid[1] + 0.25]
        ntr = args.train_tail if g.n < 1000 else (2 * args.train_tail) // 3
        t0 = time.time()
        tr = collect(code, ref, {"ens": ens}, band, 10 ** 9, batch, seed=1000, keep=True, max_keep=ntr)
        y = tr["y"]["ens"]
        assert y.numel() == tr["states"]["llr"].shape[0], (y.numel(), tr["states"]["llr"].shape)
        log(f"  training data: {tr['frames']} frames, {y.numel()} tail frames (unsolved after the front), "
            f"fail rate in the tail {float(y.float().mean()):.3f} | {time.time() - t0:.0f} s")
        res["train_data"] = dict(frames=tr["frames"], tail=int(y.numel()), fail_rate=float(y.float().mean()), band=band)
        log("  training MLP")
        res["train_mlp"] = train_scorer(mlp, tr["states"], y, g, pg, slices, args.mlp_minutes, 512, 1e-3, log=log)
        log("  training SGT readout (warm start, encoder trainable)")
        res["train_sgt"] = train_scorer(sgts, tr["states"], y, g, pg, slices, args.sgt_minutes,
                                        64 if g.n > 1000 else 128, 3e-4, log=log)
        torch.save(dict(mlp=mlp.state_dict(), sgt=sgts.state_dict()), os.path.join(out, "models", f"{name}_giveup.pt"))
        del tr
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        S = dict(rule=rule, mlp=mlp, sgt=sgts)
        labs = {"ens": ens, "k1": k1, "bp200": bp200}

        for pi, e in enumerate(grid):
            pt = dict()
            # ------------------------------------------------------------ validation -> thresholds
            va = collect(code, ref, labs, [e], args.val_frames, batch, seed=20000 + 100 * pi, scorers=S, pg=pg,
                         slices=slices, min_err=args.val_min_err, max_frames=args.max_frames)
            E = {d: va["nontail_err"][d] + int(va["y"][d].sum()) for d in labs}
            thr = {d: {m: {t: threshold_for(va["scores"][m], va["y"][d], int(round(t * E[d]))) for t in targets}
                       for m in METHODS} for d in ("ens", "k1")}
            pt["val"] = dict(frames=va["frames"], errors=E, tail=int(va["y"]["ens"].numel()),
                             auc={m: auc(va["scores"][m], va["y"]["ens"]) for m in METHODS}, thr=thr)
            log(f"  {e:.3f} dB val: {va['frames']} frames, errors {E}, tail {pt['val']['tail']}, "
                f"AUC {json.dumps({m: round(v, 4) for m, v in pt['val']['auc'].items()})}")
            del va
            # ------------------------------------------------------------ test
            te = collect(code, ref, labs, [e], args.test_frames, batch, seed=50000 + 100 * pi, scorers=S, pg=pg,
                         slices=slices, min_err=args.test_min_err, max_frames=args.max_frames)
            Et = {d: te["nontail_err"][d] + int(te["y"][d].sum()) for d in labs}
            pt["test"] = dict(frames=te["frames"], errors=Et, tail=int(te["y"]["ens"].numel()),
                              fer={d: Et[d] / te["frames"] for d in labs},
                              auc={m: auc(te["scores"][m], te["y"]["ens"]) for m in METHODS},
                              auc_k1={m: auc(te["scores"][m], te["y"]["k1"]) for m in METHODS})
            gf = {}
            for d in ("ens", "k1"):
                for m in METHODS:
                    for t in targets:
                        r = giveup_fer(te, d, te["scores"][m], thr[d][m][t])
                        r["fer_ratio"] = r["errors"] / max(1, Et[d])
                        gf[f"{d}|{m}|{t}"] = r
            pt["giveup"] = gf
            # matched comparison on the test frames: thresholds give exactly round(5 %) false give-ups each
            ye = te["y"]["ens"].bool()
            allowed = int(round(0.05 * Et["ens"]))
            caught = {}
            gj = torch.Generator().manual_seed(7)
            for m in METHODS:   # tiny random tie-break (the rule's score is a multiple of 1 / m): exact matching
                sj = te["scores"][m].double() + 1e-9 * torch.rand(ye.numel(), generator=gj, dtype=torch.double)
                tm = threshold_for(sj, ye, allowed)
                caught[m] = (sj > tm) & ye
            pairs = {}
            for a, b in (("sgt", "rule"), ("sgt", "mlp"), ("mlp", "rule")):
                ia, ib = int((caught[a] & ~caught[b]).sum()), int((caught[b] & ~caught[a]).sum())
                pairs[f"{a}_vs_{b}"] = dict(only_a=ia, only_b=ib, p=mcnemar(ia, ib))
            pt["matched"] = dict(allowed_false=allowed, fails_in_tail=int(ye.sum()),
                                 caught={m: int(caught[m].sum()) for m in METHODS}, pairs=pairs)
            log(f"  {e:.3f} dB test: {te['frames']} frames, errors {Et}, tail {pt['test']['tail']}, "
                f"AUC {json.dumps({m: round(v, 4) for m, v in pt['test']['auc'].items()})}")
            log(f"    matched ({allowed} false give-ups each): caught of {int(ye.sum())} tail failures "
                f"{pt['matched']['caught']} | " + ", ".join(f"{k} {v['only_a']}/{v['only_b']} p={v['p']:.3g}"
                                                          for k, v in pairs.items()))
            for k, r in gf.items():
                if k.endswith("|0.05"):
                    log(f"    {k}: FER x{r['fer_ratio']:.3f}, caught {r['caught']}/{r['fails_in_tail']}, "
                        f"false {r['false_giveups']}")
            del te
            # ------------------------------------------------------------ gate plumbing check (exact, deterministic)
            # plain BP through the hook (K = 1, no noise) with the rule gate: errors of the real gated decoder must
            # equal the offline bookkeeping on the same frames
            nchk = 8192 if not em else 64
            chk = collect(code, ref, {"k1": k1}, [e], nchk, min(batch, nchk), seed=90000 + pi, scorers={"rule": rule},
                          pg=pg, slices=slices)
            t5 = thr["k1"]["rule"][0.05 if 0.05 in targets else targets[0]]
            pred = giveup_fer(chk, "k1", chk["scores"]["rule"], t5)
            kref = k1 if em else k1.ref
            kref.gate = lambda x, L, C: make_score_fn(rule, g, pg, slices)(x, L, C) > t5
            errs, i = 0, 0
            while i * min(batch, nchk) < nchk:
                torch.manual_seed(90000 + pi + i)
                c, llr = code.sample(min(batch, nchk), e)
                L, _ = kref(llr)
                errs += int(((L[:, :g.n] < 0).float() != c).any(1).sum())
                i += 1
            kref.gate = None
            pt["gate_check"] = dict(frames=nchk, predicted=pred["errors"], measured=errs, given_up=pred["given_up"])
            log(f"    gate check (K1 + rule, batched, {nchk} frames): offline {pred['errors']} errors "
                f"({pred['given_up']} given up), gated decoder {errs} -> {'OK' if errs == pred['errors'] else 'MISMATCH'}")
            # ------------------------------------------------------------ B = 1 latency
            torch.manual_seed(int(e * 1000) + 3)
            xs = [code.sample(1, e)[1] for _ in range(args.b1_frames)]
            lat = {}
            from lh.giveup import edge_c2v, frame_stats, front_state
            xb = torch.cat(xs)
            pred_scores, nt = {m: [] for m in METHODS}, 0
            for j in range(0, xb.shape[0], 512):
                L0, conv, C0 = front_state(ref, xb[j:j + 512])
                r = torch.nonzero(~conv).squeeze(1)
                nt += r.numel()
                if r.numel():
                    ce = edge_c2v(pg, slices, C0[r])
                    st = frame_stats(xb[j:j + 512][r], L0[r], ce, g)
                    with torch.no_grad():
                        for m in METHODS:
                            pred_scores[m].append(S[m](xb[j:j + 512][r], L0[r], ce, st).float().cpu())
            pred_scores = {m: torch.cat(v) if v else torch.zeros(0) for m, v in pred_scores.items()}

            def timed(label, fn, h=None):
                for x in xs[:30]:
                    fn(x)
                if h is not None:
                    h.stats["given_up"] = 0
                    h.stats["tail_frames"] = 0
                r = time_b1(fn, xs, dev, warm=0)
                if h is not None:
                    r["given_up"] = h.stats.get("given_up", 0)
                    r["tail_frames"] = h.stats.get("tail_frames", 0)
                lat[label] = r
                log(f"    B=1 {label:44s} mean {r['mean_ms']:.3f} ms p99 {r['p99_ms']:.3f}"
                    + (f" | given up {r['given_up']} / tail {r['tail_frames']}" if h is not None else ""))

            timed("BP(200)", bp200)
            timed("K16 ensemble, no give-up", ens, ens if not em else None)
            timed("K1 plain cap 201, no give-up", k1, k1 if not em else None)
            if not em:
                for d, h in (("ens", ens), ("k1", k1)):
                    for m in (METHODS if d == "ens" else ("rule",)):
                        fn = make_score_fn(S[m], g, pg, slices)
                        for t in targets:
                            h.set_gate(fn, thr[d][m][t], log=log)
                            lab = f"{d} + {m} give-up @ {t:g}"
                            timed(lab, h, h)
                            lat[lab]["predicted_given_up"] = int((pred_scores[m] > thr[d][m][t]).sum())
                            log(f"      predicted give-ups on these frames {lat[lab]['predicted_given_up']} "
                                f"(front-unsolved {nt})")
                    h.gate_on = False
                    h.ref.gate = None
            pt["b1"] = lat
            res["points"][f"{e:.3f}"] = pt
            allres[name] = res
            with open(os.path.join(out, "exp31_results.json"), "w") as f:
                json.dump(allres, f, indent=1)
        # ---------------------------------------------------------------- report
        tab = [f"## {name}", "",
               f"training: {res['train_data']['tail']} tail frames, fail rate {res['train_data']['fail_rate']:.3f}; "
               f"val AUC MLP {res['train_mlp']['val_auc']:.4f}, SGT {res['train_sgt']['val_auc']:.4f}", ""]
        for ek, pt in res["points"].items():
            te = pt["test"]
            tab += [f"### {ek} dB: test {te['frames']} frames, errors {te['errors']}, tail {te['tail']}", "",
                    f"AUC (K16 labels): " + ", ".join(f"{m} {te['auc'][m]:.4f}" for m in METHODS), "",
                    f"Matched ({pt['matched']['allowed_false']} false give-ups each), tail failures caught of "
                    f"{pt['matched']['fails_in_tail']}: " + ", ".join(f"{m} {v}" for m, v in pt['matched']['caught'].items())
                    + " | " + ", ".join(f"{k} {v['only_a']}/{v['only_b']} (p {v['p']:.3g})"
                                        for k, v in pt["matched"]["pairs"].items()), "",
                    "| decoder | FER | FER / no give-up | caught failures | false give-ups | B=1 mean / p99 ms |",
                    "|---|---|---|---|---|---|"]
            for lab, dk in (("BP(200)", "bp200"), ("K16 ensemble, no give-up", "ens"), ("K1 plain cap 201, no give-up", "k1")):
                b = pt["b1"].get(lab, {})
                tab.append(f"| {lab} | {te['fer'][dk]:.3e} | 1 | - | - | "
                           f"{b.get('mean_ms', float('nan')):.3f} / {b.get('p99_ms', float('nan')):.3f} |")
            for k, r in pt["giveup"].items():
                d, m, t = k.split("|")
                lab = f"{d} + {m} give-up @ {float(t):g}"
                b = pt["b1"].get(lab, {})
                tab.append(f"| {lab} | {r['fer']:.3e} | {r['fer_ratio']:.3f} | {r['caught']}/{r['fails_in_tail']} | "
                           f"{r['false_giveups']} | {b.get('mean_ms', float('nan')):.3f} / "
                           f"{b.get('p99_ms', float('nan')):.3f} |")
            tab.append("")
        parts.append("\n".join(tab))
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write("\n".join(parts) + "\n")
        log(f"  {name} done in {(time.time() - t_code) / 60:.1f} min")
        for o in (ens, k1):
            try:
                o.release()
            except Exception:  # noqa: BLE001
                pass
        del ens, k1, bp200, sgts, mlp
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    log("done")


if __name__ == "__main__":
    main()
