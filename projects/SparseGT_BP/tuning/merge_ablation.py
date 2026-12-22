"""Screening table of the EEC ablation (ABLATION_EEC.md).

Reads the logs and rankings of the abl1 / abl2 runs and the seed-0 original (r3_k50 of
round 3), combines the seeds of an arm by geometric mean, and writes
results/ablation_eec/SCREENING.md: score per code, overall score, spread between seeds,
multiply-adds per stage and training steps in the 30-min budget.

Usage: python tuning/merge_ablation.py
"""

import glob
import json
import math
import os

from merge_tuning import RES, parse_log

CODES = ["5G_BG2_k64_n128", "mackay_204_102", "wimax_576_288", "5G_BG1_k528_n704"]
# arm: (runs = seeds, description)
ARMS = {
    "original": (["r3_k50", "ab_orig_s1"], "k x k attention + Tanner-graph bias, k=50%"),
    "ab_vn": (["ab_vn", "ab_vn_s1"], "EEC, bit tokens only, k=50%"),
    "ab_vn_k100": (["ab_vn_k100"], "EEC, bit tokens only, k=100%"),
    "ab_x": (["ab_x", "ab_x_s1"], "EEC, EfficientMPT layer, k=50%"),
    "ab_x_k100": (["ab_x_k100", "ab_x_k100_s1"], "EEC, EfficientMPT layer, k=100%"),
    "ab_x_k30": (["ab_x_k30"], "EEC, EfficientMPT layer, k=30%"),
    "ab_x_sqrt": (["ab_x_sqrt"], "gate temperature sqrt(head dim)"),
    "ab_x_nogate": (["ab_x_nogate"], "no global gate"),
    "ab_x_L4": (["ab_x_L4"], "4 layers"),
    "ab_x_lr": (["ab_x_lr"], "lr 5e-4"),
}


def gmean(v):
    return math.exp(sum(map(math.log, v)) / len(v))


def load():
    scores, extra = {}, {}
    logs = [p for pat in ("kaggle_abl1*", "kaggle_abl2*", "kaggle_tune3*")
            for p in glob.glob(os.path.join(RES, pat, "**", "log.txt"), recursive=True)]
    for p in sorted(logs):
        code, rows, _ = parse_log(p)
        for n, r in rows.items():
            scores.setdefault(n, {}).setdefault(code, r["score"])
        rk = os.path.join(os.path.dirname(p), "ranking.json")
        if os.path.exists(rk):
            with open(rk) as f:
                for r in json.load(f)["rows"]:
                    extra.setdefault(r["config"], {}).setdefault(code, r)
    return scores, extra


def main():
    scores, extra = load()
    rows = []
    for arm, (runs, desc) in ARMS.items():
        per = {c: [scores[r][c] for r in runs if c in scores.get(r, {})] for c in CODES}
        complete = all(len(per[c]) == len(runs) for c in CODES)
        overall_runs = [gmean([scores[r][c] for c in CODES]) for r in runs
                        if all(c in scores.get(r, {}) for c in CODES)]
        rows.append(dict(arm=arm, desc=desc, per=per, runs=runs, complete=complete, seeds=overall_runs,
                         overall=gmean(overall_runs) if overall_runs else float("nan")))
    rows.sort(key=lambda r: (r["overall"] != r["overall"], r["overall"]))
    L = ["# EEC ablation, screening (30 min per run)", "",
         "Score = mean BLER / BLER(BP(50)) on the same seeded frames at three high-SNR points; below 1 beats "
         "BP(50). Overall = geometric mean over the four codes, then over seeds. "
         "Repeats differ by 5-7 % on the mean and up to 26 % on one code.", "",
         "arm | change | overall | seeds | " + " | ".join(CODES), "---|---|---|---|" + "---|" * len(CODES)]
    for r in rows:
        seeds = " / ".join(f"{s:.2f}" for s in r["seeds"]) if len(r["seeds"]) > 1 else "1 seed"
        cells = [f"{gmean(r['per'][c]):.2f}" if r["per"][c] else "-" for c in CODES]
        flag = "" if r["complete"] else " (incomplete)"
        L.append(f"{r['arm']} | {r['desc']} | {r['overall']:.3f}{flag} | {seeds} | " + " | ".join(cells))
    L += ["", "## Cost: multiply-adds per stage (millions) / training steps in 30 min", "",
          "arm | " + " | ".join(CODES), "---|" + "---|" * len(CODES)]
    for r in rows:
        cells = []
        for c in CODES:
            e = extra.get(r["runs"][0], {}).get(c) or extra.get(r["runs"][-1], {}).get(c)
            cells.append(f"{e['macs'] / 1e6:.1f} / {e['steps']}" if e else "-")
        L.append(f"{r['arm']} | " + " | ".join(cells))
    md = "\n".join(L) + "\n"
    out = os.path.join(RES, "ablation_eec")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "SCREENING.md"), "w") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
