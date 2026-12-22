"""Final report of the EEC ablation: results/ablation_eec/FINAL.md.

Reads results/final_comparison/final_<code>_results.json (written by merge_sgt.py) and
compares SGT-EEC and SGT-EEC50 with the original SGT and the BP-GNN at the operating points
of COMPARISON.md: the two highest Eb/N0 where BP(200) has >= 20 frame errors, per code.

Points of one code are correlated, so the confidence interval is taken over codes: geometric
mean of the BLER ratio per code, then a t interval over the 10 log ratios.

Usage: python final/report_ablation.py
"""

import glob
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(RES, "ablation_eec")
T975_9 = 2.262  # Student t, 97.5 %, 9 degrees of freedom (10 codes)
VARIANTS = ["SGT-EEC", "SGT-EEC50"]
BUDGETS = [("5x10", "(5x10 BP it)"), ("5x40", "(5x40 BP it)"), ("5x10+OSD-2", "(5x10 BP it) + OSD-2"),
           ("5x40+OSD-2", "(5x40 BP it) + OSD-2")]


def load():
    out = {}
    for p in sorted(glob.glob(os.path.join(RES, "final_comparison", "final_*_results.json"))):
        with open(p) as f:
            r = json.load(f)
        out[next(iter(r["codes"]))] = r
    return out


def points(r, cname):
    bb = r["codes"][cname]["ber_bler"]
    return sorted(x["ebno"] for x in bb["BP (200 it)"] if x["frame_errors"] >= 20)[-2:]


def bler(r, cname, name, e):
    for x in r["codes"][cname]["ber_bler"].get(name, []):
        if x["ebno"] == e:
            return x
    return None


def compare(data, a, b):
    """Ratio a / b. Returns (per-code {code: ratio}, wins, points, skipped zero-error points)."""
    per, wins, n, zero = {}, 0, 0, 0
    for cname, r in data.items():
        logs = []
        for e in points(r, cname):
            x, y = bler(r, cname, a, e), bler(r, cname, b, e)
            if x is None or y is None or y["frame_errors"] < 5:
                continue
            n += 1
            if x["frame_errors"] == 0:
                wins, zero = wins + 1, zero + 1
                continue
            wins += x["bler"] < y["bler"]
            logs.append(math.log(x["bler"] / y["bler"]))
        if logs:
            per[cname] = math.exp(sum(logs) / len(logs))
    return per, wins, n, zero


def summary(per):
    v = [math.log(x) for x in per.values()]
    m = sum(v) / len(v)
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))
    h = T975_9 * sd / math.sqrt(len(v))
    return math.exp(m), math.exp(m - h), math.exp(m + h)


def report(data):
    L = ["# EEC ablation: final comparison", "",
         "80 min training per code, deep Monte Carlo, same frames. Ratio < 1 means the first decoder has "
         "fewer frame errors. Mean = geometric mean over the 10 codes; CI = 95 % t interval over codes, "
         "for these 10 codes and one training run each. 'Better' counts operating points (20 in total).", "",
         "comparison | budget | mean ratio | 95 % CI | better at", "---|---|---|---|---"]
    for v in VARIANTS:
        for ref in ("SGT", "BP-GNN"):
            for b, suffix in BUDGETS:
                per, wins, n, zero = compare(data, f"{v} {suffix}", f"{ref} {suffix}")
                if len(per) < 3:
                    continue
                m, lo, hi = summary(per)
                L.append(f"{v} vs {ref} | {b} | {m:.3f} | {lo:.2f} - {hi:.2f} | {wins} / {n}"
                         + (f" ({zero} with no error)" if zero else ""))
    for v, ref, t in [("SGT-EEC (5x10 BP it)", "BP (50 it)", "SGT-EEC 5x10 vs BP(50)"),
                      ("SGT-EEC (5x40 BP it)", "BP (200 it)", "SGT-EEC 5x40 vs BP(200)"),
                      ("SGT-EEC50 (5x10 BP it)", "BP (50 it)", "SGT-EEC50 5x10 vs BP(50)"),
                      ("SGT-EEC50 (5x40 BP it)", "BP (200 it)", "SGT-EEC50 5x40 vs BP(200)"),
                      ("SGT (5x10 BP it)", "BP (50 it)", "SGT 5x10 vs BP(50)"),
                      ("SGT (5x40 BP it)", "BP (200 it)", "SGT 5x40 vs BP(200)")]:
        per, wins, n, zero = compare(data, v, ref)
        m, lo, hi = summary(per)
        L.append(f"{t} | - | {m:.3f} | {lo:.2f} - {hi:.2f} | {wins} / {n}")
    L += ["", "## Ratio to the original SGT, per code (mean of the two operating points)", "",
          "code | SGT-EEC 5x10 | SGT-EEC 5x40 | SGT-EEC50 5x10 | SGT-EEC50 5x40", "---|---|---|---|---"]
    tabs = [compare(data, f"{v} {s}", f"SGT {s}")[0] for v in VARIANTS for s in ("(5x10 BP it)", "(5x40 BP it)")]
    for cname in sorted(data, key=lambda c: data[c]["codes"][c]["code"]["n"]):
        L.append(f"{cname} | " + " | ".join(f"{t[cname]:.2f}" if cname in t else "-" for t in tabs))
    L += ["", "## Training and size", "",
          "code | steps SGT | steps SGT-EEC | steps SGT-EEC50 | train batch | MACs/stage SGT | SGT-EEC | SGT-EEC50 | BP-GNN",
          "---|---|---|---|---|---|---|---|---"]
    for cname in sorted(data, key=lambda c: data[c]["codes"][c]["code"]["n"]):
        r = data[cname]
        m, macs = r["models"], r["codes"][cname]["macs"]
        st = [m.get(f"{v} (5x10 BP it)", {}).get("history", [{}])[-1].get("step", "-") for v in ["SGT"] + VARIANTS]
        bs = m["SGT (5x10 BP it)"]["train_cfg"]["batch"]
        mm = [macs.get(f"{v} (5x10 BP it)", 0) / 1e6 for v in ["SGT"] + VARIANTS + ["BP-GNN"]]
        L.append(f"{cname} | {st[0]} | {st[1]} | {st[2]} | {bs} | " + " | ".join(f"{x:.1f} M" for x in mm))
    L += cost_tables(data)
    return "\n".join(L) + "\n"


def cost_tables(data):
    """Clean single-process profiles, relative to BP(50) of the same session."""
    names = ["SGT"] + VARIANTS
    ref = {"BP-GNN": "BP (50 it)", **{v: f"BP (50 it) [{v} session]" for v in names}}
    L = ["", "## Cost relative to BP(50) of the same profiling session (early stop, Tesla T4)", "",
         "Large-batch throughput (< 1 = slower than BP(50)) and energy per codeword (> 1 = more energy than "
         "BP(50)). Mean = geometric mean over the codes.", ""]
    for title, f in (("Throughput", lambda p: list(p["gpu"].values())[-1]["throughput_cw_s"]),
                     ("Energy", lambda p: p["gpu_energy"]["energy_per_cw_uj"])):
        for b in ("5x10", "5x40"):
            cols = ["BP-GNN"] + names
            L += [f"{title}, {b}:", "", "code | " + " | ".join(cols), "---|" + "---|" * len(cols)]
            vals = {c: [] for c in cols}
            for cname in sorted(data, key=lambda c: data[c]["codes"][c]["code"]["n"]):
                prof, cells = data[cname]["codes"][cname]["profile"], []
                for v in cols:
                    a, r = prof.get(f"{v} ({b} BP it) [early-stop]"), prof.get(f"{ref[v]} [early-stop]")
                    if not (a and r and a.get("gpu") and r.get("gpu") and "gpu_energy" in a and "gpu_energy" in r):
                        cells.append("-")
                        continue
                    vals[v].append(f(a) / f(r))
                    cells.append(f"{vals[v][-1]:.2f}")
                L.append(f"{cname} | " + " | ".join(cells))
            L.append("mean | " + " | ".join(
                f"{math.exp(sum(map(math.log, vals[v])) / len(vals[v])):.2f}" if vals[v] else "-" for v in cols))
            L.append("")
    L += ["## GPU memory", "", "code | " + " | ".join(
        f"{v} train [MB] (batch)" for v in names) + " | " + " | ".join(f"{v} max batch" for v in names),
        "---|" + "---|" * (2 * len(names))]
    for cname in sorted(data, key=lambda c: data[c]["codes"][c]["code"]["n"]):
        mem = data[cname].get("memory", {})
        rows = [mem.get(f"{v} (5x10 BP it)") for v in names]
        L.append(f"{cname} | " + " | ".join(f"{m['train_peak_mb']:.0f} ({m['train_batch']})" if m else "-" for m in rows)
                 + " | " + " | ".join(f"{m['max_train_batch']}" if m else "-" for m in rows))
    return L


def main():
    os.makedirs(OUT, exist_ok=True)
    md = report(load())
    with open(os.path.join(OUT, "FINAL.md"), "w") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
