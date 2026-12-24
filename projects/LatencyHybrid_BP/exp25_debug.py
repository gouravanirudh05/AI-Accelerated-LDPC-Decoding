"""Debug: are copies >= 3 of the K-copy tail alive? Inspect the batched tail state per copy (T4)."""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lh  # noqa: E402,F401
from lh.codes import load  # noqa: E402
from lh.fastb1 import FastHybridB1  # noqa: E402
from lh.mp import MPDecoder  # noqa: E402
from lh.parallel import KRunner, gauss_offsets  # noqa: E402

dev = torch.device("cuda")
name = "5G_BG1_k528_n704"
code = load(name, dev)
g = code.graph
dec = MPDecoder(g, "spa", groups="all").to(dev)
torch.manual_seed(5)
ex = code.sample(1, 3.25)[1]
for K in (4, 16):
    h = FastHybridB1(g, dec, 12, 28, 3, K, gauss_offsets(0.3), ex, pert_rounds=2, warps=8)
    tail = h.ref.tail
    seen = {}
    orig_round, orig_clear = KRunner._round_hook, KRunner._clear_hook

    def rec(tag):
        def f(self, st):
            aux = st["aux"]
            S = st["L"].shape[0]
            r = torch.arange(S, device=dev)
            real = aux["grp"] == r // K
            c = aux["copy"] % K
            fr = ~(aux["stop"] | st["done"])
            out = []
            for k in range(min(K, 6)):
                m = real & (c == k)
                out.append((int(m.sum()), int((m & fr).sum()), float(st["prior"][m].pow(2).mean().sqrt()) if m.any() else -1,
                            float(aux["offset"][m].pow(2).mean().sqrt()) if m.any() else -1))
            out.append(dict(S=S, grp=aux["grp"][:2 * K + 2].tolist(), copy=aux["copy"][:2 * K + 2].tolist(),
                            stop=aux["stop"][:2 * K + 2].int().tolist(), done=st["done"][:2 * K + 2].int().tolist(),
                            off=[round(float(x), 2) for x in aux["offset"][:2 * K + 2].pow(2).mean(1).sqrt()]))
            seen.setdefault(tag, []).append(out)
            return (orig_round if tag == "round" else orig_clear)(self, st)
        return f
    tail.graph = False if hasattr(tail, "graph") else None
    KRunner._round_hook, KRunner._clear_hook = rec("round"), rec("clear")
    tail.hooks = {k: (KRunner._round_hook if v is orig_round else KRunner._clear_hook if v is orig_clear else v)
                  for k, v in tail.hooks.items()}
    torch.manual_seed(1)
    c, llr = code.sample(4096, 3.25)
    L, used = h.ref(llr)
    st2 = list(tail._bufsB.values())[0]
    print("  end state first rows: grp", st2["aux"]["grp"][:2 * K + 2].tolist(), "copy", st2["aux"]["copy"][:2 * K + 2].tolist(),
          "done", st2["done"][:2 * K + 2].int().tolist(), "used", st2["used"][:2 * K + 2].tolist(),
          "off", [round(float(x), 2) for x in st2["aux"]["offset"][:2 * K + 2].pow(2).mean(1).sqrt()])
    print("  tail diag-free: per copy done fraction",
          [round(float(st2["done"][:len(st2["done"])][k::K].float().mean()), 3) for k in range(min(K, 6))])
    print(f"K={K}: graph={getattr(tail, 'graph', None)} hooks at {sorted(tail.hooks)}")
    for tag, lst in seen.items():
        for i, out in enumerate(lst[:3]):
            print(f"  {tag} call {i}: per copy (rows, live, prior rms, offset rms before hook) {out}")
    KRunner._round_hook, KRunner._clear_hook = orig_round, orig_clear
    h.release()
