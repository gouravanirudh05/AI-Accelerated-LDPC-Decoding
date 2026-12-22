"""Run a trained BP-SGT model (SparseGT_BP) inside lh.engine.Runner, for a fair latency comparison.

The SGT's own ``refine`` (unchanged weights and code) is called as a hook at the stage boundaries
(iterations T, 2T, ..., S*T of an (S+1) x T schedule) on the frames that have not converged, and BP
restarts from the returned prior (c2v = 0), exactly as common.bp.staged_decode does. Converged
frames stay frozen. The current prior is kept as llr + aux["offset"].

``load_sgt(code_name, device)`` finds final_sgt_*_<code>_sgt.pt under /kaggle/input or the repo.
"""

import glob
import os

import torch

from .engine import Runner

ROOTS = ["/kaggle/input", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                        "SparseGT_BP", "results")]


def load_sgt(code_name, device):
    import sys
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    p = os.path.join(repo, "SparseGT_BP")
    if p not in sys.path:
        sys.path.insert(0, p)
    from sgt.sgt_decoder import SparseGTBPDecoder
    path = None
    for r in ROOTS:
        hits = sorted(glob.glob(os.path.join(r, "**", f"final_sgt_*_{code_name}_sgt.pt"), recursive=True))
        if hits:
            path = hits[0]
            break
    if path is None:
        return None
    st = torch.load(path, map_location=device)
    m = SparseGTBPDecoder(**st["kwargs"]).to(device)
    m.load_state_dict(st["state_dict"])
    m.eval()
    m.trained_from = path
    return m


def sgt_runner(model, dec, stages, iters, check_every=5):
    """model: SparseGTBPDecoder (warm=False); dec: lh.mp.MPDecoder (SPA, flooding, same code)."""
    assert not getattr(model, "warm", False), "only the restart schedule (final config) is ported"
    pg, g = dec.pg, dec.pg.g

    def zero(runner, st):
        st["aux"]["offset"].zero_()

    def hook(runner, st):
        n = pg.n
        aux, done = st["aux"], st["done"]
        L = st["L"][:, :n]
        c2v_e = pg.edge_messages(st["c2v"])
        v2c_e = st["L"][:, g.e_v] - c2v_e
        prior = st["prior"] + aux["offset"]
        new = model.refine_chunked(st["prior"], prior, L, v2c_e, c2v_e, g)
        keep = ~done[:, None]
        newL = torch.where(keep, new, L)
        st["L"][:, :n].copy_(newL)
        for t in st["c2v"]:
            t.copy_(torch.where(keep[:, :, None], torch.zeros_like(t), t))
        aux["offset"].copy_(torch.where(keep, new - st["prior"], aux["offset"]))

    hooks = {0: zero}
    hooks.update({s * iters: hook for s in range(1, stages + 1)})
    r = Runner(dec, (stages + 1) * iters, check_every=check_every, hooks=hooks)
    r.stats_from = 10 ** 9          # SGT needs no round statistics
    return r
