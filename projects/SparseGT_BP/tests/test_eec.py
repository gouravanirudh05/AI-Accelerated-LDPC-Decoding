"""Checks of the EEC ablation (seconds on CPU): python tests/test_eec.py"""

import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import sgt  # noqa: E402,F401
from common.bp import staged_decode  # noqa: E402
from common.train import gnn_loss  # noqa: E402
from sgt.sgt_decoder import EECBlock, SparseGTBPDecoder, bits_to_checks, checks_to_bits  # noqa: E402
from sgt.specs import load_any_code, sgt_spec  # noqa: E402

CPU = torch.device("cpu")


def build(code, **ov):
    ov.setdefault("k_frac", 0.5)
    return SparseGTBPDecoder(**sgt_spec(code, ov, quick=True)["kwargs"])


def test_edge_sums_match_dense_H():
    code = load_any_code("mackay_96_48", CPU)
    g, H = code.graph, code.graph.H
    idx = torch.stack([torch.randperm(g.n)[:30] for _ in range(4)])
    t = torch.randn(4, 30, 8)
    dense = torch.stack([H[:, idx[b]] @ t[b] for b in range(4)])
    assert torch.allclose(bits_to_checks(t, idx, g), dense, atol=1e-4)
    c = torch.randn(4, g.m, 8)
    dense = torch.stack([H[:, idx[b]].t() @ c[b] for b in range(4)])
    assert torch.allclose(checks_to_bits(c, idx, g), dense, atol=1e-4)


def test_block_matches_official_formula():
    """The attention of the official Model.py, transcribed, on a random bipartite mask."""
    torch.manual_seed(0)
    B, Ns, Nr, d, h = 3, 11, 7, 16, 4
    dk = d // h
    blk = EECBlock(d, h, 32, "n")
    src, x = torch.randn(B, Ns, d), torch.randn(B, Nr, d)
    M = (torch.rand(Ns, Nr) < 0.4).float()
    s = blk.ln1(src)
    key = blk.wq(s).view(B, -1, h, dk).transpose(1, 2)
    value = blk.wk(s).view(B, -1, h, dk).transpose(1, 2)
    key = torch.mean(key, dim=2).unsqueeze(2)
    v_out = torch.matmul(value.permute(0, 1, 3, 2), M).permute(0, 1, 3, 2)
    scores = torch.softmax(key / v_out.size(-2), dim=-1)
    ref = blk.proj((scores * v_out).transpose(1, 2).contiguous().view(B, -1, h * dk))
    ref = x + ref
    ref = ref + blk.ff(blk.ln2(ref))
    out = blk(x, src, lambda t: torch.matmul(t.transpose(1, 2), M).transpose(1, 2))
    assert torch.allclose(out, ref, atol=1e-5)


def test_untrained_is_bp_restarts():
    code = load_any_code("5G_BG2_k64_n128", CPU)
    _, llr = code.sample(32, 2.0)
    want, _ = staged_decode(llr, code.graph, 4, 10, lambda x, p, L, v, c, g: p)
    for attn in ("eec", "eec_cross"):
        got, _ = build(code, attn=attn).decode(llr, code.graph)
        assert torch.allclose(got, want)


def test_gradients_reach_every_parameter():
    for cname in ("mackay_204_102", "5G_BG2_k64_n128"):
        code = load_any_code(cname, CPU)
        for ov in (dict(attn="eec"), dict(attn="eec_cross"), dict(attn="eec_cross", eec_gate="sqrt"),
                   dict(attn="eec_cross", eec_gate="none"), dict(attn="eec_cross", k_frac=1.0)):
            m = build(code, **ov)
            torch.nn.init.normal_(m.head.weight, std=0.5)
            c, llr = code.sample(8, 1.5)
            gnn_loss(m(llr, code.graph), c, code.graph, 0.1)[0].backward()
            dead = [n for n, p in m.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0]
            # types absent from this code never get a gradient row, but the tables as a whole must
            assert not dead, (cname, ov, dead)


def test_codeword_symmetry():
    """Flipping the frame by a codeword flips the decoder output: training on random
    codewords is then equivalent to training on the all-zero word."""
    torch.manual_seed(1)
    code = load_any_code("mackay_96_48", CPU)
    w = code.encoder.random_codewords(1, CPU)
    _, llr = code.sample(16, 2.0)
    for attn in ("eec", "eec_cross"):
        m = build(code, attn=attn)
        torch.nn.init.normal_(m.head.weight, std=0.5)
        a, _ = m.decode(llr, code.graph, early_stop=False)
        b, _ = m.decode(llr * (1 - 2 * w), code.graph, early_stop=False)
        assert torch.allclose(a * (1 - 2 * w), b, atol=1e-3), attn


def test_cost_is_linear_in_k():
    code = load_any_code("5G_BG1_k1056_n1408", CPU)
    g = code.graph
    macs = {a: build(code, attn=a).macs_per_refinement(g) for a in ("global", "eec", "eec_cross")}
    print("MACs per stage, 5G n=1408, k=50%:", macs)
    assert macs["eec_cross"] < macs["global"] / 5


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
