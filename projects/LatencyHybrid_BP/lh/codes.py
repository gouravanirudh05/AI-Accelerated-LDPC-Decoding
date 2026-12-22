"""5G NR codes used in the latency experiments, with their Eb/N0 points.

eval: two Eb/N0 points where BP(50) has FER around 1e-3 and 1e-4 (the second is the
operating point used for B = 1 latency). band: training Eb/N0 range, as in
Nvidia_GNN+BP(lLatest)/final/code_bands.json.
"""

from nr_ldpc import nr_code

CODES = {
    "5G_BG2_k128_n256": dict(k=128, n=256, bg="bg2", eval=(3.0, 3.5), band=(2.0, 5.0)),
    "5G_BG1_k528_n704": dict(k=528, n=704, bg="bg1", eval=(3.5, 3.75), band=(3.0, 4.75)),
    "5G_BG1_k1056_n1408": dict(k=1056, n=1408, bg="bg1", eval=(3.0, 3.25), band=(3.0, 4.0)),
}


def load(name, device="cpu"):
    s = CODES[name]
    return nr_code(s["k"], s["n"], bg=s["bg"], device=device)
