"""Latency-oriented BP and BP + learned-module decoders (see ../README.md).

Importing this package puts the BP-GNN project's common/ and 5g_ldpc/ on sys.path
(codes, channel, reference BP), so results compare directly with the earlier hybrids.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(ROOT)
NV = os.environ.get("NV_ROOT", os.path.join(REPO, "Nvidia_GNN+BP(lLatest)"))
for _p in (NV, os.path.join(NV, "5g_ldpc")):
    _p = os.path.normpath(_p)
    if _p not in sys.path:
        sys.path.insert(0, _p)
