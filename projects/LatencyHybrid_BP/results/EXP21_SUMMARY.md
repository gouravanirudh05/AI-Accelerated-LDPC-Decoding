# Experiment 21 summary (T4, 2026-12-24; kernel gouravanirudh/lh-ldpc-exp21-t4) -- profiling, no training

Decoder: exp20 LatencyHybrid (front 12, K = 4 tail with round kernel + warm continuation, cap 100). At B = 1, only
frames that enter the tail are profiled (300 per point, or as many as found in 60000 draws); every stage is timed with
a device sync before and after (adds a few us per stage). Raw numbers: `exp21_t4/results/exp21/log.txt`.

Per tail frame (ms). 704 at 3.0 dB is not used: its first tail frames triggered one-time compilation inside the timed
window (13 ms average on the first block).
| code, Eb/N0 (tail fraction) | decode | front | tail total | blocks (5 graph replays, module in 4) | warm | host-side tail work | hand-off outside the tail |
|---|---|---|---|---|---|---|---|
| 1408, 2.5 dB (13.9 %) | 5.69 | 0.50 | 4.78 | 1.97 | 0.93 | **1.88** | **0.40** |
| 1408, 3.0 dB (0.36 %) | 4.61 | 0.63 | 3.54 | 1.67 | 0.22 | **1.65** | **0.43** |
| 704, 3.75 dB (0.04 %) | 4.76 | 0.54 | 3.77 | 1.81 | 0.41 | **1.55** | **0.45** |
| 256, 2.5 dB (1.75 %) | 10.75* | 0.30 | 10.05 | 2.43 | 5.58* | **2.04** | **0.40** |
| 256, 3.5 dB (0.03 %) | 3.83 | 0.30 | 3.09 | 1.41 | 0.14 | **1.55** | **0.45** |
(* includes a one-time compile of the warm kernel.)

* A block with a module call costs ~0.7-0.8 ms per replay vs ~0.2 ms for the plain block -> the module (OffsetNet v1
  inside the CUDA graph) costs ~0.5-0.6 ms per call (2.2-2.4 ms eager).
* About 2 ms per tail frame (40-50 %) is host-side PyTorch work: hand-off (nonzero, gathers), expansion into K copies
  (_copy_rows over ~12 tensors), per-block host checks, the ml selection, index copies.
* The BP iterations themselves (front + tail blocks without the module + warm) are well under 1.5 ms.
Next (exp22): at B = 1 the tail always holds one frame, so every host-side step has a static shape and can be
captured once in CUDA graphs (lh/fastb1.py); optionally torch.compile the module.
