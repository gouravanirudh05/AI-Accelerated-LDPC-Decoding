# Experiment 22 summary (T4, one session per code, 2026-12-24; kernel gouravanirudh/lh-ldpc-exp22-t4)

No training. New: `lh/fastb1.py` FastHybridB1 -- the B = 1 path of the exp20 decoder with every host-side tail step
recorded once in CUDA graphs (hand-off + expansion into K = 4 copies + phase A; each learned round = module + one-launch
round kernel; offsets off + warm continuation + ml selection; selection only). The graphs read the front graph's
static buffers, so a tail frame costs one graph replay and one 1-byte flag read per stage. Batches use the exp20 object,
so the FER of these rows is the exp20 decoder's (only B = 1 latency is new). Full tables: `exp22_t4/results/exp22/REPORT.md`.

## Validation (3000 B = 1 frames at the lowest Eb/N0, graphed tail vs exp20 path)
704: 85 tail frames, 5 with other decisions, 8 with other iteration counts; 1408: 393 tail frames, 17 / 17; 256: 47, 5 / 1.
The two paths are the same algorithm, but the device-side "any copy converged" stop is asynchronous: a sibling copy can
run one more iteration before it sees the flag and then become a candidate for the ml selection. The batched exp19 / exp20
validations of the same mechanism gave equal frame-error counts; the FER of the graphed B = 1 path itself was not
measured separately here (it would need ~1M B = 1 decodes per point).

## B = 1 latency, mean / p99 ms (same session)
| code, Eb/N0 | Layered BP(200) | exp20 path, cap 100 | **graphed tail, cap 100** | graphed tail, cap 200 | graphed, compiled module, cap 100 |
|---|---|---|---|---|---|
| 704, 3.0 dB | 0.158 / 2.02 | 0.251 / 5.00 | **0.197 / 2.80** | 0.221 / 3.03 | 0.271 / 3.72 |
| 704, 3.75 dB | 0.082 / 0.128 | 0.117 / 0.163 | **0.112 / 0.172** | 0.113 / 0.173 | 0.124 / 0.189 |
| 1408, 2.5 dB | 0.625 / 7.04 | 0.911 / 8.37 | **0.710 / 6.47** | 0.834 / 10.2 | 0.679 / 6.18 |
| 1408, 2.75 dB | 0.313 / 0.945 | 0.407 / 5.64 | **0.364 / 3.75** | 0.377 / 3.76 | 0.353 / 3.25 |
| 1408, 3.0 dB | 0.226 / 0.420 | 0.271 / 0.455 | **0.275 / 0.451** | 0.265 / 0.455 | 0.260 / 0.447 |
| 256, 2.5 dB | 0.081 / 0.257 | 0.169 / 3.28 | **0.116 / 1.61** | 0.181 / 2.96 | 0.184 / 2.36 |
| 256, 3.5 dB | 0.047 / 0.064 | 0.083 / 0.137 | 0.098 / 0.162 | 0.088 / 0.125 | 0.102 / 0.142 |

* Low Eb/N0: p99 -44 % (704), -23 % / -34 % (1408), -51 % (256); mean -9 to -31 %. On 1408 at 2.5 dB the hybrid's p99
  is now below layered BP(200)'s (6.5 vs 7.0 ms).
* Operating points: unchanged on 704 / 1408; on 256 the graphed row is 0.015 ms slower in mean (0.098 vs 0.083 ms) --
  the cap-200 graphed row on the same code is 0.088 ms, so part of this is instance-to-instance variation; not resolved.
* torch.compile on the module: no consistent gain (better on 1408, worse on 704 / 256); dropped.
* Remaining gap to plain layered BP at low Eb/N0: the module (~0.55 ms per call, up to 4 calls per tail frame).
