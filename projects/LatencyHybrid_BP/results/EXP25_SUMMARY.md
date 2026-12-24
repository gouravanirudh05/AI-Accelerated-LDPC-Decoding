# Experiment 25 (2026-12-24): a copy-count bug, then the noise-ensemble sweep re-run

## Bug found by the exp25 diagnostics
`lh.engine.Runner.__init__` stored its block size (check_every) in `self.K`, and `lh.parallel.KRunner` (a Runner
subclass) set its copy count `self.K` *before* calling `super().__init__`, so the base class overwrote it. Every
batched K-copy tail since exp3 therefore ran **check_every copies** instead of K:
* exp3-exp8 (Tr = 5): 5 copies whatever K was requested -- this, not "training concentrated the correction in one
  copy", is why K = 4 / 8 / 16 gave identical results in exp3;
* PersistentHybrid / FastHybridB1 batched path (check_every = Tr = 3), exp9-exp25: 3 copies (copy 0 + 2 perturbed);
* the B = 1 graphed path (lh/fastb1.py, exp22-25) builds its own buffers with the requested K = 4, so B = 1 latency
  (exp22+) was measured with 4 copies while FER came from 3 copies;
* training (lh.train.train_kway) does not use KRunner: the learned models were trained with 4 copies.
Found on the T4 (`exp25_debug.py`, kernel gouravanirudh/lh-ldpc-exp25dbg-t4): per-row state showed copy ids 0,1,2
repeating for K = 4 and K = 16. Fixed by renaming the block size to `Runner.blk`; regression test in
tests/test_mp.py ("KRunner keeps K = 4 / 16 copies"), passing on the Kaggle CPU smoke.

All hybrid FER numbers from exp3 to exp25 are therefore for 3 (or 5) copies, not the stated K. They are still valid
measurements of that (smaller) ensemble; the K = 16 vs K = 4 comparisons in exp24 / first exp25 run are void.
The buggy first run is kept in `exp25_t4_buggyK3/`.

## What the buggy run still shows (3 copies, same frames, >= 300 errors)
* Keeping the noise in the copies for the whole tail (one fixed draw, or re-drawn every round) is **worse than plain
  layered BP(200)** (704: 1.73e-3 vs 1.35e-3; 1408: 5.24e-3 vs 4.20e-3; 256: 4.1e-3 vs 3.5e-3); the perturbed copies
  then almost never converge (any_pert_conv 5-18 % of tail frames vs 38-70 % with the cleared design).
* Learned module offsets: rms about 0.25-0.30 x rms(llr) on 704, 0.13-0.20 on 1408, 0.35-0.41 on 256 -- not tiny;
  perturbed copies converge to a codeword copy 0 lacks in 28-40 % of tail frames (noise copies, cleared: 16-30 %).

The re-run with the fix (gouravanirudh/lh-ldpc-exp25-t4, version 2) repeats the sweep with real K = 4 / 16.
