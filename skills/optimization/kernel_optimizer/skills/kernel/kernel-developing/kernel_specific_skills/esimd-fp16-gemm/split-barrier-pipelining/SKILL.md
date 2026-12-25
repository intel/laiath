---
name: split-barrier-pipelining
description: >
  oneDNN-derived pattern (token `sb64` = splitBarrier with barrierFreq 64 in
  the XeHPC-family bf16 GEMM kernel that measured 73% roofline on PTL):
  barrier/sync split into fine-grained chunks every 64 K-elements instead of
  one coarse barrier per large K-slice. Load this skill when tuning the
  SLM-staging double-buffer synchronization granularity of a GEMM K-loop.
---

# Split-Barrier Pipelining (oneDNN `sb64`)

## Meaning in oneDNN (source evidence)

- `sb64` → `strategy.barrierFreq = 64; strategy.splitBarrier = true`
  (`strategy_parser.cpp:488-490`): **one split barrier every 64 K-elements**
  (partial barrier). This cuts the double-buffer SLM synchronization into fine-grained windows, instead of one full barrier
  after the whole K-slice is done.
- The bf16 kernel uses `sb64`, the INT4 kernel uses `sb128` (u4 is 0.5B per element, so 128 elements
  is the same byte count as 64 bf16 elements. **The granularity is the same when counted in bytes.**)

## How oneDNN uses it (PTL measured baseline)

bf16: `... hi pt sr br sb64 bk0 sm sn grf256 sys kv afb`. It coexists with persistent
(`pt`), VAvoid (`vav`), and stall (`st`). This shows that barrier granularity is an independent knob, orthogonal to pipeline
depth.

## Our current state

- node 15/23: SLM double buffer + **20 arrive/wait per k_slice=256** (about one sync window per 256
  K). node 10 used split arrive/wait.
- node 15's k_slice=128 variant was falsified (47.7 ms). But that falsified the **register-decode
  path**. The sync granularity of the SLM weight-stationary path has **never been swept down to 64**.
- More barriers = more XVE instructions, but in exchange the overlap windows are finer.

## ESIMD implementation suggestions

1. On the node 23 skeleton, parameterize the SLM sync window: `SYNC_EVERY ∈ {64, 128, 256}`.
   In each window, arrive/wait covers only the producer/consumer groups of the current window.
2. Use named barriers (the esimd-nbarrier-pipelining skill) for the split barrier,
   not a global barrier. Synchronize only the M subgroups that actually share data.
3. Decouple from k_slice (the SLM load granularity): loads still use large 256 blocks, but **sync** uses 64
   (oneDNN's barrierFreq is independent of unrollK).

## Expected gain and risk

- Gain: the overlap window between DPAS and SLM writes shrinks from 256 K to 64 K → the next block's compute starts earlier.
  The producer's dequant writes can be published earlier.
- Risk: barrier instruction count ×4 (XVE pressure). Over-splitting raises the share of sync overhead at K=5120.
  sb64 is a oneDNN measured value. If 64 loses and 256 wins on PTL, record that platform difference.

## Validation method

golden ULT grid sweep of SYNC_EVERY {64,128,256} × the existing arrive/wait schemes, 200 iters
each. Also watch the barrier count (GTpin/asm). Correctness: sync granularity does not affect
numerics (a barrier is only an ordering constraint), the rel_rms threshold is unchanged.
