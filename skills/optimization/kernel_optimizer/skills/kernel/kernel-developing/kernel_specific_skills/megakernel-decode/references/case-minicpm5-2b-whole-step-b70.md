# Case: MiniCPM5-2B Q4_K_M, whole decode step as one kernel, 1 × B70

**Single card, dense llama architecture, one resident launch per token**: 42 layers + final norm +
lm_head + argmax in one kernel; the token id is the only thing read back. This is the mono case for a
small dense model on one card: no all-reduce, no MoE. The whole step is bandwidth-plus-latency bound,
and the per-op path loses mostly at kernel boundaries. Plain SYCL SIMT (no ESIMD, no DPAS).

Model and data (from the prototype and the engine, 2026-12-06/07):
- hidden 2048; q 16 heads × 128, k / v 2 heads × 128 (GQA 8:1); FFN 6144; 42 layers; vocab 130560;
- GGUF Q4_K_M: Q4_K weights, Q6_K for v / down on part of the layers and for lm_head (219 MB);
- bf16 paged KV (page 64), fp32 activations, batch 1, greedy;
- weights per token ~1406 MB + KV 176 MB (4k) / 352 MB (8k).

Hardware: Arc Pro B70 (32 Xe cores), oneAPI 2026.1, clock not locked (it drifts 2400–2800 MHz in a
sustained decode). Engine: LAIATH (`LAIATH_LLAMA_MEGA` switches the per-op path back on).
Code: [`../assets/case_minicpm5_2b_whole_step/`](../assets/case_minicpm5_2b_whole_step/README.md)
(the M7 kernel, the standalone prototype, the engine entry).

## Results

Decode tok/s of the engine (perf sweep, 4k and 8k prompt, single request). % = of the penalized
roofline of that run (TPOT-tier penalty, profile 586.7 GB/s). "raw" = bytes / 586.7 GB/s.

| version | kernels / token | decode_4k | decode_8k | wall / token 4k |
|---|---|---|---|---|
| per-op path (hand-tuned kernels) | ~470 | 175.5 | 171.4 | 5.70 ms |
| M1 whole-step SIMT megakernel | 1 | 188.7 | 163.5 | 5.30 ms |
| M2 HPT 8 attention, L32 lane loads, paired dots | 1 | 195.1 | 178.1 | 5.12 ms |
| M3 roped q in SLM + transposed reduce, 16 B LSC uncached loads | 1 | 206.8 | 187.4 | 4.84 ms |
| M4 L2 prefetch of the next stage inside every hand-off | 1 | 214.8 | 192.8 | 4.66 ms |
| M5 integer nibble conversion, embedding H2D inside the call | 1 | 219.6 | 197.1 | 4.55 ms |
| M6 lazy-rescale online softmax, lm_head prefetch at the last hand-off | 1 | 221.1 | 198.0 | 4.52 ms |
| **M7 paired rows in the o projection** | 1 | **221.3** | **200.2** | 4.52 ms |

- M7 vs the per-op path: +26% (4k), +17% (8k).
- Raw roofline (2.70 / 3.00 ms raw TPOT): **59.7% / 60.0%**. Penalized roofline (tier rows of
  2026-12-07): 76.9% / 76.2%.
- Correctness: every version that changed numerics (M1, M2, M3, M6) passed the engine's greedy
  quality gate; M7 passed the full quality bundle (long-context needle included).
- Comparison: the TP2 Qwen3.6 case (per card) is 58.5% (1K) / 64.5% (32K) of its raw roofline.
  Per layer both cases move ~30–34 MB at 56–58%. The smaller model is not harder per layer; both
  pay the same per-stage cost.

## Design (M7)

- Grid 32 WG × 512 work-items (one WG per Xe core), GRF 256, all resident. Device epoch, no per-step
  host argument. Hand-off = the family's `signal` / `wait_for` ([resident-grid-and-handoffs.md](resident-grid-and-handoffs.md)).
- **5 grid-level dependencies per layer + 1 for lm_head = 211 per token.** This is the minimum for a dense
  llama layer: each of these needs every WG's result: (A) norm + QKV GEMV + RoPE, (B) attention, (C) merge +
  o projection + residual, (D) norm + gate/up, (E) SwiGLU + down + residual. Computing redundantly
  instead of syncing would need 32× the L2 reads.
- GEMV: one lane owns a 64-weight unit of a row. A row of K = 1024·KS is split over KS sub-groups,
  and partials meet in SLM in a fixed order. Rows go in batches, with the next batch preloaded. x is
  read from SLM, not held in 64 registers.
- Attention (B): split-K over 16 parts per kv head. One sub-group handles all 8 q heads of a kv head
  (HPT 8), so K/V rows are read once per WG. The roped q goes in SLM, then a transposed 2-round SLM
  reduce. Online softmax uses lazy rescale on 2-token blocks: it rescales only when the block max
  exceeds the running max.
- lm_head + argmax: Q6_K, 393–398 µs, ~94% of the stream floor. The argmax is reduced in the kernel.
- Host: one launch per token. The token goes back through a **pinned** buffer; the embedding H2D is
  enqueued in the same call.

## Where the time goes (M7 prototype, in-kernel timestamps, 4k, per token)

| part | ms | note |
|---|---|---|
| bytes / bandwidth (1560 MB) | 2.62–2.82 | down GEMV, lm_head and the memory-only KV loop stream at ≥ 94% |
| 211 grid dependencies × ~3.5 µs | ~0.74 | sync ~1.5 µs + DRAM first byte / ramp ~2 µs per dependency |
| attention split-K reduce + merge | 0.32 (8k 0.45) | |
| GEMV ALU not hidden under the loads | 0.3–0.4 | after the hand-off prefetch, stages A / C / E became ALU-bound |
| WG / SG imbalance | ~0.2 | largest in B |
| host + clock drift | ~0.13 | |

Per layer at 4k (µs, work / following hand-off): A 9.7 / 3.5, B 14.7 / 4.3, C 6.5 / 4.4,
D 27.3 / 3.9, E 18.0 / 2.2. The per-op path paid ~470 kernels × ~4.2 µs ≈ 1.97 ms. That equals
its device time (4.65 ms) minus the byte term (2.70 ms). The megakernel turns 470 kernel boundaries
into 211 grid dependencies.

## Ceiling check (prototype, interleaved 5 rounds, mean µs per token, 4k / 8k; M7 = 4293 / 4784)

| alternative | result | conclusion |
|---|---|---|
| one kernel per layer (42 launches + lm_head, enqueued together, one wait) | 4795–4870 / 5311–5336 | +0.55 ms: ~10–13 µs per kernel boundary, and the cross-layer prefetch is lost |
| flag barrier (last arriver writes a separate flag line, others poll it) | 4397 / 4904 | +0.1 ms; counter polling is faster |
| prefetch of the next stage interleaved in the GEMV loop | 4308–4502 / 4797–5022 | equal or slower |

Optimistic floor: each remaining term at its best case adds up to ~4.43 ms (4k) / ~4.86 ms (8k), ≈ 61% / 62% of raw.
These are best found so far under these conditions; not tried: an async engine pipeline (≤ ~0.05 ms),
SIMD32 hf→f packed conversion in the GEMV (~0.07 ms estimated).

## Adopted steps (prototype P-numbers; device time per token at pos 3600, one launch, event timing)

| # | change | device / token | evidence |
|---|---|---|---|
| P0 | ESIMD whole step (x in SLM, row in flight) | 5.90 ms | spill 3.9 KB |
| P1 | ESIMD: zero-init conditionally loaded row buffers | 5.77 ms | spill 1.1 KB |
| P2 | SIMT rewrite, first version | 14.6 ms | real spill 26 KB although the icpx warning was gone |
| P3 | SIMT: zero-init loop-carried locals | 6.99 ms | spill 0 (ISA) — trap below |
| P4 | lane loads = 256 contiguous B per message | 5.66 ms | lm_head memory-only 634 → 374 µs |
| P5 | fp16-denormal nibble dequant (2 nibbles per op, exact) | 5.42 ms | |
| P6 | attention 4 q heads per thread + double-buffered K/V, `native::exp2` | 5.40 ms | `sycl::exp` is the slow precise one |
| P7 | GEMV x read from SLM (not 64 registers), K/V batch 2 | 5.07 ms | 256-GRF mode |
| P8 | RoPE cos/sin once per launch in SLM (engine formula in the kernel) | 5.02 ms | = engine M1 |
| P9 | HPT 8, L32 lane loads (32 B / lane, 512 B / message), paired dots in every GEMV | 4.875 ms | = M2 |
| P10 | roped q once per WG in SLM; transposed 2-round reduce instead of a 5-level tree | 4.62–4.67 ms | B 22.3 → 18.9 µs / layer |
| P11 | 16 B LSC L1-uncached loads (`__builtin_IB_lsc_load_global_uint4(p, 0, 2)`) for merge / norm / copy | 4.58–4.60 ms | merge 7 → 2.2 µs — trap below; = M3 |
| P12 | L2 prefetch of the next stage's first rows inside every hand-off (after arrive, before the poll) | 4.31–4.40 ms | −0.23 ms; = M4 |
| M5 | nibble → float by integer ops (bit-identical to P5); embedding H2D inside the call | engine 4.55 ms wall | |
| M6 | lazy rescale; lm_head rows prefetched at the last hand-off | 8k loop 19.4 → 17.7 µs (memory-only 13.3) | |
| M7 | o projection with 2 rows per pass (bit-identical) | 4k −76 / 8k −67 µs | pairing A −11 / −8, E −25 / −15 (numerics change); any 2–3 together slower (code size) |

Prefetch budget sweep (M4, mean µs 4k / 8k): none 4572 / 5087; B→C, C→D, D→E only 4462 / 4952; all
five with 1 batch for E→A 4362 / 4890 (chosen). Larger budgets were slower.

## Tried without gain (each on the named base; "no gain from that base", not "never helps")

| idea | base | result |
|---|---|---|
| L2 prefetch at stage start / after the attention loop / in the GEMV tail / in the GEMV loop | P11, M4, M7 | equal or slower: prefetch messages slow the latency-bound stage by as much as they save |
| hoist the first GEMV row loads before the stage's norm / merge (PRE), opaque-asm stage zero | P11 | time moves into the norm / merge: L2 reads queue behind the DRAM weight loads |
| last-arriving WG merges per kv head | P9 | B +6, C −4 µs (net ~0) |
| butterfly (`permute_group_by_xor`) reduce for 8 heads × 2 tokens | P9 | 35% slower than per-token `reduce_over_group` |
| interleaved token assignment in attention | M6 base | SG imbalance gone (8k reduce 6.7 → 3.3 µs) but the strided stream made the loop slower: net 0 |
| 128 GRF with 1024-thread WGs (8 threads / EU) | P7, M6 | no gain |
| deeper row batches, 16 independent FMA accumulators, K/V batches 3 / 4 / 8 | P7–P11 | no gain |
| integer-word dequant via inline vISA | P9 | −9% instructions, no time change (GEMV not ALU-bound at that point); an asm hf conversion was 20% slower |
| ping-pong GEMV buffers, barrier with a device fence, early / deeper KV prefetch | M6 | no gain |
| deeper ESIMD prefetch rings | P1 | register allocation much worse (D 42 → 70–219 µs) |
| one kernel per layer, flag barrier | M7 | see the ceiling check |

## Traps found here

- **Spill that appears only when all stages are in one kernel** (SIMT and ESIMD). Symptom: each stage
  alone has 0 spill; the whole step spills (SIMT 26 KB). Cause: locals written only under a condition
  (prefetch buffers loaded under `if`, x arrays written under `if (sgid < 30)`) become loop-carried
  phis of the 42-layer loop, so they stay live through every stage. Find them by counting the phis
  in the loop header of the dumped LLVM IR. Fix: zero-initialize them (SIMT 27 KB → 0, ESIMD 3.9 →
  1.1 KB). The icpx "spilled around N" warning disappeared while the real spill was 26 KB: read
  `.spill size` from the IGC ISA dump (`assets/.../tools/spill.sh`).
- **`annotated_ptr` (L1-uncached) `float4` loads became 4 × d32 a64 gathers** with register-reuse
  serialization in the 16k-instruction kernel. Fix: `__builtin_IB_lsc_load_global_uint4(p, 0, 2)`
  gives one 16 B L1UC/L3C load (merge 7 → 2.2 µs).
- **Polling**: an `atomic_ref` load is an RMW, and a plain annotated UC load was hoisted out of the
  poll loop (stale value). Use `__builtin_IB_lsc_load_global_uint(p, 0, 2)` plus
  `asm volatile("" ::: "memory")` in the loop.
- **Pageable token readback costs ~0.5 ms per token** (an empty launch + 4 B pageable D2H: 368–563 µs;
  pinned: 33 µs). The first engine run looked like "no gain" because of it.
- **Bandwidth probes need random data.** memset / constant data is compressed and "reads" at
  1.1–1.2 TB/s on B70. With random data the same 32 × 512 persistent grid streams 14 MB at 554 GB/s
  and 122 MB at 595 GB/s. The Q4_K SoA 4-message pattern streams just as fast (577 / 591 GB/s), so
  message count is not the GEMV limit.
- A self-initialized variable left by a bulk rename (`x = x + z`) looked like a compiler bug. Rule
  out your own edit before you suspect IGC.

## GEMV details (Q4_K / Q6_K at M = 1, SIMT)

- Lane mapping: lane l reads 16 B at 16·l and at 256 + 16·l of a 4-block span, so each message
  covers 256 contiguous bytes. The earlier interleaved mapping touched half lines twice: lm_head
  memory-only 634 → 374 µs.
- Nibble dequant: `(q >> s) & 0x000F000F` read as two fp16 denormals gives n·2⁻²⁴ exactly (denormals
  kept), with the 2²⁴ scale applied once at the end; Q6_K adds `| ((h << 4) & 0x00300030)`. This
  roughly halves the ALU per weight vs shift / and / convert. M5 replaced it with an integer
  conversion that is bit-identical and faster.
- Memory-only and ALU-only builds of a GEMV stage take about the same time, and they add up instead
  of overlapping. After the hand-off prefetch, A / C / E are ALU-bound (NOALU build: A 8.6 → 5.4,
  C 4.4 → 1.7, E 16.8 → 13.7 µs) and D stays DRAM-bound.

## Measurement used here

- Prototype = random weights of the real shapes + a CPU reference of the first 2 layers and the lm_head
  argmax, then timing of the full step. Engine numbers come from the perf sweep; device time comes
  from `LAIATH_MEGA_TIMING` (launch + wait) and the event time.
- In-kernel stamps: `syclex::clock<clock_scope::sub_group>()` (device scope unsupported) reads a GPU
  cycle counter aligned across WGs. Record per WG per stage into a buffer and calibrate ticks / µs
  with the event time. A stamped build is ~2–3% slower.
- Stage ablations: stop after stage X, NOALU (loads only), NOFENCE, empty-work builds. In each, the
  removed part shows up as time moved elsewhere unless DRAM really goes idle.
- A/B only with interleaved rounds (4–5 rounds, compare mean and min): the clock drifts 2400–2800 MHz
  between runs.
- Check the card is idle first: a card shared with another user's job read 2–3× slower (2026-12-07).
