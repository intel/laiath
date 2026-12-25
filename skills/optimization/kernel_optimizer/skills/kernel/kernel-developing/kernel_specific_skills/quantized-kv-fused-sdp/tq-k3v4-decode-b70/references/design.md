# TQ K3V4 decode on B70 — kernel structure (node 12)

Source of truth: the header of `../assets/kernel_slot.cpp` (one block per node, newest first).
This file is the condensed map.

## Phases (3 kernels, one in-order queue, no host sync)

| phase | work | device time |
|---|---|---|
| 0 | `qh = fp16(FWHT(q) · attn_scale/D)` for the 24 rows of each KV head (2D-view butterfly; node 5 halved it vs 1-D strided selects); also builds the sorted physical page order (`ORDER=2`, 128 rank items) | 2.5 µs |
| 1 | KV walk, partial O/m/l per (head, chunk) | 65.0 µs |
| 2 | merge the 64 chunk partials per head + the 3 MTP tokens (causal), bf16 out | 2.1 µs |

## Phase 1 in detail

- **Grid**: per KV head 64 chunks × 4 pages (1024 tokens); WG = `NSLICE`(4) × `SPB`(2) = 8
  threads, 16 KB SLM; 128 WGs → 4 per Xe core (32 doubleGRF threads, 64 KB of the 160 KB SLM).
- **Thread = head-dim slice** of 64 for all 24 query rows: Q slice resident as DPAS A tiles.
- **K tile (16 tokens)**: transposed 2D load of the slice's packed bytes (lane = token). Each
  3-byte group = 8 codes = 4 code pairs; a pair indexes a 64-entry half2 SLM LUT (VS=1 gather);
  the gather's SoA result is directly a VNNI B row. QK = 3 M-tiles × (64/16) DPAS per slice.
- **Score exchange**: each slice holds a partial 24×16 score; partials are summed through one
  SLM S slot with split named barriers (WAR: arrive after reading, wait before next store;
  RAW: fence + arrive after the store, next tile's loads issued inside the window, wait before
  reading). Per tile the 4 threads each finish their own rows of the softmax.
- **Softmax**: exp2 domain, row max/sum trees, lazy O rescale only when a row max grows.
- **V tile**: 2D load as u16 so a token pair lands in one dword (lane = dim); nibble → fp16 by
  OR-ing `0x6400` (1024 + n, exact); A = P·v_scale in fp16; the `v_zero` term and the
  −1024·Σ(A) offset are folded into the per-row `z` correction (node 4 `DIET_VFOLD`).
- **O** = 24 × 64 fp32 per thread, accumulated by `dpas(acc, ...)` (no separate add).
- **Memory schedule**: copy-free ping-pong register ring (loop unrolled ×2, compile-time
  parity); persistent 2D payloads, page id re-read only at page crossings; a **far stream**:
  one owner thread per tile (round-robin) issues L2 prefetches of the head's full K/V/scale rows
  `PF2_DIST`=1 sub-stream tiles ahead, plus a prologue burst.
- **Two sub-streams** (`SPB=2`, interleaved tiles): each with its own softmax state, S/A
  region and barrier pair; folded in SLM at chunk end (sp>0 stages, sp=0 folds, one partial).
- **Partial store** (node 12): z folded into O in fp32, l-normalized, stored as fp16 in
  `[HKV][ROWS][NPART][D]` (one row's partials contiguous).

## Phase 2 (node 12)

WG per (head, row): issues all loads first (stats, one 2D fp16 block of NPART rows × P2D
dims, q / k_new / v_new slices), shares new-token scores through SLM, reduces partials in a
fixed order (deterministic). `P2Q=8` dim parts per row, `P2_PSPLIT=1`.

## Profile at node 9 (phase 1, VTune)

Occupancy 69.9%; XVE active 33.5 / stalled 37.0 / idle 29.5%; stalls SBID 43%, send 27%,
barrier 10%; XMX active 9.9%; L3 hit 38.7%; DRAM read (sampled) 276 GB/s. Still memory /
latency side; the remaining gap to roofline is phase 1 (65 µs vs ~51 µs floor).
