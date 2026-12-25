# Cross-token expert union + DPAS for routed MoE (screened, not adopted)

Idea (from a TP2 FP8 256-expert reference): for M>1 take the union of selected experts across rows, read
each expert's weights once and compute all rows that chose it with DPAS. Target: 512 experts, top-10,
I160, H2560, signed INT4 group128, TP4.

## Screen (GPU4, cold, median of 3; each row has its own baseline — do not subtract across rows)

| variant | M8 mixed routing old→new µs | high-overlap old→new µs | verdict |
|---|---:|---:|---|
| UP r1 global A, dynamic bank index | 60.18 → 203.42 | — | private 5120 B, M8 spill 512 |
| UP r2 activations in SLM | 60.16 → 131.58 | 59.80 → 43.95 | high overlap only |
| UP r4 512/256 GRF (no spill) | 65.10 → 82.71 | 63.90 → 40.50 | no spill, still slower mixed |
| UP r5 exact FMA pairs | 60.17 → 72.83 | 59.78 → 59.75 | bitwise, no gain |
| UP r7 packed A + half decode | 65.18 → 75.15 | 63.88 → 38.67 | high overlap only |
| UP r8 repeat count branch | 65.11 → 118.58 | 63.88 → 47.38 | branching/planning ate it |
| UP r9 bitset planner | 65.11 → 107.65 | 63.91 → 39.48 | no mixed gain |
| DOWN routed1024 | 50.49 → 49.44 | 50.07 → 38.00 | low overlap 59.90 vs 50.55 |

## Why it loses here

- Real routing snapshots (MTP K3 last replay, per layer): M4 ≈ 31–32 unique / 40 picks, M8 ≈ 49–53 / 80 —
  ~1.5 rows per expert, close to the synthetic "mixed" case. A fixed 8-row DPAS tile is mostly empty,
  while planning, A assembly, scatter and reduction are paid in full.
- Unique UP bytes at M8 ≈ 50 × 422400 ≈ 21 MB, unique DOWN ≈ 10.8 MB — same order as the 24 MiB L2, so
  repeated load instructions are not all repeated DRAM bytes (inference from capacity, not counters).
- "No spill" is not "faster" (r4). Dynamic bank indexing → private memory (r1).
- Rule: decide union on recorded real routing per layer, not on ideal full overlap. Geometry
  (expert count, top-k, I, precision) decides whether a reference's union win transfers.
