# TQ K3V4 decode on B70 — attempt log (run `tq_sdp_decode_b70_1`, 2026-10-21)

B70 card 0, 2600 MHz locked, golden ULT (3 rotating copies, 20/800). Times are ms of the whole
3-kernel chain; "phase 1" µs from vtune-lite/VTune (vtune-lite was unitrace when measured). All nodes passed correctness unless noted.
Each negative result holds **on the base it was measured on** (named in the row).

## Tree (all accepted nodes form one chain)

| node | base | pattern | ms | roofline |
|---|---|---|---|---|
| 0 | – | PyTorch reference | 28.08 | 0.2% |
| 1 | 0 | register-direct DPAS: dim-sliced WG, K-as-B via SLM LUT gather, V-as-B nibble magic, 24 rows per B tile, chained phases | 0.0898 | 57.3% |
| 2 | 1 | 8 KB SLM: single S slot + split named barriers → 8 WG × 4 thr per Xe core | 0.0846 | 60.9% |
| 3 | 2 | far, WG-deduplicated L2 prefetch stream of full head rows (+ prologue burst) | 0.0838 | 61.4% |
| 4 | 3 | hot-loop instruction diet: persistent payloads, copy-free ring, u32 scales, V −1024 fold into z | 0.0795 | 64.8% |
| 5 | 4 | single-launch fold of phase 0 / phase 2 (knobs) — fold lost, gain came from a 2D-view FWHT | 0.0789 | 65.3% |
| 6 | 5 | 12-bit 4096-entry K LUT (VS=2, SIMD32 message) shared by WG_CHUNKS sub-groups | 0.0778 | 66.2% |
| 7 | 6 | QK-ahead 3-stage skew (all variants lost; default = node 6 schedule) | 0.0778 | 66.2% |
| 8 | 7 | two interleaved token sub-streams per chunk, SLM fold at chunk end | 0.0762 | 67.5% |
| 9 | 8 | KV-head-pair WG (HPW=2) — falsified; best config = node 8 (noise-level) | 0.0761 | 67.7% |
| 10 | 8 | dynamic page tickets — impl killed by gateway 503 (no measurement) | – | – |
| 11 | 8 | re-issue of 10; shipped `DYN=0 ORDER=2` (sorted + staggered physical page order) | 0.0756 | 68.2% |
| **12** | 11 | split-K merge diet: fp16 l-normalized z-folded partials + latency-flat wide phase 2 | **0.0690** | **74.7%** |
| 13 | 12 | threshold-gated lazy O rescale — impl killed by quota 429 (not measured) | – | – |

## Knob results inside nodes (from the kernel header and verify sweeps)

| node (base) | knob / variant | result |
|---|---|---|
| 3 (2) | far stream distance `PF2_DIST` | best 2 at node 3; 1 after SPB=2 (node 8: 0/1/3 = 0.0796/0.0767/0.0791) |
| 4 (3) | `DIET_*` toggles | each kept (attribution in header) |
| 5 (4) | `P0_MODE` FWHT folded into phase 1 (DPAS, bit-exact) | 0.0793 vs 0.0790 separate (tie/loss) |
| 5 (4) | `P2_MODE` merge folded via last-arriver tickets | 0.0864–0.1247 (loss: one merger WG ≈ 32 GB/s) |
| 6 (5) | 12-bit LUT with 2 SIMD16 VS=2 gathers | 0.0933 (loss); with one SIMD32 VS=2 message + Q column swap 0.0783; + late LUT barrier 0.0778 |
| 6 (5) | attribution: LUT offsets in one bank row / no LUT build | bank conflicts ~1 µs, build ~1.6 µs; the rest = SLM message count |
| 7 (6) | QK(i+1) inside / after the RAW window, K_LEAD 1–2 | 0.0926–0.1202 (all lose): far stream needs lock-stepped slices |
| 7 (6) | `XCHG_SKIP` (no exchange, invalid output) | 0.0824 — slower; the exchange chain does not own phase 1 |
| 8 (7) | `SPB_MODE=1` contiguous halves / `SPB_MERGE=1` partial per sub-stream | 0.0793 / 0.0856 (loss) |
| 8 (7) | `CHUNK_PAGES` 8 / 2 | 0.0873 / 0.0863 (loss; 4 is optimum, re-confirmed at node 9) |
| 9 (8) | `HPW=2` both KV heads in one WG (14 configs) | 0.0768–0.0886 vs 0.0761 (−1.2%) |
| 9 (8) | `DEMAND_L1` 0/1/2 cache hint on demand loads | within 0.2% noise |
| 11 (8) | `DYN=1` page tickets | 0.0791–0.0820 and FAIL determinism; page granularity cannot fix a ~7 µs stream-end spread |
| 11 (8) | `ORDER` 1 / 2 / 3 | sorted ties; sorted+staggered −1.0% (kept); per-tile indexed page list +4 µs (fixed) |
| 12 (11) | `PART_FP16=0` control / `P2Q=16` / `P2_PSPLIT=2,4` | 0.0755 / 0.0704 / ≈ tie (P2Q=8 PSPLIT=1 best, phase 2 2.08 µs) |

## Not tried / open

Threshold-gated rescale (node 13, never measured); deeper DRAM page locality; the remaining
phase-1 gap (65 vs ~51 µs) with SBID 43% / send 27% stalls at node 9.
