# Design of the grouped GGUF MoE prefill kernels (v1 + tuned, B70)

## gate_up, Q4_K / Q5_K

- Thread = one tile of 32 pairs (tokens of one expert) × 16 gate rows + 16 up rows; 256 GRF;
  16-thread WG.
- **Swapped MMA**: A = x (f16, from SLM), B = weights `[8 k-pairs][16 rows]` via a transposed 2D
  load. The B operand is `sc·q` built in place (exact, see `exact-scale-folding.md`); d per block
  by accumulator rescale `s_prev / s_cur`; min term = bf16 MMA of the m codes with a 3-part bf16
  split of the f32 per-sub-block x sums.
- Tuned (bitwise equal to v1): **SB3** = triple-buffered x in SLM + split barrier (at block end:
  wait, store block b+2, signal); **LEAN** = d / dmin gathered per block; Q4_K also **RAWPF**
  (next qs chunk loaded one step ahead into registers). Q4_K 1105 → 1022, Q5_K 1272 → 1168
  (SB3 only; RAWPF was worse there, 1433).
- Marginal cost (Q4_K, m 637 / 1274 / 2548 / 4096 → 629 / 716 / 1052 / 1571 µs): 0.335 µs per
  token (73% of XMX peak), intercept ~200 µs.

## gate_up, IQ4_XS

- Same tiling; B = kvalue pairs from a **256-entry SLM byte-pair table** (32-lane gathers);
  `d·(ls−32)` f32 FMA per sub-block on the accumulator. Tuned: sub-block loop unrolled + SB3
  (1696 → 1614).
- Bound by the lookup issue mix (index ALU + SLM gather sends, x SLM loads on the same pipe);
  the FMA is free (ablation). See the attempt log for the restructures that did not help.

## down, Q5_K / Q6_K, fused with the combine

- Thread = one tile × 32 output columns. A = act rows (2D load, sorted order), B = `128 + q`
  bf16 codes; per-sub-block f32 scale / min FMA.
- v1: f32 pair rows stored at the sorted position, then a separate combine reads them via `pos[]`.
- dn v2 (fused): the f32 pair rows are never stored. Per (token, 32-column chunk) a u32 counter;
  pair rank = ascending expert; in-order ticket per WG; epilogue polls the counters and adds its
  rows in rank order (`out = out + w·row`, rank 0 `w·row`), `fence(gpu)`, increment. Counters
  live in the down kernel's unused region and are zeroed by x prep. Deterministic; differs from v1
  in the last bits (rel 6e-8). Q5_K 785 + 360 → 1082 µs, Q6_K 870 + 358 → 1187 µs.

## Routing v2

- Router without the redundant x stores (x prep rewrites them).
- Top-k also writes each pair's within-chunk rank (branch-free int4 SLM pass).
- Place: one pass per pair, `pos = base[e] + pre[c][e] + rank` (was a serial 512-entry scan):
  31.4 → 7.2 µs. Top-k 17.5 → 22.2 µs (the rank pass; ~0.24 ms per prefill, open).
- Router bound: KQ router 60 µs vs ~35 µs x-read bound (latency-bound at 1280 threads); IQ4 f32
  router 173 µs × 8 layers (FMA bound ~116), any restructure must keep the per-(token, expert)
  FMA chains verbatim (bits).
