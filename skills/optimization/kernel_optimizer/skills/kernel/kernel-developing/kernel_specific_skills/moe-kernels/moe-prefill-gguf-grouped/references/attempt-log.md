# Attempt log (each result names its base; harness m = 2548, B70, µs)

## Q4_K gate_up v1 ablations (base v1 1105)

| case | µs |
|---|---|
| no decode | 1010 |
| main DPAS → xor | 972 |
| no SLM x loads | 1076 |
| no min term | 1015 |
| no staging + barrier | 892 |
| barrier only removed | 958 |
| all off (DRAM stream) | 558 |
| DPAS only | 660 |
| one expert's weights (L3-resident) | 962 |

Savings add up almost linearly → not XMX-bound, not decode-bound; the per-thread in-order critical
path dominates. Method: `kernel_basic_skills/hw-profile-and-asm-analysis/references/ablation-ladder.md`.

## Q4_K / Q5_K gate_up: tried, no gain (base v1 unless noted)

- T = 64 tiles; 1 barrier per 2 blocks (SLM 72 KB → 1 WG/core); 128-GRF 8+8-row variant (1378);
  32-thread WG; raw / scale register prefetch; SLM A-load pipelining (spills); 1 KB SLM loads;
  min-code reuse (spills).
- OPT bits on the tuned base: loop specialised on ng, scale words decoded once (no gain); sp loop
  not unrolled (worse).
- `lsc_prefetch_2d` compiles to a 2D block load into null **with an SBID token**; token reuse waits
  for DRAM → L1/L3 prefetch at chunk / block distance 1137–1218 (worse).
- v2, normal MMA orientation, x gathered from global, no SLM, T = 64: 1272–1295 (x gathers cost
  300, min term 215). A u64 strided view for the min A operand **miscompiled**; use 2D u32 column views.
- v3, 64-pair super-tile, 32-thread WG, 108 KB SLM, 1 WG/core: 1098 at 2548, 1524 at 4096 (v1
  1571); marginal 0.275 µs/token but intercept ~400.
- v3b, same at 2 WGs/core (16-thread WG per 256-row half, 60 KB SLM): bitwise OK, no spill,
  1155 / 839 / 1608 at m 2548 / 1274 / 4096 — slower everywhere.
- Prefetcher WGs (one extra WG per tile streams the expert's qs D tiles ahead): D = 12 / 36 / 72 →
  1100 / 1238 / 1296 vs 1019 (worse: slots + L3 thrash).
- **Conclusion**: amortising per-tile work (decode / scales / staging) over 2× more MMA does not
  help; the per-(pair × row) costs (acc rescale, min-term MMA + FMA) and the in-order per-thread
  critical path dominate. Open: ablate the rescale alone; 2-step register prefetch of qs (~16 GRF).

## IQ4_XS gate_up (base v1 tuned 1613–1619; ablation build 1666–1672)

| case | µs |
|---|---|
| table gather → ALU (index kept) | 1201 |
| no index extraction, no gather | 1028 |
| `acc += tp·dl` removed | 1625 (free) |
| x SLM A loads → constants | 1516 |
| every table gather issued twice | 2506 (+836: throughput-bound) |
| table in global / L1 (`lsc_gather`), one / both matrices | 2122 / 3369 |

Restructures, all bitwise equal to v1, none faster:
- v3: 64-pair super-tile, 8 gate + 8 up rows packed in one N = 16 B, WG 32, 97 KB SLM: 1646.
- v4: 64 tokens × 32 columns (2048-float acc): spills 7–10 KB (IGC hoists all first-half DPAS).
- v5: 12-bit-index table (4096 × 8 B), 11 lanes per row per sub-block instead of 16: 1925; the same
  structure with the 8-bit table 1671 → the index ALU (+30%) and u64 lanes cost more than the
  fewer lanes save. (An earlier "same bytes, half lanes" ablation, −290 µs, was misleading: it
  also dead-coded half the index ALU.)
- Bank-private lookup tables: 1746–1850 (not bank-bound).
- Ideas left, untested: share decoded B across 2 tiles via SLM block stores / loads (est. ≤ 150 µs);
  a load-time repack of IQ4_XS (engine change, memory cost).

## Fused down + combine (base v1 down + combine; Q5_K 1145, Q6_K 1228)

- Best: ordinal 1 column slice: 1082 / 1187. Ordinal 2 / 4: act re-read 2–4×, more waits (worse).
- Ablations (Q5_K, ord 1): mainloop + ticket + v1 2D stores 808–817; no `fence(gpu)` 944 (not
  usable: ordering not guaranteed); waits ~60 (ord 1), ~120 (ord 2), ~235 (ord 4).
- Worse: serial per-pair scalar RMW 1321; transposed 8-wide `lsc_gather` RMW 1147 (instruction
  bloat); out-row L3 prefetch at thread start (no gain); hand-off chain without predecessor waits
  1291 (ticket) / 2460 (no ticket); persistent 64-WG grid with deferred release 1436; 128 WGs
  deadlock (not all resident at 256 GRF).
- Without tickets (plain group id): 2× slower.
- Fusing x prep into the KQ router: bit-exact but 106.8 vs 69.4 + 32.5 µs separate → dropped.
- Router variants: KQ with 32 or 16 experts per thread 84 / 104 (vs 60); IQ4 16 tok × 8 exp at
  256 GRF 250 and not bit-identical (FMA contraction); `grf<128>` props 218.
