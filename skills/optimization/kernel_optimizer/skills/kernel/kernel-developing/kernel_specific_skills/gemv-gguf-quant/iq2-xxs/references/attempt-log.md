# IQ2_XXS — attempt log (good and bad), B70, 2600 MHz lock, N=K=4096

Times are median µs (lower is better); % = of 587.4 GB/s. Macro names refer to the assets.

## ESIMD — adopted (chronological)

| step | M=1 | M=8 | M=16 | note |
|---|---|---|---|---|
| v1 naive XVE fp32 | 59 (12.5%) | | | spills |
| v2 DPAS, weights as B, u8 table + byte→half | 16 (46%) | | | |
| fp16 grid table + ALU signs | 13.85 | | | no sign table |
| persistent KT=32 RB=8 + doubleGRF | 11.25 | | | |
| ring refill after compute | 10.94 | | | |
| d repacked `[N/16][K/256][16]` | 10.31 (71.7%) | | | |
| MB4=1 (64-wide integer dequant) | 10.1 | | | |
| LATE1 | 9.79 | 11.25 | 12.81 | big M>1 win |
| FMALAG, MASKARG, PFL2=1 uc/ca (M=16) | 9.69 | 11.15 | 12.81 | final |

## ESIMD — rejected

| idea | result |
|---|---|
| deeper register prefetch (PFD 2–3), PFL2 ≥ 2 | worse |
| RB=16 | collapses; KT=16 at M=16 spills; std GRF worse |
| fp16 sign table (VS=4 gather) | slower than ALU signs |
| TABG (table in global/L1), LSPLIT (SLM/L1 split) | worse |
| GRF `iselect` lookup | 1.5 lanes/clk/core vs 7.46 for SLM VS=4 |
| interleaved table copies (bank spreading) | no gain |
| TSCALE (64 KB pre-scaled table, no FMA) | worse |
| SCALEB (scale folded into B in fp16) | worse |
| parity folded into S | 6% slower (longer dep chain) |
| opaque masks at M=1, PAIR (32-lane pairing) | neutral |
| GPIPE (gathers issued groups ahead) | worse |
| MB4=2/4 (multi-group wide), MB4=3 (paired gather + permuted A) | worse |
| RSPLIT (half-row reduction items) | worse |
| v5 row-stationary (thread = 16 rows × long K) | worse |
| ALOAD (reload A per chunk) | much worse |
| DLOAD2D (d via 2D load) | worse |
| IGC sinking/scheduling flags, vISA presched options | no effect |

## sycl-tla — adopted

| step | M=1 | M=8 | M=16 | note |
|---|---|---|---|---|
| port with custom Dpas::fma (B as UD), large GRF | ~10.9 | | ~15.3 | |
| local-only barrier (no ugm fence) | 10.42 (71%) | | | |
| A2D macro fix (constexpr #if trap) | | | 13.6 | |
| PFUC: L2 prefetch `.uc.ca` | | | 13.44 | CuTe's is `.ca.ca` |
| RBUNROLL=8 (full row-block unroll) | | 11.56 | 13.12 | |
| MBV=6 (vISA SIMD32 dequant, bfn.x6a) | | | 12.81 | = ESIMD |
| TABV=3 + AAFTER=1 (start-up fix, via grid) | 9.79 (75.5%) | | | round 2 |
| RROT=1 + MBV=6 + FMALAG=1 | | 11.15 (68.1%) | | round 2, = ESIMD |

## sycl-tla — rejected

| idea | M=1 | M=8 | note |
|---|---|---|---|
| MBV=6 at M=1 (before TABV) | 10.52 | | vs 10.42 |
| MBV=2 (vISA, no bfn) | 10.62 | | |
| MBV=3/4 staged gathers, MBV=5 sign table | worse / FAIL | | |
| MBV=7 (gathers 1–2 groups ahead in source order) | 10.42 / 10.94 | 11.88 | IGC re-schedules anyway |
| MBV=8 (whole block: all gathers, signs, then DPAS) | 10.62 | 12.60 | |
| REFG=0..3 (refill of rb+2 issued inside block rb) | 11.67..10.73 | | earlier = worse |
| NRING=3 | 10.62..11.35 | | |
| NOCHAIN (2 independent DPAS per group) | 10.21 (std GRF) | 11.77 | noise-level |
| std GRF (8 thr/EU capacity) KT/RB sweep | best 10.31 | | |
| KT=16 / RB=4 / RB=16 | 10.5 / 11.25 / 15+ | 12.08 (KT16) | |
| RBI (row blocks interleaved across WGs) | 10.73 | | contiguous per WG is better |
| SYNCB (loose per-block WG split-barrier sync) | 10.83 | | |
| RED4 (final reduction over all SGs + xor shuffles) | 10.42..10.73 | | slower even L2-resident |
| REDBL (vISA d32x16t uniform-address reduction) | 10.21 | 11.98..12.19 | correct, not faster |
| REDAT (SLM fp32 atomic-add reduction) | 13.65 | 18.65 | atomics are slow |
| RALL8 (128 KB unpadded REDALL, table overlaid) | | 11.98 | tail SLM-bound (~0.5 µs) |
| XBR (one block read for x at M=1) | 10.10..10.21 | | |
| TABV=1 (loads then stores, per-WI) | 10.10 | 11.77 | TABV=3 better at M=1 |
| TABV at M=8/16 (round-1 configs) | | 11.77..11.98 | M=16 13.54 — keep off there |
| SCALEB, SMUL, LATEG>0, LATE1=0, A2D=0, ALOAD, SGFENCE | worse / no effect | | |
| RTL=1..5 block-read reductions, RED2 two-stage, SBW | FAIL or slower / neutral | | |
| IGC flags (presched, CodeSinking, CodeScheduling, VISAOptions) | no effect | | NoSchedule = 2× slower |

## External reference point

llama.cpp-omni SYCL `MUL_MAT` iq2_xxs (m4096 n1 k14336) measured 2252 µs on this box —
an unoptimized path, not a meaningful baseline.
