# Fusion decisions with numbers (Qwen3.8 / Qwen4 decode, B70, 2026-10)

## Kept

| fusion | kernel result | E2E |
|---|---|---|
| Flash-HC DOWN→UP role-split kernel, DPAS, M4–8 | 39–62 → 36–37 µs (cold) | B8: TP4 INT4 25.93→23.00, TP8 INT4 23.95→21.39, TP8 FP8 22.48→19.75 ms |
| Qwen4 TP2 HC DOWN + ÷4 + SiLU, skip 12 padding rows (324 of 336) | 37.02 → 25.26 µs; HC chain 86.86 → 67.85 µs | — |
| GDN QKVZ + BA projections in one launch, small projection's WGs first (no tail) | 84.13 → 74.43 µs | — |
| Qwen4 H5120 HC grouped norm + combine+norm + gate-mix | HC chain 172.18 → 117.01 µs | TPOT 51.30 → 43.62 ms (−15%) |
| HC glue prefill capacity 4096 → 8192 rows (projection still M≤8) | large-M wrapper 6.7–8.8× | TP8 FP8 8K TTFT 3155 → 1737 ms, 32K 13865 → 7971 ms; TP4 INT4 8K 3592 → 2133 ms |
| Prefill large M (Qwen4-35B-A3B, 1 card, ESIMD): HC up GEMM + collapse in one DPAS kernel; combine_norm writes rms only | 587 → 247 µs; 596 → 436 µs (m = 2548) | 4K prefill 427 → 389 ms; details `hc-prefill-large-m.md` |

## Rejected (kernel faster, E2E flat or worse)

| fusion | kernel | E2E / why |
|---|---|---|
| GDN deferred history advance | 15.91 → 13.33 µs | 10.986 → 10.943 ms (0.39%) |
| GDN deferred conv shift into a separate small kernel | device 32.79 → 29.06 µs | host submit 17.48 → 20.62 µs, no gain |
| HC + MoE single kernel | 66.80 vs 65.82 µs unfused | 11.013 → 11.042 ms |
| peer all-reduce + norm | 20.52 vs 16.16 µs | lost |
| Prefill HC down + act fused (ESIMD v3) | 163.7 vs 177 + 3 µs | ≈ 1.3 ms / 4K, below the 3 ms bar → not wired (`hc-prefill-large-m.md`) |
| DOWN chunks sent early to peers | 47.53 vs 40.64 µs | lost |
| HC 3-stage fusion vs unfused DPAS kernels | only 0.8–2.4% | gain was the DPAS switch, not fusion |

Rule: cross-WG or cross-GPU synchronization inside the fused kernel, plus loss of per-stage launch
configuration, can cost more than the launches saved. Gate fusions on a ≥2% E2E improvement measured
in the same process with only the capability switch flipped.
