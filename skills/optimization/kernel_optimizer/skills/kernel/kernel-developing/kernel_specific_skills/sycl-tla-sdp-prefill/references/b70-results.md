# sycl-tla SDP prefill: B70 results and tuning log

Box: B70 (`8086:E223`, 32 Xe), Linux, driver 25.44.36015.5 / IGC 2.22.2, oneAPI 2026.1,
torch 2.15.0.dev+xpu, GPU 0 (card0), unlocked clock (every run PL2-limited at the 230 W cap).
Harness: `assets/bench_sdp_prefill.py` (XPU events, 2 alternating buffers, 15 samples, or 8 at
L>100K). ESIMD numbers come from `tools/esimd_fa_probe/test_{bf16io,rev256}_h3_shape.cpp`
(sycl event profiling). sysfs `act_freq`, `throttle/reasons` and hwmon energy were sampled
every ~0.1 s over each kernel's timed window.

Cell format: `median ms / TOPS / act_freq MHz / clock-normalized roofline%`, where
normalized% = TOPS / (65.536 TFLOPS/GHz × act_freq). Causal TOPS count useful work only,
4·H·D·L(L+1)/2. Shape: BF16 (ESIMD D256 = fp16), B=1, H=7:7, contiguous BLHD.
"omni CUTE" = this skill's kernel (D128 = omni production config with causal switched on;
D256 = `256/32SG/KV32/V64/K32/stages1`).

#### D128 non-causal

| Kernel | L=38208 ms / TOPS / MHz / **norm%** | L=63699 ms / TOPS / MHz / **norm%** | L=109568 ms / TOPS / MHz / **norm%** |
|---|---:|---:|---:|
| ESIMD | 44.7 / 117.2 / 2100 / **85.1%** | 123.4 / 117.8 / 2100 / **85.6%** | 360.7 / 119.3 / 2083 / **87.4%** |
| omni CUTE | 47.6 / 109.9 / 2033 / **82.5%** | 133.9 / 108.6 / 1983 / **83.6%** | 400.7 / 107.4 / 1933 / **84.8%** |
| vllm-xpu-kernels | 62.0 / 84.4 / 2250 / **57.3%** | 170.1 / 85.5 / 2183 / **59.7%** | 516.7 / 83.3 / 2117 / **60.0%** |
| torch SDPA (oneDNN micro_sdpa) | 64.1 / 81.6 / 2300 / **54.1%** | 184.9 / 78.7 / 2300 / **52.2%** | 537.6 / 80.0 / 2317 / **52.7%** |
| sycl-tla example | 234.3 / 22.3 / 2783 / **12.2%** | 675.6 / 21.5 / 2783 / **11.8%** | 2067.2 / 20.8 / 2783 / **11.4%** |

#### D128 causal

| Kernel | L=38208 ms / TOPS / MHz / **norm%** | L=63699 ms / TOPS / MHz / **norm%** | L=109568 ms / TOPS / MHz / **norm%** |
|---|---:|---:|---:|
| ESIMD | 23.1 / 113.5 / 2133 / **81.2%** | 65.1 / 111.8 / 2050 / **83.2%** | 198.5 / 108.4 / 1967 / **84.1%** |
| omni CUTE | 26.8 / 97.5 / 2233 / **66.6%** | 75.6 / 96.1 / 2100 / **69.8%** | 233.5 / 92.1 / 1983 / **70.9%** |
| vllm-xpu-kernels | 37.5 / 69.7 / 2433 / **43.7%** | 104.3 / 69.7 / 2317 / **45.9%** | 317.6 / 67.7 / 2217 / **46.6%** |
| torch SDPA (oneDNN micro_sdpa) | 33.0 / 79.3 / 2367 / **51.1%** | 94.1 / 77.2 / 2250 / **52.4%** | 277.1 / 77.6 / 2217 / **53.4%** |
| sycl-tla example | 32.0 / 81.9 / 2517 / **49.6%** | 91.2 / 79.7 / 2500 / **48.7%** | 266.5 / 80.7 / 2483 / **49.6%** |

#### D256 non-causal

| Kernel | L=38208 ms / TOPS / MHz / **norm%** | L=63699 ms / TOPS / MHz / **norm%** | L=109568 ms / TOPS / MHz / **norm%** |
|---|---:|---:|---:|
| ESIMD (fp16) | 123.1 / 85.0 / 2000 / **64.8%** | 335.7 / 86.7 / 2000 / **66.1%** | 1000.2 / 86.0 / 2000 / **65.6%** |
| omni CUTE (new D256 cfg) | 139.8 / 74.8 / 2267 / **50.4%** | 388.7 / 74.8 / 2267 / **50.4%** | 1152.3 / 74.7 / 2233 / **51.0%** |
| vllm-xpu-kernels | 165.4 / 63.3 / 2300 / **42.0%** | 455.2 / 63.9 / 2267 / **43.0%** | 1359.2 / 63.3 / 2250 / **42.9%** |
| torch SDPA (oneDNN micro_sdpa) | 120.0 / 87.2 / 2267 / **58.7%** | 332.4 / 87.5 / 2233 / **59.8%** | 977.3 / 88.1 / 2233 / **60.2%** |
| sycl-tla example [VERIFY FAIL] | 743.0 / 14.1 / 2800 / **7.7%** | 2274.8 / 12.8 / 2800 / **7.0%** | 7043.6 / 12.2 / 2800 / **6.7%** |

#### D256 causal

| Kernel | L=38208 ms / TOPS / MHz / **norm%** | L=63699 ms / TOPS / MHz / **norm%** | L=109568 ms / TOPS / MHz / **norm%** |
|---|---:|---:|---:|
| ESIMD (fp16) | 63.4 / 82.6 / 2000 / **63.0%** | 177.9 / 81.8 / 1983 / **62.9%** | 520.3 / 82.7 / 1983 / **63.6%** |
| omni CUTE (new D256 cfg) | 73.6 / 71.1 / 2283 / **47.5%** | 204.9 / 71.0 / 2217 / **48.8%** | 601.3 / 71.6 / 2183 / **50.0%** |
| vllm-xpu-kernels | 87.7 / 59.7 / 2300 / **39.6%** | 240.4 / 60.5 / 2267 / **40.7%** | 702.2 / 61.3 / 2233 / **41.9%** |
| torch SDPA (oneDNN micro_sdpa) | 61.2 / 85.5 / 2200 / **59.3%** | 173.5 / 83.8 / 2150 / **59.5%** | 507.8 / 84.7 / 2150 / **60.1%** |
| sycl-tla example | 269.6 / 19.4 / 2633 / **11.2%** | 805.0 / 18.1 / 2683 / **10.3%** | 2669.6 / 16.1 / 2717 / **9.1%** |

Notes:
- torch SDPA dispatches to oneDNN `micro_sdpa` for both causal and non-causal at Lq==Lkv
  (profiler-verified).
- The sycl-tla example 06 D256 non-causal (upstream build, no remainder-mask patch) fails
  `--verify` at unaligned L=4000, so its D256 non-causal numbers are invalid. Its non-causal
  builds spill 4-12 KB/thread.
- Correctness: non-causal max_abs 6e-5 to 1e-4 vs fp32. Causal 7e-3 to 9e-3 on rows 1-2
  (bf16 P rounding on 2-3-key rows), identical across omni/vllm/torch SDPA on the same rows.

## D256 config sweep (non-causal, L=63699)

| Q tile / SGs / KV / V / MMA-K / stages | rows/SG | spill | ms |
|---|---:|---|---:|
| 256/16/32/32/32/2 (D128 layout) | 16 | 15.6 KB | 2853.8 |
| 128/16/32/32/32/2 | 8 | 0 | 485.9 |
| 128/16/64/32/32/2 | 8 | 0 | 568.7 |
| 256/32/32/32/32/2 | 8 | 0 | 454.6 |
| 256/32/32/32/64/2 | 8 | 64 B | 431.3 |
| 256/32/32/32/32/1 | 8 | 0 | 401.6 |
| 256/32/32/64/32/2 | 8 | 0 | 395.5 |
| **256/32/32/64/32/1** | 8 | 0 | **387.2** |
| 256/32/32/128/32/1 or 2 | 8 | 8.4 KB | 1833 to 1927 |

## Causal log (D128, L=63699 unless noted)

| Variant | ms | Verdict |
|---|---:|---|
| omni default order | 75.6 to 75.8 | chosen |
| LPT heaviest-first, grid (V,H,Q-reversed) | 76.0 (L=109568: 237.5 vs 231.7) | neutral per clock |
| fold (long N-1-i then short i per WG) | 84.5 | worse |
| Q512/SG32 stages 1 / 2 | 78.2 / 76.7 | neutral; non-causal regresses to 143 / 140 |
| Q128/SG8 | 115.6 | much worse (half the K/V reuse) |
| WG-uniform causal bound | 76.3 | neutral |
| diagnostic: non-causal with head-interleaved order | 159.2 (vs 133.9) | K/V cache sharing between concurrent same-head WGs is worth ~15% |

## Round 2 (2026-09-23): causal and D256 tuning, fp32 only

Per-clock A/B numbers were taken at `lock_freq.sh 1800` (below the 230 W cap; `act_freq` holds
1800 with `throttle=none`, 155 W). Peak there is 117.96 TFLOPS. L=63699, H=7, BF16, fp32
accumulation unless marked.

### Diagnosing the causal penalty (D128)

| Run @1800 | ms | % | Reading |
|---|---:|---:|---|
| non-causal L=63699 | 146.8 | 84.0 | reference |
| non-causal Lq=63699, Lkv=31850 (same FLOPs/tiles as causal, equal lengths) | 73.6 | 83.8 | work shape itself is fine |
| causal (omni + rev order) | 85.7 | 72.0 | −12 pts |
| timing-only: non-causal codegen, triangular WG-uniform bounds ("fake-tri") | 78.0 | 79.1 | tile-length variability ≈ −5 pts |
| timing-only: causal codegen, full-length loop | 155.8 (2× work) | 78.6 | causal instantiation codegen ≈ −5..7 pts |
| causal at H=112, L=8192 (4 MB K+V per head, cache-resident) | — | 68.3 vs 82.4 half-KV | not DRAM / cache capacity |
| non-causal with per-WG rotated KV start (%-based) | 169.8 | 72.1 | but rotation code alone (offset 0) = 76.8: loop is issue-bound |
| no per-iteration WG barrier | 264.5 / 94.7 (causal) | 46.6 / 65.1 | SG lockstep = L1 sharing of K/V is essential |
| ISA diff causal vs non-causal hot loop | — | — | identical block instruction counts (softmax 266/268, GEMM1 91/93, GEMM2 169/169); mask code sits behind a last-block branch |

### D128 causal steps (per-clock @1800)

| Build | causal % | non-causal % |
|---|---:|---:|
| rev order (`X_CAUSAL_ORDER=1`) | 72.0 | 84.0 |
| + `X_D_UNROLL` | 76.5 | 82.7 |
| + stages 1 | 79.1 | — |
| + MMA_K 16 | 79.4 | 79.1 |
| + WG-uniform (unlocked: 81.0% @ L=63699, 81.9% @ L=109568) | ~81 | — |
| rejected: peel last block | 70.3 | 77.1 |
| rejected: cache whole Q tile | spill 14 KB | |
| rejected: unroll K-prefetch loops (bound 1/2/4/8) | 77.4-78.7 | |
| rejected: KV16 / V64 / MMA_K64 | 57.4 / 71.2 / 37.9 (spills) | |
| rejected: Q512/32 SG + D-unroll | 76.8 | |
| rejected: stages 3 | 74.0 | |

### D256 (fp32)

| Build @1800 | non-causal % | causal % |
|---|---:|---:|
| 256/32SG/KV32/V64/K32/stages1 (8 rows/SG) | 50.6 | 49.3 |
| + D-unroll + rev order + WG-uniform (shipped, unlocked) | 50.6 | 52.9 |
| V/O split over 2 launches (qk=256, vo=128, 16 rows/SG, S recomputed) | 36-43 | 35-41 |
| D-unroll, 8 rows/SG | 48.5 | 49.3 |

### fp16 PV accumulation (REJECTED: precision)

| Build @1800 | non-causal % | causal % |
|---|---:|---:|
| D128 fp16-O, stages 1 | 82.5 | 80.7 |
| D256 fp16-O, Q512/32 SG, 16 rows/SG | 72.1 | 65.6-66.1 |

Stress test at L=63699 vs fp32 reference (max_abs): fp32 build: flat Q=0, V=100 → 1.2e-3;
V~N(3,1) → 7.8e-3. fp16-O build: `inf` (overflow), and with a sum-threshold overflow guard still
34.0 and 0.95 (increments below fp16 resolution). ESIMD bf16io (fp16 accumulation) on the same
input returns `inf`.

## Round 3: D256 subgroup split (`X_SPLIT`), 2026-09-23

Method: oneDNN `micro_sdpa`'s D256 config was read from an IGC shader dump
(`IGC_ShaderDumpEnable=1`). The generated microkernel header gives kq sg tile 16x32, wg
128x128, 8x4 SGs; vs sg tile 32x32, wg 256x128; SLM 102912 B. ESIMD `rev256` has the same
structure. VTune `gpu-hotspots` (after `kernel.yama.ptrace_scope=0`, `dev.xe.observation_paranoid=0`)
at L=16384, H=7:

| kernel | ms | XMX active | SBID stall | Dist/Acc | barrier | L3 busy / read |
|---|---:|---:|---:|---:|---:|---:|
| old omni D256 G=8 draft (Q-SLM, per-lane addresses) | 32.0 | 25.5% | 40.0% | 17.2% | 4.5% | 90% / 782 GB/s |
| oneDNN micro_sdpa | 24.6 | 32.7% | 15.6% | 7.1% | 6.2% | 74% / 771 GB/s |
| ESIMD rev256 (fp16 PV) | 24.3 | 33.6% | 23.9% | 4.5% | 4.0% | 97% / 1160 GB/s |
| G=8 + uniform addresses (qsu7) | 29.6 | 27.6% | 32.6% | 10.7% | 6.3% | 90% / 816 GB/s |
| + cross-block pipeline, old prefetch (xu7) | 32.3 | 25.4% | 47.1% | 19.4% | 0.1% | 96% / 917 GB/s |

Hot-loop instruction mix per KV block (G=8 draft vs ESIMD). Both have 128 dpas; the draft has
~1640 other instructions against ESIMD's 860. The softmax phase alone was ~936: cross-lane row
reductions, per-dword SLM messages with 2 address ops each, and 2 de-interleave movs per P
register.

Ablations at 1800 MHz lock, L=63699 non-causal (G=8 draft, 507 ms): no P SLM reads 46.4%; no P
barrier 43.9%; no max exchange 45.2%; all three removed 32.2% (SGs drift out of L1 lockstep);
no Q reload at all (wrong result) 410.6 ms / 60.1%, which is what led to Q-in-SLM plus K/V
prefetch granularity.

Config sweep (1800 lock, L=63699 non-causal, each correct):

| config | spill | ms / % |
|---|---:|---:|
| G=2 Q256/KV32 (coordinate exchange) | 0 | 832.7 / 29.6 (scalar SLM) |
| G=2 Q256/KV32, fragment-order exchange | 0 | 789.1 / 31.2 |
| G=8 Q128/KV128/PV32 | 0 | 548.8 / 44.9 |
| G=8, MMA_K 16 | 0 | 592.3 / 41.6 |
| G=4 Q256/KV64/PV32 | 0 | 612.9 / 40.2 |
| G=4 Q256/KV128 | 1.4-3.2 KB | out of resources / slow |
| G=16 Q64/KV256 | 0 | 589.8 / 41.8 |
| G=8 final lock-step (Q-SLM, uniform addr, K/V fine prefetch) | 0 | 408.4 / 60.4 (causal 201.8 / 61.1) |
| + V prefetch 2 chunks ahead / PV chunk 64 / MMA_K 16 / K dist 2-4 | 0 | -0 to -8% |

Shipped (`X_SPLIT=8` + cross-block pipeline), unlocked, clock-normalized:
non-causal 118.9 / 330.8 / 982.9 ms = 60.1 / 61.0 / 60.7%;
causal 58.6 / 163.9 / 488.1 ms = 61.9 / 62.5 / 62.6%.
The stress suite (randn x{0.125,4}, zeros, flat V~N(3,1), flat V=100) is identical to the old
fp32 D256 build. D128 builds are unchanged (133.8 ms / 83.6%, causal 68.6 ms / 80.9%).
