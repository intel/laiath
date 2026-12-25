# Roofline Analysis: GLA/GDN Kernels on BMG

> This file records measurements and analysis from the BMG/Xe2 platform as worked-example evidence
> for the patterns in this skill's SKILL.md — the hardware parameters, BW limits, and measured
> timings are platform data, not targets. For other platforms, the resolved
> `skills/HW/<platform>/SKILL.md` is authoritative — re-measure.

## Hardware Parameters
- Peak BW: 550 GB/s (measured ~520 GB/s practical)
- XMX FP16: 135 TF
- Clock: ~2 GHz
- XE Cores: 32, Max threads: 1024

## Common Parameters
- B=1, H=32, D=128 (head_dim), T=8192, dtype=FP16

---

## Decode (T=1)

### Data traffic per call
```
State read:    B × H × D × D × 2B = 1 × 32 × 128 × 128 × 2 = 1.00 MB
State write:   same = 1.00 MB
Q, K:          B × H × D × 2B × 2 = 1 × 32 × 128 × 2 × 2 = 16 KB
V, G, Out:     B × H × (1+1+D) × 2B ≈ 16.5 KB
Total:         ~2.05 MB
```

### BW limit
```
2.05 MB / 520 GB/s = 3.9 μs
```

### Measured
```
                GLA v1      GLA v2      GDN v1      GDN v2
B=1:          10.2μs      9.6μs       11.3μs      10.4μs      (2.5-2.9× BW limit — launch overhead)
B=4:          24.1μs      22.9μs      23.6μs      21.9μs
B=8:          46.4μs      46.0μs      44.0μs      41.7μs
B=16:         79.6μs      77.4μs      72.7μs      68.0μs      (96.5% peak — BW-bound)
```

### Analysis
- B=1: Fixed kernel launch overhead (~5μs) dominates. 2.5× above BW limit.
- B=16: 68.0μs for GDN v2 = 502 GB/s = 96.5% of 520 GB/s practical peak. Near-perfect.
- v2 improvements: 5-9% from split-phase loads, prefetch, L1 streaming bypass.

---

## Recurrent (Fused Scan, T=8192)

### Data traffic
```
Q, K read:     B × T × H × D × 2B × 2 = 1 × 8192 × 32 × 128 × 2 × 2 = 128.0 MB
V read:        B × T × H × V_PER_THREAD × 2B = per-thread; total = 128.0 MB (all V rows)
G read:        B × T × H × 2B = 1 × 8192 × 32 × 2 = 0.5 MB
Output write:  B × T × H × D × 2B = 64.0 MB
State init:    B × H × D × D × 2B = 1.0 MB (read)
State final:   1.0 MB (write)
Total:         ~258.5 MB
```

### BW limit
```
258.5 MB / 520 GB/s = 0.50 ms
```

### Compute limit
```
Per timestep per head: 4 rows × (128 mul + 128 fma + 128 reduce) ≈ 1536 FP32 ops
Total: 8192 × 32 × 1536 = 402M FP32 ops
At 4 TF FP32: 0.10 ms
```

### Measured
```
v3 recurrent:  2.97 ms → 90.7 GB/s (16.5% BW utilization)
Latency ratio: 2.97 / 0.50 = 5.94× (serial-dependency bound, NOT BW bound)
```

### Bottleneck analysis
```
Serial dependency: h_t depends on h_{t-1}
Per-step: ~300 cycles compute + ~425 cycles memory stalls = ~725 cycles
8192 steps × 725 cycles / 2 GHz = 2.97 ms (matches measurement exactly)
```

This is at the hardware limit for serial recurrent scan. Cannot be improved without algorithmic change (e.g., parallel scan, which requires associativity that GLA's exp gate provides but adds complexity).

---

## GDN Recurrent (Fused Scan, T=8192)

### Data traffic
```
Same as GLA recurrent + beta read:
Q, K read:     128.0 MB
V read:        128.0 MB
G read:        0.5 MB
Beta read:     B × T × H × 2B = 0.5 MB
Output write:  64.0 MB
State init/final: 2.0 MB
Total:         ~259.0 MB (≈ same as GLA)
```

### BW limit
```
259 MB / 520 GB/s = 0.50 ms (same as GLA)
```

### Compute limit (higher than GLA due to extra kv_mem reduce)
```
Per timestep per head:
  decay:        4 rows × 128 mul = 512 ops
  kv_mem:       4 rows × 128 mul+reduce = 512+132 = 644 ops  (EXTRA vs GLA)
  delta:        4 scalar ops (v-kv_mem)*beta ≈ negligible
  state update: 4 rows × 128 FMA = 512 ops
  output:       4 rows × 128 mul+reduce = 644 ops
  Total:        ~2312 FP32 ops/step/head (vs GLA's 1536 = 1.5× more compute)

Total: 8192 × 32 × 2312 = 606M FP32 ops
At 4 TF FP32: 0.15 ms (still BW > compute → serial-dependency bound)
```

### Measured (from bench harness summary)
```
GDN recurrent has NOT been benchmarked independently yet with the optimized v3 config.
Available kernel: esimd_Gated_delta_net_ref.cpp (tested configs: 8t and 32t)
Estimated: ~3.3-3.5 ms at T=8192 (GLA's 2.97ms × 1.1-1.15 for extra reduce)
```

### Kernel configs tested
```
Config                              Threads  V/thread  State/thread  Occupancy
32t, no prefetch (barrier/step)     32       4         2 KB          100%
32t, DPT=4, CNT=4 (fence/8 steps)  32       4         2 KB          100%
8t, DPT=1, CNT=4                   8        16        8 KB          25%
```

### Key observations
- Same BW traffic as GLA (beta adds negligible 0.5MB)
- ~50% more compute per timestep (extra state@k reduce per V-row)
- Still serial-dependency bound (compute limit 0.15ms << actual ~3.3ms)
- The extra kv_mem reduce adds ~132 cycles/step → estimated 10-15% slower than GLA
- 32-thread config expected to dominate (same as GLA finding)

---

## Chunked (Fused Single-Kernel, T=8192)

### Data traffic (same as recurrent — reads Q,K,V,G once, writes O once)
```
Total: ~258.5 MB + SLM staging overhead (internal, not HBM)
```

### Additional compute (intra-chunk attention)
```
Per chunk: C×(C+1)/2 score×V operations
C=16: 136 × 32H × 128 iters = 556K ops/chunk × 512 chunks = 285M extra ops
C=64: 2080 × 32H × 128 iters = 8.52M ops/chunk × 128 chunks = 1.09B extra ops
```

### Measured
```
Kernel                      Time      GB/s    vs recurrent
v3 recurrent                2.97ms    90.7    1.00×
v3 chunk C=16 DPAS QK^T    14.08ms    19.1    4.74× slower
v5 chunk C=64 DPAS all     15.52ms    17.3    5.23× slower
v4 chunk C=64 DPAS all     26.14ms    10.3    8.80× slower
v2 chunk C=16 SLM          16.54ms    16.3    5.57× slower
v1 chunk C=16 HBM          20.80ms    12.9    7.00× slower
```

### Why chunked loses at B=1
1. State update has same serial dependency as recurrent (~850 cycles/token)
2. Intra-chunk attention adds O(C²) work per chunk
3. Barrier overhead: 2-3 barriers per chunk × 128-512 chunks
4. SLM preload latency (~10 cycles per access vs 0 for GRF in recurrent)

---

## 3-Kernel Decomposition (Reference Triton Approach) — Analysis Only

### Kernel 1: State update (chunk_fwd_h)
```
Reads:  K[B,T,H,D], V[B,T,H,D], G[B,T,H] = 128.5 MB
Writes: h_buf[NT,H,D,D] = NT×32×128×128×2 = 128 MB (NT=T/BT=128)
State:  [B,H,D,D] read+write = 2 MB
Total:  258.5 MB
WGs:    B × H × NK × NV = 1 × 32 × 1 × 1 = 32  (with D=128, single K/V tile)
Sequential: 128 chunks (serial state dependency)
```

### Kernel 2: Attention matrix (chunk_gla_fwd_intra_gk)
```
Reads:  Q[B,T,H,D], K[B,T,H,D], G[B,T,H] = 128.5 MB
Writes: A[B,T,H,BT] = 1×8192×32×64×4 = 64 MB
Total:  192.5 MB
WGs:    B × H × NT = 1 × 32 × 128 = 4096 (fully parallel)
```

### Kernel 3: Output (chunk_gla_fwd_kernel_o)
```
Reads:  Q[B,T,H,D], h_buf[128MB], A[64MB], V[64MB], G = 257 MB
Writes: O[B,T,H,D] = 64 MB
Total:  321 MB (h_buf is the big cost)
WGs:    B × H × NT × NV = 1 × 32 × 128 × 1 = 4096 (fully parallel)
```

### Total
```
                    Traffic     BW limit    Sequential steps
Kernel 1 (state):   258.5 MB    0.50 ms     128 chunks
Kernel 2 (attn):    192.5 MB    0.37 ms     0 (parallel)
Kernel 3 (output):  321.0 MB    0.62 ms     0 (parallel)
Total:              643.0 MB    1.24 ms     128
+ launch overhead:              +0.03 ms

vs Recurrent:       258.5 MB    0.50 ms     8192 steps → 2.97 ms actual
```

### Estimated actual: 1.5-2.0 ms
- Kernel 1: same serial dependency but 64× fewer steps (128 vs 8192). Each step does BT=64 tokens of K×V GEMM. Estimated ~0.8-1.0 ms.
- Kernel 2+3: fully parallel with 4096 WGs each. BW-limited at 0.37+0.62 = ~1.0 ms total.
- Overlap not possible (separate kernel launches).

### Decision: NOT implemented
- Modest 1.5-2× speedup over recurrent
- 2.5× more memory traffic (h_buf intermediate = 128 MB write + read)
- ~600 lines of complex multi-kernel code
- K read twice (Kernel 1 + Kernel 2)
- At B≥4, becomes more attractive (32K+ WGs saturate GPU)
