# Optimization History: GLA/GDN Linear Attention Kernels on BMG

> This file records measurements and analysis from the BMG/Xe2 platform as worked-example evidence
> for the patterns in this skill's SKILL.md — the timings and GB/s numbers are example data, not
> targets. The resolved `skills/HW/<platform>/SKILL.md` is authoritative for other platforms.

## Decode (T=1) Optimization

### v1 → v2: Split phases + prefetch + L1 bypass
- **v1 problem**: Per-row load→compute→store serializes memory (potential alias prevents reorder)
- **v2 fix**: Group all loads → all compute → all stores. Add prefetch before token loads. Use `streaming` L1 for state reads.
- **Result**: 5-9% improvement across all batch sizes

### Measured performance (B=1, H=32, D=128)
```
         GLA v1          GLA v2          GDN v1          GDN v2
B=1:   10.2us 208GB/s  9.6us 221GB/s  11.3us 189GB/s  10.4us 205GB/s   <- launch overhead
B=4:   24.1us 353GB/s  22.9us 372GB/s  23.6us 361GB/s  21.9us 390GB/s
B=8:   46.4us 367GB/s  46.0us 370GB/s  44.0us 388GB/s  41.7us 409GB/s
B=16:  79.6us 428GB/s  77.4us 440GB/s  72.7us 469GB/s  68.0us 502GB/s  <- 96.5%!
```

### Cache hints for decode
- State read: `streaming / cached` (bypass L1 for state, use L2)
- State write: `streaming / write_back` (write-once, bypass L1)
- q, k loads: `cached / cached` (shared across 32 threads via L1)
- Output store: `streaming / write_back`
- Prefetch: `cached / cached` (populate L2 before loads)

---

## GLA Recurrent Optimization

### v1 (esimd_gla_fused_recurrent.cpp): Baseline
- `block_load` without cache hints, scatter prefetch, barrier in hot loop
- 4.24ms, 63.9 GB/s (12.3%)

### v2 Config A: lsc + block prefetch + no barrier
- `lsc_block_load` with explicit L1+L2 cache hints
- Block prefetch (`lsc_prefetch`) instead of scatter
- Removed unnecessary barrier
- FMA form: `s = s * exp_g + k_t * v_s` (1 vmul + 1 vFMA vs 3 ops)
- PREFETCH_DIST: 4→16
- **3.04ms, 88.5 GB/s (17.0%)**

### v3 (in esimd_gla_chunked.cpp): Best recurrent
- `exp2(g * LOG2E)` instead of `exp(g)` — saves ~3 instructions
- Running pointer increments (no t*stride multiply)
- Loop split at [0, T-DIST) + [T-DIST, T) — removes bounds check
- Per-thread v-prefetch (all threads; HW deduplicates)
- **2.97ms, 90.7 GB/s (16.5%)** — at hardware limit

### v4 (pipelined): Failed attempt
- Software-pipelined loads (preload t+1 into GRF)
- 8.48ms — `if` branch + GRF spill

### Failed recurrent attempts
| Approach | Time | Why it failed |
|----------|------|---------------|
| SLM mini-batch (32 steps, cooperative q/k/v preload) | 5.37ms | Barrier overhead (512 barriers for T=8192) |
| Software-pipelined loads (preload t+1 into GRF) | 8.48ms | `if` branch in hot loop + GRF spill |
| V=8, 16 threads (50% occupancy) | 3.29ms | Occupancy loss > latency hiding gain |
| V=16, 8 threads (25% occupancy) | 4.53ms | Same — occupancy is critical |
| -O3 vs -O2 | identical | No effect on IGC backend |

---

## GDN Recurrent

### Kernel: esimd_Gated_delta_net_ref.cpp
Tested configs (B=1, H=32, D=128):
```
32t, no prefetch (barrier every step)   — 100% occupancy, baseline
32t, DPT=4, CNT=4 (fence every 8)      — 100% occupancy, lighter sync
8t, DPT=1, CNT=4                       — 25% occupancy, max work/thread
```
Estimated: ~3.3-3.5ms at T=8192 (GLA's 2.97ms × 1.1-1.15 for extra kv_mem reduce)

---

## Chunked Decomposition Optimization

### Variant performance (B=1, H=32, D=128, T=8192)
```
Kernel                    T=8K      T=16K     GB/s    vs recurrent
─────────────────────────────────────────────────────────────────
v3 recurrent              2.97ms    5.99ms    90.7    1.00x (baseline)
v3 chunk C=16 DPAS QK^T  14.08ms   28.13ms   19.1    4.74x slower
v5 chunk C=64 DPAS all   15.52ms     —       17.3    5.23x slower
v4 chunk C=64 DPAS all   26.14ms   52.24ms   10.3    8.80x slower
v2 chunk C=16 SLM        16.54ms   32.99ms   16.3    5.57x slower
v2 chunk C=32 SLM        24.23ms   48.38ms   11.1    8.16x slower
v2 chunk C=64 SLM        39.64ms   79.17ms    6.8   13.35x slower
v1 chunk C=16 HBM        20.80ms     —       12.9    7.00x slower
v1 chunk C=32 HBM        30.58ms     —        8.8   10.30x slower
```

### v4 Phase breakdown (T=8192, C=64)
```
Phase 1 (preload+barriers): 3.68ms (14.0%)
Phase 2 (QK^T DPAS):        0.11ms (0.4%)
Phase 3 (cross DPAS):        0.03ms (0.1%)
Phase 4 (intra score×V):    21.48ms (81.5%)  ← HOTSPOT
Phase 5 (state update):      1.04ms (3.9%)
```

### Score×V DPAS (v5): Fixed Phase 4 hotspot
- Applied SDP skill's pattern: score[64,64] @ V[64,128] via DPAS
- Phase 4 reduced from 21.5ms to ~10.6ms
- **v5 = 15.52ms (1.70× faster than v4's 26.33ms)**

### Failed chunked attempts
| Approach | Result | Why it failed |
|----------|--------|---------------|
| V preload into simd<float, 256> | 90ms (3.4× regression) | Runtime-indexed select on large SIMD = indirect register access |
| Incremental decay with float[C] array | 29.6ms (12% regression) | Runtime-indexed array slower than native exp2() |
| C=64 (fewer chunks, more DPAS) | 26.1ms vs C=16 14.1ms | O(C²) intra loop dominates |

### 3-Kernel decomposition (Triton reference approach) — Analysis only
Estimated 1.5-2.0ms (vs recurrent 3.02ms) but 2.5× more traffic (643MB vs 258MB).
NOT implemented — modest speedup doesn't justify complexity. See `references/roofline-analysis.md`.

### Why chunked cannot beat recurrent at B=1
1. State update has same serial dependency
2. Intra-chunk adds O(C²) work
3. Barrier + SLM preload overhead per chunk
4. Even with perfect DPAS: state update alone ≥ recurrent
