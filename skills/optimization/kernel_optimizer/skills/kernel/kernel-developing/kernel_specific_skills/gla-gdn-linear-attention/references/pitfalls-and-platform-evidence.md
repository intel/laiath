# GLA & GDN Common Pitfalls and Platform-Observed Evidence

Extracted from `SKILL.md` for `gla-gdn-linear-attention`.

## Common Pitfalls
1. **SLM barriers in hot loops**: ~50-100 cycles each. 512 barriers for T=8192 = significant overhead.
2. **`if` in hot loops**: prevents IGC optimization. Use loop-split or branchless `merge()`.
3. **Reducing occupancy**: almost always worse. 100% occupancy (32t) beats 50% (16t) or 25% (8t).
4. **Software pipelining**: extra GRF pressure → spill → slower.
5. **`reduce<float>(simd<128>)`**: ~33 cycles. 4 per step = 132 cycles = ~45% of compute budget.
6. **Per-row load-compute-store**: serializes memory. Split into phases.
7. **L1 pollution**: use `streaming` for one-shot state reads.
8. **Decode B=1 launch overhead**: ~5μs fixed on BMG (measured — see evidence). B≥4 needed for BW-bound.
9. **Runtime-indexed large SIMD**: indirect register access = 3-5× slower.
10. **Array lookup vs `exp2()`**: GPU transcendental unit is faster than indirect memory.
11. **Chunked vs recurrent at B=1**: chunked adds O(C²) intra + barriers. Cannot win.
12. **Barriers in recurrent/decode**: NOT needed. Each thread owns disjoint state rows.
13. **3-kernel extra traffic**: h_buf intermediate = 128MB write+read. 2.5× more than recurrent. Only worth it at B≥4.

---

## Platform-observed evidence (worked example on BMG/Xe2)

The numbers below were measured on one specific platform (BMG/Xe2) as evidence that the patterns above deliver real performance; they are example data, not targets. Per-platform peaks/SLM/L3 come from the resolved skills/HW/<platform>/SKILL.md — re-measure on any other platform.

### Hardware parameters (BMG, from roofline analysis)

- Peak BW: 550 GB/s (measured ~520 GB/s practical); XMX FP16: 135 TF; Clock: ~2 GHz; XE cores: 32.
- SLM is 160 KB per Xe core on Xe2/BMG and 192 KB on Xe3-PTL, split among resident WGs (the chunked SLM sizing above assumes a 64 KB per-WG budget).

### Measured decode performance (B=1, H=32, D=128, T=1)

| | GLA v1 | GLA v2 | GDN v1 | GDN v2 |
|--|--------|--------|--------|--------|
| B=1: | 10.2μs 208GB/s | 9.6μs 221GB/s | 11.3μs 189GB/s | 10.4μs 205GB/s (launch overhead) |
| B=4: | 24.1μs 353GB/s | 22.9μs 372GB/s | 23.6μs 361GB/s | 21.9μs 390GB/s |
| B=8: | 46.4μs 367GB/s | 46.0μs 370GB/s | 44.0μs 388GB/s | 41.7μs 409GB/s |
| B=16: | 79.6μs 428GB/s | 77.4μs 440GB/s | 72.7μs 469GB/s | 68.0μs 502GB/s (96.5%) |

- B=1: fixed kernel launch overhead (~5μs) dominates — 2.5× above BW limit.
- B=16: GDN v2 68.0μs = 502 GB/s = **96.5% of 520 GB/s practical peak** — BW-bound.
- v2 improvements: 5-9% from split-phase loads, prefetch, L1 streaming bypass.

### Measured recurrent performance (T=8192)

| Kernel | Config | Time | GB/s | % Peak | Status |
|--------|--------|------|------|--------|--------|
| GLA recurrent v3 | 32t, V=4, DIST=16 | 2.97ms | 90.7 | 16.5% | **HW limit** (serial-dependency bound, 6.1× BW-limit) |
| GDN recurrent | 32t, V=4, fence/8 | ~3.3ms est | ~82 | ~15% | Estimated (1.1× GLA) |
| GLA decode v2 B=16 | 32t, V=4, split-phase | 77.4μs | 440 | 84.6% | Near-peak |
| GDN decode v2 B=16 | 32t, V=4, split-phase | 68.0μs | 502 | **96.5%** | At peak |
| GLA decode v2 B=1 | same | 9.6μs | 221 | 42.5% | Launch-overhead bound |
| Chunked v5 C=64 DPAS | 32t, Score×V DPAS | 15.52ms | 17.3 | 3.3% | 5.2× slower than recurrent |
| Chunked v3 C=16 DPAS | 32t, QK^T DPAS only | 14.08ms | 19.1 | 3.7% | Best chunked variant |

Recurrent is at the hardware limit for serial recurrent scan: per-step ~300 cycles compute + ~425 cycles memory stalls = ~725 cycles; 8192 steps × 725 / 2 GHz = 2.97ms (matches measurement exactly).

### Measured chunked variants (B=1, H=32, D=128, T=8192)

| Kernel | T=8K | T=16K | GB/s | vs recurrent |
|--------|------|-------|------|--------------|
| v3 recurrent | 2.97ms | 5.99ms | 90.7 | 1.00x (baseline) |
| v3 chunk C=16 DPAS QK^T | 14.08ms | 28.13ms | 19.1 | 4.74x slower |
| v5 chunk C=64 DPAS all | 15.52ms | — | 17.3 | 5.23x slower |
| v4 chunk C=64 DPAS all | 26.14ms | 52.24ms | 10.3 | 8.80x slower |
| v2 chunk C=16 SLM | 16.54ms | 32.99ms | 16.3 | 5.57x slower |
| v2 chunk C=32 SLM | 24.23ms | 48.38ms | 11.1 | 8.16x slower |
| v2 chunk C=64 SLM | 39.64ms | 79.17ms | 6.8 | 13.35x slower |
| v1 chunk C=16 HBM | 20.80ms | — | 12.9 | 7.00x slower |
| v1 chunk C=32 HBM | 30.58ms | — | 8.8 | 10.30x slower |

Failed recurrent/chunked experiments: SLM mini-batch (512 barriers) 5.37ms; software-pipelined loads 8.48ms (`if` branch + GRF spill); V=8/16t 3.29ms; V=16/8t 4.53ms; runtime-indexed `simd<float,256>` 90ms (3.4× regression); incremental decay float[C] array 29.6ms.

### Xe2 hardware finding: scalar sub-dword gather/scatter is catastrophically slow in a serial recurrence

Scalar sub-dword (2-byte, e.g. `u16`/bf16-as-u16) gather/scatter inside a
per-token serial GDN recurrence loop measured a **3.27x kernel slowdown** vs.
the f32 equivalent on Xe2. **Fix** (in the main body above): batch the whole
per-thread state vector into one coalesced `block_load`/`block_store` and do
f32↔bf16 packing by hand with RNE conversion. Measured result: 2.35x speedup,
narrowing the bf16-vs-f32 ratio from 3.27x down to 1.38x.

### Prefetch negative result (Battlemage B390)

`xmem::lsc_prefetch` of GDN state rows ahead of the main load measured **6%
slower** on Xe2 (Battlemage B390) because the prefetch caused cache pollution —
evicting the main state loads from cache before they were used. State-row
prefetching must be a per-device-swept, flag-gated tunable, not a blanket win.

### 3-kernel decomposition (Triton reference approach) — analysis on BMG

Traffic 643.0 MB vs recurrent 258.5 MB (h_buf intermediate = 128 MB write+read, 2.5× more), BW limit 1.24 ms + 0.03 ms launch overhead vs 0.50 ms; estimated actual 1.5-2.0 ms vs 2.97 ms recurrent. NOT implemented — modest 1.5-2× speedup doesn't justify 2.5× more traffic and ~600 lines of complex code. At B≥4 it becomes more attractive (32K+ WGs saturate the GPU).
