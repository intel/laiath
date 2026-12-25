# Q5_K GEMV Optimization Journey

## Problem

Q5_K has a 5th-bit buffer (qh) that packs 1 bit per element, 8 per byte. Extracting
individual bits and adding them to the weight vector requires stride-8 scatter-add
across 32 GRF registers. This single operation dominated kernel time.

## Diagnostic Results (N=K=4096, BMG 550 GB/s)

| Test | Time | GB/s | Gap |
|------|------|------|-----|
| BW ceiling (load only) | 22.2 us | 569 | — |
| ql-only 4-bit (no qh) | 23.3 us | 541 | +1.1 us |
| Full Q5 (v1 stride-8) | 38.4 us | 327 | +15.1 us |

**The qh stride-8 scatter-add costs 15.1 us — 100% of the performance gap.**

## Approaches Tried (18 versions)

| Version | Approach | GB/s | Why it failed/worked |
|---------|----------|------|---------------------|
| v1 | float weight[512], stride-8 scatter | 327 | Baseline — stride-8 touches all 32 GRF |
| v2 | Pre-expanded qh (K bytes) | 586 | **Rejected**: inflates memory, fake BW |
| v3 | K-split=2 with SLM reduction | 284 | SLM barrier overhead > benefit |
| v4 | Per-sub-block scalar qh extraction | 92 | Scalar ops kill SIMD throughput |
| v5 | u8→u32→f32 conversion path | 298 | Extra conversion overhead |
| v6 | Split even/odd, stride-4 | 313 | Stride-4 not much better than stride-8 |
| v7 | Per-sub-block uint8 intermediate | 142 | Too many small SIMD ops |
| v8 | uint8 weight[512], stride-8 | 165 | u8 ALU generates bad ISA on Xe2 |
| v9 | Separate ql/qh dot products | 145 | Too many horizontal sums |
| v10 | VL=256 (half register pressure) | 296 | Doubles K iterations, less amortization |
| v14 | Pre-scaled activation, stride-8 read | 253 | Extra sums for min contribution |
| v15 | fp16 weight[512], stride-8 | 288 | fp16 scatter-add not efficient |
| v16a | Load VL=512, compute 2×256 | 324 | Split overhead ≈ stride savings |
| **v18** | **Pre-shuffled qh, stride-1 writes** | **529** | **Eliminated stride-8 entirely** |

## Key Insights

1. **doubleGRF hurts**: Standard 128 GRF mode (no -doubleGRF) gives 30%+ better
   performance due to higher occupancy. Only use doubleGRF when spilling occurs.

2. **Stride-N scatter cost scales with N**: stride-8 on 32 GRF is ~15x more expensive
   per element than stride-2 on 8 GRF. The cost is dominated by register file access
   patterns, not ALU.

3. **uint8/fp16 intermediates are slower**: Despite using fewer GRF, the conversion
   overhead and potentially inefficient ISA generation make them slower than float.

4. **Per-sub-block processing is slow**: Breaking the 512-wide operation into 16×32
   sub-blocks introduces too many scalar extractions and small horizontal sums.

5. **The monolithic pattern wins**: Build full weight_f[VL], dequant in-place per
   sub-block, then single VL-wide multiply + sum is optimal for v1 style.

6. **Pre-shuffle is the breakthrough**: Rearranging bits on the CPU (zero memory cost)
   transforms stride-8 scatter into stride-1 writes, eliminating the bottleneck entirely.
