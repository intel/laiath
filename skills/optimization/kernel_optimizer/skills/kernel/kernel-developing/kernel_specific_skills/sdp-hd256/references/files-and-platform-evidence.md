# HD=256 SDP — Key/Backup Files and Platform-Observed Evidence

Extracted from `SKILL.md` for `sdp-hd256`.

## Key Files

| File | Purpose |
|------|---------|
| `rev256_onednn_v2_s_scatter.h` | Current best HD=256 kernel (88 TFLOPS on BMG, s_scatter) |
| `test_rev256_onednn_v2.cpp` | Full test harness (correctness + perf benchmark) |
| `rev256_onednn_v2_83tflops_mad_fusion.cpp` | Mini benchmark (perf only, baseline comparison) |
| `flash.attn.b.mha256.fp16.opt.h` | HD=256 baseline kernel for perf comparison |
| `do_build_full.ps1` | PowerShell build script (full test) |
| `do_build.ps1` | PowerShell build script (mini/perf only) |
| `do_isa_new.ps1` | PowerShell ISA dump + disassemble script |
| `analysis/onednn_vs_ours_analysis.md` | Detailed architecture comparison with oneDNN |
| `analysis/kernel_redesign_plan.md` | WG redesign plan (8×4 = 32 threads) |
| `analysis/oneDNN_16kx16k.csv` | oneDNN ISA dump for reference |

---

## Backup Files

| Backup | TFLOPS (BMG) | Description |
|--------|--------------|-------------|
| `rev256_onednn_v2_vnni_64tflops.h` | 64 | Initial VNNI approach |
| `rev256_onednn_v2_xprefetch_68tflops.h` | 68 | Extended prefetch experiment |
| `rev256_onednn_v2_deferred_comp_70tflops.h` | 70 | Deferred compensation baseline |
| `rev256_onednn_v2_70tflops_best.h` | 70 | Cross-phase prefetch optimized |
| `rev256_onednn_v2_71tflops_nbarrier.h` | 71 | Named barriers |
| `rev256_onednn_v2_72tflops_best.h` | 72 | Best pre-transpose-opt config |
| `rev256_onednn_v2_72tflops_s_preload.h` | 72 | S-preload experiment |
| `rev256_onednn_v2_82tflops_fp16_transpose.h` | 82 | F32→FP16 before transpose (breakthrough) |
| `rev256_onednn_v2_83tflops_simd_inv.h` | 82.5 | SIMD16 reciprocal |
| `rev256_onednn_v2_83tflops_mad_fusion.h` | 82.7 | mad fusion |
| `rev256_onednn_v2_84tflops_pipelined_qk.h` | 84 | 32-thread WG, pipelined K loads, split barrier B |
| **`rev256_onednn_v2_88tflops_s_scatter.h`** | **88** | **lsc_slm_scatter S transpose elimination (current best)** |
| `rev256_onednn_v2_double_buffer.h` | 83.8 | Double-buffered S cross-iteration pipeline (reverted) |

---

## Platform-observed evidence (worked example on BMG/Xe2)

The numbers below were measured on one specific platform (BMG/Xe2) as evidence that the patterns above deliver real performance; they are example data, not targets. Per-platform peaks/SLM/L3 come from the resolved skills/HW/<platform>/SKILL.md — re-measure on any other platform.

### Performance ladder (16Kx16K, 32Q/2KV heads, HD=256, on BMG)

| Version | TFLOPS | Roofline% | Technique | Useful? |
|---------|--------|-----------|-----------|---------|
| vnni | 64 | 47% | VNNI-based QK approach | NO — slower than reversed DPAS |
| xprefetch | 68 | 50% | Extended prefetch hints | NO — marginal gain, added complexity |
| deferred_comp_70 | 70 | 52% | Deferred compensation, cross-phase prefetch | YES — foundation for all later work |
| nbarrier_71 | 71 | 53% | Named barriers instead of regular barriers | YES — small but free gain |
| best_72 | 72 | 53% | Optimal baseline configuration | YES — stable reference point |
| s_preload_72 | 72 | 53% | S-preload in VS phase | NEUTRAL — same perf, more code complexity |
| **fp16_transpose_82** | **82** | **61%** | Separate F32→FP16 from strided gather | **YES** — major breakthrough (+14%) |
| simd_inv_83 | 82.5 | 61% | SIMD16 reciprocal instead of scalar div | YES — small gain |
| mad_fusion_83 | 82.7 | 61% | fp32_sum mad fusion (mul+add → mad) | YES — incremental gain |
| pipelined_qk_84 | 84 | 62% | 32-thread WG (8×4), pipelined K loads, split barrier B | YES — previous best |
| **s_scatter_88** | **88** | **65%** | Eliminate S register transpose via lsc_slm_scatter<u32,2> | **YES** — current best |
| s_gather (reverted) | 73 | 54% | block_store + lsc_slm_gather<u32,4> read | **NO** — gather reads too expensive (-12.9 TFLOPS) |
| SLM scatter NElts=1 (reverted) | 69 | 51% | Replace transpose with 64 SLM scatter D16 ops | **NO** — major regression, scatter BW too low |
| VNNI interleave (reverted) | 82.7 | 61% | Stride-2 interleave + 8×8 uint32 transpose | **NO** — neutral, compiler generated more movs |
| Early V loads (reverted) | 82.7 | 61% | V loads before S transpose | **NO** — increased register live range hurt scheduling |
| Double-buffered S (reverted) | 83.8 | 62% | Cross-iteration pipeline with 2 S buffers | **NO** — neutral, barrier_A already syncs S writes |
| S_VNNI + transposed acc (abandoned) | — | — | Eliminate S transpose via DPAS operand swap | **NO** — hw constraints: fp16 transpose max width=4, store height max=8 |

88 TFLOPS = 64.9% of the 135 TFLOPS BMG Xe2 XMX fp16 peak. Time ladder: Baseline (opt) 178.973ms → v2 s_scatter ~100.7ms; oneDNN reference ~97ms (est, 90+ TFLOPS).

### Xe2 hardware/compiler observations

- **fp16 transpose limits (Xe2)**: `lsc_load_2d` fp16 transpose max width=4 (need 2 loads per 8D tile → 8 loads/kv_blk vs 2); `lsc_store_2d` fp16 max height=8 (can't do height=16 for transposed output store). These hardware/ESIMD API constraints killed the S_VNNI + transposed-accumulator approach.
- **Named barriers**: slightly lower overhead than generic barriers on Xe2 (71 vs 70.4 TFLOPS, +0.6T).
- **BMG's `mad` instruction**: 2× XVE throughput vs separate mul+add (mad_fusion_83: +0.2T).
- **Xe2 compiler decomposes `select<8,8>()`** stride-8 uint32 gather into `mov(4|M0)`, producing even more movs (VNNI interleave transpose — neutral/reverted).
- **Register transpose cost**: ~270 `mov (4|M0)` instructions before s_scatter; ISA evidence: softmax-section movs dropped from ~180 to ~120 with fp16_transpose, total movs between QK and VS ~566.
- **S register transpose was ~20% of kernel time** (the #1 overhead source) before elimination.

### ISA comparison: ours vs oneDNN (BMG dumps)

| Metric | Ours | oneDNN | Gap |
|--------|------|--------|-----|
| DPAS/iter | 128 | 144 | -11% |
| Max consecutive DPAS | 2 | 8 | 4× |
| Softmax movs | ~120 (4-wide) | ~74 (16-wide) | ~2.6× |
| Threads/WG | 16 (pre-84T) | 32 | 2× |
| TFLOPS | 82.7 (pre-84T) | 90+ | ~10% |

Remaining gap vs oneDNN: (1) DPAS density — oneDNN achieves 4 consecutive QK DPAS and 8 consecutive VS DPAS with `{Atomic}` tags, ours 2 consecutive with intervening sends/movs; (2) V from global — oneDNN loads V via 2D block load from global, ours loads V cooperatively to SLM first; (3) S transpose is now solved — gap narrowed from ~6 to ~3 TFLOPS vs oneDNN.

### VTune analysis (BMG, all 13 versions)

`references/vtune-analysis.md` contains the full VTune GPU hotspot analysis: XMX utilization rose from 25.6% (baseline) to 31.9% (s_scatter); Active% ~49-59%; SBID stalls dominate (21-25%) in the final versions; barrier stalls dropped from 38.4% to ~4% after the 32-thread WG redesign; L3 read bandwidth jumped 285→~900 GB/s with prefetch. Key insight: the final s_scatter version shows LOWER Active% (49.0) but HIGHER TFLOPS (87.9) — stall-profile quality matters more than raw activity. Remaining ~35% to roofline is dominated by the XMX utilization ceiling (~32% of cycles), not by memory.
