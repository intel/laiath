# oneDNN BF16 GEMM Comparison, Untried Axes, and Platform Evidence

Extracted from `SKILL.md` for `esimd-fp16-gemm`.

## oneDNN BF16 GEMM comparison (PTL, 2026-08-26)

Same-shape/data benchmark (M=4096, N=17408, K=5120, bf16xbf16->bf16, warmup
20 + 200 iters, oneDNN 3.11.2 jit:gemm:any) on the Q4K-BF16 GEMM:

| Implementation | Time | TFLOPS | % roofline (50.86T) |
|---|---|---|---|
| oneDNN bf16xbf16 | **19.55 ms** | **37.4** | **73%** |
| ESIMD node 23 (SLM WS (32,64) doubleGRF) | 26.93 ms | 27.1 | 54% |
| torch baseline (dequant+matmul) | 74.26 ms | 9.8 | 19% |

oneDNN is 1.38x faster than the best ESIMD candidate on the same data.
Strategy dump via `ONEDNN_VERBOSE=5,debuginfo=5` (note: verbose goes to
**stdout**, not stderr): the selected kernel for this shape was

```
F gemm BBS T@4N@8N 64 40 at16+m64@48 am32+m32@56 aB wg 4x8 xaf st vav
    hi pt sr br sb64 bk0 sm sn grf256 sys kv afb     score: 2.4e9 (lowest)
```

Reading (oneDNN Xe GEMM convention): `F`=fp/bf16 family (INT4 uses `G`);
C-tile 64x40 per WG; A-tile 16 (+m64@48), B-tile 32 (+m32@56); workgroup
4x8 (32 threads); `grf256`=doubleGRF; `sb64`=K sub-block 64; `sys`=shared
system memory. ~270 candidates were scored and the lowest-score one chosen.
Gap analysis: oneDNN reaches 73% roofline with the same doubleGRF+large-tile
recipe this skill mandates — the remaining ESIMD gap is implementation
quality (pipelining/occupancy), not direction.

### Which oneDNN to reference (hw fallback discovery, 2026-08-26)

`kernel.db` HWTags: `'C'`=Gen12LP, `'E'`=XeHPG, `'F'`=XeHPC, `'G'`=Xe2,
`'H'`=Xe3, `'I'`=Xe3p. `kernel_selector.cpp` falls back H→G→F when the
native family has no matching entry. **oneDNN 3.11.2 has almost NO native
Xe3 gemm kernels** (v3.11.2: `'H'`=1 entry; main: `'H'`=3, `'I'`(Xe3p)=105).
On PTL the bf16 GEMM runs the XeHPC-family kernel (`F gemm BBS ...`), and
the U4 block-wise path runs an Xe2-family kernel (`G gemm FHS ...`) — which
is why U4 output is garbage on PTL (Xe2 kernel executing on Xe3), while bf16
(19.55 ms, 73% roofline) works.

**Reference decision for PTL Q4K/GEMM work:**
- **Main reference = the XeHPC-family bf16 kernel** (`F gemm BBS T@4N@8N
  64 40 at16+m64@48 am32+m32@56 aB wg 4x8 xaf st vav hi pt sr br sb64 bk0
  sm sn grf256 sys kv afb`) — the only oneDNN kernel measured efficient on
  PTL (73% roofline, correctness PASS).
- **Do NOT reference the Xe2-family U4 kernel** (`G gemm FHS ...`) — broken
  on PTL by the hw-fallback path itself.
- main-branch `'I'` (Xe3p) entries are directional hints only (different
  silicon); `'H'` has no bf16 entries at all — Intel has not tuned Xe3
  gemm yet, our ESIMD kernels are the only PTL-tuned ones.

**Six sub-skills index the concrete techniques** (load individually, not
all at once — they are independent single-variable experiments):

| Sub-skill | oneDNN token | Idea | Priority |
|---|---|---|---|
| `persistent-hilbert-walk` | `pt` `hi` | persistent WG + Hilbert tile walk (L2 weight reuse) | ⭐⭐⭐ |
| `prefetch-distance-sweep` | `@48`/`@56` | PF_DIST sweep 8..64 (campaign's untried PF-SWEEP axis) | ⭐⭐⭐ |
| `register-bank-avoidance` | `vav` | GRF bank-conflict avoidance for DPAS/accumulators | ⭐⭐⭐ |
| `split-barrier-pipelining` | `sb64` | fine-grained split barrier every 64 K (vs our 256) | ⭐⭐ |
| `stall-after-load` | `st` | explicit stall after loads to unblock DPAS issue | ⭐⭐ |
| `k-parallel-atomic-fma` | `kv` `afb` `xaf` | cross-WG K split + atomic C accumulation | ⭐ (low) |

## Untried observation points (PTL Q4K-BF16 campaign, 2026-08-26)

A 25-node design search on the Q4K-BF16 GEMM shape (M=4096, N=17408, K=5120,
Qwen3-32B MLP up-projection; winner: SLM weight-stationary (32,64) doubleGRF at
26.93 ms / ~27.1 TFLOPS / ~54% of the 50.86 TFLOPS XMX roofline). After 22
attempts across 7 pattern families, the search tree NEVER produced a design
touching these three axes — they remain open, unvalidated opportunities:

| Axis | Idea | Status |
|------|------|--------|
| **M-CUT** (dequant-duplication axis) | Cut workgroups along M instead of N: each M-slice re-dequantizes its own weight tiles. Increases total dequant work (O(M·N·K) vs O(N·K) for weight-stationary) but shrinks the per-WG N-footprint (SLM/L2 pressure) and could open more parallelism at extreme N. Whether M-cutting ever wins at any M/N ratio is unmeasured — the entire campaign cut only along N. | Never attempted |
| **PF-SWEEP** (prefetch distance sweep) | Explicit `lsc_prefetch_2d` with a PF_DIST sweep. On BMG every prefetch distance ≥ 1 lost 8–24% (compute-bound, XVE pressure); on PTL the K-slicing dimension was swept (k_slice 128 vs 256) but a true prefetch-distance axis was never tried. | Never attempted |
| **COOP-PF** (cooperative prefetch) | A few threads prefetch the next weight tile while the rest compute, sharing via barrier. Distinct from the SLM weight-stationary staging (which is demand-driven per-K-block). | Never attempted |

Treat all three as hypothesis generators for future campaigns on this shape
class, not as validated patterns — the SLM weight-stationary staging that won
the campaign remains the direction to build on.

## Platform-observed evidence (worked example on BMG/Xe2)

The numbers below were measured on one specific platform (BMG/Xe2) as evidence that the patterns above deliver real performance; they are example data, not targets. Per-platform peaks/SLM/L3 come from the resolved skills/HW/<platform>/SKILL.md — re-measure on any other platform.

### Frequency throttling (XVE pressure vs clock)

- BMG base clock was ~1.85 GHz under GEMM load (observed with VTune).
- Adding more parallel XVE or XMX work **increases power** → frequency drops. Minimizing XVE ops in the K-loop inner body is essential to maintain clock speed on BMG.
- Observed: 4% XVE ALU2 activity at peak; any increase hurts throughput disproportionately. (`fp16_gemm_noif.cpp` at ~40% XVE ALU2 ran 1.75 GHz vs 1.85 GHz for the optimized kernel.)

### Tile walk order conclusion

On BMG with a 4096×4096 problem all 256 WGs run simultaneously (32 DSS × 8 EUs) — walk order has no effect. Walk-order optimizations only help when total WGs > GPU capacity so later WGs benefit from L2 warmup by earlier WGs. Measured sweep: LINEAR 117.95T (baseline), COL_SWIZZLE_2/4/8 −25%, Z_ORDER_2 −1.6%, Z_ORDER_4 −3.4%, Z_ORDER_8 −7.7%.

### Measured performance ladder (M=N=K=4096, FP16)

| Kernel | TFLOPS | % of 135T | Notes |
|--------|--------|-----------|-------|
| fp16_gemm_nopf | 117.10 | 86.7% | Payload CSE, no prefetch, baseline |
| fp16_gemm_nopf3 (induction vars) | 117.44 | 87.0% | +0.3% marginal gain |
| fp16_gemm_walk LINEAR | ~118.0 | 87.4% | Walk order sweep baseline |
| fp16_gemm_distpf PF_DIST=0 | 118.33 | 87.7% | Same as nopf effectively |
| fp16_gemm_2pay (2×payA+2×payB) | 113.79 | 84.3% | −2.8%: access pattern regression |
| fp16_gemm_distpf PF_DIST≥1 | <110 | <82% | Prefetch always hurts |
| fp16_gemm (original, bunched pf) | ~109 | 80.7% | Starting point |
| fp16_gemm_noif (descriptor rebuild) | 109.55 | 81.1% | Pre-optimization baseline, ~40% XVE ALU2 |
| K_STEP=64+ | ~110 | 81.5% | EU scheduler window issue |
| L1UC cache hint | ~44 | 32.6% | Catastrophic — never use |
| COL_SWIZZLE walk order | ~88 | 65.2% | GPU parallelism starvation |

### What works vs what doesn't (BMG evidence)

| Technique | Impact | Status |
|-----------|--------|--------|
| Payload CSE (single payA + payB) | +7.4% | ✅ Use always |
| No prefetch | +7.4% (vs original) | ✅ Use always |
| K_STEP=32 | Optimal | ✅ Keep |
| N_SUBS=2 double-buffer | Baseline | ✅ Keep |
| `cached/cached` for all loads | Baseline | ✅ Mandatory |
| doubleGRF enabled | Baseline | ✅ Mandatory |
| WG threads=32 | Optimal | ✅ Keep |
| Index increment (+=) | +0.3% marginal | ✅ Use |
| Any prefetch (PF_DIST≥1) | −8% to −24% | ✗ Compute-bound, adds XVE pressure |
| Z-order / COL_SWIZZLE walk | −2% to −25% | ✗ All WGs run concurrently on BMG |
| K_STEP > 32 | −6% | ✗ EU scheduler window exhaustion |
| L1UC cache hint | −63% | ✗ Kills L1 hit rate for streaming |
| 2×payA + 2×payB | −2.8% | ✗ Pattern change hurt > XVE savings |
| 4×payA + 4×payB | kernel crash | ✗ GRF spill → JIT load failure |

### Hardware numbers observed on BMG (for context only)

| Resource | Xe2 (BMG) value |
|----------|-----------------|
| XVE threads per EU | 8 |
| EU per DSS (sub-slice) | 8 |
| DSS per tile (BMG) | 32 |
| L1 | 256 KB per Xe core |
| L2 / L3 | 24 MB IP spec (~26 MB measured) |
| SLM | 160 KB per Xe core (max 128 KB per WG) |
| Base clock under GEMM load | ~1.85 GHz |
| FP16 XMX peak | ~135 TFLOPS (nominal) |
| Observed best GEMM | ~118 TFLOPS (~87% of peak) |
| Practical ceiling | ~120 TFLOPS (estimated) |

These are the numbers the pattern rules above were validated against. For any other platform (e.g., Xe3-PTL), use the resolved `skills/HW/<platform>/SKILL.md` for peaks and cache sizes, and re-measure.
