# Intel GPU Kernel Optimization — Patterns, Case Study, Tuning Levers & Rig Rules

Extracted from [`../SKILL.md`](../SKILL.md) (Sections 8–10 and verification rig guardrails). Read alongside the roofline, occupancy, bottleneck, and profiler methodology in `SKILL.md`.

## Optimization Patterns

### 1. Load/Compute Separation
Issue all `block_load`s into register tiles first, then execute compute loops so hardware pipelines loads (+29% measured).

### 2. Cross-Phase Prefetch
During VS GEMM phase, issue `lsc_prefetch_2d` for the next QK iteration's K tile when `k + KV_CHUNK < kv_len`.

### 3. Pipelined K Loads
Load `k_next` for `d + 1` immediately before `xmx::dpas` on `k_tile[d]` so memory and XMX overlap.

### 4. Loop Unrolling
Add `#pragma unroll` to critical compile-time-bounded inner loops so loop-counter overhead does not dominate small tiles.

### 5. SIMD Width Selection
Use SIMD16 for reciprocals/reductions (`1.0f / sum`), SIMD32 for `mad` fusion (`fp32_sum * delta + local_sum`), and tile-matched `select<16, 1>` views for zero-cost slicing.

### 6. Deferred Compensation (Online Softmax)
Apply `a_tile[ii] *= delta` across all Q rows **before** entering the VS DPAS loop instead of interleaving inside the VS loop.

### 7. Type Conversion Before Data Movement
Convert `fp32 -> fp16` **before** register/SLM transpose so half the bytes move (+14% measured).

---

## Optimization Priority Checklist

1. **Eliminate register spill** — use `doubleGRF`, reduce tile sizes, reorder live ranges.
2. **Maximize DPAS density** — consecutive DPAS instructions, pipelined loads.
3. **Minimize data movement** — SLM transpose (`lsc_slm_scatter`), convert before shuffle.
4. **Optimize memory access** — `block_load` over `gather`, `lsc_load_2d`, prefetch.
5. **Reduce barrier count** — named barriers, split `arrive`/`wait`, drop redundant barriers.
6. **Fine-tune arithmetic** — SIMD reciprocal, `mad` fusion, vectorized `exp`.
7. **Tune tile sizes** — balance occupancy vs work/thread vs GRF budget.

---

## Case Study: SDP HD=256 Optimization Journey (BMG)

| Stage | TFLOPS | % Peak | Key Optimization |
|-------|--------|--------|-----------------|
| Baseline (VNNI) | 64 | 47% | Initial working kernel |
| Deferred compensation | 70 | 52% | Clean DPAS pipeline |
| Named barriers | 71 | 53% | Small barrier overhead reduction |
| **FP16 before transpose** | **82** | **61%** | **Type convert before shuffle (-50% register traffic)** |
| SIMD reciprocal + mad fusion | 83 | 61% | Fine arithmetic tuning |
| 32-thread WG + pipelined K | 84 | 62% | More DPAS parallelism |
| **lsc_slm_scatter S transpose** | **88** | **65%** | **SLM scatter eliminates ~270 mov instructions** |

---

## ESIMD-Specific Tuning Levers (End-of-Workflow Only)

1. **Vector manipulation for register regioning**: `replicate_vs_w_hs` and `bit_cast_view` map directly onto Xe ISA regioning (`add (4|M0) r3.1<2>:q` in asm rather than `mov` emulation).
2. **Explicit register binding (`ESIMD_PRIVATE` + `ESIMD_REGISTER(n)`)**: last-resort GRF byte-offset pinning to eliminate measured 2–3-operand GRF bank conflicts on hottest `mad`/`add` loops (breaks general register allocation; re-verify after any edit).

---

## Verification & Rig Guardrails

- **Tiny-shape smoke rig BEFORE any full-scale attempt**: build a standalone tiny-shape rig with analytical `f(t,g,d)` token-aware inputs, exact CPU scalar reference, and per-stage capture windows across `1 / 2 / ragged / ~32` windows, then port ONLY fixed functions into the full candidate.
- **Shared geometry constants must MATCH on both sides of the harness**: print/assert `SKVN`/`SQ`/`NBSEL`-class constants in both rig and kernel at startup so stale constants never truncate tails silently.
- **Audit every loop bound & SLM zone size against the contract constant it serves**: catch leftover small debug bounds (`for i < 4` under a `512` contract) and padded SLM tables exceeding budget.
- **Numerics are a MATCHING problem against the frozen reference**: replicate the reference's arithmetic structure before "improving" precision, and delete intermediate object files when iterating so timestamp-granular builds never skip recompilation.

## External references

- oneAPI GPU Optimization Guide 2025-2 — Optimizing Explicit SIMD Kernels:
  `https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/optimizing-explicit-simd-kernels.html`
- ESIMD spec (`simd` regioning & `ESIMD_PRIVATE`):
  `https://github.com/intel/llvm/blob/sycl/sycl/doc/extensions/supported/sycl_ext_intel_esimd/sycl_ext_intel_esimd.md`
