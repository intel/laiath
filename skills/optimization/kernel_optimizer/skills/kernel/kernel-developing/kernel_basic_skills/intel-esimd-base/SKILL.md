---
name: intel-esimd-base
description: >
  Foundational Intel ESIMD GPU programming skill. Use this skill proactively
  whenever the user is writing, optimizing, or debugging any SYCL/ESIMD kernel
  for Intel GPUs — including Intel Arc, Iris Xe, or Data Center GPU Max. Covers
  kernel design, memory access patterns (block_load, gather, SLM), data types,
  vectorization, workgroup patterns, hardware characteristics, performance
  analysis, and troubleshooting. Trigger this even when the user does not
  explicitly say "ESIMD" — invoke it for any Intel GPU kernel development,
  performance bottleneck questions, or SYCL optimization tasks targeting Intel
  hardware.
---

# Intel ESIMD Base Skill

Foundational guidance for writing, optimizing, and debugging Intel GPU ESIMD kernels — applicable to any kernel regardless of algorithm. Covers kernel design, all memory access patterns, data types, vectorization, workgroup patterns, hardware characteristics, performance analysis, and troubleshooting.

---

## What Is ESIMD

ESIMD (Explicit SIMD) is a C++ programming model for Intel GPU Execution Units (EUs). Each ESIMD work-item maps to one EU thread and operates on explicit `simd<T, N>` register vectors rather than the implicit SIMD of standard SYCL. This gives direct control over:
- Register allocation and vector widths
- Memory access patterns (`block_load`, `gather`, SLM)
- Hardware intrinsics (`hmax`, `hmin`, `pack_mask`, `fbl`, `xmx::dpas`)

```cpp
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>

// Kernel lambda must be annotated:
[=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
    using namespace sycl::ext::intel::esimd;
    // ...
}
```

---

## ESIMD Execution Model (first principles — the subgroup-size-1 rule)

Per the official ESIMD specification (`sycl_ext_intel_esimd.md`): an ESIMD kernel's execution model is the base SYCL model **with the subgroup size restricted to 1**. Each subgroup maps to a single hardware thread; the compiler NEVER vectorizes across work-items in a subgroup — vectorization is expressed explicitly via `simd<T, N>` objects, and the hardware splits wider `simd<T, N>` operations into native-width instructions automatically.

- **Subgroup collectives are trivial (size 1)**: real cross-thread sync must go through workgroup SLM `barrier()` (`esimd-nbarrier-pipelining`).
- **Work-item count == hardware thread count**: a `parallel_for` of `N` work-items launches `N` hardware threads (Xe2 BMG / Xe3 PTLH: 8 threads/EU, 64/XeCore, 32 with `doubleGRF` — see `skills/HW/`).
- **Independent forward progress** between ESIMD work-items holds on modern Intel GPU generations.
- **SYCL → ESIMD (`invoke_simd`) works; ESIMD → SYCL does not** (see `sycl-esimd-build/SKILL.md`).
- **Unsupported inside ESIMD**: C/C++ device stdlib, 2D/3D `target::device` & `local_accessor`s, constant/offset accessors, and `sycl::image`/`sampler`/`stream`.

---

## Hardware Characteristics

| Architecture | GRF / thread (std) | SIMD width | FP16 / inst |
|---|---|---|---|
| **Xe1** (Arc Alchemist, Gen12) | 128 × 32B = **4 KB** | 256-bit | **16 FP16** |
| **Xe2+** (Arc Battlemage, Lunar Lake, Panther Lake) | 256 × 32B = **8 KB** (16 KB `doubleGRF`) | 512-bit | **32 FP16** |

- Optimal `simd` widths are multiples of 16 (Xe1) or 32 (Xe2+).
- Query device thread capacity at runtime when needed: `q.get_device().get_info<sycl::info::device::max_compute_units>() * 8`.

---

## Optimization Priority Checklist

| Priority | Technique | Typical Impact |
|----------|-----------|---------------|
| 0 | **Kernel design** (`range<D>`, work/thread, `constexpr`/template params) | **10–35×** |
| 1 | Memory access (`block_load`, alignment, coalescing) | 2–5× |
| 2 | Data types (FP16 > FP32, uint4/int8 for weights) | 2–8× |
| 3 | Vectorization (`hmax`/`hmin`, `detail::sum`, `merge`, avoid scalar loops) | 1.5–2× |
| 4 | Parallelization (workgroup size, SLM reduction) | 10–30% |
| 5 | Register file vs SLM (~1 cycle vs ~30 cycles) | up to 2× |
| 6 | Algorithm complexity (`#pragma unroll`, hoist invariants) | varies |

---

## Kernel Design

### Rule 1: Match Kernel Range Dimensionality to Data Shape

Use multi-dimensional `range<D>` so indices map directly to data dimensions. Never decode a 1D linear index into multi-dimensional coordinates via `%`/`/` at runtime (21.7× speedup measured from `range<1>` → `range<3>` alone).

### Rule 2: Each Thread Must Do Meaningful Work

Target **32–128+ elements per thread** (or a complete row/column/tile) rather than 1 element per thread.

### Rule 3: Use Template Parameters for All Compile-Time Constants

Make all array sizes and hot-loop bounds `constexpr` or template parameters with `#pragma unroll`.

### Rule 4: Separate Load and Compute Loops

Issue independent `block_load`s into register arrays before the compute loop so hardware pipelines memory fetches (+29% measured).

---

## Memory Access Patterns

### Block Load / Store (Contiguous Access)

```cpp
simd<T, N> data = block_load<T, N>(ptr + offset);
block_store<T, N>(ptr + offset, data);
```

- Prefer 128B or 256B loads (`block_load<half, 128>` = 256B) with coalesced cross-thread addresses.
- **CRITICAL — 4-byte default alignment**: `block_load`/`block_store` assume 4-byte alignment by default!
  - `float`, `int`, `uint32_t` (4 B): always 4-byte aligned.
  - `half`, `bfloat16` (2 B): MUST pass `properties{alignment<2>}` whenever the element offset can be odd!
  - `uint8_t`, `int8_t` (1 B): MUST always pass `properties{alignment<1>}`!

### Gather / Scatter (Non-Contiguous Access)

```cpp
simd<T, N> data = gather<T, N>(base_ptr, simd<uint32_t, N>(byte_offsets));
scatter<T, N>(base_ptr, simd<uint32_t, N>(byte_offsets), data);
```

- Offsets are **unsigned byte offsets** (`simd<uint32_t, N>`): clamp signed indices `>= 0` before casting to `uint32_t` and multiply by `sizeof(T)`. Optimal FP16 batch size: `N = 32`.

### SLM — Shared Local Memory

```cpp
constexpr int SLM_BYTES = GROUP_SIZE * sizeof(float);
slm_init<SLM_BYTES>();  // Unconditional, first statement in kernel
slm_block_store<float, 1>(local_id * sizeof(float), simd<float, 1>(partial));
barrier();              // Unconditional — ALL threads in WG must reach it
simd<float, GROUP_SIZE> parts = slm_block_load<float, GROUP_SIZE>(0);
```

---

## Companion Reference Module

Read [`references/vectorization-slm-and-quickref.md`](references/vectorization-slm-and-quickref.md) for:
- **Data types & vectorization**: FP16→FP32 accumulation, implicit scalar×vector FMA broadcast (avoiding `replicate_w`), `detail::sum` vs the silent-zero `std::reduce` bug, `select<C,S>`, `bit_cast_view`, and `pack_mask` + `fbl`.
- **Workgroup/SLM skeletons, Register vs SLM latency table, Loop/Hybrid boundary patterns**.
- **Mandatory kernel accuracy + profiling event test harness templates**.
- **Common performance/compile traps (`alignment<2>{}` parse error, inner lambda attributes, `sycl::min`, `-doubleGRF`) & Quick Reference cheat sheet**.
