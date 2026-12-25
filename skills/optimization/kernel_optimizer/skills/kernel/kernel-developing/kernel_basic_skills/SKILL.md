---
name: kernel-basic-skills
description: "Foundational SYCL-ESIMD kernel skills for Intel Xe2/Xe3 GPUs: codegen hygiene, hardware specs, DPAS operand patterns, LSC/SLM access, split-barrier pipelining, fusion, profiling, and direction management."
---

# Kernel Basic Skills

Foundational skills for writing and optimizing SYCL-ESIMD kernels on Intel Xe2/Xe3 GPUs.

## Sub-Skills

### Codegen Hygiene

| Skill | Description |
|-------|-------------|
| [esimd-codegen-hygiene](./esimd-codegen-hygiene/SKILL.md) | **Mandatory for design_agent AND impl_agent, every attempt.** Compact low-level codegen checklist (branch/divergence via merge-select, hoist rare branch, compile-time bounds + unroll, index strength reduction, alignment, GRF mode, load/compute separation, barrier placement), each item a violation-signature → canonical-fix → deep-dive-pointer triple, plus a table of common capabilities extracted from kernel-specific skills. Deliberately short so re-reading it every attempt is cheap. |

### Hardware & Architecture

| Skill | Description |
|-------|-------------|
| [intel-gpu-hw-info](./intel-gpu-hw-info/SKILL.md) | Intel GPU hardware specs across Xe2 and Xe3: XE cores, memory bandwidth, GRF sizes, SLM limits, thread counts, L3 cache, TDP |
| [dpas-operand-patterns](./dpas-operand-patterns/SKILL.md) | DPAS operand load/store patterns (Xe2/Xe3): all four operand load patterns and hardware contracts |
| [esimd-nbarrier-pipelining](./esimd-nbarrier-pipelining/SKILL.md) | Named barrier split-barrier pipelining patterns for latency hiding and overlapping operations (Xe2/Xe3) |

### ESIMD Programming Model

| Skill | Description |
|-------|-------------|
| [intel-esimd-base](./intel-esimd-base/SKILL.md) | Foundational ESIMD kernel development: design patterns, memory access, vectorization, and debugging |
| [esimd-lsc-2d-gather-scatter](./esimd-lsc-2d-gather-scatter/SKILL.md) | LSC 2D block load/store, 1D block load/store, and gather/scatter memory access patterns |
| [esimd-lsc-slm](./esimd-lsc-slm/SKILL.md) | Shared Local Memory operations: initialization, block load/store, barriers, layout design, and advanced patterns |

### SYCL SIMT (nd_range / sub_group, compiler-scheduled)

| Skill | Description |
|-------|-------------|
| [sycl-simt-codegen](./sycl-simt-codegen/SKILL.md) | Rules for hand-written SYCL SIMT kernels (not ESIMD, not sycl-tla) on Xe2, measured on B70: bytes in flight before the first wait (the main cold-GEMV lever), why "load k+1 / compute k" pipelines do not survive IGC, final-ISA audit (selected zebin, SBID-reuse bound), GRF 128 vs 256 per phase, private_size vs spill, dynamic-index/constexpr traps, UC loads, `atomic_ref::load` = RMW, P2P mailbox layout |

### Optimization Techniques

| Skill | Description |
|-------|-------------|
| [intel-gpu-kernel-opt](./intel-gpu-kernel-opt/SKILL.md) | Systematic methodology for profiling, diagnosing, and optimizing GPU kernels via roofline analysis and bottleneck identification |
| [intel-esimd-fuse](./intel-esimd-fuse/SKILL.md) | Fused multi-operation kernels using ESIMD to minimize memory traffic (e.g., softmax + top-K + normalize, or KV-cache decompression fused into decode attention) |
| [deterministic-reduction-and-bit-identity](./deterministic-reduction-and-bit-identity/SKILL.md) | Bit identity and determinism: fp-fast unroll / FMA contraction change bits, ticket-ordered cross-WG combine without float atomics (WGs not dispatched in id order), deterministic split-K, accept rule for bit-changing library calls (Qwen4 prefill kernels, B70) |
| [cross-arch-hw-optimization-patterns](./cross-arch-hw-optimization-patterns/SKILL.md) | Cross-cutting, Xe2/Xe3/common-tagged optimization patterns mined from production: dispatch ladders, memory-access choreography, SLM roles (LUT/weight-cache/reduction), reduction splitting, occupancy tuning |

### Hardware Profiling & Assembly Analysis

| Skill | Description |
|-------|-------------|
| [hw-profile-and-asm-analysis](./hw-profile-and-asm-analysis/SKILL.md) | **Mandatory for design_agent.** How to interpret verify_agent's per-node VTune hardware-profile + ISA/assembly summary (`verify.hw_profile`) and diff it across nodes to find optimization direction |

### Backend note

This file (and every skill under it) teaches **ESIMD** — hand-written,
explicit-SIMD kernels. `sycl-tla` (CUTLASS-for-SYCL, templated, compiler-
driven sub-group vectorization) is a second, Linux-only backend for GEMM/
GEMV-family ops; it does not reuse this file's HW-intrinsic-level content
because its abstraction level differs (no manual `simd<T,N>`, no hand-
picked DPAS operand loads — see `docs/sycl-tla-vs-esimd-mapping.md` for the
full concept-by-concept mapping). Its build/toolchain and op-family skills
live at `kernel_toolchain_skills/sycl-tla-build/SKILL.md` and
`kernel_specific_skills/sycl-tla-{dense-gemm,quantized-gemv}/SKILL.md`.
Backend selection (ESIMD vs sycl-tla, default ESIMD) is
`optimization-strategy/SKILL.md`'s job, not this file's.

A third style, **plain SYCL SIMT** (nd_range/sub_group kernels where IGC
allocates registers and schedules), is common in framework kernels (vLLM
XPU kernels, persistent decode kernels). Its rules are in
[`sycl-simt-codegen`](./sycl-simt-codegen/SKILL.md); the main difference
from ESIMD is that explicit software pipelining is not controllable, so
memory-level parallelism must come from batch size and load shape.

### Structural Direction Management

| Skill | Description |
|-------|-------------|
| [structural-direction-management](./structural-direction-management/SKILL.md) | **Mandatory for design_agent.** MACRO/MICRO direction rubric (`direction_class`), `search_phase` self-classification, the Reflect->Route procedure for regressed macro nodes, and `ledger_action`/`MEMORY_DIR` ledger lifecycle for protecting/reviving structurally-promising-but-currently-regressed directions |
