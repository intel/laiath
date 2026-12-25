---
name: kernel-developing
description: "Index of SYCL-ESIMD and sycl-tla kernel development skills on Intel Xe2 and Xe3 GPUs across basic codegen/hardware, build/profiling toolchain, and operator-specific recipes."
---

# Kernel Developing Skills

Skills for SYCL-ESIMD kernel development on Intel Xe2 and Xe3 GPUs.

## Skill Categories

### [Kernel Basic Skills](./kernel_basic_skills/SKILL.md)

Foundational knowledge for ESIMD kernel development: codegen hygiene (branchless merge-select, unroll, index strength reduction — read every attempt by both design_agent and impl_agent), hardware specs, ESIMD programming model, memory access patterns, DPAS compute, barrier pipelining, kernel fusion, and optimization methodology.

### [Kernel Toolchain Skills](./kernel_toolchain_skills/SKILL.md)

Build, test, profile, and integrate ESIMD kernels: SYCL compilation, correctness/performance testing, VTune/GTPin profiling, PyTorch XPU integration, and vLLM deployment.

### [Kernel Specific Skills](./kernel_specific_skills/SKILL.md)

Implementation skills for specific kernel types: SDP/Flash Attention, GEMM/GEMV, MoE, linear attention, TopK, sparse attention, and quantized compute on Xe2 and Xe3.

Quantized-KV fused SDP (`quantized-kv-fused-sdp`, from production) is indexed
inside `kernel_specific_skills/SKILL.md` above, alongside the other SDP/Flash
Attention entries — no separate top-level category.
