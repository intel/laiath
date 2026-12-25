---
name: kernel-toolchain-skills
description: "Toolchain skills for building, testing (single-GPU and multi-GPU tensor-parallel), VTune profiling, and PyTorch XPU / vLLM / LightX2V integration of SYCL-ESIMD and sycl-tla kernels on Intel GPUs."
---

# Kernel Toolchain Skills

Skills for building, testing, profiling, and integrating SYCL-ESIMD kernels into production frameworks.

## Sub-Skills

### Build & Compilation

| Skill | Description |
|-------|-------------|
| [sycl-esimd-build](./sycl-esimd-build/SKILL.md) | Compiling and running SYCL ESIMD kernels with Intel oneAPI DPC++ compiler (icpx): flags, multi-source builds, error fixes |
| [sycl-tla-build](./sycl-tla-build/SKILL.md) | Compiling and running sycl-tla (CUTLASS-for-SYCL) kernels: flags, large-GRF setup, driver/L0/IGC version pins, env pitfalls. **Linux-only** — Windows always resolves to ESIMD |
| [sycl-simt-build-and-integration](./sycl-simt-build-and-integration/SKILL.md) | Plain SYCL SIMT kernels on Linux/BMG: `sub_group_size`/`grf_size` properties (GRF256 ⇒ ≤512 thr/WG), AOT strings (bmg-g31 vs g21), IGC version as a perf parameter, spill/private/ISA inspection, loaded-DSO traps, XPU graph capture rules (static SLM, dispatcher ops, sticky buffers, cooperative launch) |
| [visa-inline-asm](./visa-inline-asm/SKILL.md) | vISA inline assembly in SYCL / ESIMD / sycl-tla kernels: when it pays, constraints (`rw`, `P`), `.decl` register aliases, LSC cache-policy fields, ISA-dump verification, traps |

### Testing

| Skill | Description |
|-------|-------------|
| [esimd-kernel-testing](./esimd-kernel-testing/SKILL.md) | Correctness verification and performance benchmarking patterns for SYCL ESIMD kernels (Xe2/Xe3) |
| [multi-gpu-tp-kernel-testing](./multi-gpu-tp-kernel-testing/SKILL.md) | Tensor-parallel (multi-GPU) kernels: PCIe link / peer-bandwidth preflight (`link_check.sh`, `p2p_probe`), the multi-process TP golden ULT (Level Zero IPC buffers, per-rank gates, rank identity, launch count per rank), peer load/store semantics (push-only), shards, hangs, wiring into one-process-per-GPU engines |

### Profiling

| Skill | Description |
|-------|-------------|
| [intel-gpu-vtune-profiling](./intel-gpu-vtune-profiling/SKILL.md) | Capturing and analyzing GPU hardware performance counters using Intel VTune Profiler, or vtune-lite (formerly unitrace) when VTune is absent |
| gtpin-profiling (internal: `an internal-only file`) | GTPin instruction-level GPU profiling of SYCL ESIMD kernels on Intel Xe2 |

### Framework Integration

| Skill | Description |
|-------|-------------|
| [kernel_xpu_integration](./kernel_xpu_integration/SKILL.md) | Building and testing SYCL/oneDNN C++ kernel extensions for PyTorch on Intel XPU (Windows) |
| [kernel_xpu_integration_linux](./kernel_xpu_integration_linux/SKILL.md) | Building and testing SYCL/ESIMD/oneDNN kernel extensions for PyTorch on Intel XPU (Linux) |
| [xpu-sycl-esimd-integration](./xpu-sycl-esimd-integration/SKILL.md) | End-to-end guide for integrating SYCL ESIMD kernels into the LightX2V video generation framework |
| [vllm-xpu-bmg-setup](./vllm-xpu-bmg-setup/SKILL.md) | Building and running vLLM on Intel Battlemage (BMG) discrete GPU with kernel testing and XPU stack setup |

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
