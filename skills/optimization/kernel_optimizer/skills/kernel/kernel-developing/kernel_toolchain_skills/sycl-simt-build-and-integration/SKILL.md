---
name: sycl-simt-build-and-integration
description: >
  Build, inspect and integrate plain SYCL SIMT kernels (nd_range/sub_group, not ESIMD, not
  sycl-tla) on Linux for Intel BMG (B60 = bmg-g21, B70 = bmg-g31) inside PyTorch/vLLM XPU
  extensions. Use when setting kernel properties (sub_group_size, grf_size), choosing AOT
  device strings, reading spill/private/SLM sizes, dumping the ISA, a code change "has no
  effect" (wrong .so loaded), XPU graph capture crashes or replays hang/return stale data,
  or a persistent/cooperative kernel must go into a FULL graph. Pitfalls are all measured
  or root-caused on vLLM XPU kernels 2026-09 … 2026-11.
---

# SYCL SIMT build, inspection and framework integration (Linux, BMG)

Internal platform notes: see `an internal-only file`.

> Part of the decode-megakernel family; start at [`megakernel-decode`](../../kernel_specific_skills/megakernel-decode/SKILL.md) (design, rules, TP2 and TP4 cases, family map). This skill: SIMT build and serving integration from the second family.

Codegen/design rules live in `kernel_basic_skills/sycl-simt-codegen`; this skill is the
mechanics around them. Deeper references:

- [`references/vllm-op-contract.md`](references/vllm-op-contract.md) — validate-then-submit
  fallback, byte-range alias checks, recordStream before first submit, per-(device,stream,M)
  workspaces, tile-map capacity, slot reuse without the GIL, derived-weight snapshots and
  `refresh_weights`, trusted/untrusted metadata, E4M3 NaN, tests that caught real bugs.
- [`references/host-work-to-device.md`](references/host-work-to-device.md) — batched metadata copy,
  block-table gather, TP greedy argmax by packets, n-gram lookup from pinned host USM, order-key
  packing, device prefix scan instead of host sync.
- [Mono host copy and run evidence](references/mono-host-copy-and-provenance.md) — when a kernel gain
  does not show up in TPOT, check in-order H2D, process config, the actually loaded library and control
  regressions; verify per driver version.

## 1. Kernel properties (use property objects, not attributes)

```cpp
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
namespace ex = sycl::ext::oneapi::experimental;
struct MyKernel {
  auto get(ex::properties_tag) const {
    return ex::properties{ex::sub_group_size<16>,
                          sycl::ext::intel::experimental::grf_size<256>};
  }
  void operator()(sycl::nd_item<1> it) const { ... }
};
// or: q.parallel_for(ndr, props, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {...});
```

- GRF 256 allows at most **512 threads/WG** (1024 is rejected at launch); GRF 128 + 1024 threads
  is legal but spill-prone (whole-layer kernel: 512–1536 B spill vs 0 at 256/512).
- GRF mode can differ per template instance (`grf_size<V == 5 ? 128 : 256>`), keep the others
  unchanged when only one tile fits 128.
- icpx's default `-ftarget-register-alloc-mode=pvc:...auto-large-GRF...` applies to PVC only; on BMG
  use the property or `-Xs "-device bmg -options -doubleGRF"` / `IGC_ExtraOCLOptions=-cl-intel-256-GRF-per-thread`.

## 2. AOT device strings

`icpx -fsycl -O3 -std=c++20 -fsycl-targets=spir64_gen -Xs "-device bmg-g31" x.cpp` (B70);
`bmg-g21` for B60 — never build B60 with g31. Torch extensions: `TORCH_XPU_ARCH_LIST=bmg`/`bmg-g21`;
vLLM XPU kernels: `VLLM_XPU_AOT_DEVICES=bmg-g31-a0`. Add `-lze_loader` for IPC code.

## 3. Driver / IGC version is a performance parameter

Same sycl-tla GEMM on B60: IGC 2.18.5 → 2.62 TFLOPS (24 with doubleGRF + heavy spill); IGC 2.22.2 +
compute-runtime 25.44 → 89.2 TFLOPS. Record IGC/runtime versions with every number; an old stack is
a correctness floor, not a performance floor.

## 4. Reading resources and ISA

1. Compile log: `Spill memory used = N bytes for kernel ...`.
2. Runtime: Level Zero kernel properties `localMemSize / privateMemSize / spillMemSize`, plus the
   max resident WG count (persistent kernels need it = #WGs launched; 32 on B70 for 512×GRF256).
3. ISA dump: `IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=<dir>` (+`IGC_DumpVISAASM=1`); set
   `SYCL_CACHE_PERSISTENT=0 NEO_CACHE_PERSISTENT=0` or a cached binary produces no dump. AOT: set the
   vars for the compiler, not the run. Offline: `ocloc compile -spirv_input -file x.spv -device bmg`.
4. Which candidate binary was selected, and how to diff two ISAs: `sycl-simt-codegen/references/igc-scheduling-and-isa-audit.md`.

## 5. Source-level traps

- Capturing a matrix/fragment by reference in a lambda turns it into a generic pointer IGC cannot
  lower (IGC 2.38); `joint_matrix` `get_wi_data` failed to compile — use macros, inline vISA or
  `__builtin_IB_subgroup_block_read_flat_*` for DPAS/2D reads.
- Several template instances of one kernel: instantiate in each TU only what it launches; non-template
  inline launchers with different bodies in different TUs violate ODR.
- A change "does nothing": check the actually loaded DSO — a thin `*.abi3.so` may rpath into a large
  `lib*_kernels*.so` in a build dir; copy both. Two DSOs registering the same Torch op cannot be mixed
  in one process; benchmark isolated builds in a fresh process.

## 6. XPU graph capture

- `work_group_scratch_size` (dynamic SLM property) crashes SYCL command-graph capture; use a static
  `local_accessor`/`local_mem_size` (same SLM, same speed).
- Call kernels through registered `torch.ops` (dispatcher), not raw pybind — raw calls have no FX node,
  cannot be split out of the capture region, and a host sync left inside hangs replay. Check
  registration with `torch._C._jit_get_schemas_for_operator` (`dir(torch.ops.ns)` is lazy).
- Graph-captured kernels need static addresses: a static buffer reallocated when n_tokens grows makes
  replay read freed memory (symptom: `!!!!` output after a large batch). Allocate sticky/max-size.
- Validate a graph by **replaying with changed inputs**: an isolated single-collective micro graph
  returned stale values on the 2nd replay (its timings were void).
- Persistent kernels can be captured with a Level Zero cooperative launch; same body/grid cost ~1.1 µs
  normal vs cooperative-in-graph. Keep epochs/counters on the device so a launch needs no host state.

## 7. Host-side cost

Moving per-call tensor-flag checks from Python into one native call: 6.72→3.87 µs for 24 tensors,
B1 25.94→25.68 ms (−1%). Worth it only after the GPU side is graph-captured.

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
