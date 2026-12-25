# External references

Moved out of `intel-gpu-hw-info/SKILL.md` (the entry file) to keep it small; the section below is unchanged.

## External references

- oneAPI GPU Optimization Guide 2025-2 (concept-level; per-SKU numbers
  differ on Xe2/Xe3 - see `skills/HW/`):
  - Overview: `https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/overview.html`
  - Execution model: `.../2025-2/execution-model-overview.html`
  - Thread mapping & occupancy: `.../2025-2/thread-mapping-and-gpu-occupancy.html`
  - Kernels (registers, spill avoidance): `.../2025-2/kernels.html`
- ESIMD spec - device queries and conditional dispatch
  (`ext::intel::esimd::info::device::*` - e.g. `has_2d_block_io_support`):
  `https://github.com/intel/llvm/blob/sycl/sycl/doc/extensions/supported/sycl_ext_intel_esimd/sycl_ext_intel_esimd.md`

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
