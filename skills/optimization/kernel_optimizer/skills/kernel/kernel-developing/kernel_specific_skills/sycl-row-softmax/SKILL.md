---
name: sycl-row-softmax
description: Long-row softmax (bf16 in/out, fp32 math, S up to 4096) in plain SYCL with one sub-group per row, the row held in registers across max / exp-sum / scale. The SYCL counterpart of the ESIMD row softmax used by intel-esimd-qk-gemm-softmax (scores matmul + softmax).
---

# SYCL row softmax (softmax half of QK GEMM + softmax)

ESIMD counterpart: [`intel-esimd-qk-gemm-softmax`](../intel-esimd-qk-gemm-softmax/SKILL.md) (`assets/softmax_rows_bench.cpp` = the
ESIMD row softmax; the scores matmul itself goes to a library GEMM). Internal platform notes: `an internal-only file`.

## Kernel (`assets/softmax_rows_sycl_bench.cpp`)

- One sub-group (16 lanes) per row; chunk c of 128 elements is one coalesced 256 B message (lane L owns elements
  c*128 + 8L .. +7) -- the same messages ESIMD issues as `block_load<uint16_t, 128>`.
- The row stays in registers as raw bf16 (S*2 bytes per row; needs 512 GRF at S = 4096) across the three passes;
  one sub-group max and one sum per row; exp recomputed in pass 3 (one DRAM read + one write total).
- RNE fp32 -> bf16 by integer rounding.

Build: `icpx -fsycl -O3 -fsycl-targets=spir64_gen -Xs "-device <dev> -options \"-ze-exp-register-file-size 512\"" -DKO_S=4096 -DKO_WG=16 -Iassets assets/softmax_rows_sycl_bench.cpp`.

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
