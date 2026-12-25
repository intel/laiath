---
name: sycl-tla-qk-gemm-gqa
description: GQA decode scoring S = scale * Q K^T (q_len 1, head_dim 128) in plain SYCL on sycl-tla's Xe atoms (2D block loads + sub-group DPAS). The SYCL / sycl-tla counterpart of intel-esimd-qk-gemm-gqa, written as an instruction-level mirror of its v3 ESIMD kernel. Use for decode-time block scoring in sparse attention (indexer / pattern detection) when a non-ESIMD kernel is wanted or is faster.
---

# sycl-tla QK GEMM, GQA decode scoring

ESIMD counterpart: [`intel-esimd-qk-gemm-gqa`](../intel-esimd-qk-gemm-gqa/SKILL.md) (its `assets/qk_gqa_v3_bench.cpp` is the
ESIMD v3 this kernel mirrors). Shared technique for sycl-tla atoms in plain SYCL:
[`kernel_toolchain_skills/sycl-tla-build`](../../kernel_toolchain_skills/sycl-tla-build/SKILL.md), section "Xe atoms in plain SYCL kernels".

Internal platform notes: `an internal-only file`,
section "Third pass". On other platforms measure both; the two compile to the same message sequence.

## Kernel (`assets/qk_gqa_v3_tla_bench.cpp`)

S^T [16 keys][16 cols] = K Q^T per 16-key step:
- **K as the DPAS A operand** via `XE_2D_U16x16x32_LD_N` (plain 2D load, 16 keys x 32 d, 2 blocks): at SIMD16 lane = d
  column and the 16 values per block are keys, which is exactly the A layout (row = key). 4 messages per 16 keys,
  one tile ahead.
- **Q^T as a constant B tile** per 16 d (VNNI dwords built once; lanes >= G are zero).
- DPAS `XE_8x16x16_F32F16F16F32_TT` (legacy atom = `__spirv_SubgroupMatrixMultiplyAccumulateINTEL`). The result
  has lane g = head g, so each active lane stores 16 contiguous halves.
- One sub-group = R consecutive keys of one (batch, kv head); `KO_WG` sub-groups per work-group. R = 64 was best
  (128 / 256 worse: fewer sub-groups in flight).
- Ping-pong over two statically named buffers; loads are unconditional (2D loads are bounds-checked, rows past the
  end read 0). See the toolchain section for why both matter.

## Build / run

```bash
icpx -fsycl -O3 -fsycl-targets=spir64_gen -Xs "-device <dev> -options \"-ze-exp-register-file-size 512\"" \
  -I<sycl-tla>/include -DCUTLASS_ENABLE_SYCL -DSYCL_INTEL_TARGET -Xspirv-translator \
  -spirv-ext=+SPV_INTEL_split_barrier,+SPV_INTEL_2d_block_io,+SPV_INTEL_subgroup_matrix_multiply_accumulate \
  -DKO_R=64 -DKO_WG=8 -I. assets/qk_gqa_v3_tla_bench.cpp -o qk_tla
./qk_tla   # correctness (incl. a tail chunk) then b1/b4 x kv 8K/32K, buffers rotated past L3
```

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
