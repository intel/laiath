# Layout-B weight loads (assets)

Analysis, numbers and the integration trap: [`../../references/framework-weight-layouts.md`](../../references/framework-weight-layouts.md).

| file | what |
|---|---|
| `layout_b_loads.hpp` | `ld_kcols` / `ld_kcols2` / `ld_kcols4`: 16 / 32 / 64 columns x 32 K rows of an fp8 matrix stored as K rows of N bytes, via `__builtin_IB_subgroup_block_read_flat_transform_u8_k32[v2/v4]`, into the registers a [N][K] row load gives (lane = column, 16 K bytes a `uint4`) |
| `layout_b_check.cpp` | byte-truth check of the three helpers against a random [N][K] matrix (PASS / FAIL each) |
| `layout_probe.cpp` | bandwidth of the routed-MoE weight reads of the single-row monokernel split (32 WG x 32 SG): [N][K] row chunks vs Layout-B 64-B-per-K-row reads, M = 1 and 8, random data |
| `build.sh`, `run.sh` | build from this directory (oneAPI DPC++, `DEV=bmg`); run on one idle card (`ZE_AFFINITY_MASK`, default 0) |

Source and license: `layout_b_loads.hpp` is copied from sgl-project/sgl-kernel-xpu
(`include/sgl_kernel/stage/xe20/xmx.hpp` of the fix for issue #669, 2026-12-22, Apache-2.0);
changes: only the three helpers and their builtin declarations, with the vector typedefs inlined.
`layout_b_check.cpp` and `layout_probe.cpp` are written for this skill (Apache-2.0).

Measured (2026-12-22, 2×Arc Pro B70 box, oneAPI 2026.1, IGC 2.38, card 0):
`layout_probe` M = 1: [N][K] 523–534 GB/s, Layout-B 603 GB/s (peak ~608). M = 8 is ALU-bound in
this simple code (148 / 169 GB/s; the Layout-B M = 8 variant spills) and says nothing about the
real batched kernels, which use DPAS.
