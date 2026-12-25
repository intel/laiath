# ESIMD ↔ sycl-tla mapping: HW-intrinsic-level concepts

This document maps every hardware-intrinsic-level concept taught by the
repo's ESIMD kernel-basic skills
(`skills/kernel/kernel-developing/kernel_basic_skills/`) to its corresponding
mechanism in `intel/sycl-tla` (Intel's SYCL port of CUTLASS — a plain-SYCL,
non-ESIMD, template-based GEMM/attention library for Xe2/Xe3). It was
produced 2026-09-02 by reading each ESIMD skill file in full and
cross-referencing against a local `sycl-tla` checkout
(`$HOME/sycl_tla_eval/sycl-tla`, commit
`87f6850680a580654b9ea2c80dbc01aeb36ad231`). Every file path and code excerpt
below was confirmed present in that checkout — nothing is invented.

**Why this exists**: sycl-tla and ESIMD target the *exact same hardware*
(the systolic DPAS array, LSC 2D-block-load engine, SLM, split-barrier
message gateway) but expose it at two different abstraction levels — ESIMD
is explicit-SIMD (the programmer manages `simd<T,N>` registers, DPAS calls,
2D-block-load intrinsics, and named barriers by hand), while sycl-tla is a
templated C++ library where the compiler auto-vectorizes across a SYCL
**sub-group** and CuTe layout algebra (`Layout`, `TiledMMA`, `Copy_Atom`)
decides register/thread assignment. Anyone porting an ESIMD-tuned kernel's
*algorithmic* ideas to sycl-tla (or vice versa) needs this mapping to avoid
re-deriving it from scratch, and to avoid the single most important mental
model correction:

> **In ESIMD, sub-group size is fixed at 1** (work-item count == hardware
> thread count; the programmer vectorizes explicitly with `simd<T,N>`).
> **In sycl-tla, sub-group size IS the SIMD width (16 on Xe2/Xe3)** — 16
> work-items collectively execute as one hardware EU thread, and the
> compiler + CuTe layout algebra (not the programmer) decide the per-lane
> assignment. Per Intel's [oneAPI GPU Optimization Guide, "Thread Mapping
> and GPU Occupancy"](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/thread-mapping-and-gpu-occupancy.html):
> `threads per work-group = work-items per work-group / sub-group-size`.
> Getting `sub_group_size<16>` wrong on the sycl-tla side is a **silent
> wrong-answer bug**, not a compile error — treat it with the same care the
> ESIMD skills treat alignment/offset pitfalls.

## Quick-reference table

| ESIMD skill | Concept | sycl-tla mechanism | Key files |
|---|---|---|---|
| `intel-esimd-base`, `esimd-codegen-hygiene` | Manual `simd<T,N>` registers, SIMD width choice, register-pressure hygiene | `TiledMMA`/`ThrLayoutVMNK` (CuTe layout algebra), fixed `SubgroupSize=16`, tile shape as compile-time template param | `include/cutlass/gemm/dispatch_policy.hpp`, `include/cutlass/gemm/kernel/xe_gemm.hpp`, `include/cute/atom/mma_atom.hpp` |
| `esimd-lsc-2d-gather-scatter` | Explicit 2D block load/store, cache hints, VNNI/transpose flags | `Copy_Atom` family (`XE_2D_U16x8x16_LD_N`, `XE_LOAD_2D_VNNI`, etc.), auto-selected by `block_2d_transform_selector` | `include/cute/arch/copy_xe_legacy_*.hpp`, `include/cute/arch/copy_xe_2d.hpp`, `include/cute/atom/copy_traits_xe_2d.hpp` |
| `dpas-operand-patterns` | Manual DPAS operand shape/VNNI packing | `MMA_Atom<XE_DPAS_TT<...>>`, `mma_traits_xe.hpp`'s `wi_interleave_t` | `include/cute/arch/mma_xe.hpp`, `include/cute/atom/mma_traits_xe.hpp` |
| `esimd-lsc-slm` | Explicit SLM tile read/write | **Absent** in the GEMM mainloop (2D-block-load direct global→register); present in FMHA epilogue's `ReduceK>1` cross-subgroup reduction | `include/cutlass/gemm/collective/xe_mma.hpp` (no SLM), `applications/flash_attention_v2/collective/xe_fmha_fwd_epilogue.hpp` (SLM used) |
| `esimd-nbarrier-pipelining` | Named/counted hardware barriers, split arrive/wait | `cute::barrier_arrive`/`barrier_wait` — scope+memory-semantics SPIR-V split barrier, no counted-ID concept | `include/cute/util/xe_split_barrier.hpp` |
| `intel-esimd-fuse` | Hand-written instruction-level op fusion | `fusion::LinComb*` / `FusionCallbacks` template composition (epilogue visitor pattern) | `include/cutlass/epilogue/fusion/xe_callbacks.hpp`, `examples/05_bmg_gemm_with_epilogues/*` |
| `intel-gpu-kernel-opt` | GRF mode (doubleGRF), tile-size/occupancy tuning, prefetch distance | `sycl::ext::intel::experimental::grf_size<N>` kernel-launch property + AOT env vars; `TileShape`/`TiledMma` template params; `DispatchPolicy::Stages` (prefetch depth) | `examples/**/xe_gemm*.cpp` (`grf_size<256/512>`), `media/docs/cpp/build/building_with_sycl_support.md`, `include/cutlass/gemm/collective/xe_mma.hpp` |

---

## Thread / SIMD / sub-group model

### ESIMD approach (from intel-esimd-base, esimd-codegen-hygiene)

- **Sub-group size is fixed at 1.** Per the ESIMD spec cited in
  `intel-esimd-base`, an ESIMD kernel's execution model is base SYCL "with
  the subgroup size restricted to 1" — the compiler never vectorizes across
  work-items. Vectorization is 100% explicit: the programmer writes
  `simd<T, N>` objects, and hardware silently splits an `N` wider than the
  native SIMD width into multiple native-width instructions. Work-item
  count == hardware thread count.
- **Per-thread work sizing is a manual design decision.** "Rule 2: Each
  thread must do meaningful work" — target 32-128+ elements/thread via
  `simd<T, N>` with N a multiple of the native SIMD width (16 on Xe1, 32 on
  Xe2+).
- **Register allocation is manual and budget-tracked by the programmer.**
  GRF is 4 KB/thread (Xe1) or 8 KB/thread (Xe2+); every live `simd<T,N>` is
  counted against this by hand ("if total live FP16 elements exceeds ~1500,
  consider `-doubleGRF`"). `-doubleGRF` doubles the register file at the
  cost of halving concurrent threads per EU — a build-time tradeoff the
  programmer chooses explicitly; a GRF-spill diagnostic is treated as an
  outright build failure.
- **Codegen hygiene is a checklist of explicit anti-patterns**: avoid
  data-dependent branches in hot loops (`simd_mask` + `merge` instead), make
  every loop bound/tile shape a compile-time constant so IGC can unroll,
  separate load and compute loops to let loads pipeline, hoist rare branches
  out of hot loops, plus assembly-level sanity checks (consecutive DPAS
  instructions, minimal `mov`/sync counts) a human/agent inspects post-build.

### sycl-tla equivalent

sycl-tla replaces every manual decision above with compile-time C++ template
composition; there is no per-lane register variable and no hand-written SIMD
width anywhere in user kernel code.

**Sub-group size is a fixed hardware constant (16)**, declared as a real
SYCL kernel-launch property. From `include/cutlass/gemm/dispatch_policy.hpp:1258/1379`:
`constexpr static int SubgroupSize = 16;` — threaded through
`DispatchPolicy::SubgroupSize` and attached to the kernel launch in
`include/cutlass/gemm/device/gemm_universal_adapter.h:596-598`:
```cpp
return compat::experimental::kernel_properties{
  sycl::ext::oneapi::experimental::sub_group_size<DispatchPolicy::SubgroupSize>
};
```
`media/docs/cpp/cute/12_intel_performance_guide.md` states this explicitly:
*"Intel Xe always uses 16-wide subgroups. The subgroup size must be set to
16 in all kernel configurations… A mismatch causes silent correctness
failures."*

**`threads per work-group = work-items / sub-group-size` is realized as
`MaxThreadsPerBlock = size(TiledMma{})`.** From
`include/cutlass/gemm/kernel/xe_gemm.hpp:85-100`:
```cpp
static constexpr int ATOM_M = get<1>(typename TiledMma::ThrLayoutVMNK{}.shape());
static constexpr int ATOM_N = get<2>(typename TiledMma::ThrLayoutVMNK{}.shape());
static constexpr int ATOM_K = get<3>(typename TiledMma::ThrLayoutVMNK{}.shape());
static constexpr auto Num_SGs = ATOM_N * ATOM_M * ATOM_K;   // e.g. 32
static constexpr uint32_t MaxThreadsPerBlock = size(TiledMma{});
```
`get_block_shape()` returns `dim3(MaxThreadsPerBlock, 1, 1)` — the SYCL
work-group's local work-item extent. `Num_SGs` (sub-groups per work-group,
e.g. 32 for an `8x4x1` layout) × `SubgroupSize` (16) == `MaxThreadsPerBlock`
(512) — the same division the task's reference formula describes, just
expressed as `MaxThreadsPerBlock / SubgroupSize == Num_SGs`.

**`TiledMMAHelper` decides how many DPAS-atom repetitions each sub-group
performs.** From `00_bmg_gemm.cpp:364-377`:
```cpp
using TileShape = Shape<_256, _256, _32>;              // work-group tile
using TiledMma = typename TiledMMAHelper<
    MMA_Atom<XE_DPAS_TT<8, float, cute::bfloat16_t>>,  // M=8,N=16,K=16 DPAS atom
    Layout<TileShape>,
    Layout<Shape<_8, _4, _1>, Stride<_4, _1, _0>>       // 8x4x1 sub-group arrangement
>::TiledMMA;
```
With this configuration each 16-work-item sub-group operates on a
contiguous 32x64x32 chunk (4x4x2 iterations) of the 256x256x32 work-group
tile — i.e. 32 DPAS-atom invocations per sub-group. `ThrLayoutVMNK`
(`include/cute/atom/mma_atom.hpp:234`) is the CuTe layout object encoding
which work-item within the sub-group owns which register fragment — the
direct analog of ESIMD's manual "this thread's `simd<T,N>` holds these N
elements," except computed via layout algebra instead of hand-written
register variables.

**Register-pressure control is exercised via template tile-shape
parameters, not manual register variables.** `12_intel_performance_guide.md`
frames `TileShape`, sub-group layout, and `PipelineStages` as the
compile-time knobs trading register footprint against occupancy/bandwidth —
the same lever ESIMD exposes via `-doubleGRF` and manual `simd` sizing, but
chosen once via template arguments (`using TileShape = Shape<...>`) rather
than tuned per-kernel by hand-counting live vectors.

### Key differences / gotchas

- **No manual register variables at all** — `Tensor`/`SubgroupTensor`
  objects (`include/cute/tensor_sg.hpp`) replace `simd<T,N>`; their physical
  GRF layout is derived from `TiledMma`/`TiledCopy`, not hand-declared.
- **Sub-group size is a hardware constant (16), not "1."** This inverts the
  ESIMD mental model: subgroup=1 means "I explicitly vectorize within one
  thread"; sycl-tla's subgroup=16 means "16 work-items ARE one hardware
  thread, compiler decides the lane assignment." Wrong `sub_group_size` is a
  silent-wrong-answer bug, same danger class as ESIMD's alignment pitfalls,
  different layer.
- **Tile shape IS the register-pressure control, resolved at compile time.**
  No `grf_size`/`large_register_file`/`doubleGRF`-equivalent **compiler
  flag** was found anywhere in this checkout (only prose describing the
  256-register budget as a constraint, not a mode switch) — but see the
  Epilogue/kernel-opt section below: a **kernel-launch property**
  `grf_size<N>` DOES exist (different mechanism, same intent).
- **DPAS-atom count per sub-group is derived (`SG_M`/`SG_N`/`SG_K` via
  `ceil_div`), not a hand-written loop trip count** — ESIMD's "32-128+
  elements/thread" rule is satisfied automatically once `TileShape` and the
  sub-group layout are chosen.
- **Codegen hygiene is enforced by `static_assert`s at compile time**
  (e.g. `BLK_M % TiledMma{}.tile_size_mnk<0>() == 0` in `xe_gemm.hpp:89`),
  a safer failure mode than ESIMD's alignment rules (which compile fine but
  silently produce wrong results if violated) — though sycl-tla still has
  its own silent-wrong-answer risk class (`sub_group_size` mismatch above).
- **No explicit SLM/barrier pipelining in the standard GEMM mainloop** — see
  the SLM section below; `12_intel_performance_guide.md` states the
  standard BF16 GEMM path bypasses SLM entirely.

---

## Tile-based global memory access, cache hints, and DPAS operand layout

### ESIMD approach (from esimd-lsc-2d-gather-scatter, dpas-operand-patterns)

- **2D block load/store**: `lsc_load_2d<T,W,H,NBlk,Transposed,Transformed,
  L1Hint,L3Hint>(payload)` / `lsc_store_2d<...>(payload, data)`, addressed
  via `config_2d_mem_access<T,W,H,NBlk>`: base pointer,
  `surface_width`/`surface_pitch` (bytes **minus 1**), `surface_height` (rows **minus 1**),
  `x_offset` (elements)/`y_offset` (rows). Hardware limits:
  `BlockWidth*BlockHeight*NBlocks*sizeof(T) <= 2048`; `W*sizeof(T)<=64B`;
  `H<=32` (load)/`H<=8` (fp16 store); base 64B-aligned.
- **`Transposed=true`** legal only for 4-/8-byte types (never `half`
  directly — workaround: load as `uint32_t` then `bit_cast_view<half>()`).
  `Transformed=true` is the separate VNNI-pack flag, mutually exclusive with
  `Transposed`.
- **`lsc_prefetch_2d<...>`** is a separate, explicit call the kernel author
  issues manually (e.g. one tile ahead).
- **Cache hints are an explicit enum at every call site**:
  `cache_hint::{cached, uncached, streaming, write_back}` for L1 and L3
  independently — a manually-tuned perf knob (measured: wrong hint choice
  can be 33%-7x slower).
- **DPAS operand contract** (`xmx::dpas<SD,RC,Tacc,Tc,Tb,Ta>`): this example uses
  `SD=8`, `RC=8` (RC is not fixed at 8 for all shapes; 2026-11-16 Correction of the old swapped
  RC/SD comment, per oneAPI 2026.1 `xmx/dpas.hpp`). fp16: `SD=8 steps x 2 fp16/step = 16`
  K-elements/call. `a_tile`/`acc` are row-major; **`b_tile` must arrive
  VNNI-packed** (`uint32[k_pair*16+n] = {fp16[n,2*k_pair], fp16[n,2*k_pair+1]}`).
  Four different manual load recipes are documented to produce this
  packing; getting the gather lane axis/NElts wrong silently produces
  garbage (no compile-time check).

### sycl-tla equivalent

Two parallel implementations exist: a **legacy** path
(`copy_xe_legacy_*.hpp`, explicit `CacheControl` enum) and a newer
**`copy_xe_2d.hpp`** path (raw inline-asm, no cache-control parameter).
Block sizes are distinct `Copy_Atom` types, e.g.
`include/cute/arch/copy_xe_legacy_U16.hpp`:
```cpp
struct XE_2D_U16x8x16_LD_N  { using BlockShape = Shape<_8,_16>; ... };   // 8x16 non-transpose load
struct XE_2D_U16x16x16_LD_V { ... };   // VNNI ("V") load, 16x16
struct XE_2D_U16x16x8_LD_T  { ... };   // transpose ("T") load
struct XE_2D_U16x8x16_ST_N  { ... };   // store
```
Naming: `XE_2D_U<bits>x<Height>x<Width>_<LD|ST>_<N|V|T>` (N=no transform,
V=VNNI-transformed load, T=transpose load) — a direct structural analog of
ESIMD's `Transposed`/`Transformed` boolean flags, reified as distinct named
types instead. The newer generic path
(`include/cute/arch/copy_xe_2d.hpp`) is parametric:
```cpp
template <int Bits, int Height, int Width, int BlockWidth = Width>
struct XE_LOAD_2D_VNNI : XE_Copy_Op_2D_Base<Bits, Height, Width, Width/BlockWidth> {
  static_assert(Bits == 8 || Bits == 16, "Unsupported data size");
  // asm: "lsc_load_block2d.ugm (M1, 1)  %0:d%2.%3x%4x%5nt flat[%1+(0,0)]"
};
```

**Copy-atom selection is automatic**, not hand-picked. `block_2d_transform_selector`
/`block_2d_selector` in `include/cute/atom/copy_traits_xe_2d.hpp` (~line
795/831) inspects the `TiledMMA`'s desired operand layout and picks
`Block2DTransform::{N,T,V}` — returning `XE_LOAD_2D_VNNI<...>` whenever the
B operand needs VNNI packing for 8/16-bit types. The GEMM mainloop
(`include/cutlass/gemm/collective/xe_mma.hpp`) declares
`using GmemTiledCopyB = void; // autoselect` and dispatches through this
selector.

**Prefetch** is explicit but shape-automatic: `xe_mma.hpp` builds dedicated
prefetch `TiledCopy`s via `make_block_2d_prefetch(copy_a/b)`, then issues
`prefetch(...)` for `DispatchPolicy::Stages` iterations ahead — same "N
tiles ahead" idea as ESIMD's `lsc_prefetch_2d`, but width/height come from a
heuristic (`gcd(shape_x, 512/sizeof_bits_v<ValType>)` — "retrieve whole
cache lines") rather than author-specified.

**Cache hints — mapping and gap**: the **legacy** path defines a matching
enum:
```cpp
enum class CacheControl {
  kDefault=0, kL1UC_L3UC=1, kL1UC_L3C=2, kL1C_L3UC=3,
  kL1C_L3C=4, kL1S_L3UC=5, kL1S_L3C=6, kL1IAR_L3C=7,
};
```
— structurally mirroring ESIMD's L1x L3 `cache_hint` matrix. **However every
call site in this checkout hardcodes `CacheControl::kL1C_L3C`** (~30 sites
across `copy_xe_legacy_builtin.hpp`/`copy_xe_legacy_spirv.hpp`) — no
plumbing lets a kernel author choose differently. The newer
`copy_xe_2d.hpp` path (the one actually wired into `xe_mma.hpp`) has **no
`CacheControl` parameter at all** — cache behavior is a fixed asm-mnemonic
suffix (`lsc_load_block2d.ugm.ca.ca.uc`, `lsc_store_block2d.ugm.uc.wb`), not
a user-facing knob.

**DPAS fixed shape matches ESIMD exactly.** `XE_DPAS_TT<M,...>`'s
`K = 256/max(bits_A,bits_B)` (-> 16 for bf16/fp16, matching ESIMD's
`SD=8x2=16`), fixed `N=16`, `dpas.<B>.<A>.8.<M>` embeds the same `RC/SD=8`
systolic constants — both libraries target the identical instruction, just
at different abstraction levels.

### Key differences / gotchas

- **Per-load cache-hint tuning is NOT exposed on the path sycl-tla actually
  uses.** The active `copy_xe_2d.hpp` atoms hardcode cache-control asm
  suffixes; the `CacheControl` enum mirroring ESIMD's hint matrix exists
  only in `_legacy` headers, itself hardcoded to `kL1C_L3C` everywhere. An
  ESIMD kernel relying on `streaming`/`uncached` hints for specific tiles
  (e.g. write-once output) has **no equivalent override** here — you'd need
  to hand-roll a new `Copy_Atom` with a different asm suffix.
- **VNNI packing for the B operand is fully automatic** — derived from the
  `TiledMMA`'s `BLayout` (`mma_traits_xe.hpp`'s `wi_interleave_t`), replacing
  all four of ESIMD's manual load recipes and their "wrong gather axis ->
  silent garbage" failure mode with a single compile-time-checked selection.
- **Byte/element-offset bookkeeping (bytes-minus-1, elements-minus-1) is
  gone** — `Copy_Atom::copy(baseoffset, width, height, pitch, coord, dst)`
  derives these internally from `cute::Layout`/`Stride` algebra, removing
  ESIMD's "x offset in elements not bytes" / "width-minus-1" pitfall classes
  entirely.
- **Prefetch tile shape is heuristic, not freely parameterizable per-call**
  the way `lsc_prefetch_2d<T,W,H,NBlk,...>` is — a port can't just pick an
  arbitrary prefetch size without either accepting the heuristic or writing
  a custom `PrefetchOp`.

---

## SLM tile-based access and barrier/pipelining

### ESIMD approach (from esimd-lsc-slm, esimd-nbarrier-pipelining)

- `slm_init<BYTES>()` must be the unconditional first statement in any
  kernel using SLM (fixed compile-time allocation size).
- Contiguous tile I/O via `slm_block_load<T,N>`/`slm_block_store<T,N>`
  (byte-granular offsets); non-contiguous via `lsc_slm_gather`/`lsc_slm_scatter`
  (element-major data layout for `NElts>1` — address-major is a common
  silent-corruption bug).
- Canonical pattern: cooperative load global->SLM by all work-items,
  `barrier()`, all work-items read arbitrary SLM offsets, second `barrier()`
  before next iteration's writes. Also used for cross-work-item reductions
  (K-split partial-sum) and as a transpose device.
- SLM is a hardware-limited, per-XE-core shared resource (64-160 KB
  depending on SKU) trading off directly against occupancy.
- **Named-barrier pipelining**: a **split barrier** decouples "signal done"
  (`arrive`, non-blocking) from "block until everyone's done" (`wait`,
  blocking) via `nbarrier` (hardware Message-Gateway unit, up to 32 named
  barriers/Xe-Core, separate producer/consumer counts). The arrive<->wait
  window is deliberately filled with independent latency-hiding work (next
  iteration's loads/prefetch, register-only ALU). Double-arrive-without-wait
  deadlocks; only add an nbarrier where no existing `barrier()` already
  provides the same guarantee.

### sycl-tla equivalent

**GEMM mainloop: confirmed, SLM is NOT used.** A repo-wide grep for
`local_accessor|__local|group_local_memory|sycl::local` returns nothing in
mainloop code — only generic CUDA-`__shared__`-to-SYCL compat shims and a
generic kernel-launch wrapper. `include/cutlass/gemm/collective/xe_mma.hpp`
(`MainloopXeL1Staged`) has no `SharedStorage`/`smem_size` symbol at all;
`Params` holds only global-memory tensors. The mainloop copies directly
global->register:
```cpp
CUTLASS_PRAGMA_UNROLL
for (; prefetch_k < DispatchPolicy::Stages; prefetch_k++) {
  prefetch(prefetch_a, pAgA(_, _, _, prefetch_k));
  prefetch(prefetch_b, pBgB(_, _, _, prefetch_k));
}
for (int k_tile = k_start_idx; k_tile < k_tile_count + k_start_idx; k_tile++, prefetch_k++) {
  barrier_arrive(barrier_scope);
  copy(copy_a, tAgA(_,_,_,k_tile), tArA);   // global -> register fragment, no SLM
  copy(copy_b, tBgB(_,_,_,k_tile), tBrB);
  if (prefetch_k < k_tile_count) {
    prefetch(prefetch_a, pAgA(_, _, _, prefetch_k));
    prefetch(prefetch_b, pBgB(_, _, _, prefetch_k));
  }
  reorder(tArA, tCrA); reorder(tBrB, tCrB);
  cute::gemm(tiled_mma, tCrA, tCrB, accum);
  barrier_wait(barrier_scope);
}
```
`Stages` (a compile-time template param of `MainloopXeL1Staged<Stages,
Schedule>`) controls only **prefetch depth** — a `CUTLASS_PRAGMA_UNROLL`'d
prologue issues `Stages` prefetches ahead; the steady-state loop issues one
new prefetch per iteration `Stages` tiles ahead. A compile-time-unrolled
software pipeline expressed as a straight-line loop, not a multi-buffer SLM
staging state machine.

**The barrier is `cute::barrier_arrive`/`barrier_wait`**
(`include/cute/util/xe_split_barrier.hpp`), a thin wrapper over SPIR-V
`__spirv_ControlBarrierArriveINTEL`/`WaitINTEL` with an explicit
`(execution_scope, memory_scope, memory_semantics)` triple — a **generic**
split control/memory barrier, no counted/named hardware barrier register
like ESIMD's `nbarrier` (no `init(count)`/producer-consumer-count concept).
In `xe_mma.hpp` it orders global-memory copy/prefetch/MMA per iteration for
latency-hiding, not to guard SLM visibility (there's no SLM there).

**SLM DOES appear** in `applications/flash_attention_v2/collective/xe_fmha_fwd_epilogue.hpp`,
specifically the `ReduceK > 1` cross-subgroup reduction (splitting the KV
dimension across subgroups requires combining their partial softmax
states):
```cpp
struct SharedStorageReduceK {
  cute::array<ElementA, size(SGTileShapeA{}) * SGPerWG{}> a_data;
  cute::array<ElementA, AlignedSGTileA_Q{} * SGPerWG{}> a_sum_data, a_max_data;
};
using SharedStorage = conditional_t<(ReduceK{} > _1{}), SharedStorageReduceK, SharedStorageNone>;
...
copy_block_r2s(tA_max, sA_max(_,_,k_blk,a_tile), sA_row_coords);
barrier_arrive(ScopeWorkgroup, SemanticsRelease | SemanticsWGMemory);
copy_block_r2s(tA_sum, sA_sum(_,_,k_blk,a_tile), sA_row_coords);
copy_block_r2s(tArA,   sA(_,_,_,k_blk,a_tile),   sA_coords);
barrier_wait(ScopeWorkgroup, SemanticsAcquire | SemanticsWGMemory);
```
A genuine register->SLM->register (r2s/s2r) staged reduction, gated by
chained split barriers — the direct sycl-tla analogue of ESIMD's "K-split
reduction via SLM." When `ReduceK==1`, `SharedStorageNone{}` is used and no
SLM is touched at all. Intra-tile softmax reduction (the common,
non-cross-subgroup case) uses `cute::reduce<0/1,...>` — register/subgroup-
shuffle-based, not SLM — mirroring ESIMD's own preference to keep per-lane
reductions in registers except when crossing subgroup/workgroup boundaries.

### Key differences / gotchas

- **No SLM staging in the GEMM mainloop, period** — confirmed by both grep
  and direct read. Don't look for an SLM double-buffer for A/B tiles; it
  isn't there. Hardware 2D block-load (LSC) instructions load tiles
  directly global->register.
- **`Stages` is prefetch depth, not an SLM ring-buffer count** — the
  "buffering" is register fragments plus L1/L2 cache warmed by `prefetch()`,
  not explicit staged memory.
- **`barrier_arrive`/`barrier_wait` is scope+semantics, not counted/named**
  — no `nbarrier`-style ID/producer-count/consumer-count/GTWY-register
  concept. The mainloop's arrive/wait pair orders global-memory operations,
  not SLM visibility.
- **SLM reappears only where cross-subgroup combination is unavoidable** —
  the FMHA epilogue's `ReduceK>1` path is the file to compare against
  (`xe_fmha_fwd_epilogue.hpp`'s `reduce_A`) when porting an ESIMD attention
  kernel's cross-subgroup reduction logic, not the GEMM mainloop.
- **An ESIMD kernel's SLM tile-caching for A/B reuse across subgroups in a
  workgroup has no direct sycl-tla knob** in the stock Xe mainloop — that
  reuse is expected to come from hardware L1/L2 caching plus the 2D
  block-load's built-in tiling. Genuine SLM-based tile sharing beyond what
  `xe_mma.hpp` provides would require a custom collective, not a template
  option in this checkout.

---

## Epilogue fusion and general kernel-optimization knobs

### ESIMD approach (from intel-esimd-fuse, intel-gpu-kernel-opt)

- **Fusion is hand-written, instruction-level code**: load once into
  `simd<T,N>` registers, chain reduction/selection/normalization/activation/
  bias ops directly in the kernel body, store only the final result — no
  intermediate global-memory round trips. Documented examples: fused
  softmax+top-K+normalize; fused quantized-KV-cache decompression into
  decode attention (measure the unfused cost fraction first — 3-7% at
  prefill vs 96-98% at decode — before committing); MoE gate+up+activation+
  down in one kernel; RMSNorm+RoPE together.
- **General optimization knob catalogue**: GRF mode (doubleGRF = 256
  regs/thread, invoked via `-Xs "-options -doubleGRF"`); tile-size/
  workgroup-size tuning against per-core thread limits and SLM budget;
  occupancy target 8-16 resident threads/core; prefetch distance; SIMD
  width choice (16 for reductions, 32 for mad fusion); plus ESIMD-only
  register-regioning/bank-conflict-pinning levers
  (`ESIMD_PRIVATE`+`ESIMD_REGISTER(n)`, last resort). Priority checklist:
  eliminate spill first, then maximize DPAS density, then minimize data
  movement, then memory access, then barriers, then arithmetic, then tile
  sizes.

### sycl-tla equivalent

**Epilogue fusion** reuses CUTLASS's "epilogue visitor"/fusion-callback
template mechanism, Xe-specialized in
`include/cutlass/epilogue/fusion/xe_callbacks.hpp`. Instead of hand-writing
fused math, a user composes a `fusion::LinComb*` type and the library wires
it into the epilogue's argument/compute tree. Confirmed operation types:
`LinearCombination`, `LinCombEltAct` (activation), `LinCombPerRowBias`/
`LinCombPerColBias`, `LinCombPerRowBiasEltAct`, `LinCombDeEltAct`/
`XeLinCombDeEltAct` (binary elementwise against an aux tensor),
`LinCombSplitK`, `LinCombSoftmaxRow`, `XeLinCombTopKSoftmaxCol`. Concrete
example — ReLU fused purely by template choice
(`examples/05_bmg_gemm_with_epilogues/05_bmg_gemm_with_epilogue_relu.cpp:364-368`):
```cpp
using EpilogueOp = cutlass::epilogue::fusion::LinCombEltAct<cutlass::epilogue::thread::ReLu,
        ElementOutput, ElementComputeEpilogue, ElementAccumulator, ElementAccumulator,
        cutlass::FloatRoundStyle::round_to_nearest>;
using FusionCallbacks = cutlass::epilogue::fusion::FusionCallbacks<EpilogueDispatchPolicy,
        EpilogueOp, TileShape, decltype(tile_shape(TiledMma()))>;
```
Per-row bias (`05_bmg_gemm_with_per_row_bias.cpp`) and softmax-row
(`05_bmg_gemm_with_epilogue_softmax.cpp`) are composed the same way.

**GRF/doubleGRF equivalent — confirmed present**, as the SYCL kernel-launch
property `sycl::ext::intel::experimental::grf_size<N>`:
```cpp
syclex::properties kernel_props{syclex::sub_group_size<16>, intelex::grf_size<256>};
```
found in `examples/12_xe20_moe_gemm_cute_interface/*.cpp` (`grf_size<512>`
under Xe3, else `grf_size<256>`), `examples/06_bmg_flash_attention/xe_fmha_fwd_runner.hpp`,
and every `examples/cute/tutorial/xe_gemm*.cpp`. This is a runtime
kernel-launch property (not a template param) — closer to ESIMD's compile
flag in spirit but a SYCL property object instead. AOT/env-var hints
(confirmed, repeated identically across CI configs and
`media/docs/cpp/build/building_with_sycl_support.md:67-70`):
```bash
export SYCL_PROGRAM_COMPILE_OPTIONS="-ze-opt-large-register-file"
export IGC_VISAOptions="-perfmodel"
export IGC_VectorAliasBBThreshold=10000
export IGC_ExtraOCLOptions="-cl-intel-256-GRF-per-thread"
```

**Tile-shape/occupancy tuning**: `using TileShape = Shape<_256, _256, _32>;`
(compile-time `cute::Shape`) is set per example/kernel-shape (the softmax
epilogue example instead uses `Shape<_32, _512, _32>`), plus an explicit
subgroup layout (e.g. `Layout<Shape<_8,_4,_1>, Stride<_4,_1,_0>>`) fed into
`TiledMMAHelper`. No documented "sweep these template params" methodology
was found in `docs/`/`CHANGELOG-SYCL.md`/README — tuning appears done by
hand-picking/instantiating different combinations per example, with
`CHANGELOG-SYCL.md` recording outcomes ("Overall performance improved from
~45% to ~78% of peak") rather than a prescriptive procedure.

### Key differences / gotchas

- **Fundamental shift: instruction-level hand-fusion vs. template-type
  composition.** ESIMD fusion means editing the kernel body. sycl-tla
  fusion means choosing a different `fusion::LinComb*` type (or composing a
  custom visitor tree) and re-instantiating the
  `FusionCallbacks`/`CollectiveEpilogue`/`GemmUniversal` stack — no
  kernel-body editing possible or expected.
- **Iteration speed differs sharply.** An ESIMD change recompiles one
  function/translation-unit. A sycl-tla `TileShape`/`TiledMma`/epilogue-type
  change recompiles the entire template instantiation chain (mainloop +
  epilogue + tile scheduler + kernel wrapper) — consistent with
  `CHANGELOG-SYCL.md` framing tile-shape support as multi-PR engineering
  effort, not a runtime knob flip.
- **What's tunable is bounded by the library's exposed template surface.**
  ESIMD authors can hand-fuse any op chain expressible in registers. In
  sycl-tla, only patterns the library ships a `fusion::LinComb*`/visitor
  specialization for are directly composable. A genuinely novel fusion
  (e.g. an orthogonal-rotation-fold KV-cache trick) requires writing a new
  visitor specialization at the library level, not a quick kernel-body edit.
- **GRF control lives in two places now, and they must agree**: the
  `grf_size<N>` property literal in source, AND the AOT env vars
  (`-cl-intel-256-GRF-per-thread`/`-ze-opt-large-register-file`) at
  build/link time — porting the ESIMD "flip doubleGRF and rebuild" habit
  means remembering both.
- **No manual occupancy math exposed at the kernel-body level.** ESIMD's
  `resident_wgs_per_core = min(thread_limit/threads_per_wg,
  slm_budget/slm_per_wg)` reasoning has no equivalent lever in sycl-tla
  source — occupancy is emergent from the chosen
  `TileShape`/`TiledMma`/`grf_size`, not set directly.
- **Register-pressure diagnosis likely still uses the same underlying
  tooling** (spill/fill via compiler output, ISA disassembly, i.e. the
  repo's own `hw-profile-and-asm-analysis` skill still applies), since
  sycl-tla still lowers to the same IGC/ze backend — no sycl-tla-specific
  spill-diagnosis guidance was found in this checkout.

---

## Scope note: what wasn't (and doesn't need to be) individually mapped

This document maps the **HW-intrinsic-level** ESIMD skills (the ones under
`kernel_basic_skills/` that teach direct hardware mechanisms: SIMD/subgroup
model, 2D-block-load, DPAS, SLM, barriers, fusion, general opt knobs). The
repo's `kernel_specific_skills/` (e.g. `sdp-bf16`, `moe-routing`,
`esimd-fp16-gemm/*`) and `kernel_toolchain_skills/` (e.g. `sycl-esimd-build`,
`xpu-sycl-esimd-integration`, `esimd-kernel-testing`) are algorithm- or
build-process-level skills that *apply* the basic-skill mechanisms above —
they don't introduce new HW intrinsics of their own, so there's no separate
1:1 mapping to produce for them. The build/toolchain layer (how to compile
and validate sycl-tla, dependency pitfalls, driver/loader alignment) is
covered separately in `~/sycl-tla-vllm-xpu-kernels-BKM.md` (build-and-run
BKM, not a HW-mapping document — that BKM is the toolchain-skill-level
analog of this file).
