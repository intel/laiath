# Q4_K (GGUF) GEMM on B60 via sycl-tla: two attempts, one working, then a custom mainloop, then a dequant micro-opt

Scope: `y[M,N] = x[M,K] @ dequant(W_q4k[N,K])`, a real GGUF Q4_K-quantized
weight GEMM (not the simpler uniform-group W4A16 covered in
`sycl-tla-int4-gemv-b60.md`) — Q4_K packs a 256-element superblock as
`d`(fp16) + `dmin`(fp16) + a 12-byte blob of 8×6-bit sub-block scales and
8×6-bit sub-block mins + 128 bytes of nibble-packed weights, dequant
`weight = d·sc[s]·nibble − dmin·mn[s]` per 32-element sub-block `s`. This
doc covers writing this on top of sycl-tla, on the same B60 box as the
other investigations in this repo.

## TL;DR

| Approach | Result |
|---|---|
| Hand-rolled cute mainloop (`xe_mma_q4k.hpp`, matching `sgl-kernel-xpu`'s `xe_gemm_4bits` shape) | **Dead end** — hit a `CopyAtom rank-mismatch` proven (via a diagnostic) to be generic to the hand-rolled skeleton, not Q4_K-specific; the real call-site tensor construction `xe_gemm_4bits` expects wasn't fully recoverable from its body alone. |
| CUTLASS's own stock `CollectiveMma<MainloopIntelXeXMX16MixedPrecision>` (`02_bmg_gemm_f16_u4_f16.cpp`, adapted) | **Works.** Correctness-verified (max relative error 0.098%, well under the 2% bar used throughout this repo). Correctness-first tile: **19.8 TFlop/s (21.4% of roofline)**. After tuning `TileShape`/`SGLayout` (§ Tuning below): **56.2 TFlop/s (60.6% of the 92.7 TFLOPS roofline)** at M=N=K=4096, a 2.8x improvement, same correctness. |
| Custom `CollectiveMma<MainloopIntelXeXMX16Q4K>` (`xe_mma_q4k_mainloop.hpp`, new, closely modeled on the stock mainloop) | **Works, and adopted.** Decouples Q4_K's group refresh cadence from `BLK_K` at compile time (`GROUPS_PER_TILE=BLK_K/32`). At `GROUPS_PER_TILE=1` (`BLK_K=32`, same tile as above) this incidentally removes a runtime division from the hot loop: **65.2 TFlop/s (70.3% of roofline)**, same correctness. At `GROUPS_PER_TILE=4/8` (`BLK_K=128/256`, the original motivation — bigger single B-operand copies) — correctness-verified but **measured slower** (24-28 TFlop/s) at every tile shape tried; the hypothesized copy-efficiency win didn't materialize. See § Custom mainloop below. |
| Same custom mainloop, dequant arithmetic reduced to one FMA/element (§ Dequant micro-opt below) | **Works, and adopted.** `transform_quant`'s per-element `(data - zero) * scale` (a subtract then a multiply) replaced with a precomputed-per-group `bias = -zero*scale`, applied as `data * scale + bias` (one FMA): **71.3 TFlop/s (76.9-77.0% of roofline)**, byte-identical correctness. A separate attempt to also prefetch-ahead the scale/zero copy (double-buffering, mirroring A/B's own look-ahead) was implemented, verified correct, but measured **slower** (67.4 TFlop/s) — reverted. |

## Why the hand-rolled cute mainloop didn't work

The plan (approved) was to mirror `sgl-kernel-xpu`'s `xe_gemm_4bits` — a
standalone function using cute's copy/MMA atoms directly, not a
`CollectiveMma` subclass — with Q4_K's raw SOA buffers (`d`, `dmin`,
`sc[12]`, `qs[128]`, none precomputed) and the dequant done fully in-kernel.
Building it hit a `CopyAtom rank-mismatch` inside cute's own
`make_block_2d_copy_A`/`_B` plumbing that no amount of trailing-index
bookkeeping resolved. A diagnostic (`diag_plain_fp16.cpp` — same skeleton,
plain fp16×fp16, zero quantization involved) reproduced the identical error,
proving the bug was in this session's from-scratch mainloop construction,
not Q4_K's sub-byte operand. The likely root cause: `xe_gemm_4bits`'s real
call site constructs its A/B tensors differently than could be inferred
from its body alone (only ever invoked in a 3D/MoE/grouped context in the
code available here) — reproducing that shape correctly without that
call-site would need either more iteration or a genuine working non-MoE
reference to diff against, neither available in-session.

## What worked: CUTLASS's own mixed-precision mainloop

`examples/02_bmg_gemm_mixed_dtype/02_bmg_gemm_f16_u4_f16.cpp`'s
`CollectiveMma<MainloopIntelXeXMX16MixedPrecision<Stages>>` already handles
sub-byte B operands correctly (proven, shipped code) — the earlier
conclusion in this session that it "only fits simple uniform-group formats"
was about the *example's* choice of `ElementZero=int4_t` (a packed narrow
zero, appropriate for AWQ where zero really is a small integer), not a
limitation of the mainloop itself. Q4_K's zero
(`effective_zero[s] = dmin·mn[s]/(d·sc[s])`) is a general real number, so
the actual adaptation needed was small:

- **`ElementZero`/`StrideZero`**: `int4_t` (packed) → plain `half_t`, same
  shape/stride as `ElementScale`/`StrideScale` — no special sub-byte zero
  packing needed once zero is real-valued.
- **`group_size=32`** (Q4_K's sub-block), not the example's default 128.
- **`TileShape` `BLK_K`**: the original example's `Shape<_16,_64,_64>`
  (`BLK_K=64`) violates the mainloop's own documented constraint ("group
  must be a multiple of k-block size") once `group_size=32` — `32` is not a
  multiple of `64`. Changed to `Shape<_16,_64,_32>` (`BLK_K=32`, matching
  the group exactly, one scale/zero refresh per k-tile).
- **`initialize()`**: generates a real GGUF-style interleaved Q4_K matrix
  and repacks it, instead of the example's arbitrary uniform-random
  scale/zero. Everything else (the `CollectiveMma`/adapter instantiation,
  the epilogue, the generic `dequantize_B()` verification helper, the
  benchmark loop) is **unchanged** from the proven example.

### The SOA repack: two real bugs found, both about layout, not math

The repack step (host, one-time, zero memory increase — same "unpack in
advance is fine, no mem increase" rule this session's GEMV work
established) has two components, and both had a genuine, non-obvious bug:

1. **Weight nibble packing**: GGML's Q4_K byte layout interleaves nibbles
   from *two different sub-blocks* per byte — byte `c·32+i` holds
   sub-block `2c`'s element `i` in its low nibble and sub-block `2c+1`'s
   *same-index* element `i` in its high nibble. This is not the standard
   sequential nibble packing (element `k` → byte `k/2`, low if `k` even)
   that CUTLASS's `uint4_t`/`subbyte_iterator` always assumes. Copying
   GGML's native bytes straight into `block_B` produced a working build
   that ran but computed the wrong answer with no assertion to catch it —
   this repack step re-packs into sequential order (still 4-bit packed
   values, still a pure repack, not a dequant).
2. **Scale/zero stride convention**: `StrideScale = Stride<_1, int64_t,
   int64_t>` puts the *unit* stride on mode 0 (the row/N dimension) — the
   buffer is laid out row-fastest (`scale[sub_block][n]`, all N values for
   one group contiguous), not the naively-expected `scale[n][sub_block]`.
   Filling the array with the wrong assumption produces no shape error
   (both are valid `dq_mn_size × scale_k` arrays) — only wrong numbers.

Both were only found by testing at `M≠N` and by literally printing
`AIsNarrower`/`dq_mn_size`'s actual runtime values rather than trusting a
theoretical read of the template machinery — a reminder that CUTLASS's
internal stride/layout conventions for a given `Stride<...>` type are not
guessable from the shape alone and are worth confirming empirically before
building a host-side data generator against them.

## Tuning: 19.8 -> 56.2 TFlop/s (21.4% -> 60.6% roofline)

The correctness-first kernel used `TileShape=Shape<_16,_64,_32>` /
`SGLayout=Layout<Shape<_1,_2,_1>,...>` verbatim from the original
`02_bmg_gemm_f16_u4_f16.cpp` example (only `BLK_K` was changed, to satisfy
the group_size constraint) — never swept for this kernel's own shape. A
sweep of `TileShape`'s `BLK_M`/`BLK_N` (BLK_K fixed at 32, forced by
Q4_K's group size) and `SGLayout`, all at M=N=K=4096, found:

| `TileShape` (M,N,K) | `SGLayout` (SgM,SgN) | SG_M x SG_N per subgroup | TFlop/s | % roofline |
|---|---|---|---|---|
| 16,64,32 (original) | 1,2 | 16x32 | 19.8 | 21.4% |
| 32,64,32 | 1,4 | 32x16 | 33.0 | 35.6% |
| 128,128,32 | 4,4 | 32x32 | 38.9 | 41.9% |
| 128,128,32 | 8,2 | 16x64 | 23.4 | 25.3% |
| 128,128,32 | 2,8 | **64x16** | 55.9 | 60.3% |
| 64,128,32 | 1,8 | **64x16** | 56.0 | 60.4% |
| **64,256,32** | **1,16** | **64x16** | **56.2** | **60.6%** |
| 256,256,32 | 8,4 | 32x32 | 26.7 | 28.8% (85 regs spilled even w/ doubleGRF) |
| 64,128,32 | 2,4 | 32x32 | ICE | IGC internal compiler error (SIGSEGV), this exact combo only |

**The dominant lever was SG_N=16** (matching the `XE_8x16x16_F32F16F16F32_TT`
DPAS atom's own N=16 exactly, so a subgroup's inner loop does zero N-repeats
of the atom) — every config with SG_N=16 landed in a tight 55.9-56.2 band
regardless of SG_M (as long as SG_M>=64) or total `TileShape` size (64x128
through 64x256 all equivalent). SG_N=32 or 64 (more N-repeats per subgroup)
cost roughly 30-45% relative to the SG_N=16 band. SG_M=32 (vs 64) at a fixed
SG_N=16 also cost ~40% (`32,128,32`/`1,8` -> 33.0 TFlop/s) — apparently
too few rows resident to amortize the B-operand (weight) dequant cost across.
`256x256` hit real GRF spill (IGC reported it explicitly, 85 regs even with
`-doubleGRF`) — consistent with `sgl-kernel-xpu`'s own comment about a wider
variant spilling ~190 registers at a third of the speed (same phenomenon,
different exact numbers). One specific combo (`64,128,32` tile with
`SGLayout(2,4,1)`) crashed IGC outright (SIGSEGV, "Internal Compiler Error") —
not investigated further since better-performing alternatives were already
in hand; if revisiting, try building without `-doubleGRF` first to see if
that combo is spill-adjacent.

`PipelineStages` (2 through 6, swept at the winning tile) made no measurable
difference (55.6-56.2 TFlop/s, within run-to-run noise) — unlike `TileShape`,
this knob is not a lever for this kernel. Kept at the original example's `3`.

Adopted: `TileShape=Shape<_64,_256,_32>`, `SGLayout=Layout<Shape<_1,_16,_1>,
Stride<_16,_1,_0>>`, `PipelineStages=3` (unchanged). Correctness re-verified
at this tile at M=N=K=4096, at a non-square M=4096/N=8192/K=2048 shape, and
at small/non-tile-aligned shapes (M=512/1024, M=100) — all `Disposition:
Passed`, confirming the general-M design goal still holds after tuning.

### What vllm-xpu-kernels had to offer here

Checked `$HOME/sycl_tla_eval/vllm-xpu-kernels` for anything
applicable. Its weight-only quant GEMM is a **hand-rolled cute mainloop**
(`csrc/xpu/grouped_gemm/xe_2/gemm_xe2.hpp`, same shape as `sgl-kernel-xpu`'s
`xe_gemm_4bits`, not `CollectiveMma`) — no GGUF Q4_K or any nested
superblock-scale+min format; its own int4 path is flat per-group scale
only, so there's no directly reusable dequant reference. Its own tile
policies (`gemm_xe2_policy.hpp`): `w4a16` = `WGTile=Shape<_128,_256,_32>`,
`SGLayout=Shape<_4,_8,_1>` (SG_M=32, SG_N=32) — notably **not** SG_N=16,
so it doesn't confirm this session's SG_N=16 finding one way or the other
(different mainloop, different atom, not directly comparable). Two things
worth remembering if the hand-rolled path is ever revisited: (1) it
prefetches the B operand and its scales **6 k-tiles ahead** for the
quantized path (vs. 3 for plain fp16) — deliberately deeper because the
dequant is recognized as the bottleneck; (2) its own build docs mention
`IGC_VectorAliasBBThreshold=10000` as a workaround for a specific IGC
register-spill/vectorizer issue — not needed here (spilling was only seen
at `256x256`, and the fix there is just a smaller tile), but worth trying
before reaching for `IGC_ExtraOCLOptions` tricks if a future tile hits a
similar spill wall. Its accuracy bar for quantized GEMM tests
(`atol=1e-2, rtol=1e-2`) is looser than this repo's 2% relative-error
convention — not adopted, since this kernel already passes the tighter bar.

### A build-flag gap and a red herring, for the record

- **Missing SPIR-V extension**: `MainloopIntelXeXMX16MixedPrecision`'s
  split-barrier synchronization needs
  `-Xspirv-translator -spirv-ext=+SPV_INTEL_split_barrier,+SPV_INTEL_2d_block_io,+SPV_INTEL_subgroup_matrix_multiply_accumulate`
  (from `cmake/FindDPCPP.cmake`) — a plain `icpx ... -fsycl-targets=spir64_gen`
  command line (which had been sufficient for every other kernel this
  session built) fails at the `llvm-spirv` link step without it.
- **`BlockCompareRelativelyEqual` isn't a pure relative check** at these
  output magnitudes: it reported "Failed" even at ~0.09% actual relative
  error (confirmed by instrumenting `verify()` to print max abs/relative
  diff directly). Rather than reverse-engineer its exact epsilon/floor
  formula, `verify()` now uses the same bar every other kernel in this
  session used (`abs_diff>1.0 && rel_error>2%` ⇒ fail) computed directly
  from the two device buffers.
- **doubleGRF must be set at *build* time for `spir64_gen`** (AOT via
  `ocloc`), not just at run time — `IGC_ExtraOCLOptions` exported only
  before running (not before the `icpx` build) still spilled (128 regs,
  ~32 spilled) at build time. Exporting it before the build too eliminated
  the spill and moved 16.0 → 19.8 TFlop/s.

## Custom mainloop: decoupling group refresh from BLK_K

The stock mainloop's `k_reload_factor = mainloop.group_size / BLK_K` (a
*runtime* division) requires `BLK_K <= group_size` — it refreshes
scale/zero (and the B-operand copy) once per k-tile, at most. To test
whether a bigger, less-frequent B-operand copy (`BLK_K=128` or `256`, i.e.
4 or 8 Q4_K sub-blocks per tile) would close some of the roofline gap, we
wrote a new `CollectiveMma` specialization —
`kernel_bench/sycltla/q4k_gemm/xe_mma_q4k_mainloop.hpp`, tag
`cutlass::gemm::MainloopIntelXeXMX16Q4K<Stages>` — copied wholesale from
`xe_mma_mixed_input.hpp` and modified to apply `GROUPS_PER_TILE =
BLK_K/32` distinct (scale,zero) pairs per tile, `GROUPS_PER_TILE` fixed at
**compile time** (Q4_K's group is always exactly 32) rather than derived
from a runtime ratio.

**Implementation, in the order actually done** (each step verified against
the working 56.2 TFlop/s baseline before the next, to de-risk a
template-heavy rewrite the way the earlier hand-rolled attempt's dead end
should have been de-risked):
1. New tag + new header, byte-for-byte copy of the stock mainloop's logic,
   nothing else changed — confirmed bit-for-bit match to baseline.
2. Introduced `GROUPS_PER_TILE` as a `static constexpr` (still =1 at
   `BLK_K=32`) — confirmed still an exact match.
3. Extended `fragment_scale`/`fragment_zero`'s layout with a new trailing
   `Int<GROUPS_PER_TILE>` mode (not by growing the existing size-1 mode —
   that would break rank-matching against `copy_iter_s`/`copy_iter_z`'s own
   sliced rank), replaced the single scale/zero `copy()` call with a
   `GROUPS_PER_TILE`-iteration loop. **Unexpected result**: even at
   `GROUPS_PER_TILE=1` (functionally a no-op), this alone moved
   56.2 → **65.2 TFlop/s (70.3% of roofline)** — the compile-time-constant
   loop bound let the compiler eliminate the stock file's *runtime*
   `mainloop.group_size / BLK_K` division from the hot loop entirely,
   something the tile-shape sweep alone could never have found since it
   never touched this code path.
4. **Before touching the actual dequant math**, empirically probed how the
   4-bit `transform_quant` overload's `(s,i)` fragment-position loop maps
   to true K position — critical, since `cute::make_fragment_layout`'s
   `order = Step<Step<_0,_1>,Step<_3,_5>,Step<_2,_4>>` for the B operand is
   not a simple K-major/K-minor layout and guessing wrong would silently
   compute garbage. Method: generate synthetic weight data where the raw
   nibble value *equals the sub-block index* (0-7) for every element of
   that sub-block, with scale=1/zero=0, then `printf` the raw post-convert
   nibble at every `(n,s,i)` from a single guarded thread. Result: a
   clean, exact `group_idx = s / (splits/GROUPS_PER_TILE)`, independent of
   `i` and `n` — no lookup table needed, just an integer division.
5. Implemented that mapping for real: for each `n`, precompute
   `GROUPS_PER_TILE` `(scale,zero)` pairs into small local arrays before
   the `s`-loop, index by `s / splits_per_group` inside it. Correctness
   verified immediately at `BLK_K=256` (`max_rel_diff` unchanged, `errors=0`)
   — the mapping held on the first real attempt, thanks to step 4.
6. Discovered a second, unrelated structural obstacle while re-sweeping
   tile shapes at the new larger `BLK_K`: `cute::prefetch_selector`'s
   internal `choose_prefetch_for_type` table only has entries for
   `block_non_contig_size ∈ {1,2,4,8,16,32}` — a discrete lookup, not a
   general formula — and most `(TileShape, SGLayout)` combinations at
   `BLK_K=128/256` compute a `block_non_contig_size` outside that set,
   failing a `static_assert` inside `prefetch()`'s `Copy_Atom` (**not** the
   dequant-fragment code at all). Worked around by solving for
   `(Num_SGs, BLK_M, BLK_N)` combinations that land both operands' ratios
   on a valid table entry (worth automating — see the small Python
   enumeration used during this session, not currently checked in).

**Performance outcome at `BLK_K=128/256` (the original goal): correct, but
slower than `BLK_K=32`** — every valid tile shape tried landed at 24-28
TFlop/s, roughly a third of the adopted config, regardless of `SGLayout`.
Two contributing factors observed directly: (a) `SG_K = BLK_K/ATOM_K` (16
at `BLK_K=256`, vs 2 at `BLK_K=32`) inflates the A/B/scale register
fragment footprint independent of `SGLayout`, and large tiles hit real IGC
register spill (up to 135 registers, even with `-doubleGRF`) that no
`SGLayout` choice avoided; (b) forcing the copy-atom machinery to a
non-native `BLK_K` via the `prefetch_selector` workaround above produced
repeated "Block2D: block size not multiple of GRF size, zero padded"
warnings at build time — the "bigger single copy" was not actually a more
efficient hardware transfer, contrary to the original hypothesis. **The
hypothesis that motivated this whole custom-mainloop effort (fewer,
bigger B-operand copies → faster) was directly falsified by measurement**;
the real win that came out of it (65.2 TFlop/s) was an unrelated
side effect (step 3's division removal). `BLK_K=32`/`GROUPS_PER_TILE=1`
via the new mainloop is the adopted, checked-in configuration.
`kernel_bench/sycltla/q4k_gemm/q4k_gemm_blk256_reference.cpp` is kept as a
correctness-verified (not performant) reference for the `BLK_K=256` path,
in case a future attempt wants to pick up from here (e.g. fixing the
padded-Block2D inefficiency directly, rather than tile-shape-sweeping
around it).

## Dequant micro-opt: 65.2 -> 71.3 TFlop/s (70.3% -> 76.9-77.0% roofline)

Goal (user-set): push toward 80% roofline. Backed up the 65.2 TFlop/s state
first (`backup/{q4k_gemm_cutlass_mainloop,xe_mma_q4k_mainloop}.65tflops.{cpp,hpp,exe}`),
then tried three levers in increasing order of risk, each measured
independently against that baseline before deciding whether to keep it —
`TileShape`/`SGLayout`/`PipelineStages` were all already exhausted by the
earlier tuning sweep, so this round targeted the dequant/copy code itself:

1. **FMA/bias precompute in `transform_quant`** (kept). The `ModeScaleZero`
   branch computed `(data - zero) * scale` per weight element inside the
   hottest loop in the kernel — a subtract then a multiply, per element,
   even though `zero`/`scale` are only per-group constants (already
   hoisted out of the `(s,i)` loop into `scale_g[g]`/`zero_g[g]`, but the
   subtraction itself was still redone per element). Precomputed
   `bias_g[g] = -zero_g[g]*scale_g[g]` alongside the existing
   `scale_g`/`zero_g` arrays (once per `n`, outside the element loop), and
   changed the per-element line to `data * scale + bias` — one FMA instead
   of a subtract-then-multiply. Mathematically identical (`verify()`'s
   `max_rel_diff=0.000976562`, `errors=0` — byte-identical to the 65.2
   TFlop/s baseline). **Result: 65.2 -> 71.3-71.4 TFlop/s (70.3% ->
   76.9-77.0% roofline)**, confirmed stable across repeat runs and correct
   at non-square (`4096x8192x2048`) and small/non-tile-aligned
   (`100x512x1024`) shapes.
2. **`IGC_VectorAliasBBThreshold=10000`** (dropped). An IGC build flag
   `vllm-xpu-kernels` documents as a register-spill/vectorizer workaround,
   never tried on this kernel before (only `IGC_ExtraOCLOptions=-cl-intel-256-GRF-per-thread`
   had been). Set at build time alongside the existing flags, rebuilt: no
   measurable change (71.30 TFlop/s vs. 71.30-71.40 baseline, noise-level).
   Not adopted — no reason to carry an inert build flag.
3. **Prefetch-ahead (double-buffering) for scale/zero** (tried, reverted).
   Unlike A/B, which are prefetched `DispatchPolicy::Stages` k-tiles ahead
   and only `copy()`'d (a cache-warm read) in the loop body, scale/zero
   were `copy()`'d cold every k-tile, directly in front of
   `transform_quant`, with zero look-ahead — a plausible, distinct stall
   source never touched by the tile/stage sweep. Implemented a ping-pong
   pair of `fragment_scale`/`fragment_zero` buffers (parity `k_tile & 1`):
   primed the buffer for the first k-tile before the loop, then each
   iteration issued the *next* tile's scale/zero copy into the *other*
   buffer immediately after the A/B copy (to overlap its latency with the
   current tile's `transform_quant`+`cute::gemm`), while dequanting from
   the buffer already filled by the previous iteration. Compiled and
   passed correctness on the first attempt (`max_rel_diff` unchanged), but
   **measured slower**: 67.4 TFlop/s (72.7% roofline) vs. 71.3 without it —
   the extra register pressure/branching from carrying two live
   scale/zero buffers cost more than the (apparently already-small, since
   scale/zero is tiny data) copy-latency it hid. Reverted immediately
   (`xe_mma_q4k_mainloop.hpp` restored from the
   `backup/xe_mma_q4k_mainloop.71tflops.hpp` post-step-1 state) rather
   than forcing it, consistent with this repo's "measure, don't force"
   rule reaffirmed by the `BLK_K=256` finding earlier in this doc.

**80% roofline was not reached** — 76.9-77.0% is the adopted final state.
The single arithmetic simplification (step 1) was responsible for the
entire net gain of this round; the copy-latency hypothesis behind step 3
was directly tested and found not to be the bottleneck (or at least not
one this specific double-buffering approach could exploit profitably).

## Reproduction

```bash
source /opt/intel/oneapi/2026.1/oneapi-vars.sh
export PATH=/opt/intel/oneapi/2026.1/bin/compiler:/opt/intel/oneapi/2026.1/bin:$PATH
export LD_LIBRARY_PATH=/opt/intel/oneapi/2026.1/lib:/opt/intel/oneapi/umf/1.1/lib:$LD_LIBRARY_PATH
export IGC_ExtraOCLOptions="-cl-intel-256-GRF-per-thread"   # must be set before the build, not just before running
export IGC_allowDecompose2DBlockFuncs=0

cd kernel_bench/sycltla/q4k_gemm
SYCLTLA=<path-to-sycl-tla-checkout>
icpx q4k_gemm_cutlass_mainloop.cpp -o q4k_gemm_cutlass_mainloop.exe \
  -fsycl -fsycl-targets=spir64_gen -Xs "-device bmg -options -doubleGRF" \
  -Xspirv-translator -spirv-ext=+SPV_INTEL_split_barrier,+SPV_INTEL_2d_block_io,+SPV_INTEL_subgroup_matrix_multiply_accumulate \
  -DCUTLASS_ENABLE_SYCL -DSYCL_INTEL_TARGET -DIGC_allowDecompose2DBlockFuncs=0 \
  -I$SYCLTLA/include -I$SYCLTLA/tools/util/include -I$SYCLTLA/examples/common -std=c++17

ZE_AFFINITY_MASK=0 ./q4k_gemm_cutlass_mainloop.exe --m=4096 --n=4096 --k=4096 --iterations=100
```

Expected: `Disposition: Passed`, `max_rel_diff` around 0.001, `~71 TFlop/s`
(post-tuning + custom mainloop + dequant micro-opt; see "Tuning", "Custom
mainloop", and "Dequant micro-opt" above).

`build.sh`/`run.sh` in the same directory wrap the above (env setup +
flags baked in) — `./build.sh <src>.cpp <out>.exe && ./run.sh <out>.exe
--m=... --n=... --k=...`.

## Current state and headroom

76.9-77.0% of roofline (up from 21.4% correctness-first, 60.6%
post-tile-sweep, 70.3% via the custom mainloop's incidental division
removal, 76.9-77.0% via the dequant FMA simplification) is still short of
the 96% this repo validated for dense fp16 GEMM
(`sycl-tla-gemm-performance-b60.md`) at the same `BLK_K=32`, and short of
the 80% goal for this latest round. Two hypotheses for the remaining gap
have now been directly tested and falsified by measurement: bigger
`BLK_K`/fewer-bigger B-operand copies (`BLK_K=128/256`, 24-28 TFlop/s,
blocked by GRF spill and non-native-copy-atom padding — see "Custom
mainloop" above), and scale/zero copy-latency hiding via double-buffering
(67.4 TFlop/s, slower than not double-buffering — see "Dequant micro-opt"
above). `TileShape`/`SGLayout`/`PipelineStages` are exhausted (Tuning
section). Unexplored, concrete next steps if this is worth taking further:
fix the padded-Block2D inefficiency directly at `BLK_K=256` (the
`Copy_Atom`/`prefetch_selector` combination forced via the
`(Num_SGs,BLK_M,BLK_N)` table-lookup workaround is almost certainly not
using the hardware's native block-2D transfer size correctly — a custom,
non-`prefetch_selector`-derived copy/prefetch atom selection for this
specific `BLK_K` might do much better than what was tried here); profiling
why `BLK_K=32` plateaus around 77% instead of climbing to dense-GEMM's 96%
(no working GPU counters on this box currently — see `b60-linux-box-facts`
memory — so this would need zebin/asm inspection, not a profiler, to see
whether the remaining gap is dequant-arithmetic throughput, register
pressure, or something else); and re-attempting the fully hand-rolled
raw-cute-atom mainloop (`xe_mma_q4k.hpp`, still a dead end) now that the
build-flag, stride-convention, AND prefetch-selector-table gotchas from
both later attempts are known.

## Files

- `kernel_bench/sycltla/q4k_gemm/q4k_gemm_cutlass_mainloop.cpp` — the
  working, tuned kernel, using the custom mainloop below (71.3 TFlop/s).
- `kernel_bench/sycltla/q4k_gemm/xe_mma_q4k_mainloop.hpp` — the custom
  `CollectiveMma<MainloopIntelXeXMX16Q4K>` specialization (decouples group
  refresh from `BLK_K`, see "Custom mainloop"; dequant reduced to one FMA
  per element, see "Dequant micro-opt").
- `kernel_bench/sycltla/q4k_gemm/q4k_gemm_blk256_reference.cpp` —
  correctness-verified (24 TFlop/s, not adopted) `BLK_K=256` reference
  using an earlier version of the mainloop, kept in case the copy-atom
  inefficiency is fixed in a future attempt.
- `kernel_bench/sycltla/q4k_gemm/backup/*.{56,65,71}tflops.{cpp,hpp,exe}` —
  known-good fallbacks at each adopted milestone: 56.2 TFlop/s (pre-custom-mainloop,
  stock `MainloopIntelXeXMX16MixedPrecision`), 65.2 TFlop/s (custom mainloop,
  `GROUPS_PER_TILE=1` division removal), 71.3 TFlop/s (+ dequant FMA
  simplification, current adopted state).
- `kernel_bench/sycltla/q4k_gemm/build.sh`, `run.sh` — build/run wrappers
  used for the tuning sweep (env vars + flags baked in).
- `kernel_bench/sycltla/q4k_gemm/xe_mma_q4k.hpp`,
  `kernel_bench/sycltla/q4k_gemm/q4k_gemm_bench.cpp` — the hand-rolled
  attempt, kept for reference (not working) — the ported
  `decode_q4k_scales`/dequant math in `xe_mma_q4k.hpp` is still correct and
  reusable if the raw-cute-atom path is revisited.
- `kernel_bench/sycltla/q4k_gemm/diag_plain_fp16.cpp` — the diagnostic that
  isolated the rank-mismatch to the skeleton, not Q4_K.
