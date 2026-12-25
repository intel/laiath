---
name: sycl-tla-build
description: "Use this skill when compiling, linking, or running sycl-tla (Intel CUTLASS-for-SYCL) kernels on Intel GPUs (Xe2: Battlemage/BMG B60/B70; Linux-only in this repo). Covers canonical icpx compile commands, large-GRF setup, driver/L0/IGC version pins, sycl-tla repo setup, framework queue passing, env-sourcing pitfalls, and common build failures."
---

# sycl-tla Build & Run Skill

Internal platform notes: see `an internal-only file`.

sycl-tla (`github.com/intel/sycl-tla`) is Intel's SYCL port of CUTLASS — a
templated C++ GEMM/attention library, not hand-written ESIMD. **This
backend is Linux-only in this repo**: every sycl-tla evaluation/tuning pass
here ran on the Linux B60/B70 box; it has never been built or run on
Windows, and the `optimization-strategy`/`director_agent` contract wiring
treats a Windows target as an automatic ESIMD resolution (see
`skills/optimization-strategy/SKILL.md`). If your target platform is
Windows, use `sycl-esimd-build` instead — do not attempt this skill there.

## Dependency: the sycl-tla repo itself

Not vendored in this repo — clone separately:

```bash
git clone https://github.com/intel/sycl-tla.git
```

Evaluation checkout used throughout this repo's sycl-tla work:
`$HOME/sycl_tla_eval/sycl-tla`, commit
`87f6850680a580654b9ea2c80dbc01aeb36ad231` (as of
`docs/sycl-tla-vs-esimd-mapping.md`). Point `$SYCLTLA` at your own checkout
— never hardcode this path. Read the repo's own `README.md` and
`media/docs/cpp/cute/12_intel_performance_guide.md` before writing a new
kernel from scratch; the worked examples under `examples/00_bmg_gemm/`,
`examples/02_bmg_gemm_mixed_dtype/`, and `examples/cute/tutorial/xe_gemm*.cpp`
are the upstream reference for this repo's own kernels — this
skill teaches *this repo's* build/dependency knowledge and indirectly
points at those upstream docs/examples rather than duplicating them.

## Driver/toolchain version pins (validated combination)

| Component | Version |
|---|---|
| oneAPI | 2026.1 |
| `intel-opencl-icd` / `libze-intel-gpu1` | 25.44.36015.5 |
| `intel-igc-core-2` / `intel-igc-opencl-2` | **2.22.2** |
| Level Zero runtime | 1.13.36015+5 |

This exact combination is the one that fixed sycl-tla's dense GEMM from a
22% "roofline gap" to 96%+ roofline (`sycl-tla-b60-evaluation` memory) — an
older IGC (2.18.5) reproduces the 22% gap as a **codegen bug**, not a
kernel-design problem. If a sycl-tla kernel measures far below expected
roofline on a new box, check `intel-igc-core-2`'s version before spending
time retuning the kernel itself. Confirmed unchanged/no-regression across
the B60→B70 hardware swap on this same driver stack (`b70-linux-box-facts`
memory).

## Canonical Compile Command

```bash
source <oneAPI>/oneapi-vars.sh --force   # top-level only, see pitfall below
export PATH=<oneAPI>/bin/compiler:<oneAPI>/bin:$PATH
export LD_LIBRARY_PATH=<oneAPI>/lib:<oneAPI>/umf/1.1/lib:${LD_LIBRARY_PATH:-}
export IGC_ExtraOCLOptions="-cl-intel-256-GRF-per-thread"
export IGC_allowDecompose2DBlockFuncs=0   # documented IGC workaround, see below

SYCLTLA=/path/to/sycl-tla
icpx kernel.cpp -o kernel.exe \
  -fsycl -fsycl-targets=spir64_gen -Xs "-device bmg -options -doubleGRF" \
  -Xspirv-translator -spirv-ext=+SPV_INTEL_split_barrier,+SPV_INTEL_2d_block_io,+SPV_INTEL_subgroup_matrix_multiply_accumulate \
  -DCUTLASS_ENABLE_SYCL -DSYCL_INTEL_TARGET -DIGC_allowDecompose2DBlockFuncs=0 \
  -I$SYCLTLA/include -I$SYCLTLA/tools/util/include -I$SYCLTLA/examples/common \
  -std=c++17 -O3
```

Every flag matters, same discipline as `sycl-esimd-build`:

| Flag | Role |
|---|---|
| `-fsycl-targets=spir64_gen -Xs "-device bmg -options -doubleGRF"` | AOT to BMG ISA, doubleGRF (see below) |
| `-Xspirv-translator -spirv-ext=+SPV_INTEL_split_barrier,...` | Required SPIR-V extensions for sycl-tla's split-barrier + 2D-block-IO + DPAS-matrix intrinsics |
| `-DCUTLASS_ENABLE_SYCL -DSYCL_INTEL_TARGET` | CUTLASS's SYCL backend switches |
| `-I.../include -I.../tools/util/include -I.../examples/common` | sycl-tla's own headers + example helper headers (`helper.h`, `sycl_common.hpp`) — a sycl-tla kernel always needs all three |

Run: same as `sycl-esimd-build` (`./kernel.exe`, always under `timeout`) —
but the run-time shell must **also** carry `LD_LIBRARY_PATH` (build.sh's
env does not persist to a later invocation in a fresh shell): missing
`libsycl.so.9`/`libze_loader.so` at launch means re-source oneAPI and
re-export `LD_LIBRARY_PATH` in the shell that runs the binary, not just the
one that built it.

## Large-GRF setup (two places that must agree)

Unlike plain ESIMD (`-doubleGRF` alone suffices), sycl-tla needs **both**:

1. `-Xs "-device bmg -options -doubleGRF"` at link (same as ESIMD).
2. `IGC_ExtraOCLOptions="-cl-intel-256-GRF-per-thread"` as a build-time env
   var (not a compile flag) — the AOT env-var route
   `media/docs/cpp/build/building_with_sycl_support.md` documents.

Missing either one silently builds a working-but-un-tuned binary (no error,
just standard-GRF codegen) — sanity-check a doubleGRF build by scanning the
exe for zebin `.text.*` sections if perf looks anomalously low (same check
`kernel_xpu_integration`'s golden-ULT build uses).

A runtime kernel-launch-property alternative also exists
(`sycl::ext::intel::experimental::grf_size<256>`), used by some upstream
examples instead of the env var — either mechanism works; this repo's own
kernels use the env-var route above.

## Env-sourcing pitfalls (found the hard way)

- **`oneapi-vars.sh` ends in a bare `return`.** Sourcing it inside a bash
  *function* silently terminates that function with no error — only
  source it at the top level of a script/shell, never inside a `run_config()`-
  style helper function. Diagnosed via `bash -x` tracing when a build
  function produced zero output.
- **`set -u` + `$LD_LIBRARY_PATH:$LD_LIBRARY_PATH`** throws "unbound
  variable" in a fresh shell with no prior value. Use
  `${LD_LIBRARY_PATH:-}` or drop `set -u`.
- A `run.sh`-style wrapper that does `cd dir && ./"$BIN"` breaks for an
  absolute-path binary (`.//tmp/x.exe: No such file`) — invoke the compiled
  binary directly with its full env instead of routing through such a
  wrapper for ad-hoc/debug builds.

## MANDATORY: pass the framework queue into CUTLASS adapters (`run(&q)`)

**The single most dangerous sycl-tla-on-golden-ULT trap, found 2026-09-09
after three whole Design-Loop runs measured garbage perf numbers:**
`GemmUniversalAdapter::run()` / `initialize()` take an optional
`cudaStream_t stream` (which in cutlass's compat layer is just
`sycl::queue*` — `gpu_generics.h`: `using cudaStream_t = sycl::queue *;`).
Called with **no stream** (the default, and what the upstream examples do —
they pair it with a global `compat::wait()`), the adapter launches on
**`compat::get_default_queue()`** (`gemm_universal_adapter.h`: `sycl::queue
q = stream ? *stream : compat::get_default_queue();`) — a DIFFERENT queue
object from the golden-ULT framework's in-order `q` that the slot receives
and the framework times/waits.

Consequence: every GEMM enqueues asynchronously onto the default queue; the
framework's timed loop measures only **host-side launch overhead**
(~6-10 μs/call), and `q.wait()` waits for nothing. The reported latency is
20x too fast, `roofline_pct` comes out at impossible 450-750%, and — the
silent part — **correctness and determinism still PASS**, because every
GEMM execution computes identical correct output and the post-loop D2H race
reads a mix of byte-identical values. Nothing in the gate machinery catches
it; only the physically-impossible roofline percentage hints at it.

**Fix (mandatory in every sycl-tla `kernel_slot.cpp`):**
```cpp
g_gemm_op->initialize(arguments, g_workspace, &q);  // stream param = framework q
g_gemm_op->run(&q);                                  // NOT bare run()
```
Measured effect on this box (same kernel, same N-rotation, 3 runs each):
bare `run()` → 6-19 μs (host jitter, N-invariant — the giveaway);
`run(&q)` → 167-178 μs, stable to ±0.2%. A CUTLASS slot whose measured
latency is N-rotation-invariant and/or jumps around at host-enqueue scale
(~5-10 μs) is almost certainly hitting this. `verify_agent`'s queue-fidelity
check greps for `run(&q)` — see `workflow/roles/verify_agent.md`.

## Golden-ULT integration builds specifically (`impl_agent`/`verify_agent` context)

The Design Loop's golden-ULT harness (`ult_framework.cpp`/`build.sh`,
frozen, never editable by any agent mid-run) was authored plain-ESIMD-
oriented: its `BASE_FLAGS` are just `-fsycl -O2 -std=c++17` — no CUTLASS
include paths, no SPIR-V extension flags, no doubleGRF IGC env var. This is
a real, confirmed gap (found 2026-09-09, first sycl-tla candidate ever run
through this harness) — a sycl-tla/CUTLASS DPAS kernel cannot compile+link
through it as materialized, without one exception below.

**Resolved entirely through the calling environment, `build.sh` bytes
never touched** (verify via `manifest.json`'s `build_script_sha256`
matching the golden build's):
- CUTLASS/cute include paths → the `CPATH` env var (a standard clang/icpx
  mechanism, equivalent to `-I`).
- `CUTLASS_ENABLE_SYCL`/`SYCL_INTEL_TARGET` → `#define`s at the top of
  `kernel_slot.cpp`, before the first CUTLASS header (functionally
  identical to `-D`, since these are only ever `#if`-checked).
- `IGC_ExtraOCLOptions`/`IGC_allowDecompose2DBlockFuncs` → env vars (as
  usual — `build.sh`'s own `-device`/`-grf` args already drive
  `-doubleGRF` correctly).
- **The one requirement with NO env-var route**: the link-only
  `-Xspirv-translator -spirv-ext=+SPV_INTEL_split_barrier,+SPV_INTEL_2d_block_io,+SPV_INTEL_subgroup_matrix_multiply_accumulate`
  flag every DPAS/2D-block-IO CUTLASS Xe kernel needs (confirmed
  exhaustively: `llvm-spirv`'s own env-var surface has no extension-list
  override; `icpx`'s config-file mechanism only reads one fixed, empty,
  shared cross-run path, not a legitimate per-run channel). **Fix**: a
  PATH-level `icpx` wrapper script (~15 lines) placed earlier on PATH than
  the real compiler, forwarding every argument unchanged and appending the
  spirv-ext flags ONLY when it detects an AOT link step (`spir64_gen`
  present, `-c` absent in argv) — `build.sh`'s own unmodified `icpx ...`
  invocations resolve to it first, so its bytes are provably untouched.
  Verified necessary and sufficient via an isolated diagnostic link
  (fails with the exact missing-extension error without the flags,
  succeeds with them). Reusable verbatim for any future sycl-tla node
  through this same harness.

## Xe atoms in plain SYCL kernels (mirroring an ESIMD kernel)

A hand-written SYCL kernel can use sycl-tla's Xe atoms directly, without the CuTe collective machinery, to issue
the same 2D block loads and DPAS an ESIMD kernel issues. Worked kernels: `kernel_specific_skills/sycl-tla-qk-gemm-gqa`,
`sycl-tla-kv-gemm` (and the decode mirror documented under `an internal-only file`). Rules found by comparing the ISA
of each mirror with its ESIMD original (`IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=<dir>`, opcode histogram of the
main kernel's `OCL_asm*.asm`):

- **Atom mapping.** `XE_2D_U32x16x8_LD_T` = ESIMD `lsc_load_2d<uint32_t, 8, 16, 1, transpose>` (lane = row, e.g. a
  K^T B tile with lane = token); `XE_2D_U16x16x32_LD_V` = `lsc_load_2d<fp16, 16, 16, 2, vnni>` (two VNNI B tiles);
  `XE_2D_U16x16x32_LD_N` = plain `<fp16, 16, 16, 2>` (lane = column, 16 rows per block: directly an A tile with
  row = the loaded row); `XE_2D_U16x8x16_ST_N` stores a C tile row block. Width / height / pitch are actual bytes /
  rows (the atoms subtract one for the builtins).
- **DPAS atom choice decides the code.** Use the legacy `XE_{2,4,8}x16x16_F32{F16F16,BF16BF16}F32_TT` atoms
  (`__spirv_SubgroupMatrixMultiplyAccumulateINTEL`). The newer `XE_DPAS_TT` is inline vISA with `"rw"` operands: IGC
  then copies every B tile into a fixed register before each dpas (in a decode kernel: 1294 instructions, 978 movs,
  vs 589 / 270 with the legacy atom).
- **At SIMD16 the DPAS C layout `[row][lane = n]` equals the A layout `[row][lane = k]`**, so a softmax-ed S tile feeds
  the PV DPAS after a float -> half convert, without shuffles.
- **Do not put a load under a runtime condition** when its result feeds DPAS: the value reaches the dpas through a
  phi and IGC copies the whole buffer (+128 movs per tile). 2D block loads are bounds-checked against (width,
  height): rows past the end read 0, so issue them unconditionally and mask the scores instead.
- **Register rings must be compile-time indexed** (fully unrolled loops) and the ring size must divide the
  unrolled step count, or the slot phase drifts between outer iterations.
- **Build flags** for a plain-SYCL translation unit that includes `<cute/tensor.hpp>`: `-I<sycl-tla>/include
  -DCUTLASS_ENABLE_SYCL -DSYCL_INTEL_TARGET -Xspirv-translator
  -spirv-ext=+SPV_INTEL_split_barrier,+SPV_INTEL_2d_block_io,+SPV_INTEL_subgroup_matrix_multiply_accumulate`
  (without the extensions llvm-spirv fails with exit code 19). Include `<cute/tensor.hpp>`, not the
  `*_legacy_builtin.hpp` files (the tree selects the SPIR-V variant); `#undef printf` after it (cute maps printf to
  the device printf, which breaks host `std::printf`).
- **The atoms' register types are ext vectors on the device but `sycl::marray` on the host pass**: keep your own
  `ext_vector_type` types and `sycl::bit_cast` at the atom call (free on the device).

## Common Build Failures

| Signature | Cause | Fix |
|---|---|---|
| `prefetch_selector`/copy-atom "no matching function" or cascading template errors | The chosen `Copy_Atom` (`GmemTiledCopyA`/`B`) doesn't exist at the requested block shape, or `BLK_N`/`SGLayout` combo isn't in the discrete size table `include/cute/atom/copy_traits_xe_2d.hpp` supports (e.g. non-power-of-2 `BLK_N=384`, `SgM=3`) | Pick a `TileShape`/`SGLayout` combination matching an already-working example's copy-atom choice first, then vary; don't assume an arbitrary shape has a matching atom |
| `static_assert failed ... size<1>(B) == size<2>(C)` in `cute/algorithm/gemm.hpp` | The chosen copy atom's fragment shape doesn't match what `TiledMma`/`SGLayout` expects for that operand at this `TileShape` (a rank/size mismatch between the copy fragment and the MMA operand tile) — hit when reusing one kernel's `TileShape`/`SGLayout` with a *different* operand's copy atom (e.g. porting Q4_K's `(64,512,32)`/`(1,32,1)` tuning to an int8 operand's `XE_2D_U8x32x32_LD_N`, which needs the copy atom's own already-proven `TileShape`/`SGLayout` instead) | Use the TileShape/SGLayout the target copy atom is already validated against (a working upstream example), not another kernel's tuned config for a different dtype/atom |
| `warning: use of deprecated ...` / `Undefined function _Z44intel_sub_group_2d_block_prefetch_...` (prefetch intrinsic) | A specific block-prefetch shape/bit-width combo isn't lowered by this IGC version | Non-fatal if correctness still passes (observed on a working Q8_0 kernel) — but treat it as a perf-tuning flag: that prefetch may be silently degrading to a slower path |
| 32-subgroup/512-work-item-per-workgroup crash (`"Total number of work-items in a work-group cannot exceed 512"`) | `SGLayout` chosen so `Num_SGs * SubgroupSize(16) > 512` | Hard hardware cap on this SubgroupSize=16 platform — 32 subgroups/workgroup is the max, not a target to sweep past |
| 22% roofline "gap" that looks like a tuning problem | Old IGC (2.18.5), not a kernel bug | Check `intel-igc-core-2` version first (see pins above) before retuning |

## `assets/`

Trimmed, already-tuned production files — read before re-deriving a
mainloop from scratch:

- `q4k_gemm_cutlass_mainloop.cpp` / `xe_mma_q4k_mainloop.hpp` — full
  compiling, correctness-verified, tuned Q4_K GEMM (see
  `kernel_specific_skills/sycl-tla-quantized-gemv/SKILL.md` for the
  weight-format-level writeup).

## Related skills

| Skill | Relevance |
|---|---|
| `sycl-esimd-build` | The ESIMD equivalent (also Windows-capable) |
| `sycl-tla-dense-gemm`, `sycl-tla-quantized-gemv`, `sycl-tla-sdp-prefill` (`kernel_specific_skills/`) | The op-family skills this build knowledge supports (the SDP one has its own `assets/build.sh` with the same flags, plus a torch-op variant) |
| `docs/sycl-tla-vs-esimd-mapping.md` | HW-intrinsic-level concept mapping (SIMD model, DPAS, SLM, fusion, GRF) between ESIMD and sycl-tla |
| `docs/sycl-tla-vllm-xpu-kernels-BKM.md` | Broader build-and-run BKM (dependency pitfalls beyond this skill's scope) |
| `optimization-strategy/SKILL.md` | Backend selection (ESIMD vs sycl-tla) — Windows always resolves to ESIMD |

## External references

- sycl-tla repo: `github.com/intel/sycl-tla` — `README.md`,
  `examples/00_bmg_gemm/`, `examples/02_bmg_gemm_mixed_dtype/`,
  `examples/cute/tutorial/xe_gemm*.cpp`,
  `media/docs/cpp/cute/12_intel_performance_guide.md`,
  `media/docs/cpp/build/building_with_sycl_support.md`.

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
