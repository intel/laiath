# sycl-tla dense GEMM performance on B60: root cause and reproduction

Scope: this document records a full investigation (2026-09-02) into why
`intel/sycl-tla`'s stock `examples/00_bmg_gemm/00_bmg_gemm.cpp` measured only
~22-24 TFLOPS (~24-26% of B60's 92.7 TFLOPS XMX roofline) on box `B60x4-01`
— a 3.5x gap vs a hand-tuned ESIMD GEMM kernel (80.64 TFLOPS, 87.0%) — and
how that gap was closed to 96%+ roofline, beating ESIMD. Read this before
concluding sycl-tla is "too slow" on BMG/B60, and before doing any new
sycl-tla dense-GEMM kernel work on this hardware.

For HW-intrinsic-level SYCL↔ESIMD conceptual mapping (SIMD/sub-group model,
DPAS operand layout, doubleGRF mechanism, epilogue fusion), see
[`sycl-tla-vs-esimd-mapping.md`](sycl-tla-vs-esimd-mapping.md) in this same
directory — that doc covers the general porting concepts; this one covers
the specific performance bug and its fix.

## TL;DR

**The ~3.5x gap was not a sycl-tla source-code problem.** It was caused by
running an IGC/compute-runtime version (2.18.5 / 25.35) a full generation
behind what sycl-tla validates in its own CI for Xe2 (2.27 / 26.01), on the
exact SKU (Battlemage Pro / B60) that has a documented hotfix release for
this driver generation. Upgrading to **IGC 2.22.2 / compute-runtime 25.44**
(one step toward, not even all the way to, the CI-validated version) fixes
it completely — no source patch, no template/tile changes needed.

| Config | Driver | TFLOPS (4096³, fp16/bf16) | % of 92.7T roofline |
|---|---|---|---|
| Stock `00_bmg_gemm.cpp`, no doubleGRF | 25.35 / IGC 2.18.5 | 2.62 | 2.8% |
| + doubleGRF (patch or env var) | 25.35 / IGC 2.18.5 | 22.0-24.0 | 24-26% |
| + doubleGRF, **new driver** | **25.44 / IGC 2.22.2** | **89.2** | **96.3%** |
| ESIMD hand-tuned (reference) | — | 80.64 | 87.0% |

## Required driver/toolchain for GEMM performance (not just correctness)

`sycl-tla-vllm-xpu-kernels-BKM.md` (also in this directory) documents
`25.35 / IGC 2.18.5` as the "known-good version combination" — that
statement is still true, but only for **correctness** (no crashes, right
answers). It is **not sufficient for performance**: on that driver, sycl-tla
GEMM kernels compile with a large GRF spill and run at ~1/4 of roofline.

**For any sycl-tla dense-GEMM work on B60, require:**

```
intel-igc-core-2 / intel-igc-opencl-2   >= 2.22.2+20121
intel-opencl-icd / intel-ocloc          >= 25.44.36015.5-0
libze-intel-gpu1                        >= 25.44.36015.5-0
libigdgmm12                             >= 22.8.2
```

(level-zero **loader** — a separate package, see the BKM's Layer 2 — is
unaffected; 1.25.2 already satisfies this release's requirement.)

Install (no source changes, standard `dpkg` upgrade of the same three
packages the BKM's Layer 1 already covers):

```bash
mkdir -p ~/local/intel-driver-25.44 && cd ~/local/intel-driver-25.44
wget https://github.com/intel/intel-graphics-compiler/releases/download/v2.22.2/intel-igc-core-2_2.22.2+20121_amd64.deb
wget https://github.com/intel/intel-graphics-compiler/releases/download/v2.22.2/intel-igc-opencl-2_2.22.2+20121_amd64.deb
wget https://github.com/intel/compute-runtime/releases/download/25.44.36015.8/intel-ocloc_25.44.36015.8-0_amd64.deb
wget https://github.com/intel/compute-runtime/releases/download/25.44.36015.8/intel-opencl-icd_25.44.36015.8-0_amd64.deb
wget https://github.com/intel/compute-runtime/releases/download/25.44.36015.8/libigdgmm12_22.8.2_amd64.deb
wget https://github.com/intel/compute-runtime/releases/download/25.44.36015.8/libze-intel-gpu1_25.44.36015.8-0_amd64.deb
wget https://github.com/intel/compute-runtime/releases/download/25.44.36015.8/ww44.sum
sha256sum -c ww44.sum
sudo dpkg -i *.deb
```

Verify: `sycl-ls` should report `25.44.36015.x` (or newer) for every
`[opencl:gpu]` / `[level_zero:gpu]` line. Per-package check:
`dpkg -l intel-igc-core-2 intel-opencl-icd intel-ocloc libze-intel-gpu1`.

This release (`25.44.36015.x`) is explicitly described in its own GitHub
release notes as **"intended for Battlemage Pro customers"** — i.e. exactly
the B60 SKU this box uses — addressing hang issues in long-running
workloads. sycl-tla's own `README.md` "Validated Software Configurations"
table lists `26.01` / IGC `2.27` as the CI-tested target for Xe2, which is
newer still; 25.44/2.22.2 was not independently re-validated against that
exact target but empirically closes the entire performance gap on this box.

## How to reproduce the 96%+ roofline result

Prebuilt copies of the two binaries below (default and legacy mainloop) live
at `kernel_bench/sycltla/00_bmg_gemm_best` and
`kernel_bench/sycltla/00_bmg_gemm_legacy_best` — re-confirmed fresh at
89.19/89.08 TFlop/s (96.2%/96.1% roofline) on 2026-09-03; run either directly
with `ZE_AFFINITY_MASK=0 IGC_ExtraOCLOptions="-cl-intel-256-GRF-per-thread" ./00_bmg_gemm_best --m=4096 --n=4096 --k=4096 --iterations=1000`
under the same oneAPI 2026.1 env as below. To build from source instead:

```bash
git clone https://github.com/intel/sycl-tla.git && cd sycl-tla
mkdir build && cd build

# Use a full, self-contained oneAPI install (avoids PATH/LD_LIBRARY_PATH
# resolving to the wrong compiler when multiple oneAPI versions coexist —
# see "Environment gotchas" below).
source /opt/intel/oneapi/2026.1/oneapi-vars.sh --force
export PATH=/opt/intel/oneapi/2026.1/bin/compiler:$PATH   # NOT auto-added by oneapi-vars.sh
export CC=icx CXX=icpx

cmake .. -G Ninja -DCUTLASS_ENABLE_SYCL=ON -DDPCPP_SYCL_TARGET=intel_gpu_bmg_g21 \
         -DCMAKE_BUILD_TYPE=Release

# This one env var is doubleGRF — no CUTLASS source patch needed.
export IGC_ExtraOCLOptions="-cl-intel-256-GRF-per-thread"
ninja 00_bmg_gemm
./examples/00_bmg_gemm/00_bmg_gemm --m=4096 --n=4096 --k=4096 --iterations=1000
```

Expected: `Disposition: Passed`, no `"compiled SIMD16 allocated N regs and
spilled around M"` warning during the `ninja` build, and
`Cutlass GEMM Performance: [~89-91]TFlop/s`.

Two other officially-documented env vars
(`media/docs/cpp/build/building_with_sycl_support.md`) were tested and made
no measurable difference on this box, but are harmless to also set:
```bash
export IGC_VISAOptions="-perfmodel"
export IGC_VectorAliasBBThreshold=10000   # tested up to 1e11, no effect either way
```

`ONEAPI_DEVICE_SELECTOR=level_zero:gpu` and `bmg-g21` vs `bmg-g31` AOT
target were also tested — no effect (this box's GPUs are confirmed `G21`
die via `lspci`; do not set `bmg-g31` for B60).

## Root-cause narrative (how this was diagnosed)

1. **Baseline measurement**: `00_bmg_gemm` (bf16, default shapes) → 2.6-3.0
   TFLOPS (2.8-3.3% of roofline). Catastrophically low.
2. **doubleGRF was never enabled.** Read `gemm_universal_adapter.h` directly:
   `GemmUniversalAdapter::run()` builds its SYCL kernel-launch properties
   with only `sub_group_size<>`, never `grf_size<>`, at all 3 call sites —
   confirmed unchanged on upstream `main` too. Fix (a 4-line local source
   patch, OR — found later, see step 6 — the equivalent
   `IGC_ExtraOCLOptions="-cl-intel-256-GRF-per-thread"` env var, no source
   change needed): 3.02 → 23.96 TFLOPS (25.9%). An 8x recovery, but still far
   from ESIMD's 87.0%.
3. **Residual ~84-90-register GRF spill, present even with doubleGRF's 256
   registers.** Constant across N-tile size (256/128/64), pipeline stages
   (1/2), output dtype (fp16/fp32), and compiler version (icpx 2025.3 vs
   2026.1, two different install layouts) — ruled out as a tunable template
   parameter. Traced to `xe_mma.hpp`'s mainloop: every K-tile iteration
   calls `reorder(tArA, tCrA); reorder(tBrB, tCrB);` — a register-to-register
   "shuffle" bridging the generic Copy_Atom's natural fragment layout to the
   MMA_Atom's required layout (`reorder_atom_xe.hpp`, real inline-asm `mov`
   instructions, not a free reinterpret). Correctness-breaking ablation
   (deleting the two `reorder()` calls) confirmed this is a genuine cost:
   spill → 0, throughput 23.88 → 39.77 TFLOPS (+66%).
4. **Checked whether a coexisting, non-deleted "legacy" API path avoids
   this.** `examples/00_bmg_gemm/legacy/00_bmg_gemm.cpp` uses
   `MainloopIntelXeXMX16` (`xe_mma_legacy.hpp`, which never calls
   `reorder()` — grep-confirmed) with explicit
   `XE_2D_U16x32x32_LD_N`/`_LD_V` copy atoms feeding the older
   `XE_8x16x16_F32BF16BF16F32_TT` MMA atom directly. Built it (same
   doubleGRF, same `TileShape<256,256,32>`+`SGLayout<8,4,1>`, same hardware):
   **zero spill, 89-91 TFLOPS, 96.4% of roofline** — beating ESIMD. This
   looked at the time like "prefer the legacy API," until step 6.
5. **Checked whether this was a source regression** introduced between the
   Oct-2025 migration commit
   (`7feb37718a42e1e637728722032b44a4738d0321`, "Use newer version of
   mma_atom and copy_atom in 00_bmg_gemm (#540)") and the checkout's Aug-2026
   HEAD. That PR's own commit message reports the author's before/after
   numbers: Old Atom 96.448 TFlop/s, **New Atom 97.259 TFlop/s** — i.e. the
   new atoms were *not* a regression on the author's machine. Checked out
   that exact historic commit in a `git worktree` and built it fresh on this
   box: it ALSO spilled (87 regs) and ALSO only reached ~22 TFLOPS. This
   ruled out "a later commit broke it" — the problem was present from the
   very first version of the new mainloop, on this box specifically. Pointed
   at environment, not source.
6. **`README.md`'s own "Validated Software Configurations" table** gives the
   actual target: Xe2 → Intel Compute Runtime `26.01`, IGC `2.27`. This box
   was on `25.35`/`2.18.5` — a full generation behind. Found
   `intel/compute-runtime` release `25.44.36015.x`, explicitly flagged in
   its own release notes as a hotfix **"intended for Battlemage Pro
   customers"** (this exact SKU), pairing with **IGC v2.22.2**. Installed
   system-wide (see above). Rebuilt the DEFAULT (non-legacy) `00_bmg_gemm`
   fresh: **zero spill, 89-91 TFLOPS, 96.3-96.4% of roofline** — matching
   the legacy path exactly. **Both mainloops perform equally well once the
   driver is current; the legacy-vs-new-API distinction from step 4 turned
   out to be a red herring.**

## What was ruled out along the way (methodology notes)

All of the following were tested and made **no** difference to the
spill/throughput on the old driver (25.35/2.18.5) — useful to not
re-litigate:
- Output dtype (fp16 vs fp32), N-tile size (256/128/64), `PipelineStages`
  (1 vs 2), workgroup barrier removal (ablation-tested; removing it made
  things *worse*, not better).
- `StreamK` scheduling (`03_bmg_gemm_streamk`): much worse at this
  perfectly-tile-aligned shape (150-register spill, 10-12 TFLOPS) — StreamK
  solves load imbalance across workgroups, which doesn't exist at a
  4096³/256-tile-aligned problem size; wrong tool for this shape.
  `ONEAPI_DEVICE_SELECTOR=level_zero:gpu`, `IGC_VectorAliasBBThreshold` up
  to `1e11`, `bmg-g21` vs `bmg-g31` AOT target, icpx 2025.3 vs 2026.1 (both
  the shared-component `/opt/intel/oneapi/compiler/2026.1` and the
  self-contained-basekit `/opt/intel/oneapi/2026.1` install layouts — byte-
  identical `clang-22` binary, confirmed via `md5sum`), `CMAKE_BUILD_TYPE`
  and `DPCPP_SYCL_TARGET` (already correctly `Release`/`intel_gpu_bmg_g21`
  in every build tested).
- vllm-xpu-kernels' own production MoE grouped-GEMM kernel
  (`cutlass_grouped_gemm_xe2`) run with `num_experts=1` (a genuine
  degenerate single-group = dense GEMM case): 23.14 TFLOPS on the old
  driver — within 4% of the hand-patched adapter's number, confirming this
  wasn't specific to the example's own launch strategy (vllm's kernel uses
  a persistent-kernel launch, not `GemmUniversalAdapter`'s static grid, and
  still hit the same ceiling on the old driver).
- Neither `vllm-xpu-kernels` nor `sgl-project/sgl-kernel-xpu` ship a plain
  dense bf16/fp16 GEMM at all — both route dense GEMM through oneDNN and
  reserve sycl-tla for grouped/MoE GEMM only. Not relevant to the root
  cause, but relevant if looking for a reference dense-GEMM implementation
  elsewhere in the ecosystem — there isn't one.

## Environment gotchas hit during this investigation

- This box has oneAPI installed via **two different, coexisting directory
  layouts** for the same 2026.1 release: the shared-component layout
  (`/opt/intel/oneapi/compiler/2026.1/`, via `setvars.sh`) and a
  self-contained basekit layout (`/opt/intel/oneapi/2026.1/`, via
  `oneapi-vars.sh`). Confirmed byte-identical compiler binary between the
  two (`md5sum` on `bin/compiler/clang-22`) — pick either consistently, but
  **`oneapi-vars.sh` does not add the `compiler` component's `bin/compiler`
  subdirectory to `PATH`** (only `icx`/`icpx` themselves) — add it manually
  if you need `clang++`/`llvm-*` tools directly.
- With multiple oneAPI versions installed, `setvars.sh --force --version
  X.Y` does **not** reliably make `which icpx` resolve to that version in
  this environment — explicitly prepend
  `/opt/intel/oneapi/compiler/X.Y/bin` to `PATH` and
  `/opt/intel/oneapi/compiler/X.Y/lib` to `LD_LIBRARY_PATH` before running
  `cmake` (the wrong compiler gets baked into the generated `build.ninja` at
  configure time if you get this wrong, requiring a full reconfigure to
  fix, not just a re-export before `ninja`).
- CMake bakes the discovered compiler's path into `build.ninja` at
  **configure** time — fixing `PATH` only before `ninja` (not before
  `cmake ..`) does not change which compiler actually links the binary.
- oneAPI 2026.1's own SYCL runtime needs `libumf.so.1`
  (`/opt/intel/oneapi/umf/<ver>/lib`) on `LD_LIBRARY_PATH` if you set
  `LD_LIBRARY_PATH` manually instead of sourcing the full `setvars.sh` —
  otherwise every Level-Zero/OpenCL adapter silently fails to load and
  `sycl-ls` reports "No platforms found" with no other indication why
  (`sycl-ls --verbose` shows the real `libumf.so.1: cannot open shared
  object file` error).
