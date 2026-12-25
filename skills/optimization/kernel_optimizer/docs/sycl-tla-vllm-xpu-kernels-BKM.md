# BKM: Building & Running sycl-tla / vllm-xpu-kernels Correctly on Intel XPU (Battlemage/B60)

Scope: this is the field-tested checklist for getting `intel/sycl-tla`
(CUTLASS's SYCL port) and `vllm-project/vllm-xpu-kernels` (which vendors
sycl-tla for its `grouped_gemm` MoE kernels) building and running **both
correctly and stably** on a Linux XPU box, without breaking the existing
PyTorch XPU pipeline. Every item below was hit for real during the 2026-09-01
bring-up on box `B60x4-01` (4x Intel B60/E210 Battlemage). Read the "Traps"
section before touching driver packages — most wasted time in the original
investigation came from not knowing these up front.

## The three independently-versioned layers

A working XPU SYCL stack has **three** separately-versioned components.
Mixing versions across them is the source of almost every bug below. Always
check all three before assuming a "torch bug" or "sycl-tla bug":

| Layer | What it is | Where it comes from | How to check |
|---|---|---|---|
| 1. IGC / compute-runtime | Intel Graphics Compiler + OpenCL ICD + Level-Zero **GPU driver plugin** (`libze-intel-gpu1`) + `ocloc` | `github.com/intel/compute-runtime` releases (bundles a matching IGC) | `dpkg -l intel-opencl-icd intel-igc-core-2 intel-ocloc libze-intel-gpu1` |
| 2. Level-Zero **loader** | The `libze_loader.so` that dispatches L0 calls to whichever GPU driver plugin is installed | `github.com/oneapi-src/level-zero` releases — **a separate project from compute-runtime**, easy to forget | `dpkg -l level-zero level-zero-devel` (or old names `libze1`/`libze-dev`) |
| 3. SYCL / Unified-Runtime compiler+runtime | `libsycl.so`, `libur_adapter_level_zero*.so` | Either the system oneAPI toolkit (`/opt/intel/oneapi/`) or pip's `intel-sycl-rt` (bundled with each `torch==X+xpu` wheel) | `python -c "import torch; print(torch.__version__)"` + check which `intel-sycl-rt` pip pulled |

**Layer 2 is the one that gets missed.** apt/dpkg never upgrades it as a side
effect of upgrading layer 1, and it has its own version number that must be
new enough for whatever compute-runtime you're running. This was the actual
root cause of the worst bug in this bring-up (see Trap #4).

## Known-good version combination (verified 2026-09-01, B60x4-01)

```
intel-igc-core-2 / intel-igc-opencl-2   2.18.5+19820
intel-opencl-icd / intel-ocloc          25.35.35096.9-0
libze-intel-gpu1                        25.35.35096.9-0
level-zero / level-zero-devel           1.25.2+u24.04     (NOT libze1/libze-dev — remove those first)
```
This satisfies **both** requirements simultaneously:
- sycl-tla needs IGC **>= 2.18.5** (compute-runtime >= 25.35) — its
  "Xe Rearchitecture" 2D-copy atoms (`SPV_INTEL_2d_block_io`,
  `SPV_INTEL_subgroup_matrix_multiply_accumulate`) don't exist in older IGC.
- torch's XPU backend needs a Level-Zero **loader** new enough for that
  compute-runtime (>= ~1.25.x here) or it segfaults on the very first
  `torch.randn(..., device='xpu')` — completely unrelated to sycl-tla.

**IMPORTANT UPDATE (2026-09-02): this combination is a CORRECTNESS floor,
not a PERFORMANCE floor.** On `25.35`/IGC `2.18.5`, sycl-tla dense GEMM
kernels (`00_bmg_gemm`) run *correctly* but compile with a large GRF spill
and hit only ~22-26% of the B60 XMX roofline (~3.5x slower than a hand-tuned
ESIMD GEMM). Upgrading to **IGC 2.22.2 / compute-runtime 25.44** (same
`dpkg -i` procedure, different package versions — see full root-cause and
reproduction steps in
[`sycl-tla-gemm-performance-b60.md`](sycl-tla-gemm-performance-b60.md))
fixes this completely: zero spill, 96%+ roofline, beating ESIMD. **For any
sycl-tla dense-GEMM performance work (not just correctness testing), use
25.44/2.22.2, not 25.35/2.18.5.** The Level-Zero loader requirement (1.25.2)
is unchanged by this — only layer 1 needs bumping further.

Torch-xpu wheel <-> oneAPI/`intel-sycl-rt` pairing (layer 3), for reference:
`2.9.1+xpu`->2025.2.1, `2.10.0+xpu`->2025.3.1, `2.11`/`2.12+xpu`->2025.3.2,
`2.13.0+xpu`->2026.0.0, nightly `2.15.0.dev*+xpu`->2026.1.0.

## Build steps

### 1. Standalone sycl-tla correctness sanity check (do this FIRST, before touching vllm-xpu-kernels)

```bash
git clone --depth 1 https://github.com/intel/sycl-tla.git
cd sycl-tla && mkdir build && cd build
source /opt/intel/oneapi/setvars.sh --force   # oneAPI FIRST, then conda (see Trap #7)
cmake .. -G Ninja -DCUTLASS_ENABLE_SYCL=ON -DDPCPP_SYCL_TARGET=intel_gpu_bmg_g21 \
         -DCUTLASS_ENABLE_TESTS=OFF -DCUTLASS_ENABLE_BENCHMARKS=OFF
ninja 00_bmg_gemm
./examples/00_bmg_gemm/00_bmg_gemm
```
Expect `Disposition: Passed`. If it says `Failed` or `Error Internal` with no
crash, layer 1 (IGC) is too old — see Trap #1. `DPCPP_SYCL_TARGET` is a CMake
variable, not passed literally to `icpx` — `FindDPCPP.cmake` translates it to
the classic AOT pattern: `-fsycl-targets=spir64_gen
-Xsycl-target-backend=spir64_gen "-device bmg-g21"` (same pattern as the
repo's `sycl-esimd-build` skill documents for ESIMD — not a new mechanism).

### 2. vllm-xpu-kernels build

```bash
# Match oneAPI version to whatever torch+xpu is ALREADY installed in the
# target conda env (see Trap #6) -- e.g. if torch nightly pulled
# intel-sycl-rt 2026.1.0, source oneAPI 2026.1:
source /opt/intel/oneapi/setvars.sh --force --version 2026.1
source <conda>/etc/profile.d/conda.sh && conda activate <env>   # conda SECOND (Trap #7)

export TORCH_XPU_ARCH_LIST=bmg-g21
export VLLM_CUTLASS_SRC_DIR=/path/to/already-cloned/sycl-tla   # reuse checkout, avoid re-fetch

cd vllm-xpu-kernels
rm -rf build vllm_xpu_kernels/*.so    # force a clean rebuild whenever torch's version changed (Trap #6)
pip install --no-build-isolation -e . -v
```
Verify the produced `.so`'s linkage matches what's actually installed:
```bash
objdump -p vllm_xpu_kernels/_C.abi3.so | grep -iE "needed|runpath"
# NEEDED libsycl.so.9   <- must match the oneAPI/torch version just sourced/active
```

### 3. Verification (do BOTH — "doesn't crash" is not sufficient)

```bash
# (a) basic import + op smoke test
python -c "
import torch, vllm_xpu_kernels._xpu_C
print(torch.xpu.is_available())
a=torch.randn(512,512,dtype=torch.bfloat16,device='xpu')
print((a@a - (a.cpu().float()@a.cpu().float()).xpu()).abs().max())
"

# (b) REQUIRED: actual sycl-tla-backed kernel correctness, not just "runs"
cd vllm-xpu-kernels
python -m pytest tests/fused_moe/test_grouped_gemm.py -k "test_xe_grouped_gemm and not fp8" -v
# exercises torch.ops._xpu_C.cutlass_grouped_gemm_interface (the real cutlass
# XE2 grouped-GEMM path), checked against a float32 reference via
# torch.testing.assert_close(rtol=2e-2, atol=1e-2). All should PASS.
```
Also re-run the golden/production torch env's own smoke test afterward to
confirm the driver/loader change didn't regress it — never assume the
existing pipeline is unaffected just because the new one works.

## Traps hit during this bring-up (read before repeating any driver work)

1. **Old IGC → silently WRONG GEMM numerics, not a crash.** IGC 2.8.3 (this
   box's original version) compiles and runs sycl-tla's BMG kernels without
   error but produces incorrect results (`Disposition: Failed` in
   `00_bmg_gemm`'s built-in reference check). No error message, no crash —
   easy to miss if you don't independently verify output. Fix: IGC >= 2.18.5
   (compute-runtime >= 25.35) for correctness. **For performance, IGC 2.18.5
   is NOT enough** — it compiles GEMM kernels with a large GRF spill,
   ~1/4 of roofline. Use IGC >= 2.22.2 (compute-runtime >= 25.44) instead;
   see `sycl-tla-gemm-performance-b60.md` in this directory.

2. **`bmg-g31-a0` device ID missing from ocloc's device table** on old
   drivers → vllm-xpu-kernels' hardcoded
   `AOT_DEVICES="pvc,bmg,bmg-g21-a0,bmg-g31-a0"`
   (`CMakeLists.txt:253`) fails to link ("Failed to parse target"). Fixed
   automatically once driver >= 25.35 is installed (that ocloc knows the
   device). Override exists if needed: `VLLM_XPU_AOT_DEVICES` /
   `VLLM_XPU_XE2_AOT_DEVICES`.

3. **`-DBUILD_SYCL_TLA_KERNELS=OFF` is broken** in this repo revision (hits
   an unrelated missing-include-path bug, `csrc/utils.h` not found) — a
   pre-existing repo bug, not a sycl-tla issue. Don't rely on this flag to
   "just test the non-GEMM ops."

4. **THE BIG ONE — driver upgrade (to fix #1) breaks torch's own XPU backend
   entirely**, even bare `torch.randn(..., device='xpu')` with zero
   sycl-tla/vllm_xpu_kernels involvement. Segfaults inside
   `libur_adapter_level_zero_v2.so.0`, in a lambda handling
   `ze_device_vector_width_properties_ext_t` — looks exactly like an
   upstream Unified-Runtime bug (null function pointer from
   `zeDriverGetExtensionFunctionAddress`). **It is NOT.** Reproduces
   identically across torch 2.10/2.13/nightly-2.15, both UR adapter
   generations (`SYCL_UR_USE_LEVEL_ZERO_V2=0` doesn't help), every oneAPI
   version 2025.3-2026.1 — i.e., every "fix" that touches layer 3 fails
   because the actual bug is in **layer 2**. Confirmed via
   `strace -f -e trace=openat`: ALL processes load the same
   `/lib/x86_64-linux-gnu/libze_loader.so.1` from the ONE system apt package,
   regardless of which oneAPI/pip version's own runtime is active. That
   package (`libze1` 1.17.42) was far older than what compute-runtime >=25.35
   was built/tested against (`oneapi-src/level-zero@v1.25.1`, per
   compute-runtime's release notes).
   **Fix:**
   ```bash
   sudo dpkg -r libze-dev libze1
   sudo dpkg -i level-zero_1.25.2+u24.04_amd64.deb        # oneapi-src/level-zero release
   sudo dpkg -i level-zero-devel_1.25.2+u24.04_amd64.deb  # symlink + headers, needed to link
   ```
   No source patch, no LD_PRELOAD shim, no UR/adapter hack needed or wanted.
   **Lesson: when a crash appears only after upgrading ONE layer of this
   stack, check the OTHER two layers' versions before writing a workaround.**
   A `strace -f -e trace=openat` (or equivalent) telling you which library
   file is *actually* resolved at runtime is the fastest way to find this —
   env vars and conda/pip layers can silently mask which system package is
   really in play.

5. **`-lze_loader` link failure** after fixing #4: the `level-zero` package
   (runtime-only) doesn't ship the unversioned `libze_loader.so ->
   libze_loader.so.1` symlink needed by the linker. Fix: also install
   `level-zero-devel` (same version).

6. **`ImportError: undefined symbol ... LIBUR_LOADER_0.12`** /
   `/usr/local/lib/libsycl.so.8` picked up unexpectedly: the compiled
   `_C.abi3.so` had `RUNPATH=$ORIGIN` and `NEEDED libsycl.so.8`, which
   resolved against an unrelated stray system file (`/usr/local/lib/libsycl.so.8`,
   unknown provenance) once the conda env's own torch had since been
   upgraded to a nightly build that needs `libsycl.so.9`. **`vllm_xpu_kernels`
   must be rebuilt any time the torch version in its conda env changes** —
   its `.so` is not forward/backward compatible across `intel-sycl-rt`
   major-SONAME bumps. Check with
   `objdump -p _C.abi3.so | grep -i needed` after every torch upgrade in
   that env.

7. **Environment-sourcing order and scope matter.** Always
   `source setvars.sh` BEFORE `conda activate` (conda's own `bin/` must win
   `PATH`, otherwise you silently get oneAPI's global `python`/`pip` instead
   of the conda env's). **When just testing plain torch loading (not
   compiling a kernel), do NOT source the global oneAPI env at all** — torch
   bundles its own pip `intel-sycl-rt` runtime and mixing in the system
   oneAPI's `LD_LIBRARY_PATH` can mask or introduce unrelated issues. Only
   source oneAPI (and only the *matching* version) when you specifically
   need to compile against it.

8. **`LD_PRELOAD` interposition does not work** for intercepting Level-Zero
   loader calls like `zeDriverGetExtensionFunctionAddress` — the loader
   resolves driver functions through an internally-populated dispatch/DDI
   table, not standard PLT/GOT dynamic symbol resolution. A shim logging
   every call showed zero invocations. Don't waste time on this approach for
   L0-level bugs.

9. **dpkg package renames across compute-runtime eras** cause install
   conflicts: `intel-level-zero-gpu` was renamed `libze-intel-gpu1` (needs
   `sudo dpkg -r intel-level-zero-gpu(-dbgsym)` before installing the new
   name); `intel-ocloc` became a separate package from what used to be
   bundled in `intel-opencl-icd` (install/upgrade `intel-opencl-icd` first
   or you'll hit a `libocloc.so` file conflict).

10. **Never relay a sudo password through a chat/tool-call channel.** All
    privileged installs in this bring-up were done by handing the operator
    the exact `sudo dpkg -i ...` command to run themselves in their own
    terminal — no password ever passed through an agent or logged
    conversation.

## Quick diagnostic toolkit

- `strace -f -e trace=openat <cmd>` — confirms which actual `.so` file gets
  loaded, cutting through env-var/conda confusion.
- `gdb -q -batch -ex run -ex bt --args <cmd>` — root-causes native
  segfaults; go straight to the backtrace, don't guess.
- `objdump -p <file.so> | grep -iE "needed|runpath|rpath"` — catches
  SONAME/link mismatches like Traps #5/#6 before you even run anything.
- `dpkg-deb -x <pkg>.deb <dir>` — non-root local extraction, useful for
  *diagnosing* a version-gap hypothesis quickly, but do NOT use
  `LD_LIBRARY_PATH` injection of an extracted driver into a live torch
  process as a real fix — it can itself crash differently than either the
  old or the properly-installed new state.
