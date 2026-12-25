---
name: sycl-esimd-build
description: "Use this skill when compiling, linking, or running SYCL ESIMD kernels targeting Intel GPUs (Xe2: Lunar Lake/LNL, Battlemage/BMG; Xe3: Panther Lake/PTL, Panther Lake-H/PTLH; Arc) using the Intel oneAPI DPC++ compiler (icpx). Covers canonical compile commands, device target flags, doubleGRF, spill detection, run commands, invoke_simd flags, and common errors."
---

# SYCL ESIMD Build & Run Skill

Internal platform notes: see `an internal-only file`.

Compile and run SYCL ESIMD kernels on Intel GPUs using `icpx` (Intel oneAPI DPC++ compiler).
Assumes oneAPI env is already sourced (`setvars.bat` / `setvars.sh` already called).

---

## Canonical Compile Command (BMG / Battlemage)

```bash
icpx <source>.cpp -o <output>.exe \
  -fsycl \
  -fsycl-targets=spir64_gen \
  -Xs "-device bmg -options -doubleGRF"
```

**Every flag matters — do not omit or rearrange:**

| Flag | Role |
|------|------|
| `-fsycl` | Enable SYCL compilation mode |
| `-fsycl-targets=spir64_gen` | AOT compile to SPIR-V → GPU ISA via IGC |
| `-Xs "..."` | Pass options through to the SPIR-V → ISA backend |
| `-device bmg` | Target Battlemage (BMG) GPU ISA |
| `-options -doubleGRF` | Enable 256-register GRF mode (16 KB/thread) |

**Common wrong variants (do not use):**
```bash
# WRONG — target string not recognized by IGC:
-fsycl-targets=intel_gpu_bmg_g21

# WRONG — -doubleGRF as top-level flag is silently ignored:
icpx ... -doubleGRF

# WRONG — -O3 has no effect on GPU kernel code path:
icpx ... -O3
```

---

## Other Device Targets

```bash
# Arc A-series (Alchemist / DG2 / Xe-HPG)
-Xs "-device dg2 -options -doubleGRF"

# Ponte Vecchio (PVC / Xe-HPC)
-Xs "-device pvc"

# Generic SPIR-V (JIT at runtime, slower startup, no device-specific opts):
-fsycl-targets=spir64
# (omit -Xs entirely for pure JIT mode)

# Multiple targets (AOT + JIT fallback):
-fsycl-targets=spir64_gen,spir64 -Xs "-device bmg -options -doubleGRF"
```

---

## Run Commands

### Windows (PowerShell wrapper required for SYCL GPU dispatch)
```powershell
powershell.exe -Command "& './output.exe'"
# or from PowerShell prompt directly:
& '.\output.exe'
# or with arguments:
powershell.exe -Command "& './output.exe' 4096 4096 4096"
```

### Linux / WSL
```bash
./output.exe
./output.exe 4096 4096 4096
```

**Why PowerShell on Windows**: SYCL runtime GPU dispatch requires the process to be launched through the Windows GPU scheduler context. Direct bash `./output.exe` may fail to enumerate the GPU device.

**Windows runtime PATH trap (observed on this box)**: a freshly built exe
that "worked for the agents but not for you" is almost always a runtime
DLL resolution problem, not a kernel problem. Two requirements before the
first run (not just the first build):
1. oneAPI compiler `env/vars.bat` must be sourced in the SAME shell (sycl9.dll, OpenCL.dll live in `compiler/<ver>/bin`).
2. **UCRT api-sets**: this machine's `C:\Windows\System32` lacks the 64-bit
   `api-ms-win-crt-*.dll` forwarders (only SysWOW64 + ucrtbase exist). The
   conda env carries them — add `<miniforge>\envs\<env>\Library\bin` to PATH
   (observed: `vllm-test` env; keep the same env the workflow agents use).
   Without it the process dies at load with `0xC0000135` (or cmd prints
   "`<exe>` is not recognized" — same failure). A **powershell.exe wrapper
   must own the process**: `powershell.exe -NoProfile -Command "& '.\exe'"`
   (see Run Commands above). cmd.exe launching the exe directly is NOT the
   wrapper — chain it inside the cmd line.

**Always run under a timeout (mandatory).** A sync-buggy kernel (barrier
divergence, deadlocked atomic spin — see `esimd-codegen-hygiene` §6a) never
returns: the process sits at 0% CPU and hangs the session. Windows:
```powershell
$p = Start-Process -FilePath '.\output.exe' -PassThru -NoNewWindow
if (-not $p.WaitForExit(120000)) { $p.Kill(); Write-Output 'HUNG_KERNEL_KILLED' }
```
Linux: `timeout 120 ./output.exe`. On expiry, kill and fix the sync in the
kernel — never retry the same binary.

---

## Checking for Spill Warnings

After compilation, check stderr for:
```
warning: <kernel_name>: kernel uses N bytes of scratch space for spills/fills
```

| Spill bytes | Action |
|-------------|--------|
| 0 | Clean — proceed |
| 1–512 | Minor — usually tolerable but degrades performance |
| >512 | Significant regression — reduce tile size, unroll factor, or payload object count |
| 3840+ | Likely causes JIT kernel load failure ("No kernel named ... was found") — must fix |

To surface warnings explicitly:
```bash
icpx ... 2>&1 | grep -i spill
```

---

## 256 GRF is silently dropped by JIT / `-fsycl-link` images (B70) — R

A kernel declared with the `grf_size<256>` kernel property (ESIMD or SYCL) **compiles at 128 GRF when its image is JIT-compiled** — e.g. a framework DLL built
with `-fsycl-link` (device code linked and JIT-finalized at load). No warning; the kernel spills.
Measured on B70 in two independent kernels of one engine (2026-12): an IQ4 MoE gate_up 4.2 ms /
layer in its harness vs ~23 ms in the engine; a Q4_K MoE gate_up 1.1 ms vs 7.2 ms (4K prefill
696 vs 304 ms).

- Build 256-GRF kernels **AOT** (`-fsycl-targets=spir64_gen -Xs "-device bmg ..."`) in a TU / DLL
  whose objects are linked directly, and resolve them from the host (dlsym with a fallback).
- **Check numGRF and spill in the final binary**: `IGC_ShaderDumpEnable=1
  IGC_DumpToCustomDir=<dir>`, then grep `numGRF` / `spill` in the kernel's `.asm`. Harness builds
  and engine builds can differ; check the engine one.
- Confirm in the engine with per-kernel busy time (vtune-lite) against the harness number.

## Other IGC / ESIMD traps seen at prefill shapes (B70, 2026-12, O)

- IGC segfaults (−11) on some harmless variants (e.g. moving a prefetch two iterations earlier);
  keep the last compiling variant and bisect the edit.
- `lsc_scatter` of 16 floats × 16 lanes is illegal (GenXLoadStoreLegalization): max 8 dwords ×
  16 lanes per message.
- `lsc_prefetch_2d` compiles to a 2D block load into null **with an SBID token**; reusing the
  token waits for DRAM, so a "prefetch" can stall the thread.
- A u64 strided view built for a DPAS A operand miscompiled; use 2D u32 column views.
- Headers with kernels included by several TUs: put them in an anonymous namespace (internal
  linkage) or the link fails with ODR errors.
- One-kernel AOT builds take ~15 s; an engine rebuild ~20 min → develop in a standalone harness,
  then integrate.

## Build Diagnostics

### Show full compilation pipeline
```bash
icpx ... -v 2>&1 | head -40
```

### Dump generated SPIR-V (for debugging)
```bash
icpx ... -fsycl-dump-device-code=<dir>
```

### Show IGC assembly output
```bash
# Add to -Xs string:
-Xs "-device bmg -options '-doubleGRF -vc-codegen-dump=after-finalize'"
```

### Check which GPU device is visible at runtime
```cpp
// In your SYCL host code:
sycl::queue q(sycl::gpu_selector_v);
std::cout << q.get_device().get_info<sycl::info::device::name>() << "\n";
```

---

## Compilation Success Indicators

```
Compilation from IR - skipping loading of FCL
Build succeeded.
```
`"Compilation from IR"` is normal for AOT path — not an error.

---

## Common Errors and Fixes

| Error message | Cause | Fix |
|---------------|-------|-----|
| `argument unused during compilation: '-doubleGRF'` | `-doubleGRF` passed as top-level flag instead of inside `-Xs` | Move to `-Xs "-device bmg -options -doubleGRF"` |
| `No kernel named <X> was found` (runtime) | GRF spill causes JIT load failure | Check spill warning; reduce tile size or payload count |
| `SPIR-V link error: unresolved external` | Conditional branch inside kernel referencing host-side variable | Move branch outside kernel; use C++ template dispatch |
| `invalid explicitly-specified argument for template parameter 'Transposed'` | `lsc_prefetch_2d` called with payload object | `lsc_prefetch_2d` has no payload API; use inline ptr form |
| Device not found / `No GPU device` | oneAPI env not initialized or wrong device | Check `setvars` was called; check `sycl-ls` output |
| Slow startup (30+ seconds) | JIT compilation (`spir64` target) | Use AOT `spir64_gen` with `-device bmg` |
| Kernel 3–7× slower in the engine than in its harness, spills only there | `grf_size<256>` dropped by a JIT / `-fsycl-link` image (B70) | AOT TU linked directly; check numGRF in the IGC dump (section above) |
| `warning: use of deprecated ...` | Old ESIMD API (pre-2024 header) | Update oneAPI toolkit or use experimental namespace |

---

## Verify Environment

To confirm oneAPI env is active:
```bash
which icpx          # should resolve to oneAPI install path
icpx --version      # should show Intel(R) oneAPI DPC++/C++ Compiler
sycl-ls             # lists visible SYCL devices including GPU
```

Expected `sycl-ls` output with BMG present:
```
[opencl:gpu:0] Intel(R) OpenCL Graphics, Intel(R) Graphics ...
[ext_oneapi_level_zero:gpu:0] Intel(R) Level-Zero, Intel(R) Graphics ...
```

---

## Golden-ULT build environment contract (agent harnesses)

The kernel_optimizer workflow's golden ULT `build.bat` NEVER sources oneAPI
itself — it requires `icpx` AND a `python` on PATH **in the same subshell**
(the `manifest.json` step needs python; the link needs icpx). This is the
environment contract every agent-side caller (benchmark/impl/verify) must
satisfy before the first build attempt.

### Environment assembly — resolve, never hardcode

**Platform scope**: the assembly steps and failure signatures below are
Windows-shaped (`env\vars.bat`, PATH, UCRT/UCRT-forwarder signatures). On
**Linux**: `source <oneAPI>/setvars.sh` (the same resolve-then-probe discipline
applies), then run the identical four-tool closure probe. A worked Linux
example — setvars invocation, `icpx: command not found` handling, and a full
PyTorch-extension build pipeline (`kernel_xpu_integration_linux`) — lives in
`kernel_specific_skills/infllmv2-sparse-attention/kernel-build/SKILL.md` and
its `references/build-troubleshooting.md`; consult those rather than
reinventing here.

oneAPI installs come in TWO layouts and multiple side-by-side versions, and
`env\vars.bat` does NOT put the AOT backend tools on PATH in newer layouts.
Assemble the environment by **discovery** (glob + file-existence checks), never
by assuming a version or directory shape:

1. **Enumerate candidate roots** (highest version first):
   - `<PF86>\Intel\oneAPI\compiler\<VER>\` (compiler-package layout; has `env\vars.bat`)
   - `<PF86>\Intel\oneAPI\<VER>\` (standalone layout; has `bin\icpx.exe`, `bin\compiler\llvm-foreach.exe`, `bin\ocloc.exe` or `ocloc\<VER>\bin`)
   `<PF86>` = `%ProgramFiles(x86)%`. A box may hold several `<VER>`s — verify by
   file presence, not by path string memory.
2. **Source** the chosen root's `env\vars.bat` (compiler-package layout) or
   prepend `bin` + `bin\compiler` of the standalone layout to PATH.
3. **Tool-closure probe — one shot, all four tools, before any kernel work:**
   ```bash
   icpx --version && ocloc --version && llvm-foreach --version && python --version
   # Linux: after `source <oneAPI>/setvars.sh`, same probe (see kernel-build link above)
   ```
   `icpx --version` alone is NOT sufficient: it passes while `ocloc` /
   `llvm-foreach` are missing, and the failure only surfaces later as
   `gen compiler command failed` mid-build. If `ocloc`/`llvm-foreach` do not
   resolve after sourcing, append the standalone layout's `bin` and
   `bin\compiler` dirs to PATH explicitly. If `python` does not resolve, add
   the pipeline-declared conda env's root (watch the WindowsApps `python.exe`
   store shim — it resolves "successfully" and does nothing).
4. **Resolve the root ONCE per run** and reuse it (export into the subshell
   chain). Re-discovery per attempt is wasted probes and risks picking a
   different root midway.
5. **LIB (link libraries): only when a link error demands it.** The golden ULT
   build self-links through icx — no MSVC discovery needed. For ad-hoc
   debug/rig builds that do hit `LNK1104`/`libmmd`-class errors, compose LIB
   by globbing newest-first: `MSVC 14.*\lib\x64`, Windows Kits `10.*\um\x64` +
   `ucrt\x64`, oneAPI `compiler\<VER>\lib`. Never persist the discovery into
   committed files.

### Failure signatures (all observed; fix is environmental, not kernel work)

| Signature | Root cause | Fix |
|---|---|---|
| `icpx: warning: ocloc tool could not be found` then `llvm-foreach: no such file` / `gen compiler command failed` | AOT backend tools not on PATH (new oneAPI layout; vars.bat covers only the compiler) | append standalone `oneAPI\<VER>\bin` + `bin\compiler` to PATH; re-probe closure |
| `ULT_MANIFEST_PYTHON_MISSING` | no `python` in the build subshell | add the pipeline-declared python env root to PATH (avoid the WindowsApps shim) |
| exe dies at load `0xC0000135` / "`<exe>` is not recognized" | runtime DLL resolution (UCRT forwarders / sycl9.dll), not a kernel fault | source `env\vars.bat` in the SAME shell that RUNS; add the conda env's `Library\bin`; launch via a powershell wrapper |
| `LNK1104` / `libmmd` / `svml_disp` link or load errors | ad-hoc build lacking MSVC/WinSDK/oneAPI libs | step-5 LIB composition (glob, newest-first) |
| cmd "is not recognized" for an existing `.bat` | cmd did not inherit the bash cwd | invoke the bat by ABSOLUTE path |
| build hangs minutes with no output | environment, in every observed case | kill; re-run the tool-closure probe in a fresh subshell; retry once |

### Discipline (unchanged from the earlier contract; still mandatory)

- **If any probe tool fails to resolve, STOP and fix the environment.** Never
  spend build attempts on the kernel while the toolchain is incomplete — the
  compile will fail or hang regardless of the kernel's quality.
- **A hung build (no output for minutes) is an environment problem in every
  observed case**, not a kernel problem: kill the compile, re-run the probe in
  a fresh subshell, retry once. Do NOT wander into vcvars64/MSVC discovery for
  the golden ULT build (icx self-links).
- **Never poll a build with `sleep 60/90/100` loops** — if it hasn't finished
  in ~3-4 minutes, kill it and re-probe.
- **`-Xs "-device <dev> [-options -doubleGRF]"` is a LINK-step option only.**
  On a `-c` step icpx warns "argument unused" and silently drops it, and a
  link without `-Xs`/`-fsycl-targets=spir64_gen` yields a spir64-JIT binary
  where the AOT device and `-doubleGRF` never apply (JIT never honors
  doubleGRF). The golden ULT build.bat was fixed for this (2026-08): the
  AOT tag `-fsycl-targets=spir64_gen,spir64` goes on `-c` AND link, and
  device+GRF ride one combined `-Xs` at the link; `grf=double` with
  `device=jit` fails loudly (`ULT_GRF_DOUBLE_REQUIRES_DEVICE`). Sanity
  check a doubleGRF build's product before trusting its numbers: scan the
  exe for zebin `.text.*` sections (a JIT-only exe has none).
- The role files (`impl_agent.md`, `verify_agent.md`, `benchmark_agent.md`)
  reference this section as their environment checklist.

---

## Full Example: Compile and Run GEMM Kernel

```bash
# 1. Compile (AOT for BMG, doubleGRF)
icpx fp16_gemm_nopf.cpp -o fp16_gemm_nopf.exe \
  -fsycl -fsycl-targets=spir64_gen \
  -Xs "-device bmg -options -doubleGRF"

# 2. Check for spill
# (grep stderr output for "spill" — if Build succeeded and no spill warning, proceed)

# 3. Run (Windows)
powershell.exe -Command "& './fp16_gemm_nopf.exe'"
```

---

## Reference Files

## invoke_simd — SYCL kernel calling an ESIMD function (extra compile requirements)

`invoke_simd` (experimental) lets a regular SYCL kernel call an ESIMD
function with SIMD-width group semantics. It needs compile flags a plain
ESIMD build does not, plus runtime env vars:

```bash
# function pointers are not allowed in SYCL/ESIMD by default:
#   -fsycl-allow-func-ptr  (via -Xclang)
# caller and callee must stay in the same module:
#   -fno-sycl-device-code-split-esimd
clang++ -fsycl -fno-sycl-device-code-split-esimd -Xclang -fsycl-allow-func-ptr -o inv inv.cpp
# run:
IGC_VCSaveStackCallLinkage=1 IGC_VCDirectCallsOnly=1 ./inv
```

The ESIMD callee is marked `[[intel::device_indirectly_callable]] SYCL_EXTERNAL
... SYCL_ESIMD_FUNCTION`. Do not attempt this pattern inside the golden ULT's
kernel slot without those flags — the slot builds with the frozen `build.bat`
flag set, which does not include them.

| File | Contents |
|------|----------|
| `references/flags-reference.md` | Full flag reference for `icpx`, `-Xs`, IGC options |
| `references/errors-and-fixes.md` | Expanded error catalog with diagnosis steps |
| `references/multi-source.md` | Linking multiple `.cpp` files, header-only kernels, CMake integration |

---

## External references
- ESIMD README (invoke_simd section + compile/run flags):
  `https://github.com/intel/llvm/blob/sycl/sycl/doc/extensions/supported/sycl_ext_intel_esimd/README.md`
- invoke_simd spec (experimental):
  `https://github.com/intel/llvm/blob/sycl/sycl/doc/extensions/experimental/sycl_ext_oneapi_invoke_simd.asciidoc`

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
