# Golden ULT — C++ template (pipeline-agnostic, frozen framework + mutable kernel slot)

This directory is the **golden ULT**: the single, pipeline-independent ULT
that measures func + perf for the whole run. It is a different thing from
`../laiath_kernel_ult/` (the Rust template used by `benchmark_agent` ONLY
for LAIATH-pipeline baseline reproduction via `laiath_kernels.dll` — the
name was corrected from `kernel_ult/` because it is pipeline-specific, not
generic). The former `../kernel_ult_multiphase/` directory was deleted — its
conventions are folded into this file's "Multi-phase authorship" section
below. This template is the C++ host + SYCL-ESIMD golden ULT that
benchmark_agent materializes once per run and every downstream agent builds
against.

## The immutable / mutable split (non-negotiable)

| File | Status | Who may touch it |
|---|---|---|
| `ult_framework.cpp.template` | **IMMUTABLE** | No one, ever, except a template revision in git |
| `ult_config.h.template` | **IMMUTABLE** (template); generated per run and frozen | benchmark_agent generates + freezes it; nobody edits it afterward |
| `build.bat` / `build.sh` | **IMMUTABLE** | No one — the only knobs are the `[device] [grf] [flavor]` args (AOT target + doubleGRF + flavor), already parameterized. `build.bat` is the Windows script; `build.sh` is its byte-identical Linux port (same flags, same hash-reuse mechanics, same `ULT_BUILD_OK`/`manifest.json` contract) |
| `kernel_slot_stub.cpp` | **MUTABLE** — the only mutable file | benchmark_agent (empty stub / baseline kernel), impl_agent (candidate), verify_agent (candidate re-test) |

**Everything in the framework is pure** — no agent-specific hooks, no
run-specific code. Run specifics (buffer paths/sizes, tolerance, timing
counts, sweep copies) live ONLY in the generated `ult_config.h`.

## Tensor-parallel variant (`platform.tp`)

For contracts with `platform.tp` (several GPUs of one host), benchmark_agent
materializes `ult_framework_tp.cpp.template` as `ult_framework.cpp` and
`kernel_slot_tp_stub.cpp` as the slot stub; `build.sh`/`build.bat` are
unchanged. ult.exe forks one process per rank (each sees every rank's card,
runs one in-order queue on its own card gpu_ids[r]), as serving does; cross-rank
buffers come from `ult_tp_alloc_symmetric(bytes, peers)` (Level Zero IPC,
fds passed over a Unix socket), checked at start-up by device kernels
(`ULT_TP_IPC` lines). The slot is `kernel_slot_tp_run(q, rank, world,
dev_ptrs, n)` plus TP alloc/free hooks; rank logs go to `ult_rank<r>.log` and
are printed by the parent. Needs the Level Zero headers (level-zero-dev). `gen_ult_config.py` emits `ULT_TP`, `ULT_IN_RANK_PATHS`,
`ULT_REF_RANK_PATHS_ALL`, `ULT_OUT_WRITE_RANK_PATHS`, `ULT_OUT_REPLICATED` (all
sizes are per rank). Gates, on every output: per-rank correctness, per-rank
determinism, and rank identity (outputs byte-identical across ranks) for each
replicated output.
`latency_ms` = the slowest rank's mean per call (`rank_ms` lists all). Run with
`ZE_AFFINITY_MASK=<gpu_ids>` and `ULT_TIMEOUT_S`. The single-GPU framework
ignores the TP block (`ULT_TP 1`). Worked example + traps:
`skills/kernel/kernel-developing/kernel_toolchain_skills/multi-gpu-tp-kernel-testing/`.

**Launch count** (`fusion_scope`): `workflow/tools/count_launches.py <ult_dir>`
on the profile build counts UR kernel launches per slot call, per queue and per
rank (all queues summed; `--max-kernels N` checks the limit: 1 for `one_kernel`,
`kernel.max_kernels_per_call`, default 8, for `mega`).

## Run-time shapes and support shape cases (`support_cases`)

`gen_ult_config.py` declares, in every `ult_config.h`, `ult_in_dim(i, d)`,
`ult_in_ndim(i)`, `ult_out_dim(o, d)`, `ult_out_ndim(o)`, `ult_axis("<kernel.axes key>")` and
`ult_case_name()` (-1 / no value when absent), and DEFINES them only in the framework TU
(`ULT_FRAMEWORK_TU`, set by both framework templates). The slot is a separate TU, so these are
run-time values there -- no constant folding, as in serving. STATIC shape keys (same in every
case, or `kernel.shape_binding.static`) are also emitted as constants `ULT_AXIS_<KEY>` /
`ULT_DIM_<NAME>_<d>`; DYNAMIC keys get no constant. With `support_cases` in the contract
(user_discipline.md Rule 14) benchmark freezes one golden ULT per case (`gen_ult_config.py --case
<name>` into `<RUN_DIR>/ult_cases/<name>/`, plus `baseline.json` when the baseline could be
timed); the same `kernel_slot.cpp` is built and gated in each by `workflow/tools/run_shape_cases.py`
(correct; at most 1.5x the case baseline when there is one). The run prints `ULT_SHAPE_CASE: <name>` before
`ULT_RESULT`. A slot that reads `ULT_IN_SIZES` / `ULT_OUT_SIZES` would be specialized per case
build and fails that tool's source check.

## Intermediate buffers & multi-phase solutions (transparent to the framework)

A kernel solution MAY call multiple phase kernels (all inside
`kernel_slot_run`), and MAY need intermediate buffers as scratch carriers
between phases. The framework is **phase-transparent** — it neither knows
nor cares how many phases a solution has or what intermediates it uses.
The contract:

- **Allocation/free lives in `kernel_slot_stub.cpp`**:
  `kernel_slot_alloc_intermediates(q)` (called once before warmup, returns
  the count) and `kernel_slot_free_intermediates(q)` (called once after
  outputs are read back). Agents write/change these freely — intermediate
  requirements legitimately differ between optimization attempts.
- **Intermediate buffers are NEVER allocated inside `kernel_slot_run`** —
  the per-iteration hot path is allocation-free by contract.
- The framework reports the allocated count in `ULT_RESULT`
  (`"intermediate_buffers": N`) so callers can sanity-check.

**Intermediate-buffer duty (three layers, one auditable chain):**

| Layer | Writer | Content | Consumer / check |
|---|---|---|---|
| **1. Slot hooks (ULT-side truth)** | baseline: `benchmark_agent`; candidate: `impl_agent` | `kernel_slot_alloc/free_intermediates` — shapes, byte sizes, lifecycle | framework calls them; nobody else edits |
| **2. Declaration (pipeline-side truth)** | `impl_agent` only | `ult.intermediate_buffers` (shape/dtype per buffer) | `integration_agent` wires the pipeline from it; `verify_agent` cross-checks (layer 3) |
| **3. Consistency check** | `verify_agent` (deterministic) | asserts `ULT_RESULT.intermediate_buffers == ult.intermediate_buffers.length` and that declared shape×dtype bytes match the hooks' allocations | mismatch → pass-through anomaly report (never fixed by verify) |

Phase declarations (`ult.phases` produces/consumes) reference the same
buffer names as layers 1–2, so all three layers are name-consistent and
auditable. The declaration field is integration's input, not the golden
ULT's interface.

## Multi-phase authorship + per-phase profiling

A solution MAY decompose into phases. The framework is phase-transparent;
these conventions exist ONLY for profiling instrumentation.

**Authorship (impl_agent)** — when the pattern naturally decomposes into
phases:

1. Every phase body is its own exported symbol `<kernel.name>__phase<i>`
   (`extern "C"`, plain C linkage, one `q.submit(...).wait()` each).
2. `kernel_slot_run` calls the phase symbols in order — identical to what
   each phase symbol does, no duplicated code.
3. Each phase symbol only reads buffers produced by earlier phases (or the
   Input Contract's inputs) and only writes buffers later phases consume —
   this is what makes per-phase isolated profiling possible.
4. Fill `ult.phases` in the structured output: one entry per phase with
   `name`, `symbol`, `produces`, `consumes` (buffer names from the FFI
   signature / intermediate_buffers).

Phase symbols are profiling instrumentation — the pipeline-integration path
(integration_agent) uses only the main export, never the `__phase` symbols.

**Per-phase profiling (verify_agent)** — ONE whole-kernel profile build
(`build.bat <dev> <grf> profile`, NO phase arg) serves every phase: it runs
all phases in order each iteration, and VTune's `-report hotspots
-group-by=computing-task` export returns one row PER PHASE KERNEL (each
`__phase<i>` symbol is its own row with the full column set, plus its own
`Computing Task:Average Time`). Run the THREE VTune passes against this
single exe (compute-extended + stall-sampling + global-memory-accesses —
all required for the full hw_profile), export each with both
`-group-by=computing-task` (per-phase rows) and `-group-by=gpu-stack`
(whole-kernel merged row), and curate with
`workflow/tools/curate_hw_profile.py` (writes `hw_profile_full.json` +
`hw_profile_per_kernel.json`; do NOT hand-parse the CSVs). Read each
phase's `hw_profile`/`asm`/`latency_ms` from its own computing-task row
(asm for all phases comes from the SAME zebin: `ocloc disasm` emits one
`.text.<symbol>.asm` per kernel — see `intel-gpu-vtune-profiling`'s Quick
Start). Rules: correctness is checked ONLY on the full-pipeline ULT, never
per phase; profile counts never feed verdict numbers; write each phase's
curated `hw_profile`/`asm`/`full_profile_path` into its own
`verify.phase_profiles[i]`.

There is deliberately NO per-phase profile build: a profile build times the
whole pipeline and VTune splits phases from that one exe, so a phase-isolated
variant (an earlier `ULT_PROFILE_PHASE=<i>` build) was removed as dead
machinery. CPU-side per-phase timing questions can use the `computing-task`
rows (`Computing Task:Average Time`) instead — no extra build needed.

## Buffer sweep (cache-flush, frozen per run)

The framework allocates `ULT_SWEEP_COPIES` copies of **every** in/out buffer
and rotates through them in the timed loop (iteration `i` uses copy
`i % SWEEP`), so the live working set exceeds the HW L3 and cache residency
cannot pollute the measurement. benchmark_agent computes the count from the
HW info skill's L3 size (`SWEEP = floor(L3 / total_buffer_bytes) + 2`,
floor 3, **capped at 64** — for tiny buffers the formula explodes and the
allocation/copy overhead would dominate the measurement) and freezes it
into `ult_config.h` via `gen_ult_config.py`. Slot-owned intermediates are
not swept by the framework (it cannot size them) — they are allocated once
per process, which is the documented limitation.

Inputs of >= 4 x L3 (`ULT_IN_SWEPT[i] == 0`: an expert pool, a KV cache; or
`"sweep": false` in the contract) are allocated once and shared by every
copy: SWEEP copies of them would not fit on the card. The sweep count is then
sized from the swept bytes only; `ult_config.json` reports
`device_bytes_per_rank`. Shared does NOT mean cold: every call reads a slice
of such an input (the selected experts, the KV positions), and a slice below
4 x L3 stays partly cache-resident across timed calls. Two framework
mechanisms make that slice cold (benchmark_agent.md "Shared inputs: the
touched slice must be cold"; `cache_state` in `ult_config.json`):

- **Per-copy input variants** (`ULT_IN_NVAR` / `ULT_IN_VAR_OFF` /
  `ULT_IN_VAR_PATHS`, `gen_ult_config.py --variants`): copy c of a swept input
  is loaded from variant c % NVAR (variant 0 = the contract file), e.g. routing
  ids that select other experts or an offset base, so consecutive calls touch
  different slices. SWEEP is a multiple of every NVAR. The two correctness
  calls restore the contract inputs, so variants never change the gate.
- **L3 flush** (`ULT_L3_FLUSH`, `--l3-flush`): a read of `ULT_L3_FLUSH_BYTES`
  (4 x L3) before every warmup and timed call; flush-only calls are timed after
  the window and subtracted (`ULT_L3_FLUSH: flush_ms=... flush_plus_call_ms=...
  latency_ms=...`), `ULT_RESULT` says `"l3_flush": true`, and the
  `ULT_L3_FLUSH_LAUNCHES_PER_CALL` line lets `count_launches.py` subtract the
  flush launch. Prefer variants for kernels much shorter than the flush.

A config from an older generator (no `ULT_HAS_IN_VARIANTS` / `ULT_L3_FLUSH`)
still builds and runs exactly as before.

## Every output, from calls on fresh inputs

The gates cover EVERY `output_bins` entry (`ULT_REF_PATHS[o]`, one
comparator per output in `ult_compare.h`: own dtype, own tolerance when the
entry has `tolerance`). An output with `inplace_of: <input>` is that input's
post-call state (a KV-cache write, an in-place residual): the framework
passes the input's buffer for it (`ULT_OUT_INPLACE_OF[o]`), no separate
allocation. After the timed loop the framework restores copy 0's (then copy
1's) inputs from the host, fills the outputs with 0xFF (NaN for floats: an
element never written fails the NaN check), calls the slot once and reads
every output back; the gates and the determinism check use these two calls.
With several outputs, `ULT_CORRECTNESS_OUT: <o> PASS|FAIL` lines precede the
summary line; the summary's PASS needs all of them.

The timed loop is bracketed by `ULT_TIMED_BEGIN` / `ULT_TIMED_END` lines;
`workflow/tools/count_launches.py` counts launches only there.
`run_ult.sh` kills any run after `ULT_TIMEOUT_S` (default 900 s, 0 = off) and
prints `RUN_ULT_TIMEOUT`.

## Mandatory correctness checks (cannot be disabled)

Besides the generated tolerance gates (`ult_compare.h`, per contract), the
framework enforces two checks on EVERY run that no tolerance choice can
turn off:

1. **No NaN/Inf** (`ult_compare.h`): every parsed element of candidate AND
   reference is checked with `std::isfinite` before any gate math; any
   non-finite element fails outright (non-finite candidate = broken kernel,
   non-finite reference = corrupt golden bin). A single NaN can never poison
   the rel-err metrics.
2. **Run-to-run determinism** (framework `ULT_DETERMINISM` line): the sweep
   two correctness calls (fresh inputs, copy 0 and copy 1) are two
   INDEPENDENT executions; ALL their outputs must be byte-identical
   (`bytes_diff=0`). A jittery kernel (racing atomics,
   uninitialized reads, timing-dependent paths) produces run-to-run-varying
   output and fails even when numerically close to the reference — its
   numbers are not benchmarkable. Requires `ULT_FW_ITERS >= 2` (guaranteed
   by the canonical counts) and is skipped for the empty-stub build.

The `ULT_CORRECTNESS` PASS/FAIL line always derives from the generated
gate's returned bool, never re-derived from `worst <= tol` (a tolerated
outlier — <=3% of elements within 10x the budgets on the default policy —
legitimately prints `worst > tol` while the gate PASSes).

## How each role uses it

- **benchmark_agent** (owns the golden ULT):
  1. Materializes `ult_framework.cpp` + `ult_config.h` (generated from
     `meta.io_buffers` / `meta.tolerance` / the canonical roofline-weighted
     count) + `kernel_slot_stub.cpp` into `<RUN_DIR>/ult/`.
  2. **Baseline IS already SYCL/SYCL-ESIMD** (the common case for this
     workflow's own kernels): place the existing baseline kernel source into
     `kernel_slot.cpp` (replacing the stub body) → `build.bat <dev> <grf>` →
     **benchmark_agent MUST run this golden ULT and test its func + perf** —
     the golden ULT IS the baseline's own measurement (the ULT and the
     baseline kernel are unified into one artifact, exactly what candidate
     builds will look like later). Intermediate buffers are NOT specified by
     benchmark_agent — the kernel owns its own intermediates, SLM, barriers;
     the framework only provides in/out buffers per `ult_config.h`.
  3. **Baseline is anything else** (a PyTorch operator, a kernel in another
     language, a future pipeline's kernel): the golden ULT only needs to
     **compile and run** — `build.bat <dev> <grf> empty` (empty stub). No
     func/perf validation is performed THROUGH the golden ULT for such
     baselines; benchmark_agent measures the baseline via its own
     pipeline-specific path and records it as `perf.latency_ms`. The
     empty-stub build still matters: it measures pure framework + launch
     overhead (`t_empty`), provides the sanity floor ("no candidate can be
     faster than this"), and is the bridge that lets the SAME frozen
     framework host the later candidate builds.
  4. Writes `manifest.json` (via build.bat) and records the baseline number
     in node 0 + `timing_convention.json`.
- **impl_agent**: copies the frozen `ult_framework.cpp` / `ult_config.h` /
  `build.bat` from `<RUN_DIR>/ult/` into its own scratch, writes the
  candidate as `kernel_slot.cpp` (starting from `kernel_slot_stub.cpp`), runs
  the SAME `build.bat <dev> <grf>` with the SAME device/grf as the golden
  build (read from `<RUN_DIR>/ult/manifest.json`). Never edits the copied
  framework/config/build script.
- **verify_agent**: compiles impl's `kernel_slot.cpp` the same way (its own
  scratch copy of the frozen trio) and re-tests; profiling exes via
  `flavor=profile`. Build/correctness errors are PASSED THROUGH (reported),
  never fixed — the kernel slot is impl's deliverable.

## Resume reuse (benchmark_agent)

The golden ULT is per-KERNEL, not per-run: the built artifact persists in
the cross-run cache `workflow/.ult_cache/<kernel.name>/ult/` (git-ignored;
same scheme as the LAIATH Rust ULT cache). benchmark_agent checks the
CACHE before materializing anything into `<RUN_DIR>/ult/`:

- Cache `manifest.json` exists AND `framework_sha256`/`config_sha256`
  match the current template+generated-config AND `slot_sha256` matches
  the kernel slot source AND `build_script_sha256` matches the current
  build.bat AND `device`/`grf`/`flavor` match what would be built → **copy
  the cached build into `<RUN_DIR>/ult/` and reuse the compiled `ult.exe` +
  recorded numbers; do NOT recompile or re-run.** (`build_script_sha256`
  was added when the AOT/doubleGRF mechanics were fixed (2026-08); any
  cache manifest without the field, or with the old script hash, must be
  treated as a MISMATCH — its binary is the buggy JIT product.)
- Cache miss or any hash/device/grf/flavor mismatch → build fresh in
  `<RUN_DIR>/ult/`, then copy the whole build into the cache for the next
  run of this kernel. (Within one directory, build.bat's `.fw_hash`
  mechanism additionally skips framework recompiles when only the slot
  changed.)

`<RUN_DIR>/ult/` remains the per-run materialization downstream agents
(impl/verify) read — the cache is only benchmark_agent's reuse layer.

## Compile flags (frozen)

Everything in `BASE_FLAGS` (`-fsycl -O2 -std=c++17 -Wall
-D_CRT_SECURE_NO_WARNINGS`) is fixed. The ONLY negotiable switches, all via
build.bat args:

- `-device` AOT target: `jit` (default) | `ptl` | `bmg`
- doubleGRF: `std` (default) | `double` — **requires an AOT device**:
  `build.bat jit double` fails loudly (`ULT_GRF_DOUBLE_REQUIRES_DEVICE`),
  because the runtime JIT path never honors `-doubleGRF` (oneAPI docs,
  verified on this box).
- flavor: `kernel` (default) | `empty` | `profile` — `empty` adds
  `-DULT_EMPTY_STUB=1` (framework-overhead measurement only); `profile` adds
  `-DULT_PROFILE_WARMUP=2 -DULT_PROFILE_ITERS=32`. One whole-kernel profile
  build serves every phase: verify_agent splits it via VTune's
  `-group-by=computing-task` report by kernel name (no `phase` arg — the
  phase-isolated variant was removed).

**AOT + GRF mechanics (do not move these flags):**

- `-fsycl-targets=spir64_gen,spir64` (the AOT tag) is on the `-c` steps AND
  the link step whenever `device != jit`. Without the tag at `-c` the
  objects hold generic spir64 IR and the link-step AOT silently produces a
  kernel-less binary (verified by laiath-kernels/build.rs).
- `-Xs "-device <dev> [-options -doubleGRF]"` lives ONLY at the link step,
  as ONE combined string (`-device ptl -options -doubleGRF` — the exact
  form laiath-kernels/build.rs uses, verified to reproduce production ISA
  byte-for-byte). On a `-c` step icpx warns "argument unused" and DROPS it.
- Historical bug this fixes (2026-08, cross-validated on PTL): an earlier
  build.bat put the `-Xs` flags on the `-c` steps, so every build was a
  spir64-JIT binary where neither the AOT device nor doubleGRF ever applied
  (0 zebin blobs; JIT ignores `-doubleGRF`). A doubleGRF-designed kernel
  then measured ~3x pessimistic (8.5 KB spill at 128-GRF vs zero at
  256-GRF; same kernel: 17,664 B / 3.78 ms → 9,984 B / 1.19 ms).

The empty-stub build uses the SAME flags as kernel builds (only adds
`-DULT_EMPTY_STUB=1`) — otherwise the framework-overhead number would not
be comparable to candidate numbers. The define is passed on the command
line; `ult_config.h`'s `ULT_EMPTY_STUB` default is `#ifndef`-guarded so the
command line always wins. The framework TU is compiled with the same flavor
flags as the slot TU (the obj-reuse hash includes the flavor), so a
framework obj built for one flavor is never reused for another.

## Timing counts (frozen per run)

`ULT_WARMUP` / `ULT_ITERS` in the generated `ult_config.h` ARE the canonical
roofline-weighted count from benchmark_agent's timing-convention logic
(default 20/800, scaled under the 3-minute cap, floored 5/20). No agent may
override them at compile or run time. Changing the counts = regenerating
`ult_config.h` + a full rebuild (a manifest-visible change).

The ONLY sanctioned exception is `flavor=profile`: profile builds resolve
their counts from `ULT_PROFILE_WARMUP`/`ULT_PROFILE_ITERS` (2/32) instead.
Profile exes (reduced counts, for profiling/timing isolation) NEVER feed
correctness/perf verdicts — `ULT_RESULT` reports the counts actually used so
a reader can always tell which build produced a number.

## Build environment notes (Windows, this box — read before running build.bat)

Two machine realities that cost real build cycles if discovered the hard way:

- **`NoDefaultCurrentDirectoryInExePath=1` is set on this box** — Windows
  process resolution does NOT search the current directory, so a bare
  `build.bat` / `ult.exe` invocation fails with "not recognized". Always
  invoke as `.\build.bat <dev> <grf> [flavor]` (or with an absolute
  path). build.bat itself uses `cd /d "%~dp0"`, so the arg forms above are
  unaffected once the script is found.
- **`python` must be on PATH** for the manifest step (the batch has no other
  way to hash + write JSON). The oneAPI compiler env alone does not provide
  it — the caller's env setup (e.g. the same `launch_pytorch_xpu.bat`-style
  PATH that adds oneAPI DLL dirs) must also add a python dir (this box:
  `<MINIFORGE_ROOT>`). build.bat fails loudly with
  `ULT_MANIFEST_PYTHON_MISSING` rather than silently skipping the manifest.
- **OneAPI env vars are NOT inherited** — source the compiler/ocloc
  `env\vars.bat` (absolute paths, e.g.
  `C:\Program Files (x86)\Intel\oneAPI\compiler\2026.1\env\vars.bat`) in the
  same cmd session before invoking build.bat, per call. And mind cmd's
  parse-time `%VAR%` expansion: set `PATH` extensions in a *sequential*
  batch file or after the vars.bat call in its own line — a compound
  `call vars.bat && set PATH=x;%PATH%` expands `%PATH%` BEFORE vars.bat runs
  and wipes the dirs it just added.

## Build environment notes (Linux — read before running build.sh)

`build.sh` is the Linux port of `build.bat` and is invoked with the SAME
args and emits the SAME contract (`ULT_BUILD_OK device=... grf=... flavor=...`
+ `manifest.json`). Role files say "build.bat"; on a Linux box use
`build.sh` with identical arguments. Linux box realities:

- **Source the oneAPI env first, per call**: `source /opt/intel/oneapi/setvars.sh --force`
  (bash only — `sg`/dash sh will not source it correctly). Without it the
  script fails loudly with `ULT_ICPX_MISSING`. Unlike Windows there is no
  `NoDefaultCurrentDirectoryInExePath` trap — invoke as `./build.sh <dev> <grf> [flavor]`.
- **`python3` must be on PATH** for the manifest step (same rule as
  Windows: the manifest requires a python; `python3` first, `python` fallback,
  then `ULT_MANIFEST_PYTHON_MISSING`).
- **GPU device access** requires membership in the `render` group
  (`/dev/dri/renderD*`), otherwise the built `ult.exe` fails to enumerate the
  device at runtime.
- **Freq pinning** is NOT done by this script — the caller (director_agent)
  locks the clock first via `tools/lock_freq.sh` (sysfs), matching the locked
  MHz convention of the platform HW skill.
- Flags are passed via bash arrays (`"${DEV_FLAGS[@]}"`) because bash does
  NOT re-tokenize embedded quotes inside `-Xs "-device bmg"` the way cmd.exe
  does; the manifest records the flag strings byte-identical to build.bat's.
- Output name stays `ult.exe` (an ELF named `ult.exe` runs fine on Linux and
  keeps every downstream reference valid).

## Output contract of `ult.exe`

Prints one parseable JSON line on stdout:

```
ULT_RESULT: {"correctness_passed": true|false, "latency_ms": <mean per-call>,
             "warmup": N, "iters": N, "sweep_copies": N,
             "intermediate_buffers": N, "empty_stub": true|false,
             "profile_phase": true|false}
```

Exit code 0 = correctness passed (or n/a for empty stub), 1 = correctness
failed, 2 = framework/config error. Candidates write their output buffers
to `ULT_OUT_WRITE_PATHS` (never over the reference `ULT_REFERENCE_OUTPUT_PATH`).
`warmup`/`iters` report the counts actually used (canonical or profile);
`intermediate_buffers` reports what the slot's alloc hook allocated (verify's
consistency check input); `profile_phase: true` marks a profile build.
