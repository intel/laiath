# pytorch pipeline knowledge

This file exists ONLY for the three pipeline-aware roles named in the plan:
`benchmark_agent`, `integration_agent`. No other role
file may reference this document — if you are a role other than those three
and something led you here, stop and say so in your report instead of
reading further.

**flashinfer-bench** (+ PyTorch-XPU) is the second target pipeline this
scaffold drives optimization against, alongside LAIATH (see
`laiath_pipeline.md`). It is a GPU kernel benchmarking framework — source at
`INPUT_CONTRACT.meta.pipeline.paths.harness_repo` — that measures a
candidate `Solution`'s correctness and performance against a `Definition`'s
reference implementation, over one or more `Workload`s. It is one concrete
`pipeline.type` value in the Input Contract (`"pytorch"`); other
pipeline types are out of scope for this document.

**All filesystem paths in this document come from
`INPUT_CONTRACT.meta.pipeline.paths` — never from any assumed or hardcoded
location.** The caller names the trees it actually has on disk:
`harness_repo` (the measurement harness — currently the flashinfer-bench
repo — read/call, never edit) and `kernel_package` (the pipeline's own
deliverable tree). `director_agent`
validates both exist before the run starts, so a missing path means a broken
contract, not a path to invent.

Unlike LAIATH (a Rust inference engine you wire a kernel into by editing its
crate tree), flashinfer-bench itself is never edited — it is a **measurement
harness** you call from outside. The kernel deliverable this pipeline
actually owns and commits into is
**`<pipeline.paths.kernel_package>`** (a standalone PyTorch-XPU extension
package: SYCL ESIMD kernel sources + a pybind11 `.pyd`/`.so` binding), the
flashinfer-bench equivalent of LAIATH's `laiath/` tree.

## What a "pytorch case" is

A pytorch case = one `Definition` (an operator's interface: axes,
inputs/outputs, reference implementation) paired with one concrete
`Workload` (actual axis values + input data), optionally exercised as a
registered `Solution` against that `Definition`. The Input Contract's
`meta.kernel.name`/`meta.kernel.op_kind` name the operator; there is no
single global "run everything" command — a case is always scoped to one
`Definition`+`Workload` pair, run via `flashinfer_bench.bench.Benchmark` or
`flashinfer_bench.apply.apply()`.

## How to build/run this pipeline — read the existing skill first

Do not re-derive PyTorch-XPU build steps or the kernel package build from
scratch. **`skills/pipeline/pytorch/SKILL.md`** (in this same
`kernel_optimizer` repo) is the authoritative how-to guide, covering:

- **Stage 1**: PyTorch-XPU source build (JIT vs AOT SYCL compilation,
  `TORCH_XPU_ARCH_LIST`, the `BuildFlags.cmake` JIT patch, the runtime DLL
  launcher).
- **Stage 2**: the custom SYCL ESIMD kernel package project layout
  (`kernel_package/CMakeLists.txt`, `csrc/`, `lgrf_uni/`, `python/`,
  `build.bat` on Windows / `build.sh` on Linux) — standard-GRF vs doubleGRF
  kernel builds.
- **Stage 3**: wiring a built kernel into flashinfer-bench as a `Solution`.
- **Stage 4**: device target reference (Xe2/Xe3 `ocloc` target strings).
- **`assets/`**: runnable scripts (`build_pytorch_xpu.bat`,
  `launch_pytorch_xpu.bat`, `test_pytorch_xpu.py`,
  `test_flashinfer_bench_xpu.py`, `test_kernel_integration.py`) and the full
  `kernel_package/` project template (build the `_ext` extension
  from source with its `build.bat`/`build.sh`; no prebuilt binary is tracked) — use these as your starting templates,
  don't reinvent the build/launch scaffolding.

Invoke that skill by name/path when you need the exact build commands; this
document only covers the flashinfer-bench-*specific* case-resolution,
reproduction, and integration procedures the skill doesn't already own.

## Key flashinfer-bench APIs (for reproduction and integration)

From `flashinfer_bench/data/`: `Definition` (`name`, `op_type`, `axes`
(`AxisConst`/`AxisVar`), `inputs`/`outputs` (`TensorSpec{shape, dtype}`),
`reference` (a `run()` function), `tags`, `constraints`), `Solution`
(`name`, `definition`, `spec: BuildSpec{language, target_hardware,
entry_point, binding}`, `sources: [SourceFile{path, content}]`), `Workload`
(`axes: Dict[str,int]`, `inputs: Dict[str,InputSpec]`, `uuid`).

From `flashinfer_bench/bench/`: `Benchmark(trace_set, config).run_all()` runs
every `Solution` against every `Workload` for a `Definition` and writes
`Trace`s back into the `TraceSet`. `BenchmarkConfig`/`ResolvedEvalConfig`
default to `warmup_runs=10, iterations=50` — **this workflow always overrides
to the roofline-weighted timing convention produced by `benchmark_agent`**
(`MEMORY_DIR/timing_convention.json`; default 20/800, scaled down under a
3-minute cap — see `benchmark_agent.md`'s "Timing convention" section).
Pass `BenchmarkConfig(warmup_runs=<warmup>, iterations=<iters>)` with those
values; never the library defaults, never the baseline-only reduced count
(that one is not exposed by design). Actual timing goes through
`flashinfer_bench/bench/timing.py::time_runnable`, wrapping
`flashinfer.testing.bench_gpu_time_with_cupti`.

From `flashinfer_bench/apply/`: `apply(def_name, args=..., fallback=...)` /
`enable_apply(dataset_path, apply_config)` — a process-level runtime that
dispatches a call to the best-known `Solution` for a `Definition` (by
`ApplyKey`, an axes-based lookup) via a `TraceSet`-driven `ApplyTable`; no
separate manual "register" call exists — dispatch is purely
trace/table-driven, i.e. **a `Solution` is registered by adding it (and at
least one passing `Trace`) to the `TraceSet` on disk**, not by an API call
inside your code.

See `docs/tutorials/bring-your-own-kernel.mdx` (in `<pipeline.paths.harness_repo>` — the `flashinfer-bench`
repo) for the end-to-end worked example of adding a custom kernel this way —
follow that document's persistence convention rather than inventing a new
one.

## Reproducing the baseline for this pipeline (`benchmark_agent`'s job only)

This section is `benchmark_agent`'s procedure for reproducing the
**existing** baseline (the reference PyTorch-XPU implementation named in
`meta.baseline.source_path`/`callable`) — it does NOT apply to `impl_agent`
or `verify_agent`. Those two roles are deliberately kept pipeline-unaware:
they always write/build/test a **candidate** as pure C++ host + SYCL-ESIMD,
compiled directly to a standalone exe via the oneAPI toolchain, regardless of
which pipeline the run targets — see `impl_agent.md`/`verify_agent.md`. Only
the *baseline* (an existing PyTorch call) and the *final wiring* (after
verification) are pipeline-specific; the candidate's own build/test loop
never is.

**The golden ULT's role in this path (empty-stub build).** The baseline
itself is measured HERE (PyTorch path below), never through the golden ULT —
but the golden ULT must still be materialized and built by `benchmark_agent`
BEFORE this reproduction: it is the single artifact every candidate build
will use, and its `build.bat <dev> <grf> empty` run measures `t_empty` (pure
framework + launch overhead), which is the sanity floor — no candidate can
measure faster than it, and a candidate that does is a measurement-trust
problem, same handling as the roofline check. See
`benchmark_agent.md`'s "Golden ULT ownership" for the materialization
procedure; this section is only about the PyTorch baseline reproduction.

This pipeline is Python/PyTorch-XPU, not Rust — there is no dynamically-
loaded DLL + `LoadLibraryW`/`GetProcAddress` ULT here. Instead:

- **Environment (caller-provided)**: ALL PyTorch steps run in
  `INPUT_CONTRACT.meta.pipeline.paths.python_env` — the caller's conda env
  (`<python_env>/bin/python`, launched via
  `skills/pipeline/pytorch/assets/launch_env.sh` with
  `CONDA_PREFIX=<python_env>`). The caller owns the torch/oneAPI alignment:
  the env's `intel-sycl-rt` runtime must match the oneAPI compiler used for
  kernel builds (reference pairing on this box: torch 2.10.0+xpu <-> runtime
  2025.3.1 <-> oneAPI 2025.3; a mismatched runtime fails extensions with
  missing runtime symbols, e.g. `createKernelNameBasedCache`). Never use a
  different env and never install torch yourself.
- **Harness**: a small, standalone Python script that runs
  `meta.baseline.callable` (the reference PyTorch-XPU implementation) and
  times it with `torch.xpu.Event(enable_timing=True)` — template off
  `skills/pipeline/pytorch/assets/test_kernel_integration.py`'s
  structure (`test_import`/`test_..._correctness`/`test_..._perf` shape) for
  the general shape, even though there is no `.pyd` to import yet at this
  stage (that only exists once `integration_agent` builds one, later).
- **Timing**: use the roofline-weighted canonical count from
  `MEMORY_DIR/timing_convention.json` (see `benchmark_agent.md`'s
  "Timing convention" section — default 20/800, scaled down under a 3-min
  cap). Do not use flashinfer-bench's own library defaults
  (`warmup_runs=10, iterations=50`), and do not use the baseline-only
  reduced count (that one is not exposed by design).
- **Correctness**: compare the baseline's output against the Input
  Contract's `output_bins` (or a freshly-computed fp32 reference if none is
  captured yet) using `meta.tolerance.metric`/`value` — never a separately
  invented threshold, same rule as the LAIATH ULT.
- **Device buffers**: `torch.Tensor.to("xpu")` handles device placement —
  there is no manual `malloc_device`/`memcpy_h2d` step like LAIATH's raw
  `kernel32` FFI ULT; PyTorch's XPU backend owns that.
- **DLL/launch environment**: running PyTorch-XPU needs the oneAPI runtime
  DLLs on `PATH` — use
  `skills/pipeline/pytorch/assets/launch_pytorch_xpu.bat` (Windows; on
  Linux use `skills/pipeline/pytorch/assets/launch_env.sh`) (or its
  `os.add_dll_directory()` equivalent inside the harness script) rather than
  re-deriving the DLL search path from scratch.

## Writing integration code for a new candidate kernel (`integration_agent`'s job)

`impl_agent` hands you `IMPL_RESULT.ult.kernel_source` — `file_name`,
`exported_symbol`, `content`, `ffi_signature`. It never touches disk. Wiring
that candidate in is entirely your job:

1. **Write the kernel + binding**: place `kernel_source.content` under
   `<pipeline.paths.kernel_package>/csrc/` (host wrapper) or `<pipeline.paths.kernel_package>/lgrf_uni/`
   (doubleGRF ESIMD kernel, if the pattern needed it — see
   `skills/pipeline/pytorch/SKILL.md` Stage 2's standard-GRF vs
   doubleGRF table for which applies), and register it in the pybind11
   module (`csrc/entry.cpp`-equivalent) under the plain `<kernel.name>`
   symbol `impl_agent` exported — no pipeline prefix needed here, unlike
   LAIATH (flashinfer-bench has no equivalent naming convention to apply).
2. **Rebuild**: run `<pipeline.paths.kernel_package>/build.bat` on Windows
   (CMake + Ninja + `icx.exe`, per Stage 2) or `<pipeline.paths.kernel_package>/build.sh`
   on Linux, to produce the updated `.pyd`/`.so`.
3. **Register as a `Solution`**: write a `Solution` JSON (per
   `docs/tutorials/bring-your-own-kernel.mdx`'s convention) pointing
   `spec.entry_point` at the new extension's exported symbol, targeting the
   `Definition` matching `INPUT_CONTRACT.meta.kernel.name`/`op_kind`. Add at
   least one `Trace` recording the measured `speedup_over_baseline` from
   `VERIFY_RESULT.perf` (do not re-derive a new number here — see the scope
   note below) so `apply()`'s `ApplyTable` can find and dispatch to it.
4. **Sanity-check dispatch**: one `apply()` call or one narrow
   `Benchmark.run_all()` pass over just this `Definition`, confirmed to exit
   cleanly and dispatch to the new `Solution` — this is a wiring check, not a
   re-measurement of the kernel-level speedup (`verify_agent` already
   measured that at warmup=20/iters=500-1000; do not spend a second real
   benchmark re-proving the same number here).
5. **Commit**: `git commit` inside `<pipeline.paths.kernel_package>` (`git init` it first if
   this is the first time this pipeline's workflow has run — expected on a
   fresh setup). Never commit into `flashinfer-bench` (the measurement
   harness repo) or `kernel_optimizer` (this repo) for this pipeline's
   kernel deliverable.

## Scope note: no E2E gate here either

Same rule as LAIATH's integration procedure: this workflow guarantees a
**kernel-level** speedup (`verify_agent`'s `>=1.1x` gate), never a
pipeline/model-level (E2E) one. Whether a model that calls this operator via
flashinfer-bench's `apply()` runtime actually gets faster end-to-end — and
whether to revert the `Solution` registration if not — is the operator of
that model's own call, outside this workflow.
