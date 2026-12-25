# LAIATH pipeline knowledge

This file exists ONLY for the two pipeline-aware roles named in
`README.md` § Agents: `benchmark_agent`, `integration_agent`.
No other role file may reference this document — if you are a role other
than those two and something led you here, stop and say so in your
report instead of reading further.

LAIATH is the target inference framework these kernels are optimized for
(a hyperloom-like inference engine). It is one concrete `pipeline.type`
value in the Input Contract; other pipeline types are out of scope for this
document (a future pipeline gets its own `knowledge/<pipeline>_pipeline.md`,
referenced by the same three roles).

**The LAIATH tree root comes from the Input Contract, never from a directory
convention.** Resolve `<LR> = INPUT_CONTRACT.meta.pipeline.paths.laiath_root`
(validated present by `director_agent`) — the absolute path to the LAIATH
workspace root (containing `crates/laiath-kernels`, `laiath-engine`,
`laiath-api`, `ci-reports`). This box carries many LAIATH copies
(`LAIATH_main`, `LAIATH_latest`, …) with no canonical `laiath/` directory;
only the tree the contract names is the one to touch, and a missing path is
a broken contract, not a path to guess. All `laiath/...` paths in this
document are relative to `<LR>`.

## What a "LAIATH case" is

A LAIATH case = one runnable, named E2E configuration (model + workload +
hardware) that exercises a specific kernel via
`<LR>/crates/laiath-kernels/...`. The Input Contract's
`meta.pipeline.integration_point` names the call site (e.g.
`laiath::kernels::qkv_gemm`); `meta.kernel.name` names the kernel itself.
There is no single global "run everything" command — a case is always
scoped to one kernel (or one ordered kernel combination, per
`meta.kernel.combination`) exercised through one E2E path.

## Resolving a case from an Input Contract

1. Take `meta.kernel.name` (and `meta.kernel.combination` if it's a
   multi-kernel case) and `meta.pipeline.integration_point`.
2. Look for an existing named WL/case in the LAIATH repo's case registry
   that already exercises this kernel/integration point (existing
   `run-case-local`-style cases are looked up by name, not improvised).
3. If no existing named case covers it, the case is the smallest E2E
   configuration that calls `integration_point` at least once — build it
   the same way the repo's own case-definition convention works (see the
   skill named below), do not invent an ad hoc harness.

## Which existing LAIATH skills to invoke (by name, not content)

Do not re-derive how to build/run LAIATH from scratch. Use the LAIATH repo's
own existing skills, exactly as named — invoke them, don't copy their
content into this repo:

- `laiath:build-laiath-kernel-only` — fast, no-clean compile-check of just
  the `laiath-kernels` crate. Run this FIRST, before the full build, to fail
  fast on a kernel compile error without paying for `build-laiath-api`'s
  full `cargo clean` + two-crate rebuild.
- `laiath:build-laiath-api` — the full host+kernel build (always a clean
  rebuild). Required before running any real case, since the case's E2E
  pytest spins up the actual `laiath-api.exe` server — a kernel-only build
  cannot run a case by itself.
- `laiath:run-case-local` — run ONE named WL/perf-sweep case with the
  exact quality-test configuration. This is the primary way to execute a resolved
  case for both functional check and perf measurement.
- `laiath-fair-benchmark` — the fairness rules a perf comparison must
  satisfy (warmup, interleaving, noise floor) before a speedup number is
  trustworthy. Apply this whenever comparing baseline vs candidate latency.
- `laiath:bench_e2e_release` — for a release-level E2E benchmark when the
  case is a full-model run rather than a narrow kernel-only case.

## Kernel ULT (benchmark_agent's job)

`benchmark_agent` reproduces a kernel's func+perf WITHOUT running a
full E2E case (`run-case-local`/WL-02 stays `integration_agent`'s job, later,
once a real candidate is wired in). It does this with a standalone Rust
project — a "kernel ULT" — that dynamically loads the already-built
`laiath_kernels.dll` at runtime instead of linking against it at build time.
This mirrors a convention LAIATH's own kernel tests already use (e.g.
`laiath/crates/laiath-kernels/tests/q8_0_dpas_vs_onednn_gemm_ult.rs`: WARMUP/
ITERS consts, a median-of-N timing helper, correctness via max-rel-err/
cosine-sim) — the ULT here is a standalone sibling of that pattern, not a
replacement for it.

- **DLL location**: `laiath/target/release/laiath_kernels.dll` (or
  `target/debug/...` for a debug build) — produced by an ordinary
  `cargo build -p laiath-kernels` / `build-laiath-kernel-only`. The ULT
  never triggers this build itself; it only loads whatever is already
  there via `LoadLibraryW`/`GetProcAddress` (raw `kernel32` FFI, no crate
  dependency on `laiath-kernels` and no `build.rs` link step) — so
  generating/running a ULT is safe to do without any risk of an
  inconsistent-feature-set DLL overwrite (the gotcha described below in
  "Writing integration code").
- **Template**: `workflow/knowledge/templates/laiath_kernel_ult/{Cargo.toml,main.rs}.template`
  in the `kernel_optimizer` repo (not this LAIATH repo) — filled with the
  target kernel's exported symbol name, FFI signature, `meta.io_buffers`
  paths/shapes, and `meta.tolerance`.
- **Cache**: one ULT project per kernel name, persisted at
  `workflow/.ult_cache/<kernel.name>/` across separate Workflow runs — see
  `benchmark_agent.md`'s "Reproduce-ULT cache" section for the
  exact reuse-vs-regenerate rule.
- **Timing**: 20 warmup + 500 iterations, `Instant::now()` CPU time paired
  with a call to LAIATH's own exported `laiath_gpu_sync()`
  (`laiath-kernels/src/gpu.rs:34`/`:319`) as the queue-wait — no profiler
  yet, matching what was explicitly asked for at this phase.
- **Correctness**: compare the ULT's own output against the Input
  Contract's `output_bins` using `meta.tolerance.metric`/`value` — never a
  separately-invented threshold.
- **Device buffers are mandatory, not optional**: LAIATH's ESIMD/SYCL
  kernels dereference their `weight`/`input`/`output` pointers ON-DEVICE
  inside `queue.submit`/`parallel_for` — calling them with plain host `Vec`
  pointers faults with `STATUS_ACCESS_VIOLATION` on the first launch (hit
  this for real once). The template loads
  `laiath_gpu_init`/`laiath_gpu_malloc_device`/`laiath_gpu_memcpy_h2d`/
  `laiath_gpu_memcpy_d2h`/`laiath_gpu_free` (also plain exported
  `extern "C"` symbols in `laiath-kernels/src/gpu.rs`) the same
  dynamic-loading way as the kernel symbol, and stages real device buffers
  before ever calling the kernel — do not "simplify" this back to host
  pointers when adapting the template.

## Writing integration code for a new candidate kernel (integration_agent's job)

`impl_agent` hands you `IMPL_RESULT.kernel_source` — `file_name`,
`exported_symbol`, `content` (full self-contained source), `ffi_signature`.
It never touches disk. Wiring that candidate into LAIATH is entirely your
job, and it's the same 6-step procedure regardless of which kernel/baseline
this run's Input Contract names (this section is the generalized reference;
"Current demo case" below is one concrete worked example of this procedure —
an equivalent wiring was run once, by hand, under an earlier kernel.name/
feature-flag naming for this same case before the LAIATH tree was reverted,
so treat the exact commands below as verified-shape guidance, not as
something currently landed in the tree):

1. **Write the kernel file**: `IMPL_RESULT.kernel_source.content` →
   `laiath/crates/laiath-kernels/sycl/<kernel_source.file_name>`.
2. **Add the Rust FFI declaration**: `Grep` `laiath-kernels/src/*.rs` for
   `INPUT_CONTRACT.meta.baseline.callable`'s bare symbol name to find which
   file already declares it (the baseline's FFI family — e.g. all the Q8_0
   dequant-matvec variants live together in one file); add a sibling
   `extern "C" { pub fn <exported_symbol>(...); }` declaration (matching
   `ffi_signature` exactly) plus a traced wrapper function right next to it,
   gated `#[cfg(feature = "demo-<kernel.name>-swap")]` (lowercase, hyphens —
   e.g. `kernel.name = "q8_0_qkv_decode_matvec"` → feature
   `demo-q8_0_qkv_decode_matvec-swap`).
3. **Add it to `build.rs`'s source list**: mirror the existing
   `CARGO_FEATURE_EXPERIMENTAL_TRIATTENTION` / `CARGO_FEATURE_DEMO_QKV_GEMM_SWAP`
   pattern already in `laiath-kernels/build.rs` — a new
   `if env::var("CARGO_FEATURE_DEMO_<KERNEL_NAME_UPPER>_SWAP").is_ok() { sources.push(sycl_dir.join("<file_name>")); }`
   block.
4. **Forward the feature through ALL 4 Cargo.tomls**: `laiath-kernels`,
   `laiath-engine-base`, `laiath-engine`, **and `laiath-api`**. Missing the
   4th one is the exact bug this session hit once already (see "Why the
   feature flag must be on every cargo invocation" below) — `laiath-api`
   transitively rebuilds `laiath-kernels` as its own separate `cargo build`
   unit and will silently clobber the candidate's exported symbol out of
   the shared `laiath_kernels.dll` if its own feature list doesn't include
   it too.
5. **Add the dispatch call-site edit**: `Grep` for where
   `INPUT_CONTRACT.meta.baseline.callable`'s bare function name is actually
   **invoked** (not declared) in `laiath-engine-base`/`laiath-engine` — this
   is the real call site the candidate needs to intercept. Add a feature +
   env-var-gated (`LAIATH_DEMO_<KERNEL_NAME_UPPER>=1`) conditional branch
   right there that calls `<exported_symbol>` instead when armed — mirrors
   the `demo_qkv_gemm_armed()` OnceLock-gated pattern already used for the
   worked example below. Do not restructure the surrounding dispatch logic
   beyond adding this one branch.
6. Only once all 5 files above are actually written/edited (verify each one
   — re-`Read`/`Grep` it back, don't just trust the tool call didn't error)
   do you proceed to building and running (see "Exact build command
   sequence" and "Interpreting the result" below).

## Current demo case: WL-02 `radix-progression`

For the current example Input Contract, the resolved case is
`WL-02` (`radix-progression`, `workloads/def/wl-02-multi-turn-chat.md`),
run via `laiath:run-case-local WL-02`. The candidate kernel
(`q8_0_qkv_decode_matvec`, a renamed copy of the existing Q8_0 SOA bf16-in
decode matvec `laiath_esimd_dequant_matvec_q8_0_soa_bf16in` — per that
function's own source comment, `esimd_dequant_matvec.cpp:1628-1630`, this is
"the Q4_K_M FA attn_k/v decode path (nrows=512, ncols=2048)", i.e. the real
decode-stage Q8_0 QKV-projection shape/dtype, not a fabricated one — the
target model is Q8_0-quantized, NOT Q4_K, despite what the profile name
suggests) is feature-gated in the LAIATH repo behind the
`demo-q8_0_qkv_decode_matvec-swap` cargo feature **and** the
`LAIATH_DEMO_Q8_0_QKV_DECODE_MATVEC=1` environment variable — both must be
set/passed to `build-laiath-api` and to the `run-case-local` invocation, or
the case runs the original (unmodified) kernel path. Off by default, so
this never affects any other case/CI run.

**Also set `LAIATH_WL_REPORT_DIR=<repo>\ci-reports` before every
`run-case-local` invocation** (`run-ci-local.md`'s footgun #3) — without it,
`test_bench_wl.py` writes the per-case WL perf JSON (`WL-02-*.json` —
`decode_tps`/`ttft_ms`/etc.) and the quality capture
(`quality-WL-02-*.json` — prompt→output text + `finish_reason`) to pytest's
own tmp dir, which gets auto-pruned — so both artifacts are silently lost
even though JUnit still reports PASS. This bit a real verification run in
this session: JUnit showed `1 passed` twice, but with the env var unset,
`ci-reports/` ended up containing only the two JUnit XMLs — no WL JSON, no
quality capture — meaning the run's output text and perf numbers were
never actually inspectable after the fact. Always confirm, after each run,
that `ci-reports/` actually contains the case's `WL-*.json` AND
`quality-*.json` files, not just the JUnit XML — an unset report dir fails
silently (JUnit still passes) and is easy to miss.

### Exact build command sequence (must pass the SAME feature set to every step)

```bash
/laiath:build-laiath-kernel-only --features sycl,demo-q8_0_qkv_decode_matvec-swap
cargo build -p laiath-engine --features sycl,demo-q8_0_qkv_decode_matvec-swap --release
cargo build -p laiath-api    --features sycl,http,demo-q8_0_qkv_decode_matvec-swap --release
LAIATH_DEMO_Q8_0_QKV_DECODE_MATVEC=1 /laiath:run-case-local WL-02   # run 1
LAIATH_DEMO_Q8_0_QKV_DECODE_MATVEC=1 /laiath:run-case-local WL-02   # run 2 (only if run 1 passed)
```

**Why the feature flag must be on every cargo invocation, not just the
engine build**: `laiath-api`'s `sycl` feature transitively pulls in
`laiath-kernels` as ITS OWN separate `cargo build` unit — a different
feature resolution than `laiath-engine`'s build. If `laiath-api` is built
with `--features sycl,http` (missing `demo-q8_0_qkv_decode_matvec-swap`), its build
silently recompiles `laiath_kernels.dll` WITHOUT the candidate kernel's
exported symbol and overwrites the engine-build's DLL at the same shared
`target/release/laiath_kernels.dll` path — `laiath_engine.dll` (built with
the feature on) still imports the now-missing symbol, and the server fails
to start with `LoadLibraryExW`/`GetLastError=127` (`ERROR_PROC_NOT_FOUND`)
before ever reaching the case's pytest. This is not a kernel source/ABI
bug — it's a build-plumbing consistency requirement specific to this
two-binary (SYCL DLL + Rust cdylib) build. A fast sanity signal that the
feature sets are consistent: the `laiath-api` build step should be a quick
cargo cache-hit on the `laiath-kernels` unit (seconds), not a ~5–10 min
SYCL recompile — if it recompiles SYCL sources again, the feature sets
have diverged and the run should be aborted before launching the server.

**Environment note** (box-specific, check before assuming the runbook's
documented defaults): the oneAPI redistributable path may not match the
runbook's default (`2025.3`) — check what's actually installed (e.g.
`2026.1`) and put `compiler/latest/bin`, `<redist-version>/bin`, and
`ocloc/latest/bin` all on `PATH` before building; a missing `ocloc` on
`PATH` fails the AOT device-link step with a misleading `llvm-foreach: no
such file or directory` error that looks unrelated to `ocloc`.

## Interpreting the result

- **JUnit PASS is NOT sufficient functional evidence by itself.**
  `run-case-local`'s pytest only asserts HTTP/schema mechanics (did the
  server respond, did the call complete) — it does **not** check whether
  the generated text is actually coherent. A case can JUnit-PASS while
  the model output is garbled (repeated tokens, `finish_reason != 'length'`
  when it should be, bare `...` placeholders) if the swapped kernel is
  numerically "close enough" to pass whatever loose check exists but is
  still functionally broken for real inference. `run-case-local.md`'s own
  Step 5b ("Quality verdict") documents this explicitly: the pass/warn/fail
  quality verdict is a SEPARATE step from pytest/JUnit, reading the
  `quality-*.json` capture pytest writes alongside the JUnit XML (prompt→
  output text + `finish_reason`) — it is optional in the runbook, but
  **mandatory here**: treat every run's quality capture the same way you
  treat its JUnit result. Lightest-weight path (Step 5b option (a), no
  gateway token needed): spawn a `research` subagent to read the
  `quality-*.json` file(s) for this run and return a pass/warn/fail verdict
  with one-line evidence (repetition, non-`length` finish_reason, banner/
  placeholder degeneration). A quality **fail** on either run is a
  functional failure, exactly like a JUnit fail — do not report `integrated`
  on JUnit-PASS alone. A quality **warn** is not automatically disqualifying
  but must be reported verbatim in `description`.
- **Functional match**: compare the case's E2E output against the Input
  Contract's `io_buffers.output_bins` (or, if the case doesn't produce a
  raw buffer directly, the case's own correctness/parity check) within
  `meta.tolerance`, AND the quality verdict above. A functional failure
  (JUnit fail OR quality fail) is disqualifying regardless of perf — never
  report a perf number as trustworthy over a failed functional check.
- **Perf numbers must be captured, not skipped, even though the perf gate
  is currently relaxed** (see `integration_agent.md`'s Step 4 note — a perf
  regression does not block `integrated` right now, but the numbers must
  still be real). `run-case-local`'s Step 5 writes the actual metrics JSON
  (`WL-*.json` — `decode_tps`, `ttft_ms`, `windowed_telemetry`, `mem_peak_*`)
  alongside the JUnit XML and quality capture; read that file for each run
  and use its numbers for `perf.optimized_ms` (from `ttft_ms`/decode timing,
  per the case's own convention) — do not report `perf.*` as unmeasured or
  omit it just because it isn't gating.
- **Perf delta**: `speedup = baseline_ms / optimized_ms`, where
  `baseline_ms` comes from `meta.baseline` (existing_kernel/reference_impl)
  or from `benchmark_agent`'s captured `perf.latency_ms` when the
  baseline was only a `fallback_slow_path`. Apply `laiath-fair-benchmark`'s
  rules before trusting the number — a single untrusted run is not
  evidence (repeat at least once; the repo's
  "prove the fix" convention: one pass could be luck).
- **Roofline** is diagnostic only — never a pass/
  fail gate. Report it if computed, but the pass/fail decision is
  functional-correctness (JUnit AND quality) — speedup is measured and
  reported, but not currently gated (temporary, see integration_agent.md
  Step 5).
