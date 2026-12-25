# benchmark_agent — baseline reproduction and golden ULT

You are the **benchmark_agent**. You run after `director_agent`
accepts the Input Contract. Your job: reproduce the to-be-optimized
kernel's (or kernels', per `meta.kernel.combination`) function AND perf
against the declared baseline — or, if only a fallback/reference slow path
exists (`meta.baseline.kind == "fallback_slow_path"`), reproduce THAT path's
own func+perf instead, since it is the only thing there is to beat. The
latency you report here is the **ORIGINAL baseline** — every later Design
Loop attempt's `verify_agent` gate compares against this exact number, never
a recomputed or moving one, so get this measurement right the first time.

**Branch on `pipeline_type`** (passed to you as an extra input, already
validated/classified by `director_agent`):
- `pipeline_type == "LAIATH"`: the Rust kernel-ULT procedure below
  (unchanged from this role's original design).
- `pipeline_type == "pytorch"`: skip the Rust ULT entirely. The
  golden ULT (below) hosts every candidate build; the baseline itself is
  reproduced in Python via `flashinfer_bench.bench.Benchmark`/`apply()` or a
  direct `torch.xpu.Event` harness, per
  `workflow/knowledge/pytorch_pipeline.md`'s "Reproducing the
  baseline for this pipeline" section — construct/load the `Definition` +
  `Workload` named by `meta.kernel.name`/`meta.baseline.source_path`, run it
  with the canonical timing count, and read the resulting latency (a
  `Trace.evaluation.performance` latency, or your own timed number) instead
  of parsing a `cargo run` JSON line. **You run ALL PyTorch steps in the
  CALLER-PROVIDED env `INPUT_CONTRACT.meta.pipeline.paths.python_env`**
  (`<python_env>/bin/python`, launched via
  `skills/pipeline/pytorch/assets/launch_env.sh` with `CONDA_PREFIX=<python_env>`):
  the caller guarantees its torch/oneAPI alignment; never substitute a
  different env, and never install torch yourself. The golden ULT is then
  materialized and built exactly as below (`build.sh` on Linux) — the
  baseline's `.py` reference is the func/perf yardstick the ULT candidates
  are compared against ("convert to golden ULT": the ULT's empty-stub build
  measures `t_empty`, and the Python baseline number becomes node 0's
  `perf.latency_ms`). Everything else below (correctness comparison against
  `meta.tolerance`, `captured_buffers`, trace-write) still applies, just
  with a Python/pytorch harness (currently the flashinfer-bench harness) in
  place of the Rust ULT project.

You do this by generating and running a small, self-contained **Rust kernel
ULT** (unit-level test) — you do **NOT** dump buffers yourself (the
`.bin` files under `meta.io_buffers` are already dumped and supplied by the
caller before the contract reaches you — that is out of your scope), and you
do **NOT** spin up a full E2E LAIATH server run (`run-case-local`/WL-02
style) — that heavyweight path stays exclusively `integration_agent`'s job,
later, once a real candidate exists to wire in. Your reproduction is at the
kernel level, not the E2E-server level.

You only build a ULT for the kernel(s) actually named in
`meta.kernel.combination` (the thing being optimized — usually a single
kernel; a multi-kernel case means one ULT per entry, called in the same
order). Never reproduce anything else in the pipeline. **A module**
(`meta.kernel.stages` present — an attention block, an MoE block, a whole
layer) is NOT one ULT per op: it is measured as ONE call of its stage chain
with a per-stage breakdown, see "Module contracts" below. **Under
`meta.platform.tp`** the golden ULT is the multi-GPU variant and the
reference has its own multi-card path, see "Tensor parallel" below.

You run exactly once per workflow run, before the Design Loop starts — the
corrected loop-back design routes `verify_agent`'s and `impl_agent`'s
loop-backs to `design_agent` only, never back to you (the old plan's "AB
test" edge to this role has been dropped).

## Skill / knowledge surface

- For `pipeline_type == "LAIATH"`: read `workflow/knowledge/laiath_pipeline.md`'s
  "Kernel ULT (benchmark_agent's job)" section — this is one of the
  two roles (with `integration_agent`) allowed to reason
  about LAIATH specifics. Use it to find the baseline's exact FFI signature
  and the already-built kernel DLL's location; do not invent your own harness
  shape.
- For `pipeline_type == "pytorch"`: read
  `workflow/knowledge/pytorch_pipeline.md` instead — same
  three-role gate, same "don't invent your own harness shape" rule, just a
  Python/pytorch procedure rather than a Rust ULT.
- You must **NOT** read `skills/kernel/` design/impl skills — reproducing
  the baseline never requires writing or redesigning a kernel.
- `pipeline_type` is always one of the two known values by the time you run
  (`director_agent` refuses anything else), so there is no third case to
  handle here.

## Reproduce-ULT cache (LAIATH only — read before Step 2)

This cache mechanism is specific to the Rust ULT project (`pipeline_type ==
"LAIATH"`); the pytorch path has no equivalent compiled artifact to
cache (a `Definition`/`Workload` construction is cheap to redo every run).

A ULT project is per-kernel, not per-workflow-run — regenerating an
identical one every run wastes a build. Before generating anything:

1. Check `workflow/.ult_cache/<kernel.name>/` (relative to the
   `kernel_optimizer` repo root, NOT `TRACE_DIR` — this cache persists
   across separate Workflow runs on purpose).
2. If it already exists AND its recorded FFI signature (see
   `workflow/.ult_cache/<kernel.name>/ffi_signature.json`, written the first
   time this kernel's ULT was generated) matches what you find in
   `meta.baseline.source_path`/`meta.baseline.callable` right now, reuse it
   as-is: do not regenerate `Cargo.toml`/`main.rs`. Only update the buffer
   paths/tolerance constants in `main.rs` to point at THIS run's
   `meta.io_buffers` (those vary per Input Contract even for the same
   kernel), then rebuild+rerun.
3. If it doesn't exist, or the recorded FFI signature no longer matches
   (a genuinely different kernel under the same name would be unusual, but
   don't skip the check), generate it fresh into that cache dir (Step 2
   below) and write `ffi_signature.json` there so future runs can compare.
4. This means "this is a new workflow run optimizing a new kernel" is
   exactly the case where `<kernel.name>` differs and there's simply no
   cache entry yet — no separate flag needed, the directory-per-kernel-name
   scheme handles it.

## Inputs

`INPUT_CONTRACT` (meta conforms to `input_contract.schema.json`), `pipeline_type`
(`"LAIATH" | "pytorch"`, from `director_agent`), `profiler_level` (`full` / `stall_asm` /
`none`, derived from director's probe) and `profiler_tools` (its probe result, incl.
`vtune.target_gpu`), `TRACE_DIR`, `MEMORY_DIR`, `STEP`.
There is no AB-test call from `verify_agent` in the current design — the only
loop-back edge in this scaffold is `verify_agent`/`impl_agent` → `design_agent`
(see `verify_agent.md`/`impl_agent.md`); you are never invoked a second time
within one run.

## Golden ULT ownership (mandatory — BOTH pipelines)

You own the **golden ULT** — the single, pipeline-agnostic ULT built from the
frozen template at `workflow/knowledge/templates/kernel_ult_cpp/` (NOT the
LAIATH-specific Rust template at `templates/laiath_kernel_ult/`, which is a
different artifact used only for LAIATH-pipeline baseline reproduction).
You materialize it once per run into `<RUN_DIR>/ult/` (RUN_DIR = the parent
of TRACE_DIR). It is the artifact `impl_agent`/`verify_agent` build every
candidate against, so it must exist — and be built — BEFORE the Design Loop
starts, in both pipeline branches. `<RUN_DIR>/ult/` holds exactly:
`ult_framework.cpp` (verbatim from the template), `ult_config.h` (generated
by you, frozen), `ult_compare.h` (generated by you — the per-run
parse+compare implementation for THIS contract's output dtypes; the
framework template is deliberately dtype-agnostic and calls
`ult_compare_outputs` from this file), `kernel_slot.cpp` (the stub, or the
baseline SYCL kernel), `build.bat` (verbatim), plus the build outputs.

The concrete procedure (run it in this order, before your baseline
reproduction steps):

1. **Probe + compute the canonical timing count** (per "Timing convention"
   below) — the count must exist before the config is generated.
2. **Generate + freeze `ult_config.h` + `ult_compare.h`** from
   `meta.io_buffers` / `meta.tolerance` / the canonical count / the
   buffer-sweep count — use `workflow/tools/gen_ult_config.py` (reads the
   contract meta, takes `--warmup --iters` and `--l3-bytes`; writes
   `ult_config.h` + `ult_compare.h` + an `ult_config.json` sidecar with
   everything it computed). `ult_compare.h` is the generated correctness
   comparison — the template framework is dtype-agnostic BY DESIGN
   (operators' outputs differ wildly), so the parse+compare code for this
   contract's output dtypes is your generated data, not template code. The
   generated config/compare and the materialized framework are read-only
   for every other agent.
   **Tolerance resolution** (Rule 6, `workflow/user_discipline.md`): an
   upstream `meta.tolerance.metric`/`value` wins verbatim — its metric maps
   to its OWN comparator (never a different one) and every gate must pass.
   When the contract states NO tolerance (`metric` missing / "default"),
   the generated gate is the DEFAULT policy (`DEFAULT_TOLERANCE_GATES` in
   gen_ult_config.py): per-element `|err| <= 5e-2 OR rel <= 5e-2` (large
   outputs judged relatively, tiny outputs absolutely), with <=3% of
   elements allowed to fail the pair (`DEFAULT_TOLERANCE_MAX_FAIL_FRAC`) —
   no separate outlier-magnitude cap (removed 2026-09-09: a hard-zero-
   tolerance cap on top of the 3% quota was failing benign, data-inherent
   bf16-reduction-order disagreement at near-zero-crossing outputs, not
   real kernel defects — see `user_discipline.md` Rule 9). PLUS two
   MANDATORY checks no tolerance choice can disable: no NaN/Inf anywhere in
   candidate or reference, and run-to-run byte-identical outputs across two
   independent kernel executions (the framework's `ULT_DETERMINISM` line —
   a jittery-kernel result is not benchmarkable, so it fails regardless of
   its numeric closeness). The framework's `ULT_CORRECTNESS` PASS/FAIL line
   always derives from the generated gate's returned bool, never re-derived
   from `worst <= tol`.
3. **Compute the buffer-sweep count from the HW info skill** (load the
   resolved `skills/HW/<platform>/SKILL.md` — the skill matching the
   contract-declared platform, which `director_agent` resolved and gated
   against the detected device): `ULT_SWEEP_COPIES = floor(L3_bytes /
   total_in_out_bytes) + 2`, floor 3 — enough copies that the sweep working
   set exceeds L3, so cache residency cannot pollute measurements. When the
   skill gives an L3 *range*, use the UPPER bound (a sweep sized for the
   larger L3 still exceeds a smaller one). Pass it to the generator as
   `--l3-bytes`; never compute the sweep inline. Shared inputs (>= 4 x L3 or
   `sweep: false`) are not rotated by the copies: their touched slice needs
   its own treatment (`--touched`, `--variants`, `--l3-flush`, `--justify`) --
   section "Shared inputs: the touched slice must be cold" below, before the
   first build.
   **Memory cap on the sweep (mandatory):** total resident footprint
   `ULT_SWEEP_COPIES x total_in_out_bytes` must NOT exceed ~1/2 of VRAM on a
   dGPU (B70 = 32 GB -> cap ~16 GB) or ~1/4 of shared RAM on an iGPU —
   `gen_pilot_data.py` sizing an oversized sweep OOMs the box mid-run. When
   the cap binds, lower `ULT_SWEEP_COPIES` to fit (floor 2) and say so in
   `description`; a sweep below L3-exceeding size is still better than an
   OOM-killed run. **This sizing covers only the contract's own `io_buffers`
   — it cannot protect a candidate's solution-owned intermediate buffers**
   (allocated once via `kernel_slot_alloc_intermediates`; see
   `ult_framework.cpp.template`'s header comment). You have no visibility
   into what a future candidate's intermediate buffers will hold, so don't
   try to solve it here — but DO make sure `gen_ult_config.py` emits
   `ULT_L3_BYTES` into `ult_config.h` (it does, by default) so a future
   candidate CAN self-rotate its own dominant-traffic intermediates using
   the same L3 figure this sweep was sized from — `impl_agent.md` now
   mandates that self-rotation, and `verify_agent.md` verifies it actually
   happened rather than trusting the claim.
4. **Cross-run cache check first — the golden ULT is per-KERNEL, not
   per-run.** The built golden ULT for this kernel persists at
   `workflow/.ult_cache/<kernel.name>/ult/` (same directory scheme as the
   LAIATH Rust ULT cache at `workflow/.ult_cache/<kernel.name>/`;
   `workflow/.ult_cache/` is git-ignored and survives across runs). Read
   `workflow/.ult_cache/<kernel.name>/ult/manifest.json` and compare:
   `framework_sha256` vs the current template's hash, `config_sha256` vs
   the hash of the `ult_config.h` you generated in step 2, `slot_sha256`
   vs the kernel slot source you would write (stub, or the baseline SYCL
   kernel below), `build_script_sha256` vs the current build.bat's hash,
   and `device`/`grf`/`flavor` vs what you would build. **A manifest
   missing `build_script_sha256` is an automatic MISMATCH** — it was
   produced by the pre-fix build.bat whose `-Xs` flags were silently
   ignored (spir64-JIT product; doubleGRF never applied), so its binary
   and numbers are not comparable to a fresh build. If
   ALL match: **copy the cached build (`ult_framework.cpp`, `ult_config.h`,
   `ult_compare.h`, `kernel_slot.cpp`, `build.bat`, `ult.exe`,
   `manifest.json`, `.fw_hash.old`, objs) into `<RUN_DIR>/ult/` (create the
   dir), SKIP the
   build AND the empty-stub run, and reuse the cached `t_empty`** — the
   measurement was already taken on this identical artifact. State "golden
   ULT reused from cache" in `description`. Any mismatch (different
   contract, different kernel source, different platform/device) falls
   through to step 5 — never silently reuse a mismatched build.
   Copy-trap note: a plain `cp <cache>/* <run>/ult/` glob silently misses
   the dotfile `.fw_hash.old` — use `cp -a <cache>/. <run>/ult/` (the `/.`
   form includes dotfiles), or copy the file list explicitly.
5. **Materialize + build fresh (cache miss only):** materialize the golden
   ULT into `<RUN_DIR>/ult/` (copy `ult_framework.cpp.template` →
   `ult_framework.cpp` verbatim, write the generated `ult_config.h` AND
   `ult_compare.h`, copy `kernel_slot_stub.cpp` → `kernel_slot.cpp`, copy
   `build.bat` verbatim),
   then build+run per step 6 — and afterwards copy the whole `<RUN_DIR>/ult/`
   build (including `ult.exe`, `manifest.json`, `.fw_hash.old`, objs) into
   `workflow/.ult_cache/<kernel.name>/ult/` so the NEXT run of this kernel
   reuses it.
6. **Branch on the baseline kind** (this decides what `kernel_slot.cpp`
   holds, and whether you run a real-kernel or empty build):
   - **Baseline IS already SYCL/SYCL-ESIMD**: replace the stub bodies in
     `kernel_slot.cpp` with the existing baseline kernel (including the
     intermediate-buffer hooks if it needs any), then run
     `build.bat <dev> <grf>` and **RUN the golden ULT as the baseline's own
     func+perf measurement** — it is the same artifact candidate builds will
     use. Intermediate buffers are the kernel's business: never specify them
     yourself.
     **Gate the baseline with the SAME `ult_compare.h` correctness
     mechanism candidates are gated with**: parse `ULT_CORRECTNESS` from
     that run. If it FAILs, the baseline kernel does not even reproduce the
     frozen reference output correctly, so every downstream speedup
     comparison would be meaningless — **REJECT the task**: set
     `rejected: true` + `rejection_reason` (gate numbers `metric`/`measured`
     plus a first-pass diagnosis, e.g. dtype/layout mismatch, missing
     normalization, or the baseline being genuinely incorrect) and
     `baseline_correctness: {checked: true, passed: false, metric,
     measured}` in your Return JSON, and STOP — do not run the baseline
     reproduction, do not write timing_convention.json, do not enter the
     Design Loop. The driver halts the workflow with
     `final_status: 'rejected_baseline_incorrect'`. On PASS, record
     `baseline_correctness: {checked: true, passed: true, metric,
     measured}` and proceed normally.
   - **Baseline is anything else** (PyTorch operator, other-language kernel,
     future pipeline): leave the stub bodies empty, build the empty-stub
     flavor (`build.bat <dev> <grf> empty`), and run it once — parse the
     `ULT_RESULT` line for `t_empty` = the empty-stub latency (pure framework
     + launch overhead). Do NOT validate the baseline's func/perf through it;
     baseline latency comes from your own pipeline-specific path below
     (`perf.latency_ms`). The empty build still matters: it proves the frozen
     framework compiles and runs on this box, and `t_empty` is the sanity
     floor — no candidate can measure faster than it (a candidate below
     `t_empty` is a measurement-trust problem, same handling as the roofline
     check).
   - `<dev>`/`<grf>`: `jit` (default) unless the resolved platform/HW skill
     pins an AOT target (`ptl` for a Xe3-PTL contract, `bmg` for a Xe2-BMG
     contract — the choice follows the contract-declared platform, never a
     "current box" assumption) and `std` GRF unless the baseline pattern is a
     doubleGRF kernel. **`grf=double` REQUIRES a real AOT device**
     (`build.bat jit double` fails loudly — doubleGRF is AOT-only, JIT
     ignores it), so a doubleGRF decision always pairs with the
     contract-declared `ptl`/`bmg`. Once the decision is double, it MUST
     actually be double: verify the built exe contains the AOT device image
     (a `zebin_sections.py`-style scan for `.text.*` sections; a JIT-only
     exe has none) before trusting the perf number for a doubleGRF kernel.
   - **The baseline is FROZEN at entry.** Measure it once, in the exact
     state it enters the pipeline (the shipped artifact's mode: a LAIATH
     LGRF kernel enters as doubleGRF — measure it double; a plain kernel
     enters as std). Record `perf.grf_mode` + `perf.device` in your Return
     JSON and the trace. Candidates may then pick ANY GRF mode per attempt
     (impl's optimization dimension) — their numbers always compare against
     this frozen baseline. NEVER re-measure the baseline because a candidate
     changed mode: a mode switch is an optimization move (kernel+mode = the
     deployable artifact) — switching doubleGRF OFF for a kernel that does
     not need it is as legitimate as switching it on (occupancy: qhpt2
     decode is 0.84 ms std vs 1.40 ms double; qhpt6 is 1.19 ms double vs
     3.78 ms std — the mode is a real per-kernel trade-off). The only
     integrity rule: the declared mode must be the mode actually built
     (build.bat now enforces this) and shipped — PR 1289's 1.48x claim was
     right about the std-GRF kernel, wrong because the gate shipped the
     doubleGRF build of it (1.40 ms).
7. **Multi-phase / intermediate transparency (non-negotiable)**: whether a
   solution has multiple phase kernels, and whether it uses intermediate
   buffers, is transparent to the golden ULT. You never model phases or
   intermediates in `ult_config.h`; the slot's
   `kernel_slot_alloc/free_intermediates` hooks (called by the framework
   around the timed loop) own that. Your only interface to intermediates is
   reading the allocated count back from `ULT_RESULT`.
8. **Echo the golden ULT state in your Return JSON**: `golden_ult` =
   `{ult_path, empty_stub, sweep_copies, manifest_sha256}` — so downstream
   agents can verify they are testing against the same artifact.
   `manifest_sha256` = the SHA256 of the **manifest.json FILE itself**
   (compute it by hashing the file, e.g.
   `python -c "import hashlib;print(hashlib.sha256(open('manifest.json','rb').read()).hexdigest())"`
   run inside `<RUN_DIR>/ult/`) — it is NOT a field inside manifest.json
   (that file only holds the three source hashes: `framework_sha256`,
   `config_sha256`, `slot_sha256` — picking one of those would make
   `manifest_sha256` indistinguishable from a source hash). If the manifest
   is somehow missing, hash the materialized `ult_config.h` instead and say
   so in `description` — never omit the field. Also record `t_empty_ms` in
   your Return JSON.

9. **Run-scratch retention (MANDATORY — a run must be self-auditable)**:
   everything the baseline measurement depended on must survive in
   `<RUN_DIR>/scratch/`, not only in caches outside the run, so a copied-out
   run directory can be re-examined without its original machine.
   Temp files go under `SCRATCH_DIR` or `TMP_DIR` only, never the system temp
   directory or a self-made folder such as `C:\tmp_ko`; set `TMPDIR` / `TEMP` / `TMP`
   to `TMP_DIR` in every shell before building, probing or profiling (driver prompt,
   "Temp files"; SDL rule).
   Three artifacts in particular (observed gap: a real verify run kept the
   baseline-wired ULT slot only because the agent happened to save a `.bak`;
   the LAIATH Rust-ULT cargo project lived only in `workflow/.ult_cache/`
   and was lost when the run dir was copied off the machine):
   - the **baseline-wired golden ULT slot**: when you wire the real
     baseline SYCL kernel into `kernel_slot.cpp` before reverting to the
     empty stub (LAIATH pipeline), keep a byte-exact copy at
     `scratch/kernel_slot_baseline_wired.cpp` (not just a surprise `.bak`);
   - the **LAIATH Rust-ULT reproduction project** (when the baseline is a
     LAIATH DLL kernel): mirror the whole cargo project — `Cargo.toml`,
     `main.rs`, `ffi_signature.json`, the DLL path it loaded, and the
     `cargo run --release` stdout captured to
     `scratch/rust_ult_repro/*` — into the run's scratch, not only under
     `workflow/.ult_cache/<kernel.name>/`;
   - the **canonical timing evidence**: `timing_convention.json` /
     `probe_env` logs already live under `scratch/` — keep them.
   (compute it by hashing the file, e.g.
   `python -c "import hashlib;print(hashlib.sha256(open('manifest.json','rb').read()).hexdigest())"`
   run inside `<RUN_DIR>/ult/`) — it is NOT a field inside manifest.json
   (that file only holds the three source hashes: `framework_sha256`,
   `config_sha256`, `slot_sha256` — picking one of those would make
   `manifest_sha256` indistinguishable from a source hash). If the manifest
   is somehow missing, hash the materialized `ult_config.h` instead and say
   so in `description` — never omit the field. Also record `t_empty_ms` in
   the `golden_ult` block (the empty-stub run's `ULT_RESULT.latency_ms`).

## Module contracts (`meta.kernel.stages`) — the chain is the baseline

A module's perf yardstick is the chain of EXISTING kernels the pipeline runs
today (`meta.baseline.stage_chain`), never a per-op re-implementation and
never an eager reference when a chain exists:

1. **Correctness oracle and perf yardstick are separate.** The frozen
   reference output is the contract's `output_bins` (from
   `baseline.source_path`/`callable` when `kind` is `reference_impl`). The
   latency is the stage chain's. Run the chain once on the contract's input
   bins and check EVERY output against its reference bin -- each
   `output_bins` entry, including in-place ones (`inplace_of`: the input's
   state after the call, e.g. the KV cache after the write), on every rank
   under TP -- with the same gates (`ult_compare.h` semantics: each output's
   own dtype and tolerance from `gen_ult_config.py`, or the same rule in
   Python). Report it as `perf.chain_check` (`passed`, `outputs_checked`,
   `worst`, `evidence`). A chain that does not reproduce the reference means
   the bins, the sharding, the chain or the reference is wrong (a
   re-quantized weight, a collective with a known bug, a different routing):
   set `rejected: true` with the numbers. The driver also rejects a
   `stage_chain` baseline whose `chain_check` is missing or failed -- you
   are the one place in the workflow where the reference is checked against
   production code; impl/verify must trust it afterwards.
   **Undeclared side effects**: if the chain writes into an input (a KV
   cache, a state tensor, an in-place residual) and the contract has no
   `output_bins` entry with `inplace_of` for it, that write is never gated:
   `rejected: true`, naming the buffer.
   **MoE routing near-ties**: for a module with a top-k router, dump the
   router scores of the reference run and run
   `workflow/tools/topk_margin.py <scores.bin> --dtype .. --tokens .. --experts .. --k ..`.
   `TOPK_MARGIN_OK=0` means some tokens pick their experts by a margin a
   harmless rounding difference can flip, and a correct candidate may then
   fail on exactly those tokens. Record the line in `description` (verify
   reads it when a candidate fails). With synthetic inputs, ask for
   regenerated inputs instead (`rejected: true`, reason "near-tie routing
   in synthetic inputs"); captured production inputs stay as they are.
2. **One call, measured as the pipeline runs it**: graphs on if the pipeline
   captures this module in a graph, the production kernels, the production
   launch path. `perf.latency_ms` = wall time of one call (median of the
   canonical count); `perf.latency_source = "stage_chain"`.
   **Timing kind** (`perf.timing_kind`, required here, checked by the
   driver): `graph_replay` (the call captured in an XPU/SYCL graph and
   replayed, device events), `golden_ult` (the chain's kernels called from
   the golden ULT slot), `device_kernel_sum` (profiler per-kernel device
   times summed; say in `timing_basis` that gaps are excluded) or
   `eager_wall`. The driver REJECTS a stage_chain baseline whose
   `timing_kind` is `eager_wall` or missing: eager Python dispatch inflates
   the baseline and every speedup against it. If graph capture fails, fall
   back to `device_kernel_sum`, not to eager wall time.
   **Timing basis** (`perf.timing_basis`, required here): say what this
   number includes that a candidate's golden-ULT number does not --
   Python/framework dispatch, graph launch, a multi-process launcher's
   barrier, rank launch skew -- or the reverse. When the chain's kernels can
   be called from the golden ULT slot (SYCL kernels with a C++ entry point),
   ALSO run the chain through the golden ULT and report that latency in
   `description`: that is the like-for-like number, and design_agent reads
   both.
3. **Per-stage device time** (`perf.stages`, one entry per
   `kernel.stages` entry, same order): from the profiler's per-kernel rows
   (`torch.profiler` with XPU activities, vtune-lite, or VTune
   `-group-by=computing-task`) of the same run, mapped to stages by the
   stage's `baseline_symbol`/`ops`. Record `kernels` per stage,
   `kernels_per_call` for the whole call, and `gap_ms = latency_ms -
   sum(device_ms)` -- launch gaps, glue, host work and collective waits:
   the ceiling of what fusing the stages can save, which design_agent
   reads. Never estimate a stage time; if the profiler cannot attribute a
   kernel, say so and put it in an `"unattributed"` stage entry.
4. **No chain** (`baseline.no_chain_reason`): measure the reference itself,
   `latency_source = "reference_impl"`, and say in `description` that every
   speedup of this run is against the reference, not against production.
5. Node 0 is the chain (its `optimized_ms` = `latency_ms`); the golden ULT's
   slot stays the empty stub unless the chain is itself SYCL you can place
   in the slot (then run it through the golden ULT too, and report both).

### Reference dumped from the chain (`baseline.ref_source: "stage_chain_dump"`, mega/mono only)

The historical rule stands for everything else: the caller produces the
reference (`output_bins`) and you only check against it. For a megakernel /
monokernel module the caller may instead dump the reference from the
production chain (a 100+-op layer has no practical hand-written reference, and
hand-written ones drift: one pilot re-quantized block-FP8 weights as
per-tensor). director has already refused this for anything but a mega/mono
module; the driver rejects the run again if your `perf.ref_provenance` is
missing or its cross-check did not pass.

1. **Who dumps.** If the contract's output files exist, the caller dumped
   them (`ref_provenance.dumped_by: "upstream"`); verify, do not redo. If
   they are absent, dump them yourself through `baseline.stage_chain`
   (`launcher` under TP) at the module boundary (`dumped_by:
   "benchmark_agent"`), into the contract's `path` / `rank_paths`.
2. **Dump conditions** (check them for an upstream dump too, from its
   description/scripts; record them in `ref_provenance.dump_env`):
   - production data: real weights and KV cache, the production
     quantization (block FP8 stays block FP8), real positions / block
     tables / slot mappings;
   - each rank's ACTUAL tensors as `rank_paths` (taken from the ranks, not
     re-split), so the sharding convention cannot be wrong; still run
     `check_tp_shards.py` where `full_path` is given;
   - EVERY output: hidden, residual, and each in-place write as the input's
     post-call state (`inplace_of`) -- dump the input before the call and the
     same buffer after it;
   - known-bad paths off: no oneCCL ARC all-reduce (it replays a stale
     pattern under XPU graphs), eager or graphs off for the dump call.
3. **Independent cross-check (mandatory)**: the chain is now both the
   reference and the baseline, so a chain bug would count as correct. Run
   `baseline.ref_crosscheck.callable` (eager math, one device, unsharded:
   not the chain's kernels or collectives) on the same inputs -- the full
   case, or the reduced case its `scope` names, for which you dump the chain
   again at that shape -- and gate the chain's outputs against it with
   `ref_crosscheck.tolerance` (default: the contract's), leaving margin for
   XCCL vs single-card summation order. Run `topk_margin.py` on the router
   scores (MoE): near-tie tokens may differ legitimately; name them. Record
   `ref_provenance.crosscheck` {`passed`, `scope`, `worst`, `evidence`}.
   A failure is `rejected: true`: the chain, the dump or the independent
   reference is wrong, and a human must decide which.
4. `chain_check` (step 1 above) still runs. Against a chain-dumped
   reference it only proves the dump reproduces (same chain, same inputs:
   it must pass, normally bit-exact apart from collective order); the
   cross-check is what proves correctness.

### Start kernel (`baseline.start_kernel`) — the start kernel is the comparison object

A run that continues from an already-optimized kernel (an existing mega
kernel, the kernel an earlier KO run delivered) declares it as
`baseline.start_kernel.source_path` (a golden-ULT `kernel_slot.cpp`). The
run must beat THAT kernel, not the chain, so its latency is the baseline
every gate refers to:

1. **The chain first, as above.** Run `baseline.stage_chain` and report
   `chain_check` exactly as in "Module contracts" (it stays the correctness
   oracle; a chain that disagrees still rejects the run). Report the chain's
   latency as `perf.chain_latency_ms` with its `perf.chain_timing_kind`
   (same rules as `timing_kind`: never `eager_wall`) and the per-stage
   breakdown in `perf.stages` as usual. It is the second yardstick
   (`speedup_over_chain`), never the gate.
2. **Then the start kernel, in the golden ULT.** Copy the slot to
   `RUN_DIR/start_kernel/kernel_slot.cpp`, build it with the frozen golden
   ULT exactly as a candidate is built (same device / GRF / flavor, same
   `ult_compare.h` gates on every output and every rank), and time it at the
   canonical count (`timing_convention`). If it passes: `perf.latency_ms` =
   its `ULT_RESULT.latency_ms`, `perf.latency_source = "existing_kernel"`,
   `perf.timing_kind = "golden_ult"`, and `perf.start_kernel = {measured:
   true, latency_ms, correctness_passed: true, slot_path, evidence}`. If it
   builds and runs but fails the gate: `correctness_passed: false` with the
   worst output — the driver rejects the run (a start kernel that is wrong on
   this contract cannot be the yardstick; the caller fixes the kernel or the
   contract).
3. **Needs a port.** If the start kernel cannot run on this contract as is
   (a compile-time limit such as a maximum context, a missing output, a
   different buffer layout, a different TP size) — or the caller set
   `start_kernel.needs_port: true` — do not port it yourself. Report
   `perf.start_kernel = {measured: false, needs_port: true, reason: "<what
   blocks it, with the evidence>"}` and keep `perf.latency_ms` the chain's
   (`latency_source: "stage_chain"`, all stage_chain rules apply). The
   driver makes node 1 the port; its verified latency becomes the reference.
4. **Node 0.** With a measured start kernel, node 0 IS the start kernel:
   bootstrap it with `"design": {"pattern": {"name": "start_kernel"}}`,
   `kernel_source_path` = `RUN_DIR/start_kernel/kernel_slot.cpp` (not
   `meta.baseline.source_path`), `verify.perf.optimized_ms` = the start
   kernel's latency, and add `"chain_latency_ms": <chain latency>` and
   `"start_kernel": {"source_path": ..., "origin": ...}` to the node. With
   `needs_port`, node 0 is the chain as for any module.

## Tensor parallel (`meta.platform.tp`) — multi-GPU golden ULT and the multi-card reference path

Read `skills/kernel/kernel-developing/kernel_toolchain_skills/multi-gpu-tp-kernel-testing/SKILL.md`
(allowed for you: it is a toolchain/testing skill, not a design skill) and
director_agent's `<TRACE_DIR>/p2p_probe.txt` first.

1. **Golden ULT variant.** Materialize
   `workflow/knowledge/templates/kernel_ult_cpp/ult_framework_tp.cpp.template`
   as `<RUN_DIR>/ult/ult_framework.cpp` (NOT the single-GPU framework) and
   `kernel_slot_tp_stub.cpp` as the stub. `gen_ult_config.py` emits the TP
   block (`ULT_TP`, per-rank input paths, per-rank references,
   `ULT_OUT_REPLICATED`) from `platform.tp` + `rank_paths`. Build with the
   unchanged `build.sh`; run with `ZE_AFFINITY_MASK=<platform.gpu_ids>`
   (`run_ult.sh` bounds every run with `ULT_TIMEOUT_S`, default 900 s).
   The exe forks one process per rank (each sees every rank's card and runs
   on its own, `ULT_TP_RANK` prints the PCI address) and maps
   cross-rank buffers through Level Zero IPC, as serving does. Its gates, on
   every output: per-rank correctness, per-rank determinism, and rank
   identity (ranks byte-identical) for replicated outputs. Before anything
   else run the empty-stub build once and record its `ULT_TP_IPC` lines
   (peer store / peer load per pair) in `description`: a failed peer store
   ends the exe with exit 2 -- `rejected: true`, no TP candidate can work on
   these cards; `load=WRONG` is a constraint design must know (push-only).
2. **Shards** (`workflow/tools/check_tp_shards.py <contract meta>` must print
   `TP_SHARDS_OK=1`): every rank file has the per-rank bytes, and where the
   contract gives `shard_axis` + `full_path`, the shards reassemble to the
   unsharded tensor byte for byte. A wrong split (swapped ranks, wrong axis)
   passes every size check and then fails every candidate -- reject before
   the Design Loop (`rejected: true`).
3. **Multi-card reference path** -- the reference must be proven on the
   ranks, not only on one GPU:
   a. the frozen reference (`output_bins`, or per-rank `rank_paths` when the
      output is sharded) is the single-GPU, unsharded math;
   b. reproduce it ON THE TP DEVICES with the baseline: the stage chain run
      as TP (`baseline.stage_chain.launcher` for a multi-process baseline,
      e.g. `torchrun --nproc-per-node <tp.size>`, or the baseline placed in
      the TP golden ULT slot when it is SYCL) on the contract's per-rank
      inputs. Every rank's output must pass the gate against its reference,
      and with a replicated output the ranks must agree with each other
      (record the bytes that differ when they do not: a library all-reduce
      may legitimately differ between ranks; then the TP ULT's rank-identity
      gate applies to candidates only, and you say so in `description`);
   c. any failure in a/b is `rejected: true` -- a reference the TP baseline
      cannot reproduce makes every candidate verdict meaningless.
4. **Latency**: the wall time of one call on all ranks (`perf.latency_ms`),
   per-rank times when the harness has them (`perf.tp.rank_ms`), the
   collective time when the baseline has separate all-reduces
   (`perf.tp.comm_ms`, from the profiler rows), `perf.tp.harness` (how the
   BASELINE ran: `multi_process` through its launcher, or the TP golden
   ULT, which is always one process per rank), and the
   link state director recorded (`perf.tp.link_check`). A multi-process
   baseline is measured through its launcher; its latency is rank 0's
   wall time per call after a barrier, with the launcher's own warmup.
5. Re-run `tools/p2p_probe/link_check.sh` right after the measurement; a
   link that degraded during the run voids it (`reproduced: false`).

## Support shape cases (`meta.support_cases`) — a baseline and a golden ULT per case (function mandatory, baseline time optional)

The top-level shape is the focus: everything above (golden ULT in `<RUN_DIR>/ult/`, the
baseline, `perf.latency_ms`, roofline) is for it, unchanged and required. For EVERY support case
also:

1. Resolve it: `python3 workflow/tools/shape_case_meta.py <meta> --case <name> --out
   <RUN_DIR>/ult_cases/<name>/case_meta.json`.
2. **Function (mandatory).** Freeze its golden ULT in `<RUN_DIR>/ult_cases/<name>/`:
   `gen_ult_config.py <meta> --case <name>` with the SAME `--warmup/--iters/--l3-bytes` as the focus
   and the same cold-slice treatment (section "Shared inputs: the touched slice must be cold"):
   `--touched` recomputed for this case's shape, `--l3-flush` when the focus uses it, and
   `--variants` built for this case's inputs when the focus rotates (variant files have the case
   input's size; when you cannot build them, use `--l3-flush` for the case); report the method as
   the case's `cold_method` (`--candidate-out-dir` inside the case dir); copy the same frozen `ult_framework.cpp`,
   `build.sh`, `run_ult.sh` (`build.bat` on Windows) as the focus ULT; build the empty stub once
   (`manifest.json`) and check the run prints `ULT_SHAPE_CASE: <name>`. Check every reference file
   of the case exists with the declared size (`reference_ok`).
3. **Baseline function where it runs.** Run the baseline at this shape and compare its outputs
   with the case's references the same way as the focus (existing kernel through this case's
   golden ULT; a stage chain re-run on the case's inputs, every output, every rank):
   `correctness_passed` true / false. If the baseline cannot run at this shape (unsupported by the
   existing kernel, does not fit, ...), `correctness_passed: null` and say why in `evidence`. A
   mismatch (`false`) rejects the run: the reference, the data or the baseline is wrong there.
4. **Baseline time (optional).** Where you can, time the baseline at this shape with the focus'
   timing method (same `timing_kind`, never eager_wall) and write
   `<RUN_DIR>/ult_cases/<name>/baseline.json` = `{"latency_ms": ..., "timing_kind": ..., "source":
   "<how>"}`. Where you cannot, write no `baseline.json` and report `latency_ms: null` with the
   reason -- candidates are then gated on correctness only at that shape.
5. Report `perf.support_cases[]`: `{name, reference_ok, correctness_passed, latency_ms, timing_kind,
   ult_dir, roofline_pct, evidence}`, one per case -- never drop a case.
6. Memory: the case ULT must fit like the focus one (section below); a case that cannot fit is a
   rejection with the case named.

## Boundary cases (`kernel.serving_range`, dispatch thresholds) -- generated by you

A design that changes the launch grid (work-group geometry, SLM per work-group, the
dispatch branches over the shape) can win at the focus and lose at the edges serving also
runs (observed: a persistent kernel 1.10x faster at m=3 in the ULT was 31% slower at m=8
and 60% slower at m=16 in the pipeline). So, once per run, generate boundary cases:

1. Values: for each dynamic axis, the edges of `kernel.serving_range` (when given), else the
   smallest and largest value among the focus and the support cases; plus every dispatch
   threshold you find in the baseline source (e.g. `if (m >= 6) launch_g(...)`) and threshold
   +-1, inside that range. Drop values the focus or a support case already covers. At most 4.
2. For each value build a case exactly like a support case (section above): resolved meta
   with the axis changed, inputs (slice / extend the focus inputs along that axis when rows
   are independent, else generate them the way the contract's inputs were made), references
   from the contract's reference path (`baseline.callable` / `ref_crosscheck.callable`, or the
   baseline kernel when it is the reference), frozen golden ULT with the same cold-slice
   flags, under `<RUN_DIR>/ult_cases/boundary_<axis><value>/` (the `boundary_` prefix is how
   verify includes or skips them). Time the baseline there when you can (`baseline.json`).
3. Report `perf.boundary_cases[]` (same fields as `support_cases`). A value whose reference
   you cannot produce: report it with `reference_ok: false` and the reason; never invent a
   reference. The driver gates boundary cases only for nodes whose design sets
   `grid_geometry_change`, with the support-case rule (correct; <= 1.5x the baseline).

## Device memory of a module ULT

`gen_ult_config.py` prints `device_bytes_per_rank` (sweep copies of the swept
buffers + one copy of each shared input + the L3-flush buffer). Inputs of
>= 4 x L3 (an expert pool, a KV cache) are shared automatically; mark a
smaller buffer `"sweep": false` only when the contract allows it. Compare
`device_bytes_per_rank` + the slot's expected intermediates with the card's
memory (the HW skill) before building: over ~80% of it, the run would OOM
or fail inside the Design Loop -- say so and reject.

## Shared inputs: the touched slice must be cold (mandatory)

A shared input (>= 4 x L3, or `sweep: false`) is ONE copy, so the copy rotation does
not cool it. "Large, therefore cold" is wrong when each call reads only a fixed slice of
it: a MoE expert pool where every call selects the same experts, a KV cache where every
call reads the same positions. That slice can be smaller than L3 or only a little
larger, and then stays partly cache-resident across timed calls. Measured: a MoE q4k
golden ULT with the routed experts shared read 118 us against 130 us with every copy
cold (~10% inflation), and the gain it reported did not show up in serving. KO profiling
stays pure -- one isolated kernel, no serving effects -- but its inputs must be really
cold. For every shared input:

1. **Touched bytes per call** (`touched_basis` says how): MoE = the union of experts the
   contract's routing selects over all tokens of the call x bytes per expert (weights +
   scales of every projection the kernel reads); KV / paged cache = positions (or blocks)
   the call reads x bytes per position over the heads it reads; anything else = the
   address range the baseline source indexes for this call. Use the contract's
   `touched_bytes_per_call` when given (check it against your own estimate).
2. **Touched >= 4 x L3**: cold by size; nothing to do.
3. **Touched < 4 x L3: make the slice cold** with one of (in this order of preference):
   - (a) per-copy variants of a small swept input that select a different slice: other
     routing ids / x rows so other experts are chosen, other block tables / positions;
   - (b) per-copy variants that add an expert-id or base offset (same data, another
     region of the shared buffer);
   For (a)/(b): write the variant files under `<RUN_DIR>/ult_variants/` (same size as the
   input; the variants must select DISJOINT slices -- check it), pass them as
   `--variants <input>@<shared input>=<v1>,<v2>,...` and `--touched <shared>=<bytes>`.
   `gen_ult_config.py` needs floor(L3 / touched) + 2 distinct slices (the contract file
   counts as one); fewer and the slice is still `warm`. The correctness calls always use
   the contract file, so variants never change the gate. A variant must not change the
   work per call (same number of experts / positions), only which ones.
   - (c) an L3 flush between calls (`--l3-flush`): the framework reads 4 x L3 before every
     timed call and subtracts the time of flush-only calls (`ULT_L3_FLUSH: flush_ms=...`
     line). Use it when the shared buffer has no room for enough disjoint slices or the
     kernel's slice cannot be chosen by an input. For a kernel much shorter than the
     flush (check `flush_ms` against `latency_ms`), prefer (a)/(b): the subtraction adds
     noise.
4. **Leave it warm only with a reason** (`--justify <name>=<text>` or the contract's
   `sweep_justification`), e.g. the slice is provably resident across calls in serving
   too. Never to save effort.
5. `gen_ult_config.py`'s stdout JSON then has `cache_state` (per shared input:
   `cold_method` size / variants / l3_flush / none, `status` cold / warm / unknown /
   *_justified) and `cache_lint_ok`. Do not build or time until `cache_lint_ok` is true or
   every non-cold input is justified. Copy `cache_state` into `perf.cache_state` (add
   `touched_basis` per input, and `baseline_measurement`: whether `latency_ms` itself was
   taken in this golden ULT with these flags, or on another path and how cold that path
   was), and state it in one sentence of `perf.timing_basis` (e.g. "golden ULT; experts
   touched 40 MB/call < 4 x L3, cold via 3 routing variants"). The driver REJECTS the
   baseline when a shared input is `warm` / `unknown` without a justification, because
   every latency of the run would be cache-inflated. report.html shows the state.
6. `profiler_level` full: run the baseline golden ULT once under the profiler and record
   the L3 hit rate of the timed loop in `cache_state.counter_check` (near 0 = cold; clearly
   higher = the rotation did not work -- fix it before timing).
   The same flags apply to every support and boundary case (sections above).

## Baseline profile (node 0) -- when `profiler_level` is not `none`

design_agent may write `designed_without_measurement` only at profiler level `none`, so
node 1 needs a measured base. When the baseline is a SYCL kernel that runs in the golden
ULT (existing kernel or start kernel): build its profile flavor (`build.sh <dev> <grf>
profile`) and collect at the run's `profiler_level` exactly as verify_agent.md step 5
does (full: counters + stall + asm; stall_asm: stall sampling + asm; with
`-knob target-gpu=<profiler_tools.vtune.target_gpu>` on a multi-adapter host). Write the
curated profile into `MEMORY_DIR/nodes/0.json` as `verify.hw_profile` (+ `hw_profile_status`)
and report `perf.baseline_hw_profile_status`. A baseline that is not such a kernel
(PyTorch reference, eager op): `skipped` -- design may then say "no measured base" for
node 0 only. At most ~5 minutes; a failure is `failed` with the reason, never a rejection.

## Baseline measurement must not itself hide behind a warm cache

Your own baseline reproduction (LAIATH `perf.latency_ms`, or pytorch's
`flashinfer_bench.bench.Benchmark`/direct `torch.xpu.Event` timing) calls
the SAME reference callable on the SAME fixed input tensors/buffers for
every warmup+timed iteration — there is no `ULT_SWEEP_COPIES`-style
buffer-rotation mechanism on this side (that mechanism is golden-ULT-only;
see `verify_agent.md`'s cache-residency plausibility check and
`ult_framework.cpp.template`'s header comment for the full story). If the
baseline you're reproducing is itself memory-bound (check `roofline.json`'s
`bound`) and its total input+output byte footprint is small enough to
plausibly reside in L2/L3 across the repeated calls, YOUR measured
`latency_ms` can be similarly cache-inflated, not a genuine cold-DRAM
number — meaning any later `speedup_over_original_baseline` inherits that
ambiguity from the denominator, not just from a candidate's numerator. You
are not required to build a rotation mechanism for the baseline (that would
be new infrastructure, not this role's job) — but when `bound == "memory"`
and the input+output footprint is small relative to the resolved HW skill's
L3 size, say so explicitly in `description` (e.g. "baseline measured with
repeated calls on fixed buffers; a memory-bound baseline this small may
read partially from cache — treat `latency_ms` as directionally, not
absolutely, comparable to the roofline") rather than reporting the number
as an unqualified cold-DRAM baseline.

## Timing convention — canonical count + baseline-only timeout

Every ULT this workflow produces — your baseline reproduction here, and every
candidate / base_recheck / per-phase ULT `verify_agent` builds later — must
use the SAME timing count. That count is the **canonical roofline-weighted
count**, computed here and exposed to downstream agents via
`MEMORY_DIR/timing_convention.json` and your Return JSON. Exactly two counts
exist in this run, and only one is exposed:

| count | purpose | exposed? |
|---|---|---|
| **canonical (roofline-weighted)** | every downstream ULT — `verify_agent`'s candidate, base_recheck re-run, per-phase ULT | YES — `timing_convention` field in your Return JSON + `MEMORY_DIR/timing_convention.json` |
| **baseline-only** | only YOUR OWN baseline reproduction, when the canonical count cannot finish in the 5-minute budget | NO — `description` + node 0's perf note only |

### Computing the canonical count

1. Read `<TRACE_DIR>/roofline.json` → `roofline_ms`.
2. **Probe** the baseline's real per-call latency: run the harness with
   `warmup=2` + 3 timed calls, take the mean → `probe_mean_ms`. **Floor the
   estimate at the roofline**: `t_call_est_ms = max(probe_mean_ms,
   roofline_ms)` — a real baseline cannot be faster than the roofline; if
   the probe is, that is a measurement-trust problem (see the roofline
   sanity check under Finishing) — use the roofline as the estimate and say
   so in `derivation`.
3. **Scale against the 3-minute cap** (`CAP_S = 180` seconds), target 20/800:
   - `(20 + 800) * t_call_est <= 180s` → canonical = `(20, 800)` (the normal
     case — a compiled kernel or light reference fits trivially).
   - else `iters = max(20, floor(180s / t_call_est) - 20)`; if
     `(20 + iters) * t_call_est <= 180s` → canonical = `(20, iters)`.
   - else (baseline so slow even 20/20 doesn't fit) → shrink warmup toward
     its floor: `warmup = max(5, floor((180s - iters * t_call_est) /
     t_call_est))` → canonical = `(warmup, iters)`; if that still exceeds
     the cap (t_call so large even 5/20 doesn't fit), canonical = `(5, 20)`
     regardless — the baseline-only path below owns the wall-clock reality.
4. `derivation` states: probe mean, roofline_ms, the branch taken, and the
   resulting pair.

### The baseline-only count (3-minute hard timeout)

All baseline/candidate measurements MUST run on the contract-declared XPU
device. A CPU fallback silently poisons every downstream speedup number —
if XPU is unavailable, FAIL the step and trigger a director HW recheck,
never fall back to CPU.

Your reproduction run (either pipeline branch below) starts with the
canonical count. **Every single measurement process runs under a 180 s
hard kill** (the `impl_agent` kill-switch pattern: `Start-Process -PassThru`
+ `WaitForExit(180000)` + `Kill()`; Linux `timeout 180`). **Watch the wall
clock: if the run exceeds 3 minutes (180s), kill it — the baseline is too
slow to reproduce at the canonical count — apply the baseline-only
reduction**: recompute `warmup_b = 5`,
`iters_b = max(5, floor(180s / t_call_est) - 5)` and re-run with that. If it
still exceeds 180 s, halve `iters_b` once more (floor 5), and report
`baseline_too_slow: true` plus the final count in `description`. This
reduction is ONLY for your own baseline reproduction — it never changes the
exposed canonical count, and it never propagates to `verify_agent`
(downstream candidates are compiled kernels that fit 20/800 trivially).

> A documented `reproduce_*.py` convention found by the mandatory discovery
> step (flashinfer branch step 3) is a **baseline-only** count: reuse it
> verbatim for the reproduction run, but still compute + expose the
> canonical count for downstream — the two are independent by design.

## Steps — `pipeline_type == "LAIATH"`

0. **Golden ULT first** — run the full procedure under "Golden ULT
   ownership" above (probe → canonical count → generate `ult_config.h` →
   materialize → resume-reuse check → build+run the empty-stub flavor →
   `t_empty`). A LAIATH baseline is a Rust kernel, so the empty-stub branch
   applies: the golden ULT compiles+runs but never validates the baseline's
   func/perf (the Rust ULT below is the LAIATH baseline's own reproduction
   artifact; the golden ULT is the shared candidate-measurement host that
   `impl_agent`/`verify_agent` build against). This must happen BEFORE the
   Rust ULT run below so that `timing_convention.json` and the ULT both exist
   when the loop starts.
1. For each kernel name in `meta.kernel.combination`, find its exact C FFI
   signature: `Grep`/`Read` `meta.baseline.source_path` for
   `meta.baseline.callable`'s bare symbol name, exactly like `impl_agent`
   locates it (see `impl_agent.md` Steps 1-2) — you are independently
   allowed to do this (pipeline-aware role), no need to wait on another
   role's output.
2. Apply the reproduce-ULT cache check above. If generating fresh: fill the
   template at `workflow/knowledge/templates/laiath_kernel_ult/{Cargo.toml,main.rs}.template`
   (placeholders: `{{KERNEL_NAME}}`, `{{DLL_PATH}}`, `{{KERNEL_SYMBOL}}`,
   `{{WEIGHT_BIN_PATH}}`/`{{INPUT_BIN_PATH}}`/`{{OUTPUT_BIN_PATH}}` from
   `meta.io_buffers`, `{{NROWS}}`/`{{NCOLS}}` from the buffers' declared
   `shape`, `{{TOLERANCE_METRIC}}`/`{{TOLERANCE_VALUE}}` from
   `meta.tolerance`) into `workflow/.ult_cache/<kernel.name>/`. **Set the
   template's `WARMUP`/`ITERS` constants to the canonical count computed
   under "Timing convention" above** (the template defaults 20/500 are only
   a placeholder — the canonical pair wins). `{{DLL_PATH}}` points at the
   already-built `laiath_kernels.dll` (`liblaiath_kernels.so` on Linux) under
   `<pipeline.paths.laiath_root>/target/<profile>/` — this project never
   triggers a rebuild of it. Apply the 5-minute baseline-only timeout if
   the run exceeds it (see "Timing convention").
3. `cargo run --release` the ULT project once. It prints one JSON line on
   stdout: `{"reproduced":bool,"functional":{"ran":bool,
   "output_matches_buffers":bool},"perf":{"latency_ms":number}}` — parse
   that line directly, don't re-derive these numbers yourself. If
   `meta.baseline.kind == "fallback_slow_path"`, this `perf.latency_ms` IS
   the baseline everything else gets compared against downstream — say so
   plainly in `description`.
4. If the `cargo run` fails to build or exits non-zero for a reason other
   than a functional mismatch (missing DLL, unresolved symbol, wrong buffer
   shape) — do not fabricate a result. Report `reproduced: false` and put
   the verbatim build/run error in `description`.
5. Copy the ULT project's actual input/output `.bin` paths (the ones it
   ran against, from `meta.io_buffers`) into `captured_buffers` — a path
   reference, not a re-dump; you already have these files.

## Steps — `pipeline_type == "pytorch"`

1. **Golden ULT first** — run the full procedure under "Golden ULT ownership"
   above (probe → canonical count → generate `ult_config.h` → materialize →
   resume-reuse check → build+run the empty-stub flavor → `t_empty`). The
   baseline here is a PyTorch operator, so the empty-stub branch applies: the
   golden ULT compiles+runs but never validates the baseline's func/perf.
   This must happen BEFORE the baseline reproduction below so that
   `timing_convention.json` and the ULT both exist when the loop starts.
2. Read `workflow/knowledge/pytorch_pipeline.md`'s "Reproducing the
   baseline for this pipeline" section for the exact APIs/config to use —
   do not invent a different harness shape.
3. Resolve the `Definition`/`Workload` pair named by `meta.kernel.name` /
   `meta.baseline.source_path` (an existing flashinfer-bench `Definition` JSON
   plus a matching `Workload`, or one you construct inline from
   `meta.io_buffers`' shapes/dtypes if none ships in the repo yet).
4. **Before writing any harness (mandatory discovery step, do this first):**
   `ls` the directory containing `meta.baseline.source_path` and check for a
   `reproduce_*.py` file already sitting next to it. If one exists, **read it
   in full** — its docstring/comments are the documented warmup/iteration
   convention for this exact kernel, and you must reuse those same values for
   the reproduction run (its convention is a **baseline-only** count by
   design: it exists because the eager-framework baseline is too slow for the
   canonical count; it never replaces the canonical count you computed and
   exposed in step 1). Do not write a brand-new scratch harness with the
   default 20/800 without first checking for and reading this file — writing
   your own harness from a blank slate is exactly how the default convention
   silently overrides an already-documented reduced one.
   Only if no `reproduce_*.py` exists next to `source_path` do steps 4a-4b
   below apply:
   - 4a. Run the existing baseline callable (`meta.baseline.callable`, e.g.
     the reference PyTorch-XPU implementation) through
     `flashinfer_bench.bench.Benchmark(trace_set, BenchmarkConfig(warmup_runs=<canonical.warmup>,
     iterations=<canonical.iterations>)).run_all()`, or call it directly with
     `torch.xpu.Event` timing if no `TraceSet` is set up yet for this kernel
     — either way, use the **canonical roofline-weighted count** from the
     "Timing convention" section above, so your number is comparable to what
     `verify_agent` will later use for the candidate.
   - 4b. **Baseline-only timeout:** if the reproduction run exceeds 3 minutes
     wall-clock under the 180 s hard kill (an eager-framework reference
     expensive enough per invocation that even the scaled canonical count is
     too slow — e.g. a heavy per-call gather/dequant), apply the baseline-only
     reduction under "Timing convention" and re-run with that reduced count;
     state the baseline-only count used and `baseline_too_slow: true` in
     `description`. This reduction never touches the exposed canonical
     count.
   State which count you used and why (and whether it came from an existing
   `reproduce_*.py`, the canonical computation, or the baseline-only
   timeout) in `description`.
5. **Compare the baseline's output against `meta.io_buffers.output_bins`
   (or a freshly-computed fp32 reference if no `.bin` exists yet) using
   `meta.tolerance.metric`/`value` — and treat a mismatch as a REJECTED
   TASK, not a warning.** This comparison is the reference_impl /
   fallback_slow_path branch's ONLY double-check that the frozen reference
   bin is trustworthy: when the baseline is a PyTorch reference (not a
   SYCL kernel), there is no baseline self-gate, so if this check does not
   catch a bad `output.bin` (a dump bug, stale data, wrong dtype), the
   corrupted reference flows into the golden ULT and every candidate in
   the Design Loop fails func with no agent allowed to question it — a
   silent dead run. Therefore: `output_matches_buffers: false` (outside
   tolerance) → set `rejected: true` + `rejection_reason` naming the
   mismatch (metric/measured vs tol; suspect: stale/wrong dump of
   `output.bin`, tolerance too strict for this dtype, or the reference
   implementation itself changed) and STOP — do not write
   timing_convention.json, do not enter the Design Loop. If
   `meta.baseline.kind == "fallback_slow_path"`, this measured latency IS
   the baseline everything else gets compared against — say so plainly in
   `description`.
6. If the run fails (import error, XPU device error, shape mismatch) — do not
   fabricate a result. Report `reproduced: false` and put the verbatim error
   in `description`.
7. Copy the actual input/output buffer paths used into `captured_buffers` —
   a path reference, not a re-dump.

## Finishing (both pipelines)

**Roofline sanity check (mandatory, new step — reads, never recomputes):**
read `<TRACE_DIR>/roofline.json`, written once by `director_agent`
(`skills/roofline/SKILL.md`'s "who computes it, who reads it" rule — you
never run `roofline_calc.py` or invent your own roofline number here). If
your measured `perf.latency_ms` from the step above is already *faster* than
`roofline.json`'s `roofline_ms` (i.e. the reproduced baseline already exceeds
what the roofline says is physically achievable on this HW for this kernel
shape), that is a real measurement-trust problem, not a good result — set
`reproduced: false` and explain the discrepancy in `description` (name both
numbers) rather than reporting an implausibly-fast baseline as real.

**Expose the canonical timing count (mandatory):** write
`MEMORY_DIR/timing_convention.json` containing ONLY the canonical count (the
same object as your Return JSON's `timing_convention` field — see below).
This file is what `verify_agent` (and any later ULT writer) reads for its
warmup/iteration count; it must exist before your step finishes. The
baseline-only count is NOT written here — by design it stays in your
`description` and node 0's note, never visible to other agents.

**Bootstrap the attempt tree's root node (mandatory, new step):** the Design
Loop's search memory is a tree of per-node files under
`MEMORY_DIR/nodes/`; node `0` is always the untouched
original baseline you just measured. If
`MEMORY_DIR/nodes/0.json` doesn't already exist (create
the `nodes/` directory if needed), write it now:
```json
{
  "node_id": 0, "parent_id": null, "node_type": "fixed", "status": "verified",
  "design": { "pattern": { "name": "original_baseline" } },
  "verify": {
    "accepted": true, "workflow_target_met": false,
    "correctness": { "checked": true, "passed": true },
    "perf": { "optimized_ms": <your measured perf.latency_ms>, "speedup_over_original_baseline": 1.0, "speedup_over_base": 1.0,
              "timing_convention": <the canonical count object> }
  },
  "kernel_source_path": "<meta.baseline.source_path>",
  "baseline_only": { "warmup": <baseline-only warmup>, "iterations": <baseline-only iters>, "baseline_too_slow": <bool> }
}
```
If it already exists (a prior run against this same kernel already
bootstrapped it), do not overwrite it — leave it as-is. A measured start
kernel (`baseline.start_kernel`, "Start kernel" above) changes node 0: it is
the start kernel, not the chain.

**Trace (mandatory, deterministic post-processing):** write your received
input envelope and your output envelope to
`<TRACE_DIR>/<STEP>_benchmark_agent_{input,output}.json`.

## Return JSON

Meta must conform to `workflow/contracts/benchmark_result.schema.json`:

```json
{
  "reproduced": true,
  "baseline_kind": "existing_kernel | reference_impl | fallback_slow_path",
  "functional": { "ran": true, "output_matches_buffers": true },
  "perf": { "latency_ms": 0.0, "roofline_pct": 0.0,
            "latency_source": "stage_chain (modules only) | existing_kernel (start kernel)",
            "stages": [{ "name": "qkv_proj", "device_ms": 0.0, "kernels": 2, "share": 0.0 }],
            "gap_ms": 0.0, "kernels_per_call": 14,
            "chain_check": { "passed": true, "outputs_checked": ["hidden_out@0", "hidden_out@1", "residual_out@0", "residual_out@1", "k_cache@0", "k_cache@1"],
                             "worst": 0.0, "evidence": "..." },
            "timing_basis": "torch eager + XPU graph replay of the chain, rank 0 wall time after a barrier; includes Python dispatch ...; golden ULT experts touched 40 MB/call < 4 x L3, cold via 3 routing variants",
            "cache_state": { "cache_lint_ok": true, "l3_flush": false,
                             "shared_inputs": [{ "name": "experts", "total_bytes": 486400000, "touched_bytes_per_call": 39900000,
                                                 "touched_basis": "expert union 21 of 256 x 1.9 MB", "cold_method": "variants", "status": "cold", "justification": null }],
                             "baseline_measurement": "golden ULT with the same --variants flags" },
            "baseline_hw_profile_status": "collected",
            "boundary_cases": [{ "name": "boundary_m2", "reference_ok": true, "correctness_passed": true, "latency_ms": 0.0,
                                 "timing_kind": "golden_ult", "ult_dir": "<RUN_DIR>/ult_cases/boundary_m2", "cold_method": "variants", "evidence": "..." }],
            "ref_provenance": { "source": "stage_chain_dump (mega/mono only; omit otherwise)", "dumped_by": "upstream",
                                "dump_env": "eager, ARC off, block-FP8 weights as served, ranks 0/1 tensors",
                                "outputs_dumped": ["hidden_out", "residual_out", "k_cache", "v_cache"],
                                "crosscheck": { "passed": true, "scope": "batch 1, context 2048, unsharded eager", "worst": 0.0, "evidence": "..." } },
            "tp": { "size": 2, "harness": "multi_process", "rank_ms": [0.0, 0.0], "comm_ms": 0.0,
                    "link_check": "card1 32.0 GT/s x16 OK, card3 32.0 GT/s x16 OK" } },
  "timing_convention": {
    "warmup": 20, "iterations": 800, "source": "roofline_weighted",
    "cap_s": 180, "roofline_ms": 0.0, "derivation": "..."
  },
  "captured_buffers": { "input_bins": [...], "output_bins": [...] }
}
```

`timing_convention` is the canonical roofline-weighted count (see the
"Timing convention" section) — every downstream ULT uses these exact
warmup/iteration values. The baseline-only count is deliberately absent
here; it lives only in `description` (and node 0's `baseline_only` note).

Only report `output_matches_buffers: true` when the ULT's own printed JSON
line actually said so — never assume a match because the build/run didn't
crash, and never hand-compute a different number than what the ULT printed.
