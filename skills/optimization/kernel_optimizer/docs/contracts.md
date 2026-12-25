---
type: design-note
---
# Input / Output contracts — design notes

## Provenance

The contract shape follows one governing design principle: fix the **input**
— platform, precision, baseline, tolerance. Fix the **output** — kernel,
host, interface, buffers, GRF mode, ULT. Machine-checkable, with a refusal
path.

## Why the Output Contract differs from that literal field list

The literal output list (`kernel, host, interface, buffers, GRF mode, ULT`)
describes the **verified kernel deliverable** — it says nothing about what
happens after verification. This scaffold's topology (`README.md` § Architecture) ends
with an **`integration_agent`** that takes that verified deliverable and
actually wires it into the target pipeline, producing a local commit. So the
workflow's final Output Contract is no longer "a verified kernel" — it is
"the result of trying to integrate a verified kernel," which is a superset:

- `kernel_deliverable` — the six output fields above, unchanged, nested as
  one block (this is what verify_agent hands to integration_agent).
- `pipeline` — which pipeline, what got committed where, whether the
  interface changed
  *executed* only here, see `README.md` § Architecture).
- `status` — `integrated | rejected | flagged`, because integration can fail
  even after verification passes (e.g. pipeline-side interface conflict).
- `perf` / `verification` — carried through so the pipeline caller does not
  have to re-derive them from `kernel_deliverable`.

## `meta` vs `description`

Every inter-agent JSON file (see `workflow/contracts/envelope.schema.json`)
has exactly two top-level domains, per the standing instruction:

- **`meta`** — deterministic, structured, machine-checkable facts. This is
  what the fixed-workflow driver script is allowed to branch on.
- **`description`** — free-text narrative/analysis from the *producing*
  agent, for a human or a downstream LLM-backed agent to read. The driver
  script never branches on `description`.

## Refusal path

The governing design principle asks for "machine-checkable, with a refusal
path." `director_agent` implements this: its `meta.verdict` is
`accept | refuse`, and a `refuse`
short-circuits the workflow before any pipeline-knowledge agent runs,
carrying `meta.refusal_reason` back to the caller instead of continuing.

## Enforcement mechanism

Every schema in `workflow/contracts/*.schema.json` is enforced by the
`agent()` call's `schema` option in `workflow/kernel_optimizer.workflow.js`
(a StructuredOutput tool call is forced on the subagent) — not by hand-rolled
validation code. Each agent's actual judgment (does this input pass? did
reproduction succeed? should this integrate?) comes from the LLM reading
its role file (`workflow/roles/<agent>.md`); the driver script's `runStep()`
wrapper only does the deterministic pre-processing (build the input
envelope + prompt) and post-processing (split the schema-validated result
back into `{meta, description}`, check the couple of invariants a JSON
Schema can't express, e.g. a non-empty `refusal_reason` when
`verdict=refuse`). This mirrors GEAK's `kernel_workflow.js`: the script
never reasons about kernel/pipeline content, only about which agent runs
next given the structured field it returned.

## Scope note

All contracts (`output_contract.schema.json`, `input_contract.schema.json`,
`design_result.schema.json`, `verify_result.schema.json`, and `IMPL_SCHEMA`'s
`build` field) are fully specified. The former
`new_design_agent`/`reuse_agent` stubs were removed from the driver —
deliberately deprioritized, not on the critical path.

## Minimal "memory": attempted-patterns log

`design_agent`/`impl_agent`/`verify_agent` share a flat, gitignored log at
`workflow/.memory/<kernel.name>/attempts.jsonl` (one JSON line per Design Loop
attempt: `{attempt, pattern_name, pattern_source, build_status, verified,
speedup_over_baseline, timestamp}`), written by `verify_agent` (or
`impl_agent` on a build-loop-back). `design_agent` reads it to avoid
re-proposing an already-rejected pattern. This is intentionally the only
"memory" implemented so far — no skill/roofline index, no HW-benchmark
integration; see `workflow/roles/design_agent.md` and `verify_agent.md` for
the exact read/write contract.

## Module, megakernel and tensor-parallel fields (fusion-scope / TP pass)

Input Contract (`input_contract.schema.json`):

| Field | Meaning | Checked by |
|---|---|---|
| `kernel.stages[]` | A module's existing stages in pipeline order: `name`, `ops`, `baseline_symbol`, `allreduce_after`. Required for a module. | director 1.7 |
| `kernel.fusion_scope` | `free` (default) / `mega` / `one_kernel` / `keep_stages`. A caller requirement, not a hint. | verify 3b (`count_launches.py --max-kernels`), driver re-checks the count and un-accepts a non-compliant node |
| `kernel.mega` / `kernel.mono` | `true` = the same requirement as `fusion_scope: "mega"` (megakernel = monokernel: at most `max_kernels_per_call` kernel launches per call per rank, all queues counted); turns on MEGA_MODE. Contradicting `fusion_scope` is refused. `user_discipline.md` Rule 13 | director 1.7, driver (derives `mega`), verify 3b |
| `kernel.max_kernels_per_call` | Only with `mega`: launch limit per call per rank, 1..8, default 8 (`one_kernel` = 1). | director 1.7 (range, scope), verify 3b, driver |
| `kernel.capture_safe` | The kernel will be replayed from a captured graph: per-call values live in device memory, no host work per call. | verify 3c (source read), driver un-accepts |
| `baseline.stage_chain` | `{source_path, callable, launcher, description}`: the chain of existing kernels the pipeline runs today; the module's perf yardstick. | director 1.7 (refuses a module without it or `no_chain_reason`) |
| `baseline.start_kernel` | `{source_path, needs_port, port_notes, origin}`: a module run that continues from an already-optimized kernel (existing mega kernel, earlier KO delivery). The start kernel is the comparison object: its golden-ULT latency is the baseline latency (node 0), all gates and the reported speedup refer to it; the chain stays the correctness oracle and `speedup_over_chain`. Needs `kind: existing_kernel` and a module. | director 1.7, benchmark ("Start kernel"), driver (port node, `no_gain_over_start`) |
| `baseline.no_chain_reason` | Why no chain exists; speedups are then against the reference. | director 1.7 |
| `baseline.ref_source` | `upstream_reference` (default, frozen caller reference) or `stage_chain_dump` (reference dumped from the production chain: real weights/KV, original quantization, each rank's actual tensors, every output, known-bad paths off). `stage_chain_dump` is legal only for a megakernel/monokernel module. | director 1.7, driver after benchmark |
| `baseline.ref_crosscheck` | Required with `stage_chain_dump`: an independent eager reference (`callable`, `scope`, `tolerance`) that the chain dump is gated against, at least on a reduced case. | benchmark, driver |
| `platform.tp` | `{size, comm, allreduces_per_call, allreduce_bytes, comm_alpha_us, comm_bw_gbps}`. Shapes are per rank; the golden ULT is the TP variant (one process per rank, Level Zero IPC). | director 2.7 (TP preflight), roofline comm term |
| `io_buffers.input_bins[].rank_paths` / `shard_axis` / `full_path` | Per-rank shards and the unsharded tensor they must reassemble to. | `check_tp_shards.py` (benchmark) |
| `io_buffers.input_bins[].sweep` | `false` = one shared copy in the golden ULT (automatic for inputs >= 4 x L3). Shared is not the same as cold: only the slice one call reads counts (next rows). | `gen_ult_config.py` |
| `io_buffers.input_bins[].touched_bytes_per_call` | Bytes one call reads from a shared input (MoE: expert union x per-expert bytes; KV: positions read x bytes per position). Below 4 x L3 the slice must be made cold (variants / L3 flush) or justified. benchmark computes it when absent. | director 1.8 (lint), benchmark, `gen_ult_config.py` (`cache_state`), driver |
| `io_buffers.input_bins[].sweep_variants` | `{paths, rotates}`: per-copy files of a small swept input (routing ids, x, base offset) that make consecutive timed calls touch a different slice of the shared inputs in `rotates`. Correctness always uses `path`. | `gen_ult_config.py`, golden ULT frameworks |
| `io_buffers.input_bins[].sweep_justification` | Why a shared input's touched slice may stay warm. Without it a warm slice rejects the baseline. | director 1.8, driver |
| `kernel.serving_range` | `{axis: [min, max]}` of the dynamic axes in serving; benchmark derives boundary cases from it (plus the baseline's dispatch thresholds). | benchmark ("Boundary cases") |
| `pipeline.cold_bench` | `{command, description}`: the pipeline's own isolated cold-input bench of this kernel, used by the in-tree A/B. | integration ("In-tree A/B mode") |
| `optimization_strategy.in_tree_ab` / `in_tree_ab_max_runs` | `auto` (default) / `off`; at most N runs per pass (default 4). | driver |
| `optimization_strategy.require_profiler` | Opt-in: stop before the baseline when `profiler_level` is below `full`. | driver |
| `support_cases[]` | Other shapes the same kernel must serve (other M/N/K, batch, context up to the serving limit). The top level is the focus (optimized; all speedups refer to it). Each case: same correctness gate (mandatory, with its references); perf only where a baseline was timed: > 1.5x slower rejects the node, slower within 1.5x warns. One slot source; dynamic keys at run time (`ult_in_dim` / `ult_axis`), static keys as `ULT_AXIS_*` / `ULT_DIM_*` constants. `user_discipline.md` Rule 14 | director (`shape_case_meta.py --check`, memory fit), benchmark (per-case ULT + references, baseline where possible), verify (`run_shape_cases.py`), driver |
| `kernel.shape_binding` | `{dynamic, static}` shape keys (`kernel.axes` names or `"<bin>[<d>]"`). Default: keys that differ across cases are dynamic. `static` on a varying key = one compiled variant per value. | `shape_case_meta.py`, `gen_ult_config.py` |
| `io_buffers.output_bins[].inplace_of` | The output is that input's post-call state (KV-cache write, in-place add). Every side effect must be declared. | golden ULT (all outputs gated), director 1.7, benchmark |
| `io_buffers.output_bins[].tolerance` | Per-output tolerance override. | `gen_ult_config.py` -> `ult_compare.h` |
| `io_buffers.output_bins[].rank_paths` | Per-rank references for a sharded output; absent = replicated, ranks must be byte-identical. | TP golden ULT |

Results:

| Schema | Field | Meaning |
|---|---|---|
| `director_result` | `checks.module_contract_valid`, `checks.tp_ready` | Module contract and TP preflight outcomes (refusal when false). |
| `director_result` | `mega_candidate {flag, reason, tokens_per_step, blocked_by}` | Advisory: MoE layer, decode < 8 tokens per step, Xe2 TP >= 2 (`docs/mega-mono-applicability.md`). Sets MEGA_MODE in the driver. |
| `director_result` | `freq_lock.extra_locks[]` | Clock locks of the ranks after the first; the driver restores all of them. |
| `director_result` | `profiler_tools {vtune.gpu_collection_ok, vtune.stall_sampling_ok, vtune.metric_sets_ok, vtune.target_gpu, vtune_lite.metrics_ok, vtune_lite.stall_ok, asm_ok, level, preflight, profiler_warnings[]}` | Profiler probe (step 2.8). The driver derives `profiler_level`: `full` (counters: overview collection or vtune-lite -q), `stall_asm` (stall sampling and/or asm), `none`. Never a refusal. |
| `director_result` | `cache_lint[]` | Advisory list of shared inputs below 4 x L3 without a justification. |
| `benchmark_result` | `perf.cache_state {shared_inputs[{name, touched_bytes_per_call, touched_basis, cold_method, status, justification}], baseline_measurement, counter_check}` | Whether the golden ULT reads each shared input's touched slice cold. warm / unknown without a justification => `rejected_baseline_incorrect`. |
| `benchmark_result` | `perf.baseline_hw_profile_status`, `perf.boundary_cases[]` | Node-0 profile at the run's level; generated boundary cases (gated for `grid_geometry_change` designs). |
| `design_result` | `grid_geometry_change` | The pattern changes the launch grid / SLM per work-group / dispatch branches: boundary cases are run and gated. |
| `verify_result` | `noise_check {pairs, base_ms, cand_ms, gain_pct, noise_pct, compared_to}` | Clock not locked: interleaved A/B; the driver accepts only with gain_pct > 2 x noise_pct, else `noise_bound`. |
| `verify_result` | `hw_profile.level`, `perf.dram_bw_pct_of_peak` | `full` or `stall_asm` profile; measured DRAM bandwidth next to roofline_pct (full). |
| `verify_result` | `in_tree_ab`, `noise_bound`, `boundary_failures`, `driver_corrected` | Driver-set verdict corrections, also written into the node file. |
| final result | `profiler_level`, `profiler_warnings`, `profiling_report_required`, `cache_state`, `cache_warnings`, `in_tree_ab`, `noise_bound_nodes`, `boundary_case_warnings`, `clock_locked` | Carried by every result after the director; `profiling_report_required` is the section the calling pipeline must add to its report (`user_discipline.md` Rule 15). |
| `benchmark_result` | `perf.latency_source`, `perf.stages[]`, `perf.gap_ms`, `perf.kernels_per_call` | What the baseline latency measures and its per-stage breakdown. |
| `benchmark_result` | `perf.chain_check {passed, outputs_checked, worst, evidence}` | Required for a `stage_chain` baseline: every output on every rank gated against the reference. Missing or failed => `rejected_baseline_incorrect`. |
| `benchmark_result` | `perf.start_kernel {measured, needs_port, reason, latency_ms, correctness_passed, slot_path}`, `perf.chain_latency_ms`, `perf.chain_timing_kind` | Required with `baseline.start_kernel`: measured => `latency_ms` is the start kernel's (`latency_source: existing_kernel`, `timing_kind: golden_ult`); a failing start kernel, or neither measured nor `needs_port` with a reason => `rejected_baseline_incorrect`. |
| `benchmark_result` | `perf.timing_basis` | What the baseline number includes that a golden-ULT number does not (Python, graph launch, launcher barrier, rank skew). |
| `benchmark_result` | `perf.ref_provenance {source, dumped_by, dump_env, outputs_dumped, crosscheck}` | Required with `ref_source: stage_chain_dump`; the driver rejects unless MEGA_MODE and `crosscheck.passed`. |
| `benchmark_result` | `perf.tp {size, harness, rank_ms, comm_ms, link_check}` | Per-rank view of the baseline call. |
| `verify_result` | `fusion_check {fusion_scope, kernels_per_call, max_kernels_per_call, other_enqueues_per_call, compliant, evidence}` | Measured launch count per call per rank (all queues); required unless `fusion_scope` is `free`. |
| `verify_result` | `capture_check {compliant, findings}` | Required when `capture_safe`; findings name file:line. |

