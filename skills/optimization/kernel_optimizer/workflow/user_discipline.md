
# kernel_optimizer user discipline

**Upstream caller's manual for invoking `workflow/kernel_optimizer.workflow.js`
from ANY directory** (a pipeline-side session, a different repo, or a session
where `kernel_optimizer` isn't cloned yet). Not a Claude skill — a plain
document: read it before constructing an Input Contract or launching a run,
and follow every rule for the rest of the session whenever you call or wrap
the workflow's `Workflow()` invocation.

`kernel_optimizer`'s own `CLAUDE.md` only auto-loads for a session whose
**working directory** is inside that repo. If you are calling
`workflow/kernel_optimizer.workflow.js` from somewhere else — another
project's pipeline, a different repo entirely, or a session where
`kernel_optimizer` hasn't even been cloned yet — nothing loads that guidance
for you automatically. This document is that guarantee, from anywhere.

You MUST follow all the rules below for the rest of the session, every time
you call or wrap a call to `kernel_optimizer.workflow.js`'s `Workflow()`
invocation, regardless of your own working directory.

## Step 0 — locate `kernel_optimizer`

If you don't already know the local path to the `kernel_optimizer` repo:

- Search for `kernel_optimizer.workflow.js` on disk (e.g. a name-based file
  search) before assuming a path.
- If it isn't present at all, it needs to be cloned from wherever your team
  hosts it before you can invoke its workflow — ask the user for the clone
  URL/location if you don't have it. Do not guess a path.

Everything below refers to that repo root as `<KO_ROOT>`.

## Rule 1 (MANDATORY) — read the design doc before touching Design Loop logic

Before modifying `<KO_ROOT>/workflow/kernel_optimizer.workflow.js`'s Design
Loop section, any of `<KO_ROOT>/workflow/roles/{design,impl,verify}_agent.md`,
or reasoning about why the tree-search/backtracking/cost-model behaves the
way it does, read `<KO_ROOT>/docs/design-loop-tree-search.md` first. It is
the single source of truth for that design (tree-structured search memory,
judgment-based backtracking, sweep vs fixed nodes, the attempt-budget cost
model) — skipping it risks reintroducing bugs already fixed there.

This rule does NOT apply to simply *running* an existing, unmodified
workflow — only to changing its Design Loop logic or reasoning deeply about
its internals.

## Rule 2 (MANDATORY) — collect agent transcripts after every run, yourself

`<KO_ROOT>/workflow/copy_agent_transcripts.sh` is never run automatically by
the workflow, for any caller, in any directory. This is a harness
limitation: the harness only reveals a run's raw JSONL transcript directory
as the synchronous return value of the very `Workflow()` tool call that
starts the run (printed as "Transcript dir" / "Run ID" in that call's launch
result). That path cannot be threaded into the workflow script's own `args`
(it doesn't exist yet when `args` are built), and the running script has no
way to discover it afterward — so nothing inside `kernel_optimizer.workflow.js`
itself can do this for you, no matter who calls it or from where.

Whenever you call `Workflow()` against `kernel_optimizer.workflow.js` (fresh
or via `resumeFromRunId`), from this session, in any directory:

1. Note the "Transcript dir" and "Run ID" printed in that call's own launch
   result, immediately — before doing anything else with the result.
2. As soon as the run completes, run:
   ```
   bash "<KO_ROOT>/workflow/copy_agent_transcripts.sh" <transcript_dir_from_step_1> <run_id_you_passed_in_args>
   ```
3. Confirm `<KO_ROOT>/workflow/.runs/<run_id>/agent_transcripts/` now has one
   `agent-*.jsonl` per agent call plus `journal.jsonl`.

The workflow's own final return value also carries a `post_run_required_step`
field restating this — treat seeing that field as your cue to act immediately,
not as something already handled for you.

## Rule 3 (MANDATORY) — bump `resume_epoch` on every `resumeFromRunId` relaunch

`kernel_optimizer.workflow.js`'s `envDriftCheck()` reruns three HW/timing
rechecks (`rerunOriginalBaseline`, `rerunBaseNode`'s verify_agent recheck, and
Tier-2's `director_agent` HW recheck) whenever a node regresses >20%
against its base. These measure **real-time physical state** (GPU clock,
thermal throttling) — but `agent()` calls inside a `Workflow` script are
cached by `(prompt, opts)`, and a deterministic script replaying its own
history reaches byte-identical prompts at the same step position across
separate `resumeFromRunId` relaunches. Without a cache-buster, a later resume
that reaches the same `(nodeId, baseNodeId)` env-drift check can silently
replay a stale verdict from hours earlier (e.g. a real-but-transient
throttling dip that has long since recovered) instead of measuring the
environment as it actually is right now.

The fix is `args.resume_epoch`: a driver-side `RESUME_EPOCH` constant (read
from `args.resume_epoch`) is interpolated as an `EPOCH_TAG` into all three of
those prompts, so any resume with a new `resume_epoch` value is guaranteed a
cache miss on them (a live rerun), while everything else in the run (design/
impl/verify steps that legitimately want their cached, deterministic replay)
is untouched.

**Whenever you call `Workflow({resumeFromRunId, args})` against this
workflow, pass a `resume_epoch` value in `args` that you have not used for
this `run_id` before** (e.g. an incrementing integer, or the resume
timestamp) — every fresh relaunch, not just ones you suspect hit a stale
cache. Skipping this on a resume risks exactly the silent stale-verdict
replay bug this rule exists to prevent. Skill-file/skill-content edits (e.g.
to files under `skills/`) take effect on the next agent invocation that reads
them and do **not** need a `resume_epoch` bump or a fresh relaunch by
themselves — only the HW/timing recheck prompts above are cache-sensitive to
resumes.

Set `resume_epoch` **only** on resumes, never on a run's first launch: the
driver also treats a non-empty `resume_epoch` as "this pass is a resume",
which (among other things) turns lite mode off (Rule 11).

## Rule 4 (MANDATORY) — supply pipeline paths in the contract; never hardcode them

The Input Contract's `meta.pipeline.paths` is the ONLY carrier of the target
pipeline's tree paths (`harness_repo`, `kernel_package`,
`laiath_root` — see `input_contract.schema.json`). When you construct an
Input Contract for a `Workflow()` call:

1. Fill `meta.pipeline.paths` with the ABSOLUTE paths of the trees the
   machine actually has on disk for the pipeline type you declare —
   `pytorch` needs `harness_repo` (currently the flashinfer-bench repo) +
   `python_env` (the caller-provided conda env; torch/oneAPI alignment is
   the caller's responsibility — reference pairing on this box: torch
   2.10.0+xpu <-> intel-sycl-rt 2025.3.1 <-> oneAPI 2025.3) + `kernel_package`;
   `LAIATH` needs `laiath_root` (name the exact LAIATH copy; this box has
   many, with no canonical `laiath/` directory).
2. Never leave them out, never let an agent derive them from a directory
   convention, and never put a hardcoded path in any role/knowledge file —
   `director_agent` refuses a contract whose declared pipeline's paths
   are missing, and that refusal is the correct outcome: it means the
   contract is incomplete, not that a path should be invented.

## Rule 5 (MANDATORY) — one timing count for the whole run, produced by benchmark_agent

`benchmark_agent` computes the run's **canonical roofline-weighted
timing count** (target 20/800, scaled under a 3-minute cap via the
roofline.json estimate, floored at 5/20) and writes it to
`<RUN_DIR>/memory/timing_convention.json` plus its Return JSON. Every ULT in
the run — `verify_agent`'s candidate measurement, base_recheck re-runs,
per-phase ULTs, integration sanity passes — must use exactly that count. Two
consequences for anyone invoking or wrapping the workflow:

1. **Never override or re-invent the count.** A downstream agent that picks
   its own warmup/iteration numbers breaks comparability with the baseline
   number `verify_agent` gates against; the canonical count is the only
   allowed source.
2. **The baseline-only reduced count is not exposed by design.** When the
   baseline reproduction exceeds its 5-minute budget, `benchmark_agent`
   reduces its OWN warmup/iterations (baseline-only, recorded in node 0 and
   `description`) — that reduced count must never be used by any other
   agent and never quoted as the run's convention.

## Rule 6 (MANDATORY) — prepare the Input Contract before calling; pipeline-specific rules live in knowledge/

The workflow only validates contracts — nothing inside it produces the
contract data. When you construct an Input Contract for a `Workflow()` call,
fill the REQUIRED schema fields (`contract_version`, `kernel`, `platform`,
`precision`, `baseline`, `tolerance`, `io_buffers`, `pipeline`) per the
preparation rules for the pipeline you declare. The rules are
pipeline-specific and indexed, not duplicated here:

- **`pipeline.type == "LAIATH"`** → read
  `<KO_ROOT>/workflow/knowledge/contract_preparation_laiath.md`.
- **`pipeline.type == "pytorch"`** → read
  `<KO_ROOT>/workflow/knowledge/contract_preparation_pytorch.md`.

Both preparation docs share this shape, and the three hard stops below are
the same for both pipelines:

1. **`io_buffers` bin FILES must exist on disk before the call.** Shapes and
   dtypes are derivable (kernel FFI / Definition JSON), but the actual
   `.bin` payloads (inputs + the reference output used as the correctness
   gate) are never generated by the workflow. Produce them first: random
   inputs + run the baseline once for the reference output (the pilot
   `gen_pilot_data.py` pattern), or export real values from the engine at
   the call site. Garbage in → garbage gates.
2. **`tolerance` is schema-REQUIRED (omitting it is a director refusal) —
   declare `{metric: "default", value: 0.05}` unless the user chose
   otherwise** (the `value` field is ignored by `gen_ult_config.py` when
   `metric: "default"` — it always substitutes `DEFAULT_TOLERANCE_GATES`;
   declare `0.05` anyway so the contract's own text isn't misleading).
   `"default"` maps to the repo's standard lenient gate
   (elementwise abs-OR-rel 0.05/0.05, 3% quota, no outlier cap — see
   Rule 9). A user-chosen named metric (`max_rel_err` / `max_abs_err` /
   `cosine_sim`) wins verbatim as a STRICT single comparator — never pick
   one on the caller's behalf, and never declare a bit-identical-class one
   (the step-1.5 screen refuses those on reduction-heavy/XMX ops).
3. **`pipeline.paths` must name real trees on disk** (Rule 4) and
   `baseline.kind` must match the pipeline's reality: LAIATH baselines are
   `"existing_kernel"` (an already-built SYCL kernel in
   `laiath_kernels.dll`), pytorch baselines are usually
   `"reference_impl"` (a Python `run()`).

**For LAIATH, also note**: the baseline being SYCL means `benchmark_agent`
places the existing baseline kernel source into the golden ULT's
`kernel_slot.cpp` and gates IT with the same `ult_compare.h` correctness
mechanism candidates are gated with — a failing baseline (`ULT_CORRECTNESS`
fail) causes a task REJECT, not a silent proceed (see `benchmark_agent.md`'s
"Branch on the baseline kind"). And for integration verification, resolve an
E2E case per the preparation doc (existing named WL case, or the smallest
configuration calling `integration_point`); if the user has a specific case
in mind it must be stated in `meta.task`/`hints` — the contract schema has no
`case_name` field.

## Rule 7 (MANDATORY) — prepared-data failures are RETURNED to the caller; fix and re-trigger with a FRESH run_id, never resume

The workflow halts with a machine-readable failure report when the prepared
data itself is wrong — it does NOT limp into the Design Loop on a poisoned
baseline. Two halt shapes, both returned in the `Workflow()` result and both
also rendered to `<RUN_DIR>/report.html`:

- **`final_status: "rejected_baseline_incorrect"`** with `rejection_reason`
  (gate metric/measured + first-pass diagnosis) — triggered when the
  baseline reproduction fails its own correctness gate:
  - `existing_kernel` (LAIATH) baseline fails the golden-ULT
    `ult_compare.h` gate — causes: tolerance too strict for this
    baseline/reference pair, or the baseline implementation disagreeing
    with the reference bin (dtype/layout mismatch, missing normalization,
    genuinely wrong baseline);
  - OR the `reference_impl` reproduction's output does not match the
    contract's frozen reference bin (`output_matches_buffers=false`).
- **`final_status: "halted_reference_suspected"`** with
  `ref_suspicion_reason` — triggered only on NON-numerical hard evidence the
  reference is corrupt (file missing / size mismatch / all-constant /
  all-NaN bytes), from impl/verify. Never on numerical disagreement (that
  is a candidate defect and stays in the normal Design Loop).

**Upstream user's contract when you see either**: read the failure report
(return value + `<RUN_DIR>/trace/` + report.html), fix the ROOT CAUSE (adjust
`meta.tolerance` — it was stated by the user, so the user owns the
correction; regenerate the reference `output.bin`; fix the baseline
implementation), then **re-trigger with a NEW `run_id`**. Never resume
(`resumeFromRunId`) a halted run after fixing prepared data: the resume
replay is cache-keyed by `(prompt, opts)`, so it replays the SAME failed
benchmark/ref-suspicion verdict instead of re-measuring with the fixed data.
The fresh run rebuilds the benchmark step from the corrected contract.

Candidates failing correctness inside the Design Loop are NOT a halt — that
is the normal search (only 3 consecutive functionally-incorrect attempts with
no correct one ever halts the whole run).

## Rule 8 (MANDATORY) — the complete `final_status` catalog: every way a run can end, and what the caller must do

Rule 7 covered the prepared-data halts. This is the full catalog of every
`final_status` the workflow returns (the `Workflow()` result's top-level
`final_status` field), so a caller can classify any outcome without reading
workflow internals. Two are SUCCESS, the rest are caller-action halts.

**Success outcomes (no action needed):**

| final_status | What it means | Notes |
|---|---|---|
| `integrated` | a qualifying node was wired into the target pipeline; `output_contract` carries the kernel deliverable + perf | final_status equals `output_contract.status` |
| `stopped_roofline_ceiling` | a node hit >= `roofline_ceiling_pct` (default 97) of the hardware roofline and 3 rechecks confirmed it — search stopped early (fires regardless of `optimization_strategy.mode`), integration still ran | `output_contract` holds the integration result |

**Caller-action halts (all follow the same shape: read the report, fix the
root cause, re-trigger with a NEW `run_id` — never `resumeFromRunId` a
halted run; see Rule 7 for why):**

| final_status | Trigger | Returned diagnostics | Caller action |
|---|---|---|---|
| `refused` | `director_agent` validation failure: contract violates the schema, `pipeline.paths` missing for the declared type, `pipeline_type` unclassifiable, **or the tolerance screen fires** — an effectively-bit-identical tolerance (`cosine_sim` >= 0.99999 / `max_rel_err` <= 1e-7 / `max_abs_err` <= 1e-9) on an XMX-computable or reduction-heavy op (matmul-family, or any op that reduces over a contracted dimension). Such a gate silently forbids the DPAS/reordered-reduction directions that op class needs, so the run refuses up front instead of burning budget inside the baseline's scalar skeleton | `input_check` (contains `refusal_reason` + `refusal_recommendation` with a concrete tolerance proposal) | Discuss the `refusal_recommendation` with the user: relax the tolerance per the proposal (`cosine_sim` 0.999 is very safe; `max_rel_err` should be >= 1e-3, not 1e-4 — the harness's rel-err formula has a 1e-4 absolute floor and DPAS-vs-scalar deviation approaches 1e-4, so 1e-4 risks false failures), OR state explicitly that bit-identical output is a hard product requirement (e.g. argmax stability) — the search then excludes reorder directions by construction. Fix the contract, re-trigger fresh |
| `rejected_baseline_incorrect` | baseline fails its own correctness gate (Rule 7); OR (modules, Rule 13) the stage chain's outputs disagree with the reference / no `chain_check` was reported; OR (Rule 13 item 9) the start kernel fails the golden-ULT gate, or was neither measured nor reported as needing a port; OR a `stage_chain_dump` reference on a non-mega run or without a passing independent cross-check; OR (Rule 14) a support case without its references / case ULT, or whose baseline disagrees with them; OR TP shards that do not reassemble, an undeclared in-place write, a module that would not fit in device memory; OR (Rule 14 item 8) a shared golden-ULT input whose touched slice stays warm / unknown without `sweep_justification` | `rejection_reason` + `baseline_correctness` | Fix tolerance / reference bin / baseline / shards / contract outputs; give `touched_bytes_per_call` / `sweep_justification` |
| `halted_reference_suspected` | non-numerical hard evidence the frozen reference is corrupt (Rule 7) | `ref_suspicion_reason` | Replace the reference, re-trigger fresh |
| `halted_no_correct_attempt` | 3 consecutive functionally-incorrect attempts AND no correct attempt ever — dead tree | `consecutive_incorrect` + `human_hints` (driver-surfaced diagnosis: 1. `meta.tolerance` too strict for the output dtype — near-zero softmax outputs need a 1e-4 floor; 2. reference bin trustworthiness — was `output_matches_buffers`/`baseline_correctness.passed` actually true; 3. candidate direction genuinely wrong) | Work the `human_hints` in order, re-trigger fresh |
| `halted_environment_drift` | a node regressed <0.8x vs its base AND `envDriftCheck` confirmed GPU clock/thermal drift rather than a real design regression (3 rechecks: original baseline, base node, HW state) | `env_drift_diagnostics` | Let the GPU recover (clock/thermal), re-trigger fresh |
| `no_gain_over_start` | start-kernel run (Rule 13 item 9): no correct node is faster than the start kernel (or the start kernel is already at the roofline ceiling) | `start_reference` (start / chain latency, port node) + `best_partial_attempt` | Nothing to integrate: keep the start kernel; try other `hints`, a bigger budget, or stop |
| `start_kernel_port_failed` | start-kernel run whose start kernel needed a port: the port node failed correctness twice, or the budget ran out before a port was verified | `start_kernel_port_failure` + `start_reference` | Port the start kernel to the contract yourself (or fix `port_notes` / the contract), re-trigger fresh |
| `stopped_by_caller` | the caller wrote `{"stop": true}` to `<RUN_DIR>/control.json` (Rule 16) and no node qualified by then; nothing integrated | `caller_control` (what was applied, when, by whom) + `best_partial_attempt` | Nothing to do unless you want more: a fresh run, or resume the same `run_id` after removing the stop (Rule 16) |
| `design_loop_exhausted` | budget fully spent with NO qualifying node | `best_partial_attempt` (best non-qualifying node, if any); in a lite-mode pass also `lite_mode_escalation` | Decide: raise `budget.attempts`, improve `hints`, or accept the partial result. After a lite run: resume the same `run_id` (same contract, new `resume_epoch`) to continue in full mode on the same tree — see Rule 11 |
| `stopped_profiler_unavailable` | the caller set `optimization_strategy.require_profiler: true` and director_agent's profiler probe (step 2.8: preflight + real collections on a probe exe) found `profiler_level` below `full` (no per-kernel counters) -- stopped before the baseline, no attempt budget spent | `profiler_tools`, `profiler_level`, `profiler_warnings` (missing item + exact fix + who: sudo / docker / agent) + `reason` + `caller_action` | Apply the `profiler_warnings` fixes on the execution host (`dev.xe.observation_paranoid=0`; intel-metrics-discovery + libdrm2 in the image; `-knob target-gpu` on a multi-adapter host; `docker exec --privileged`), or drop `require_profiler`; re-trigger fresh. Without `require_profiler` the run continues at the available level -- report it per Rule 15 |
| `halted_infra` | an agent call in the Design Loop returned no result after the harness's retries (gateway 5xx, quota 429, aborted stream) — not a kernel or contract problem | `infra_failure` (`role`, `step`) | **Exception to "re-trigger fresh"**: once the gateway/quota recovers, resume the SAME `run_id` (same contract, new `resume_epoch`); the tree on disk is intact |
| `flagged` | integration could not complete due to environment/wiring defects (missing pipeline path on disk, build-env issue) — the kernel itself is fine | `output_contract.status` with the missing path/defect named | Fix the environment, re-trigger fresh |
| `rejected` (integration) | the already-verified kernel FAILS functional/regression in the real E2E integration (the only genuine kernel-side rejection after the loop) | `output_contract` with the failure detail | Diagnose the integration defect, re-trigger fresh |

**Profiling flag (every result after the director):** `profiling` is
`full` (every correctness-passing node of the pass has a hardware profile),
`partial` or `none`, with `profiling_detail` (`nodes_profiled`,
`nodes_considered`, `not_profiled` with each node's `hw_profile_status` and
`hw_profile_reason`, and the director's `profiler_tools`). `none` means the
search designed every attempt from the roofline and timings alone -- treat
its directions as unmeasured; `report.html` shows the same as a banner.
Gate on it, or set `optimization_strategy.require_profiler: true` to stop up
front instead.

**Non-status noise:** `report.html` generation failure is logged and NEVER
changes `final_status` — ignore it. `contract_fingerprint_mismatch` is a
resume-only signal (disk state from a different contract): if you ever see
it, the resume was attempted against a changed contract — stop, and start a
new `run_id` instead. Design-Loop candidate correctness failures are not a
halt at all (normal search; only `halted_no_correct_attempt` halts).

## Rule 9 (MANDATORY) — the default correctness gate is the standard; stricter gating needs an explicit user requirement

`gen_ult_config.py` fills a contract's tolerance section with
`DEFAULT_TOLERANCE_GATES = [("max_abs_err", 0.05), ("max_rel_err", 0.05)]`
when the contract leaves the metric unspecified: elementwise
**abs-OR-rel**, up to 3% of elements may fail the pair, plus mandatory
NaN/Inf and determinism gates — **no separate outlier-magnitude cap**
(removed 2026-09-09; see below). That default already
absorbs DPAS-vs-scalar reordering and low-precision-operand rounding; it is
what the framework's own healthy kernels pass with zero allowance.

**Loosened 2026-09-09** from `0.01/0.01` with a 10×-of-budget outlier cap,
after a real sycl-tla Q4_K candidate
(`q4k_gemv_sycltla_m48_n14336_k4096` run, node 1) failed correctness on
exactly 18/688128 elements (0.0026%, already far under the 3% quota) whose
disagreement traced to PyTorch's own bf16 reduction-order sensitivity at
near-zero-crossing, heavy-cancellation dot products — confirmed via an
independent from-scratch recompute (bf16-rounded weights, fp32 accumulate)
that disagreed with the SAME golden reference by a comparable amount at the
same points. A hard-zero-tolerance outlier cap stacked on top of an
already-generous quota punishes exactly this class of benign, data-inherent
floating-point disagreement, not a real kernel defect. The 3% quota alone
(a bug wrecking a large fraction of elements still fails) remains the only
exceedance guard, paired with the wider 5% base bar.

**Do not override it with a single strict metric** (e.g. `max_rel_err: 0.03`)
unless the product genuinely requires that exact property, stated up front in
the contract. Such an override silently changes the semantic: with the 1e-4
denominator floor, `max_rel_err: 0.03` demands an effective absolute
tolerance of 3e-6 on near-zero outputs — far below bf16 pipeline rounding —
and manufactures thousands of gate failures on outputs that are numerically
fine (the QSA sparse SDP pilot spent days chasing 482k "failures" whose
worst absolute error was 9.8e-4 across all 25M points).

If a candidate fails a user-chosen strict gate, first re-measure under the
default gate before treating it as a kernel defect; and when authoring a new
pilot contract, declare `tolerance: {metric: "default", value: 0.05}` (the
schema requires the field — omitting it is a director refusal, learned on
qsa_sparse_sdp_b70_v4) unless the user explicitly asked for a different,
named metric.

### Row invariance instead of bit-equality (multi-row / speculative-verify kernels)

A verify kernel that processes m rows (m changes per call, for example DFlash2's
adaptive width) is often required to be **bit-identical to the m=1 kernel** so
that speculative output equals plain decode. That gate rules out exactly the
designs that pay at small m: dequantize each expert once for all rows that
chose it, DPAS with M padded to 8, split-K with a different fixed order, fused
stages. In the MoE verify run that motivated this section, node 1
(expert-major dequant-once) was dropped for that reason alone, and the hc_mix
run could not try DPAS.

The target behind every one of these gates is a model-level one: the optimized
build must not flip the greedy token relative to the base build at positions
outside a near-tie (top-1 / top-2 logit margin above the near-tie margin). The
host engine's equivalence tests assert argmax with such a margin, not logit
bits. A kernel round meets that target with the checks below; it does not
need bit-identity with the base. Bitwise equality is a determinism contract,
needed where timing picks the path (batching, adaptive verify width), and
that is why item 2 below stays bitwise.

What the caller usually needs instead:
1. accuracy: the default tolerance against the reference output (the m=1
   kernel's output or the host oracle), same order of error as the m=1 kernel;
2. row invariance: row r's result does not depend on m or on the other rows'
   contents (bitwise), so the verify result does not change with the width the
   controller picked: declare `kernel.row_invariance {inputs, outputs}` and give
   support cases whose row-indexed inputs are row prefixes of the focus inputs
   (m=3 rows = the first 3 rows of the m=5 focus); `run_shape_cases.py` checks
   it bitwise. A prefix pair keeps each row at the same index, so it does not
   catch a kernel whose result depends on the row's position (observed: the
   compiler contracted `a + b*c` into an FMA in some unrolled row copies only,
   `-ffp-contract=off` did not stop it, so row 0 rounded differently from rows
   >= 1; in serving the token verified at row k becomes row 0 of the next
   call, and end-to-end output changed run to run). Also put a kernel test in
   the caller's repo that places a row with its own inputs (its own routing,
   for MoE) at every position of m = 2..8 with random neighbours and compares
   every output bitwise;
3. run-to-run determinism: the ULT's mandatory determinism gate.

The model-level check is task accuracy, not identical greedy text (one flip on
a near-tie changes the whole trajectory): run base and optimized builds on the
same box (driver / IGC versions change outputs), with every nondeterministic
engine stage made deterministic, and compare per-case flips (McNemar).
Example: Qwen4-35B-A3B DFlash2 on BFCL multi_turn_base, relaxed verify kernels
133 vs base 133 of 200, flips 10 vs 10, 45 of 45 same-box reruns identical.

Declare a bit-identical gate only when the product really requires spec output
== plain decode output byte for byte, and say so in `meta.hints` with the
owner's decision. Tolerance against m=1 plus 2 and 3 is the recommended
default for verify kernels.

## Rule 10 (MANDATORY) — `platform.backend` default is ESIMD; sycl-tla is Linux-only and strict when declared

`INPUT_CONTRACT.meta.platform.backend` (schema enum `sycl-esimd` /
`sycl-tla` / `auto`) chooses the kernel backend the Design Loop targets:

1. **Absent or `"auto"` → resolves to `sycl-esimd`.** This is the default
   for every contract that doesn't explicitly ask for sycl-tla.
2. **An explicit `sycl-esimd` or `sycl-tla` wins strictly** — the search
   follows the caller's declared backend, not a judgment call about which
   fits the kernel better.
3. **sycl-tla is Linux-only in this repo** (see
   `skills/kernel/kernel-developing/kernel_toolchain_skills/sycl-tla-build/SKILL.md`).
   On Windows: absent/`"auto"` silently resolves to `sycl-esimd` (no
   caller action needed — this is just the default doing its job); but an
   **explicit `"sycl-tla"` declaration on Windows is a `director_agent`
   refusal**, not a silent downgrade — `director_agent` checks this before
   the Design Loop ever starts, and the returned `refusal_reason` will name
   the mismatch. Re-trigger with `backend: "sycl-esimd"`/`"auto"`, or move
   the run to a Linux box, per the same "fix the root cause, re-trigger
   with a fresh `run_id`" discipline as every other refusal in Rule 8's
   catalog.
4. When resolved to `sycl-tla`, `design_agent` reads
   `sycl-tla-build`/`sycl-tla-dense-gemm`/`sycl-tla-quantized-gemv`
   (and `sycl-tla-sdp-prefill` for SDP/attention prefill) instead of the
   ESIMD skill tree — the two GEMM/GEMV op-family skills are sycl-tla's
   recommended path in this repo, and the SDP prefill skill is its starting
   point for attention; elsewhere sycl-tla is
   usable-if-requested but not recommended, and `design_agent` will attempt
   writing a new sycl-tla kernel from the library's own primitives before
   falling back to ESIMD (see `optimization-strategy/SKILL.md`'s "Backend
   selection" section for the full resolution rule).

## Rule 11 (OPT-IN) — lite mode: the switch, what it changes, when to use it

Lite mode is a shorter search for **simple** kernels. It is **off by
default** and only turns on when the caller sets it explicitly in the
Input Contract:

```json
{ "meta": { "lite_mode": true, "...": "..." } }
```

**What it changes** (and nothing else — the golden ULT, the correctness gate
of Rule 9, and the single timing count of Rule 5 are exactly the same as a
full run):

| | Full mode (default) | Lite mode |
|---|---|---|
| Design Loop attempt budget (`max_budget`) | 10 | **2** |
| impl_agent internal change-compile-run budget per node (`impl_internal_budget`) | 40 | **10** |
| Budget cost of a `macro` attempt | 2x | **1x** (so 2 = two real attempts) |
| design_agent's direction choice | full tree search | single highest-confidence, skill-documented direction per attempt |
| `optimization_strategy.mode` | default `stop_at_threshold` | same default (stops at the first qualifying node); an explicit `exhaust_budget_pick_best` is honored |

**When lite mode turns itself off** (the run then behaves exactly like a
full run, and the final result's `run_mode.disabled_reason` says why):

1. **`budget.attempts` is set explicitly.** An explicit budget always wins;
   `lite_mode: true` together with `budget.attempts` runs in full mode with
   that budget (and impl's 40-attempt budget).
2. **Any resume.** Lite mode applies to a run's **first pass only**. A
   `Workflow({resumeFromRunId})` relaunch (Rule 3's `resume_epoch` set, or
   attempt nodes already on disk) always runs in full mode: max budget 10
   (or `budget.attempts`), impl budget 40, macro 2x, with every node from
   the lite pass re-costed at full-mode rates. This is also the intended
   escalation path: when a lite run ends `design_loop_exhausted`, resume the
   same `run_id` with the **same** Input Contract (keeping `lite_mode` in it
   is fine — the flag is excluded from the resume fingerprint) and a new
   `resume_epoch`, and the search continues in full mode on the same tree.

**When to use it** — simple kernels, small fusions, or kernels whose share
of end-to-end time is small, where a quick good-enough result beats the best
possible one. Fewer attempts means the run may stop short of the optimum
that a full run would reach. "Simple" is defined by the roofline, using the
outermost bands of `workflow/tools/roofline_calc.py`'s ROI table:

- memory-bound with memory:compute >= 100x (rows 1-2,
  `extreme_mem_bound_100x` / `extreme_mem_bound_1000x`), or
- compute-bound with compute:memory >= 100x (rows 12-15,
  `extreme_compute_bound_*`).

`roofline_calc.py` reports this as `roofline.json`'s `lite_mode_fit`
(`simple`, `dominance_ratio`, `bound`). When lite mode is requested for a
kernel that is not simple, `director_agent` returns a warning in
`input_check.lite_mode_fit.warning` (surfaced in the run log and the final
result's `run_mode.lite_mode_fit`) — it **never refuses**, because the caller
opted in.

**How to tell which mode ran:** every final result carries `run_mode`
(`lite`, `lite_requested`, `disabled_reason`, `max_budget`,
`impl_internal_budget`, `macro_cost`), and `report.html`'s summary line
starts with `mode: lite (...)` or `mode: full (...)`.

### Latency floor: under ~5 us, roofline % stops mattering

`roofline_calc.py` adds a latency floor to the ROI model: 5 us per serialized
grid-wide sync (a launch on the critical path or an all-work-group barrier).
A single op whose node runs at or under 5 us is "low" ROI whatever its
roofline % -- the remaining gain is in fusing it with its neighbours, so if
you want that gain, give KO the neighbouring ops in one contract
(`kernel.stages`, Rule 13); for several ops the floor is 5 us x the
serialized syncs director estimates, and each node's real sync count lowers
its own floor (`skills/roofline/SKILL.md` "Latency floor"). What a low tier
does is unchanged (design strategy, ledger cap; never effort, never a stop).

## Rule 12 (OPT-IN, recommended for power-capped GPUs) — pass the clock the real workload runs at

The HW skills give peaks at a locked clock (PTL 12XE: 2100 MHz). A real
workload on a power-capped GPU does not run there. Measured on an unlocked
Xe3 PTL iGPU (65 W PL1, 70 W PL2, tau ~32 s) during a 7.7K-token LLM
prefill: ~1.65-1.7 GHz while PL2 applies, ~1.42-1.45 GHz once PL1 takes
over; the XMX-heavy optimized build clocked lower than the XVE-heavy
baseline under the same cap (~1.44 vs ~1.7 GHz). A % of a 2100 MHz roofline
then mixes kernel quality with the power state.

When the caller measured the workload's steady-state clock (LAIATH:
`.laiath/scripts/prefill_freq.py`, which samples only inside the phase being
optimized), pass it:

```json
{ "meta": { "clock": { "suggested_mhz": 1440, "power_state": "PL1", "os": "linux",
                       "clock_sensitive": true, "allow_unlocked": true,
                       "source": "laiath-prefill-freq" } } }
```

- `clock_sensitive: true` only when the caller's profile says the target
  phase is compute-bound (LAIATH rule: >= 80% of the phase time in
  compute-bound kernels). For a memory-bound kernel pass `false` (or omit
  `clock`): bandwidth does not scale with the clock.
- director_agent locks to `suggested_mhz` (saving the original range;
  the driver restores it on every exit path and reports `freq_restored`
  in the final result), or measures unlocked when `allow_unlocked` is set
  and the lock cannot be taken.
- Two roofline denominators are always reported: `roofline_pct` (measured
  clock, used for ROI tier and the roofline-ceiling stop) and
  `roofline_pct_nominal` (HW-skill locked clock, for cross-box comparison).
  See `skills/roofline/SKILL.md` "Locked vs measured clock".
- `freq_restored` in the final result: `true` (restored and read back),
  `false` (restore failed -- restore by hand with `tools/lock_freq.sh
  restore --from <TRACE_DIR>/freq_lock_state.json` or
  `an internal-only file -Restore <file>`), `"not_locked"`.

### Reuse first: dequant + oneDNN before a custom kernel

For a quantized GEMM-shaped op with a large M (prefill: many rows per
weight), the first thing to try -- before a Design Loop run -- is
dequantizing the weights into a per-call staging scratch and calling oneDNN
(bf16/fp16). It is a short integration, often the largest single win, and
it is the baseline a custom kernel must beat. Never keep the dequantized
weights alive across calls (`meta.constraints.no_persistent_weight_copy`,
default true). Then:

1. Reuse slower than the existing path: drop it, go to KO (lite first).
2. Reuse faster: keep it. If it is still below 60% of the measured-clock
   roofline, put the op on a "rewrite later" list and move to other ops.
3. Come back to the list (KO `lite_mode: true`, then full) only when the
   other ops stop yielding (e.g. two rounds in a row below 2% end-to-end).

Where reuse loses: few rows per weight matrix (decode; MoE experts with a
small M per expert), where writing the dequantized copy costs more than the
GEMM reads -- e.g. a 160-expert top-16 MoE at a 4096-token chunk gives ~410
rows per expert and ~1 GB of bf16 writes per layer-chunk; a fused in-register
dequant kernel wins there (`moe-quant-gemm-kernels`).

## Rule 13 (MANDATORY for modules, megakernels and multi-GPU) — say it in contract fields, never in hints

A request that is more than one op -- an attention block, a decoder layer, a
megakernel -- or that runs on several GPUs is only enforced when it is in the
Input Contract's fields. Words in `hints` / `task` ("please fuse into one
kernel", "use mono") are read by the agents but never enforced; director
accepts such a contract and says so in its description. When to ask for a
megakernel at all: `docs/mega-mono-applicability.md`.

1. **Mega = mono, at most 8 kernels.** `kernel.mega: true`, `kernel.mono:
   true` and `kernel.fusion_scope: "mega"` are the same requirement; set any
   one of them. Effect: the module must run as a megakernel design of at most
   `kernel.max_kernels_per_call` (default 8, at most 8) kernel launches per
   call per rank, every queue counted -- verify counts the launches
   (`workflow/tools/count_launches.py --max-kernels N`) and the driver rejects
   every candidate above the limit, whatever its speed; the run is a
   megakernel run (impl_agent also on the strongest model, design reads the
   megakernel skills). Why not exactly one: a latency-bound stage can need
   its own launch shape (Qwen4 QSA layer: a WG-specialized indexer front
   kernel plus a back-half kernel, 2 launches, beat the single kernel 147.4
   vs 179.8 µs; `megakernel-decode/references/case-qwen4-indexer-tp2-b70.md`).
   For exactly one launch set `fusion_scope: "one_kernel"` (or
   `max_kernels_per_call: 1`). Contradictions are refused (mega/mono true
   with `fusion_scope` `free` or `keep_stages`; `mega` and `mono`
   disagreeing; `max_kernels_per_call` without `mega`).
   `fusion_scope: "keep_stages"` = never fuse across the declared stages;
   `"free"` / absent = design_agent decides from the numbers (director's
   advisory `mega_candidate` may still steer it there).
2. **A module declares its stages and its yardstick.** `kernel.stages` (>= 2
   for mega/mono), one entry per existing kernel or tight op group, pipeline
   order, `allreduce_after` where the pipeline all-reduces. The perf
   yardstick is the chain of kernels the pipeline runs today:
   `baseline.stage_chain` (`callable`, and `launcher` for a multi-process
   baseline); without one, `baseline.no_chain_reason` (then every speedup is
   against the reference, and the report says so). director refuses a module
   with neither. benchmark_agent gates the chain's outputs against your
   reference (`chain_check`); a chain that disagrees rejects the run.
3. **Every output, including in-place writes.** List every output of the
   module in `output_bins`; a write into an input (KV cache, recurrent state,
   in-place residual) is an output with `inplace_of: <input name>` whose
   `path` holds the input's post-call state. The golden ULT gates every
   declared output; an undeclared write is never checked and is refused.
   Declare the production layout too: a tensor the pipeline keeps
   non-contiguous (e.g. an fp8 weight stored as a transposed view) gets
   `production_strides`. Dumping it with `.contiguous()` and no strides makes
   the kernel read a layout that does not exist in serving, and integration
   then needs a persistent weight copy (seen: ~18 MB per layer per rank).
4. **Reference.** You provide it (`output_bins`, the historical rule;
   `baseline.ref_source` absent or `upstream_reference`). For a mega/mono
   module ONLY you may dump it from the production chain instead
   (`ref_source: "stage_chain_dump"`): real weights and KV, the production
   quantization (never re-quantize, e.g. block FP8 stays block FP8), each
   rank's actual tensors as `rank_paths`, every output, known-bad paths off
   (oneCCL ARC all-reduce off; eager or graphs off for the dump). Do the dump
   yourself where you can (you know the hook point); benchmark_agent dumps
   through `stage_chain` only when the output files are absent. Then
   `baseline.ref_crosscheck` is required: an independent eager reference (not
   the chain's kernels or collectives), at least on a reduced case -- the
   chain is also the baseline, so its bugs would otherwise count as correct.
5. **Graph capture.** If the pipeline replays the kernel from a captured
   graph, set `kernel.capture_safe: true`: per-call values must live in
   device memory, and verify checks the slot source. Graph-level work
   (capture ranges, metadata refresh between replays) stays yours.
6. **Multi-GPU (`platform.tp`).** `tp.size`, `gpu_ids` in rank order, `comm`
   (`any | in_kernel_p2p | separate_collective`), `allreduces_per_call` /
   `allreduce_bytes` for the roofline. Every `io_buffers` shape is per rank;
   a sharded buffer gives `rank_paths` (one file per rank, taken from the
   pipeline's ranks when possible) and, where the reference is unsharded,
   `shard_axis` + `full_path` (`check_tp_shards.py` proves the split). An
   output without `rank_paths` is replicated: ranks must be byte-identical.
   director checks every card first (foreign processes, PCIe link, peer
   bandwidth, clock lock); the golden ULT runs one process per rank with
   Level Zero IPC buffers, like serving.
7. **Tolerance.** Leave room for a library all-reduce's summation order
   (XCCL vs single card) and, for MoE, for routing near-ties
   (`workflow/tools/topk_margin.py` on the router scores; with synthetic
   inputs, regenerate them instead). Per-output `tolerance` is allowed (e.g.
   exact for an index output).
8. **Big buffers.** Inputs of >= 4x L3 are kept as one copy in the golden
   ULT; mark another always-cold buffer `"sweep": false`. A module whose
   buffers do not fit the card's memory is rejected before the Design Loop.
9. **Continuing from an existing kernel.** When the run starts from an
   already-optimized kernel (an existing mega kernel, the kernel an earlier
   KO run delivered), that kernel is the comparison object: set
   `baseline.kind: "existing_kernel"` and `baseline.start_kernel.source_path`
   (the kernel as a golden-ULT slot; `needs_port` / `port_notes` when it does
   not run on this case as is, `origin` for the report). benchmark_agent
   measures it in the golden ULT; `target_speedup`, partial credit, the
   `exhaust_budget_pick_best` ranking and the reported speedup are over it,
   and node 0 is the start kernel. `baseline.stage_chain` stays the
   correctness oracle and the second number (`speedup_over_chain`). A start
   kernel that needs a port is ported by the driver's first node, whose
   verified latency becomes the reference. No node faster than the start
   kernel ends as `no_gain_over_start` (nothing integrated). Saying "start
   from the existing kernel" only in `hints` gates against the chain: a node
   1.1x faster than the chain is then `verified` even when it is slower than
   the kernel you started from.

Field reference: `workflow/contracts/input_contract.schema.json`,
`docs/contracts.md`. Integration failures end the run (`rejected`); there is
no loop back to the design step -- decide on a new run.

## Rule 14 (MANDATORY when serving has more than one shape) — one focus shape, declared support shapes

A kernel that serves several shapes (other M/N/K, batch sizes, context
lengths up to a serving limit such as 512K) is ONE run with ONE kernel: the
top-level `io_buffers` / `kernel.axes` are the **focus** shape, and every
other shape it must serve is a **support case** in `support_cases`. Shapes
that are only mentioned in `hints` / `task` are not gated, and a kernel tuned
on the focus alone can be wrong at another shape (32-bit offsets, SLM or
grid sized for the focus) while passing every gate.

| | focus (top level) | support case (`support_cases[]`) |
|---|---|---|
| correctness | the contract's tolerance, every output, every rank | **the same gate -- mandatory** |
| baseline | required (as today) | optional: timed where benchmark can (same timing method), skipped where it cannot |
| perf | the optimization target: `target_speedup`, roofline, partial credit and the final speedup all refer to it | loose: with a baseline, slower than it is a warning and more than **1.5x** slower rejects the node; without one, correctness only |
| who measures | benchmark (baseline), verify (candidate) | the same, one frozen golden ULT per case under `<RUN_DIR>/ult_cases/<name>/` |

```json
"io_buffers": { "...": "the focus shape, e.g. context 32K" },
"support_cases": [
  { "name": "ctx512k", "why": "serving upper bound (max_model_len)",
    "axes": { "context_len": 524288 },
    "io_buffers": {
      "input_bins":  [ { "name": "k_cache", "shape": [8192, 64, 2, 256], "path": ".../ctx512k/k_cache.bin" },
                       { "name": "v_cache", "shape": [8192, 64, 2, 256], "path": ".../ctx512k/v_cache.bin" },
                       { "name": "block_table", "shape": [1, 8192], "path": ".../ctx512k/block_table.bin" },
                       { "name": "seq_lens", "shape": [1], "path": ".../ctx512k/seq_lens.bin" } ],
      "output_bins": [ { "name": "output", "path": ".../ctx512k/output.bin" } ] } },
  { "name": "ctx4k", "why": "most frequent short-context bucket", "...": "..." }
]
```

1. **What you get.** The driver enforces it:
   - benchmark must report every case with its function -- the case's golden
     ULT and references, and the baseline agreeing with them wherever the
     baseline runs at that shape -- or the run is rejected before the Design
     Loop. A case baseline that cannot be timed is skipped, not a rejection.
   - a node is accepted only when verify (`workflow/tools/run_shape_cases.py`)
     shows every case correct, and no case more than 1.5x slower than its
     baseline where one exists (slower but within 1.5x: a warning in the log
     and in the node's `support_warnings`). The search optimizes the focus
     only; a support case may end far below its roofline.
2. **One kernel source; dynamic shapes at run time, static shapes as
   constants.** The same `kernel_slot.cpp` is built for every case. A
   **dynamic** shape key reaches it only at run time -- `ult_in_dim` /
   `ult_out_dim` / `ult_axis` (defined by the framework, not foldable) or the
   input data (`seq_lens`), as in serving. A **static** key is also a
   compile-time constant (`ULT_AXIS_<KEY>`, `ULT_DIM_<NAME>_<d>` in
   `ult_config.h`). Default: a key whose value differs between the focus and
   any case is dynamic, the rest static. Override with
   `kernel.shape_binding`: `"static": ["head_dim"]` makes a varying key a
   build configuration (one compiled variant per value, e.g. focus hd128 vs
   support hd256); `"dynamic": ["batch"]` keeps a key a run-time variable
   although every case has the same value. Keys are `kernel.axes` names or
   bin dims `"<name>[<d>]"` (`"x[0]"` = M of input `x`). A slot that reads
   `ULT_IN_SIZES` / `ULT_OUT_SIZES` fails the source check (it would be
   specialized per case build). Run-time dispatch to shape-specific paths
   inside the source is fine.
3. **Data per case.** Overlay on the focus, matched by name: list the inputs
   whose shape or file changes (omitted inputs, e.g. weights, reuse the focus
   file) and EVERY output with that case's reference. Names, order, dtypes,
   `inplace_of`, `sweep`, tolerance stay the focus'; case `axes` may only
   override keys the focus `kernel.axes` has. Under `platform.tp` a
   sharded input that changes shape needs this case's `rank_paths`. Produce
   the references the way you produced the focus reference (Rule 13 item 4
   for a dumped reference) -- references are mandatory for every case; for an upper-bound shape too big to dump from
   serving, synthetic inputs (fixed seed) plus a reference from the
   production kernel and an independent eager check are acceptable -- say so
   in `why`. `workflow/tools/shape_case_meta.py <contract> --check` validates
   the overlay before you call and prints which keys are dynamic.
4. **Choose few cases.** Each case costs a golden ULT build and run per
   verified node (impl runs a subset per iteration). Pick the serving upper
   bound plus one or two shapes that matter (a frequent bucket, the smallest
   one); do not list every M. Shapes between the cases are not gated.
5. **Memory.** Every case's buffers must fit the card once (inputs >= 4x L3
   are not swept); director rejects a case that cannot fit (e.g. a 512K KV
   cache on a single 32 GB card -- give it under `platform.tp`, or lower the
   bound).
6. **Integration.** The integrated kernel's eligibility covers the focus and
   every support case, up to the largest; shapes beyond the largest case keep
   the pipeline's existing path. Dynamic keys are passed at run time; a
   per-configuration static key means one compiled variant per value,
   selected at the call site.
7. **Serving range and boundary cases.** Give `kernel.serving_range` (e.g.
   `{"m": [2, 20]}`) when you know it: benchmark_agent then generates
   boundary cases at its edges and at the baseline's dispatch thresholds, and
   any design that changes the launch grid is gated on them (a grid change
   can win at the focus and lose at m=16). Give `pipeline.cold_bench` when the
   pipeline has an isolated cold-input bench of the kernel: every new best
   node is re-timed with it once (in-tree A/B, `optimization_strategy.in_tree_ab`).
8. **Shared inputs.** For an expert pool / KV cache shared in the golden ULT
   (`sweep: false` or >= 4 x L3), give `touched_bytes_per_call` when you know
   it (expert union x per-expert bytes; positions read x bytes per position).
   Below 4 x L3 benchmark_agent must make that slice cold (variants / L3
   flush); a warm slice is allowed only with `sweep_justification`, otherwise
   the run ends `rejected_baseline_incorrect` (every latency would be
   cache-inflated).

## Rule 15 (MANDATORY) — report missing profiling tools at the end of your optimisation report

A run continues at whatever profiling level the host offers -- `full`
(per-kernel counters + stall sampling + asm), `stall_asm` (no counters) or
`none` -- and never refuses for profiling (unless you set
`optimization_strategy.require_profiler: true`). Most of what is missing can
only be fixed by a user with sudo or docker rights, so it must not disappear
inside a result field:

1. **Before the contract (recommended):** run `bash tools/profiler_preflight.sh`
   (add `--collect tools/bw_probe/bw_probe.exe --result-dir <dir>` for one real
   collection) on the execution host, inside the container the run uses. It
   changes nothing and prints `OK` / `MISSING` + the command per item. Tell the
   user what is missing before the run if you can.
2. **After the run (mandatory, whatever you did before):** every result after
   the director carries `profiler_level`, `profiler_warnings` and, when the run
   was not fully profiled, `profiling_report_required`. Your own final
   optimisation report MUST end with a section titled
   **"Profiling 工具缺失 / profiling tools missing"** that states:
   - the level the run used (e.g. "no HW counters, stall sampling + asm only",
     or "no profile at all") and which conclusions are therefore inferred, not
     measured (`profiling_report_required.inferred_conclusions`: memory-bound,
     roofline pct, cache coldness);
   - what the user must do, as commands: the sudo sysctl and package installs
     (`sudo sysctl -w dev.xe.observation_paranoid=0`; intel-metrics-discovery +
     libdrm2 in the image), how to start or enter the container (`docker exec
     --privileged <container> ...`, or `--privileged` / `--cap-add PERFMON
     --device /dev/dri` at creation), `-knob target-gpu=<dGPU>` on a host with
     an iGPU (`profiler_warnings[].fix`, `needs` sudo / docker);
   - the nodes to re-profile or re-run once that is done
     (`profiling_report_required.nodes_to_reprofile`).
   Also report `noise_bound_nodes`, `in_tree_ab` verdicts and `cache_warnings`
   when present: they say which speedups did not survive a stricter
   measurement.

## Rule 16 (OPT-IN) — change the budget or stop a running run: control.json, softer than a kill

An upstream caller has three ways to cut a run short. Pick the softest one
that is fast enough:

| # | How | What the run does | Use when |
|---|---|---|---|
| 1 | write `{"budget": N}` to `<RUN_DIR>/control.json` | the round in flight finishes; from the next round on the budget is N. When `budget_used >= N` the loop ends as if the budget had run out: best node per `optimization_strategy`, integration, report | the plan changed (e.g. a perf batch needs the budget elsewhere) |
| 2 | write `{"stop": true}` | the round in flight finishes (its node takes part in the best-node pick); no new round; best qualifying node → integration wrap-up only → report | you need the run to end now but want its result |
| 3 | kill the run (`TaskStop` / stop the workflow) | ends at once: no best-node pick, no integration, no report, a locked clock is not restored | real urgency only; **you** clean up (restore the clock with `tools/lock_freq.sh restore --from <TRACE_DIR>/freq_lock_state.json`, delete half-built files, decide what to keep from `memory/nodes/`) |

- `<RUN_DIR>` is `<workflow_dir>/.runs/<run_id>/` (on the execution host in
  `exec_target` mode). Write the whole file at once (write a temp file, then
  `mv`), e.g. `{"budget": 4, "by": "perf-session", "reason": "batch replanned"}`
  or `{"stop": true, "by": "perf-session", "reason": "target met elsewhere"}`;
  `by` / `reason` are optional and land in the log and the report.
- The driver reads the file at the top of every round (a small agent call,
  the driver itself has no file access), so "now" means "after the round in
  flight": design + impl + verify of one node, minutes to an hour. A budget
  may go up as well as down; lowering it below `budget_used` ends the loop at
  the next check. Lite mode keeps its macro cost.
- Result: every exit after the loop carries `caller_control {applied[],
  stopped_by_caller, initial_budget, final_budget}`; `max_budget` and
  `run_mode.max_budget` are the final budget; report.html's measurement-trust
  card lists each change. A stop with a qualifying node returns the
  integration status as usual (`integrated`, ...) plus
  `caller_control.stopped_by_caller: true`; without one it is
  `stopped_by_caller` (Rule 8).
- Re-cost on your side: a run planned at budget 10 that you end at 2 has
  spent 2 (`budget_used`), not 10. A pipeline that charges its own budget by
  the planned KO size should re-charge by the actual spend (LAIATH:
  `skills/pipeline/laiath-kernel-reuse-levels.md` §6).
- The file stays in `<RUN_DIR>`: before you resume a stopped run, delete it
  or set `"stop": false`, or the resumed pass stops again at its first round.

## Shared GPU (RECOMMENDED when anything else can use the run's GPU)

When another job can use the same GPU during the run (a second KO run, a
kernel agent, a serving benchmark, a profiler collection), pass
`args.gpu_lock = "<absolute lock file path>"` (on the execution host in
`exec_target` mode; the same path for every job that uses that GPU). The
driver then tells every agent to run each GPU command through
`<KO_ROOT>/tools/gpu_lock.sh <lock> <role>-<node> timeout -s KILL <s> <cmd>`,
and the other jobs must use the same wrapper and lock file. Leaving it unset
keeps the prompts byte-identical.

- "Check that nothing else is running, then launch" is a race. Use the lock.
- The process doing the GPU work holds the lock. Never hold it from a watcher
  loop waiting on another session or process: an ssh ControlMaster session
  never exits, so a holder waiting on it deadlocks every later job (observed).
- Builds, codegen and ocloc asm dumps do not take the lock; one locked section
  is one test, one A/B block or one profiler collection.
- `<lock>.log` records WAIT / GOT / DONE per job. Attach it to the run
  report when timings look inconsistent.

## Remote execution target

Pass `args.exec_target = { ssh_host, container?, ko_root }` to `Workflow()`
when the GPU box you're targeting is NOT the machine your own Claude Code
session runs on (e.g. driving a remote Linux GPU box from a Windows
session). `ssh_host` and `ko_root` (the absolute path to this
`kernel_optimizer` checkout ON the execution host) are required; `container`
is optional — omit it to run directly on the host. When set, every agent
step that builds/benchmarks/verifies acts on that host over SSH via
`<KO_ROOT>/tools/ko_exec.sh` (`run`/`put`/`get`) instead of locally — see the
"REMOTE EXECUTION TARGET" note the driver appends to every such agent's
prompt for the mechanics. Leaving `exec_target` unset keeps the workflow
byte-identical to today's fully-local behavior.

**One-time execution-host setup** (do this once per box, before the first
`exec_target` run against it, or whenever the checkout may be stale):

1. `git config --global --add safe.directory <ko_root_of_the_LAIATH_checkout>`
   on the execution host (or inside the container, matching wherever the
   LAIATH checkout actually lives) — a container-mounted checkout is owned
   by a different uid than the container user by default and git refuses to
   operate on it otherwise.
2. Sync the target's LAIATH checkout to the commit you're actually testing.
   If the execution host has no outbound network (common for a locked-down
   GPU box), `git fetch`/`pull` from the real remote will hang/fail — instead
   create a local bundle of the missing commits (`git bundle create
   <file> <remote_head>..<local_head>`), upload it with `ko_exec.sh put`,
   then on the target: `git fetch <bundle_path> main:incoming && git merge
   --ff-only incoming` (fails loudly, not silently, if it isn't a
   fast-forward — resolve before proceeding, don't force it).
3. Upload the `kernel_optimizer` tree itself to `ko_root` with `ko_exec.sh
   put` — this is a separate, plain-file copy, NOT a git checkout (the box
   may have no path to the internal kernel_optimizer remote either). Exclude
   any `*.exe`/`*.dll` (prebuilt Windows tool binaries, irrelevant on Linux;
   the probes are rebuilt from source in step 4).
   Also exclude the root `embargo/` directory when it is inside what you copy
   (internal Windows tool kits; large and irrelevant on Linux).
4. Build the probes for the box's device target (prebuilt binaries are not
   tracked, so this is mandatory: e.g. `bash tools/bw_probe/build.sh bmg`,
   `bash tools/xmx_probe/build.sh bmg`, `bash tools/xpu_card/build.sh bmg`,
   `bash tools/cache_probe/build.sh bmg` for any BMG-die part including
   B60/B70; skip any whose .exe already exists and is newer than its .cpp) via `ko_exec.sh run` — needs the oneAPI
   env (`source /opt/intel/oneapi/setvars.sh --force < /dev/null`, both
   scripts already do this themselves) and `icpx` on the execution host.
5. **Frequency-lock privilege gotcha**: `tools/lock_freq.sh` needs
   root-writable sysfs freq files. Try it un-privileged inside the container
   first; if it fails (read-only `/sys` in the container — common), fall
   back to running it directly on the **host**, not the container, via
   `ko_exec.sh run <ssh_host> ""` (empty container). Watch for a path trap
   here: `ko_root` (e.g. `/work/kernel_optimizer`) is very often a path that
   exists ONLY inside the container's own writable layer, not a bind mount
   visible on the host filesystem — running `lock_freq.sh` at that same path
   directly on the host will just fail with "No such file or directory". If
   so, separately copy `tools/lock_freq.sh` (and its CRLF stripped, per this
   repo's `.gitattributes`) to a real host-native path via `scp`/`ko_exec.sh
   put` with no container argument, and run it from there instead.

**Post-run pull-back order**: once the run finishes, pull the remote
`workflow/.runs/<run_id>/` directory back with `ko_exec.sh get` into this
repo's own local `workflow/.runs/<run_id>/`, THEN run
`copy_agent_transcripts.sh` locally exactly as Rule 2 already describes
(unchanged — the harness-side transcript directory it reads from is always
local to your own session, regardless of `exec_target`).

## Relationship to `<KO_ROOT>/CLAUDE.md`

`CLAUDE.md` states the same post-run rules but only reaches a session whose
working directory is already inside `kernel_optimizer`. This file is the
single portable copy for upstream callers; if the underlying mechanism
changes (e.g. a future harness version that threads the transcript path into
`args` directly), update this file — there is no second copy to keep in
sync.

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
