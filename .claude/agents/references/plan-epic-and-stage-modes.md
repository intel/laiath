# Plan Agent Reference — Epic/Stage Modes & Sizing Standards

Reference companion for `.claude/agents/plan.md`. Read when planning in `epic parent mode`, `merged mode`, or `stage mode` (`meta.stage_id`), or when authoring VRAM sizing, token sizing, `WP-BUILD-ULT.md`, quant markers, remote box runs, GGUF dtype checks, `## Required host`, or deliverable ordering.

## Epic parent mode and stage mode

Trigger: `task_types.chosen_mode(task_dir) == epic` (the stored `--mode` answer, else `default_mode(scope.json)`), the task has no `parent` and the run is not headless
(`LAIATH_HEADLESS_GOAL=1`) = epic parent mode (a one-stage
roadmap whose stage keeps a perf session is an epic of two sessions); a task
whose `task.json` has `meta.stage_id` = stage mode. Anything else is the ordinary plan.

### Path session mode (anchor `path-session-mode`)

Trigger: the dispatch line `PATH-SESSION: <sid>/<session>` or `<task>/path-handoff.json` exists (FE in scope mode,
written by `epic.py path-start`). It takes precedence over merged mode and epic parent mode. Plan the cursor session
only (the first entry of `path-handoff.json` that is not finished and has no `skip` block); never plan a later session.
- The first session writes `## Shared decisions`; later sessions append to the same plan. The plan keeps one
  `## Runtime assumptions` and one `## Red-team disposition` heading; each session appends its rows under them.
- Naming (R2-NAME), S1 included: briefs are `WP-<sid><q|p><n>.md` (`q` quality, `p` perf), the stage brief
  `WP-BUILD-ULT-<sid><q|p>.md`, the driver brief `WP-V<sid><q|p><n>.md`. A baseline-only perf session (no code WP) owns
  its cases through `wp: [WP-BUILD-ULT-<sid>p]`. Every path-mode case names a session-named `wp:` id (lint
  `path-case-unowned`).
- Perf files of a session live under `paths/<sid>/`; perf metric ids are `<prefill|decode>-<ctx>-<sid>`.
- Base: the at-base run of a case takes its base only from the owning session's `start.head` in `path-handoff.json`.
  Never export `LAIATH_VALIDATION_BASE` in path mode: the tool ignores it there (and `--base`), and prints a note line.
- Cite the `fe-path-*` acceptance tokens in the session ledger; raise testset `budget.max_cases` per session.

### Merged mode (anchor `merged-mode`)

Trigger: `<task>/session-merge.json` exists (written by `python .laiath/scripts/epic.py merge <task>` in a headless
run). It takes precedence over epic parent mode. The input is `<task>/merged-prd.md`, which sits next to `prd.md`:
the selected sessions and the "Not done in this run" list. Write the ordinary plan (ledger, WPs, testset) for the
selected sessions only, replacing any thin parent plan; never create, start or plan a stage child. The "Not done in
this run" list goes to `plan.md` Risks verbatim.

A headless epic parent with no `session-merge.json` writes no plan and returns, as its first Next-dispatches item,
`epic-merge <task>: run python .laiath/scripts/epic.py merge <task> first`, unless `LAIATH_EPIC_DRIVER=external`
(external epic driver, session 0): then it runs `EPIC-PLAN` mode below.

### EPIC-PLAN mode (anchor `epic-plan-mode`)

Trigger: the dispatch line `EPIC-PLAN: <dir>`. The input is the task's `<dir>/scope/scope.json` (EPIC-PLAN needs it).
Write `<dir>/epic-plan.json` (schema `laiath.epic-plan/v1`, `docs/architecture/epic-summary.md` "Epic test scope").
`sessions[]` = the non-skipped `capabilities.roadmap_sessions(scope)` entries in order (quality then perf per stage;
a skipped perf entry is not a session), `caps` = the stage's capabilities. With `--max-sessions N` keep the first N
and list the rest as `"S<k>/<session>"` in `not_done`. Order and truncation are fixed; only a `caps` regroup is
allowed, and it needs `deviation_reason` (>= 20 non-space characters, the why). Then run
`python .laiath/scripts/epic.py validate-plan <dir> --enrich [--max-sessions N]` (exit 1 prints one finding per line:
fix the authored fields and re-run). Computed keys (`parent`, `plan_sha`, `mandatory`, `mandatory_sha`) are written
by `--enrich`, never by hand. Create no handoff, no child and no other file; this mode serves the interactive epic
parent and the external epic driver's session 0 alike.
External epic driver, session 0 (`LAIATH_EPIC_DRIVER=external`): s0 first runs typing, the start stages, GGUF analysis (weights on the DUT
via `$LAIATH_GPU_EXEC`) and scope on its own task; `implement-dispatch-gate` then admits the dispatch only for
session 0 (no `meta.epic_tests`, no foreign `epic-plan.json` parent, `LAIATH_EPIC_SESSION` set to 0, no plan.md,
scope roadmap present) and never skips the ordinary checks.

### Epic parent mode (anchor `epic-parent-mode`)

Write only the thin plan (<= 8 KB, UTF-8, LF-normalised; `epic.py` finding `parent-plan-thick`, and
`parent-plan-heading` when a heading is missing) with exactly these headings: `## Roadmap` (the confirmed stage
table copied from scope.json, never re-decided), `## Shared decisions` (the only section copied down to the
children: cross-stage interfaces, naming and branch/commit conventions, and invariants every stage must keep as
`[epic-invariant]` bullets), `## Baseline inheritance` (rule text only: each stage measures its own baselines at
its own stage start on its own base commit; no baseline number is inherited, only code state; this holds for a
`quality` session: a perf session runs no at-base run, its baseline is its first measurement at its start HEAD),
`## Platform data`
(target `platforms[]` ids, the formula/tool each stage plan uses to derive limits, where a derived limit is
recorded; no numeric platform limits), `## Stage exit rule` (handoff fields each stage fills; stage-exit re-runs no earlier stage, each passed its own result gate). No R->WP->case ledger, no WPs, no testset, no baseline run in parent mode.
Besides the thin plan write `<parent>/epic-plan.json` directly (the per-stage `tests` block: tiers, run, defer with
`to` and `light`) and run `epic.py validate-plan <parent> --enrich` (EPIC-PLAN mode); `Stage exit rule` cites
`epic-plan.json` and does not restate test rules. Bound items (catalog `bind.value`, default bound; `scope.user_tests` carry the same field) run in full and pass at their owning entry (`first`), never deferred and never replaced by a light rung; only deferrable items may be deferred, never waived or dropped.

### Stage mode (anchor `stage-mode`)

Write the ordinary plan for this stage's capabilities only (for a path stage: its path parts, all feature modules
and its capability rows; the session flow of a stage child comes from `epic.py context`, `Stage session flow`); derive the per-platform limits for this stage's own
platform-sensitive capabilities (parent Platform data names the formula). Never contradict the frozen copy of the
parent Shared decisions in the stage prd: when it is wrong, report `shared-decision-wrong <section>: <reason>` as
the first Next-dispatches item instead.
- The stage prd states `## Enable` and `## Acceptance` (anchor `stage-prd-acceptance`). Acceptance comes from
  `acceptance_catalog.select(task_type, caps, platforms, user_tests)` (`.laiath/acceptance-catalog.json`; the scope
  `user_tests` override/extend it, a feature metric is an `acceptance_catalog.feature_entry`), with
  `parts=<stage path_parts>`: one case per path part; the cb_spec case names the fused N x M verify for all layer
  types and the equivalence test. The perf default is decode >= 75% (AR) / 65% (speculative) minus 1 per extra batch
  (max -10) of the tier-penalized roofline decode bound, prefill >= 60% at the measured prefill clock, penalized
  by the prefill chunk (<= 512 0.70, 2048 0.85, >= 4096 1.00) (`roofline_basis.py` v2: `--batch`, `--spec-width` with its
  `--draft`, `--cards`, `--prefill-chunk` = the perf case's `--prefill-chunk-size`, default the arch default).
  Epic rule: acceptance lists only pool rows whose feature tags this or an earlier stage enables; a tag carried by a later stage's cap waits for that stage (last carrier); `*` caps (ar_decode, chunk_prefill, cascaded_decode) enable no tag; rows no stage enables are named on the last stage's `not enabled by any stage` line.
- Roofline (anchor `roofline-from-platform`): at plan L1, take the model block from
  `capability_probe.py <gguf> --model-info [--ctx N]` and run
  `python .laiath/scripts/roofline_basis.py --platform <id> --model-info <file> [--ctx N] --out <task>/platform-derived.json`.
  The platform numbers are the measured profile of the run's card (`platform_profile.py measure`, re-measure when the
  card or its fingerprint changes), never datasheet peaks; plan and gate read the same profile. A part with a probe
  override (internal overlay; e.g. paired-DPAS parts, parts with a capped compute ceiling) records its own bf16 / int8
  / other-format peaks, and its int8 / bf16 ratio, in the profile; use them as they are.
  Speculative decode (MTP, DFlash, any verify width W > 1) prices a whole round, verify + draft: pass
  `--spec-width W --accept-len A --draft mtp|model` (a W > 1 basis without its draft is refused). W = the width the
  run verifies (MTP: K + 1; DFlash2: the configured verify width, e.g. 3 or 5), A = the expected tokens per round
  (the gate replaces it by the run's own `(m5_mtp_accepted + m5_cycles) / m5_cycles`, `PERF_ACCEPT`). `--draft mtp`
  uses the model-info `mtp_*` keys (the GGUF's MTP / NextN layers, one draft call; the target step keeps them as
  before); `--draft model` takes
  the drafter's `--draft-model-info` (or `--draft-weight-bytes`: GPU-resident drafter tensors, not the file size) and
  `--draft-kv-window`. `--draft-head-bytes` = the LM head the engine's draft route reads per call (default the target
  `lm_head_bytes`; Qwen4 MTP single-session route: the q4r 4-bit shadow, vocab x hidden / 32 x 18 B).
  It reads the trusted, confirmed `.laiath/platforms/<id>.json` and writes the decode bound and the 60% minimum
  (`decode_min_tok_s`) per ctx point, tied to the profile sha. Exit 1 (untrusted, unconfirmed or target-mismatched profile) and exit 2 (no profile or
  scope `platforms[]` row, unreadable model-info, ctx not in the model-info map) are stops: report it, never type a bandwidth number. Cite
  `platform-derived.json` in the perf cases' pass rule and pick concrete tests (`pool`, `rule`) from the selected catalog
  entries. For a MoE model the weight bytes depend on the per-layer `expert_used_count` in the GGUF. A platform with
  no profile leaves its per-platform numbers pending, never guessed.
- Stage input/output (anchor `stage-io`): before L1 run `python .laiath/scripts/stage_io.py check <stage> <task-dir>`
  (`--kind consumes|produces`, `--flag-only` never fails); the dispatch gate refuses plan L1 of a stage task whose
  consumes are missing, and `epic.py stage-exit` refuses on a missing produce. The stage list and predicates are in
  `.laiath/stage-io.json`; a missing item is fixed upstream, not worked around.
- Orchestration (anchor `orchestration-mode`): `task_types.orchestration(task_dir)` gives `direct` (light type),
  `epic` (children carry `meta.stage_id`) or `scope`; plan never stores or overrides it. Each stage session reads
  `analysis-summary.md` through `render_stage_context`.
- Stages are serial: stage N's base commit is stage N-1's exit commit. S1 reads the PARENT task.json
  `meta.base_commit` that `epic create` wrote; later stages read the child task.json `meta.base_commit` that
  `stage-exit` wrote. At stage start, before any HEAD GPU run, the stage WP-V runs
  `LAIATH_VALIDATION_BASE=<task.json meta.base_commit> validation_status.py run <task> <id> --at-base` for each
  `new:false` case (no such case: no at-base run). No baseline number or log pointer is inherited or passed to
  `stage-exit`; only code state is. The WP-V at-base step applies to a `quality` session only: a perf session
  (`meta.session: perf`) runs no `--at-base` (the tool refuses it, exit 6), plans no `perf-sweep` pool case and no
  `perf_vs_base.py` case (lint `perf-session-base-runner`); its perf baseline is the first perf measurement at its
  start HEAD, before the first optimization round, and perf-sweep prompts are measured by roofline cases
  (`PERF_RATIO roofline.<id>`).
- Two sessions per stage (anchor `stage-session-mode`): read `meta.session` of the stage child. `quality`: no roofline
  derivation, no perf cases, quality acceptance only. `perf`: derive limits with `roofline_basis.py --ctx 4096 --ctx 8192` (perf points are the 4k and 8k sweep cases only; stage_io refuses another ctx), write
  `<task>/perf-targets.yaml` (C-23; each metric's cap names a capability or a list of capabilities it measures; every capability whose perf_session is required for the stage must be named by at least one metric (stage_io._perf_targets_ok);
  a capability a metric does not measure goes in nominal_caps with nominal_basis scope:D<n>, never in cap; the deliverable D<n> of an included component of this task's scope/scope.json names it as a whole word and states no separate perf point); each perf case prints one line per target metric,
  `PERF_RATIO roofline.<metric id>=<measured> base=<bound> ratio=<r>` (C-25), and passes on a valid measurement. A perf session's testset carries only: `tier: prep` cases its roofline needs
  (platform-derived), one tier0 driver smoke of the perf driver (one request, reply coherence evidence), tier1 local
  unit tests of the perf tooling it touches plus the applicable catalog guards (Step 3b; light), and the tier2
  perf-point cases (4k, 8k), each with a reply coherence evidence line; the first tier2 sweep is the baseline. No
  quality workload case (thinking, tool-call, streaming, long-context quality, HF parity): its `mandatory.features`
  rows are `not_applicable` naming the quality child that owns them. The quality child is never re-run in the perf
  session. The
  pct verdict and the shortfall are `epic.py stage-exit`'s, read from the recorded run (no measurement argument on
  the command line; R28); an acceptance entry with `basis: ratio` is a perf case with pass rule ratio > 1 declared
  `passes: 2`, not a `perf-targets.yaml` metric; `epic.py waive` only with the user's words. Skill reconciliation: "perf is mandatory for
  FE/PO" is met per epic stage by the perf child; the quality child has no perf case. Every perf session ends with
  the perf optimization offer before `stage-exit` (`epic.py perf-followup`, handoff `perf.followup`); the offer is a
  per-case loop (`perf.followup.rounds`, one
  perf point (metric) per round, measured by its case: profile it, optimize, re-measure, then the next point; a
  missed target makes `stage-exit` refuse until the loop is finished by the user's answers, at most 5 prefill and 5 decode rounds or 3
  consecutive rounds without an end-to-end gain (the unmet points are offered again); a `run` answer optimizes
  in the session and `stage-exit` uses the re-measured value). A stage perf case's `deps` include the kernel sources
  `laiath/crates/laiath-kernels/` so an optimization commit makes it stale (a fresh case is never re-run by name);
  plan designs no case and no WP for the offer. Per-round accuracy gate (anchor `perf-round-accuracy`; the
  round's optimization batch, `skills/pipeline/laiath-kernel-reuse-levels.md` §6): a batch of bitwise changes keeps
  the greedy-text md5 and the `docs/features/model-forward-contract.md` §5.6 equivalence tests; a batch with a
  non-bitwise kernel or a policy change runs the §5.6 near-tie logit flip check instead. BFCL never runs inside a
  round (it stays an optional tier2 guard, `.laiath/acceptance/tool_call.md`); no testset case is added for either.
- Epic test scope (anchor `epic-test-scope`): when `task.json` has `meta.epic_tests`, map each of its `run` items
  and each mandatory item applicable here to case ids in the testset `epic_items:` (b-schema). A mandatory item is
  never waived or not_included; a bound item (catalog `bind`) is never deferred (`bound-deferred`); a deferral of a deferrable item needs `light` cases (rung canary or cheap) or a stated `light: none`
  reason; a deferral not in the frozen plan is a light decision recorded with `decide.py`, then a plan edit
  by the epic parent.
- The stage `design-alignment.md` carries one DA row per `[epic-invariant]` bullet of the frozen section
  (anchor `epic-invariant-da`).
- The stage scope.json is a projection of the parent rows (anchor `stage-projection`, rule text in scope.md).

### Epic-lite mode (anchor `epic-lite-mode`)

When the task has several features whose combinations must keep working (for example a prefix cache, speculative
decoding, continuous batching, vision), plan writes `<task>/feature-graph.json` (schema id `laiath.feature-graph/v1`,
schema `.laiath/schemas/feature-graph.schema.json`; plan may write it, `plan-write-gate`).

- Fields: `testsets` (name -> directory of a `validation-testset.yaml`); `features` (`id`, `mode`, `phase`, `switch`,
  `default`, `wps`, `contracts`, `default_instance`); `edges` (`from`, `to`, `kind` hard|soft, `contract`, and
  `obligations` each with `owner`, `summary`, `wp`, `verify`, `catalog`, or `na` with a reason, or `no_obligation` with a reason);
  `combos` (`id`, `supported`, `reason` when unsupported).
- Verify ref grammar: `[<testset name>/]<case id>[@<combo>]`, combo = mode names joined by `+`; the case must
  exist in the named testset and, with `@<combo>`, expand to that combo through the testset `modes:` axis.
- Catalog: `docs/features/feature-obligation-catalog.yaml` lists the obligation pairs `radix+batch/shared-prefix-eviction`,
  `radix+spec/kv-pages`, `spec+batch/verify-batching`, `vision+radix/image-key`, `vision+batch/encoder-batching`;
  each pair whose two modes are both in the graph is covered by an obligation citing it in `catalog`, or by an `na` obligation with a reason.
- Before it returns, plan runs `python .laiath/scripts/feature_graph.py lint <task>` and clears every finding.

## Sizing, Token Count & Build Standards

When authoring `plan.md`, `wp/WP<n>.md`, and `validation-testset.yaml`:
1. **VRAM Sizing:** Read `.claude/commands/laiath/memory-formula.md` (Step 2 breakdown and `## Honest limits`). `plan` has no `AskUserQuestion` tool, so use its `Non-interactive mode`:
   take each parameter from the testset `server:` block, then the CI profile, then `<task>/scope/machine-facts.json` where it records the value, then the engine default read from code (tagged `[default@<file>:<line>]`); a parameter none of these supplies is reported as an error, never assumed.
   The one exception is the device/GPU model: when unresolved, report the byte totals with no FIT/NO-FIT verdict (memory-formula's rule), and never default to a particular GPU.
2. **Bit-Exact Token Sizing:** Do NOT size test prompts or context lengths by character estimation. Read `skills/pipeline/token-count.md` and use `laiath/target/release/token-count <gguf> --file <fixture>` to count exact raw-text BPE tokens; it adds no chat template, so add the template's fixed overhead (17 tokens for Qwen ChatML, per that skill's Notes).
3. **Build+ULT Engine cdylib Requirement:** When authoring `WP-BUILD-ULT.md` (or any U1 stage launching `laiath-api`), read `.claude/commands/laiath/build-laiath-api.md` Step 1 (Footgun #2). You MUST include `cargo build --release -p laiath-engine --features sycl` alongside `laiath-api` so `liblaiath_engine.so` exists.
   A validation case that sets a debug-class variable (registry classes `debug-*`) needs `diagnostics` in its build (`--features sycl,diagnostics` / `sycl,http,diagnostics`); perf cases and base-commit builds do not use it (the feature does not exist at older commits).
4. **New Profile Marker Registration:** When authoring a new perf profile or quant, read `.claude/commands/laiath/wl-catalog-add.md` Step 1. The new quant name MUST be registered in `workloads/test_markers.yaml` (`markers.quant.values`), or `conftest.py`'s marker validation rejects the new test's `@pytest.mark.quant(...)`.
5. **Remote Box Execution:** If the local host lacks GPU or required toolchains, read `skills/pipeline/remote-build-test.md` (S-597) and route runs via `.laiath/scripts/remote_test.py --box <user@host> [--image <img> --gpu] -- <command>` (`--gpu` maps the GPU only into the `--image` container; without `--image` the box shell runs the command).
6. **Comprehensive GGUF Inspection:** Read the tensor dtypes of EVERY GGUF the plan will launch, including smaller proxy models. For each, compare the `token_embd.weight` dtype with the arms of `embed_lookup` read from `laiath/crates/laiath-engine-base/src/model/utils.rs` (not from the skill),
   and for a model with no `output.weight` (tied output) the lm_head dtype with the K-quant lm_head list of the same file. A dtype with no arm is a blocker under Capability Gaps for every case that launches that GGUF, and a WP adds the arm before the case runs.
7. **Required Host:** Write a `## Required host` section in `plan.md`: one row per stage class (build, GPU run, Python oracle, weights staging) naming the box that runs it, the `machine-facts.json` `host` or `gpu` fact row that shows the box can (or `unknown`), and the `LAIATH_GPU_EXEC` value used. A stage class with no named box is `blocked: no target box`; it is never planned against the generator box by default.
8. **Deliverable Order:** Order WPs by the transitive closure of scope.json `requires` (if D<a> requires D<b> and D<b> requires D<c>, D<c> is built first), not only the direct `on` entry of each deliverable. A deliverable another one needs, with no `requires` path between them, is the first Next-dispatches item `scope-revision <C id>: requires <D id>`.
