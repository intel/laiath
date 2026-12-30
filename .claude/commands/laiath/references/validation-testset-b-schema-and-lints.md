# Validation Test Set — Per-Task Artifact Schemas & Lint Rules (§7–§7d)

Extracted reference module B for `.claude/commands/laiath/validation-testset.md`.

## 7. Per-task artifact schema

Three artifacts, all under `.laiath/tasks/<task>/`: the design yaml (this
task's cases, written once by `plan`, edited by `implement` only to fill
`anchors`), an append-only run log, and a derived status view rebuilt by
`validation_status.py` after every dispatch. Results never live in the
design yaml — see §7b/§7c.

**Thinking in the request.** Every designed case that sends a chat request sets thinking ON or OFF explicitly in the request payload (per-request flag, e.g. `"thinking": false` / `chat_template_kwargs.enable_thinking`). No case relies on the server or template default, and no case uses a server env such as `LAIATH_DEFAULT_THINKING` to stand in for the per-request flag. The only exception is the ME thinking-default case (and the 2b known gap below).

**ME thinking-default case.** One request with no thinking flag. Expected = the GGUF chat template's default when `enable_thinking` is undefined (renders `<think>\n` => thinking open/ON; renders `<think>\n\n</think>\n\n` => closed/OFF). Evidence = the rendered prompt tail (e.g. `LAIATH_DUMP_PROMPT_IDS` / verbose prompt) or the response's reasoning block, compared with that expectation. Known gap: ModelEnable 2b's `laiath_capture_hidden.py` sends no per-request flag yet (BENCH change deferred); until then the testset must state how 2b gets thinking OFF (e.g. the server env) and why the in-request rule cannot yet apply to it.

### 7a. `validation-testset.yaml` (design, mechanically checkable)

A `tier: tier0` case runs in the tier0 sweep (and again in `--tier all`); a
`tier: tier1` or `tier: tier2` case only in its own tier sweep (and `--tier all`).
Legacy `tier: smoke` / `tier: full` values are still read (smoke = tier0; full =
tier1 or tier2 by the heavy rule) but are never written. This file also serves as the `.laiath/workflow.md` Rule 3
pre-test record.

```yaml
schema: validation-testset/v1
task: <task-slug>
task_type: [FE]                 # FE|ME|BF|PO|MAINT; list = union of rules
pass_policy: explicit           # v2: passes are declared per case (default 1); absent -> lint passes-legacy-testset
target: {model: <name>, gguf: <path>, profiles: [<ci-profile>...],
         feature_gguf: <path>}   # feature_gguf: FE with its own weights only; triggers lint gguf-analysis (plan Step 0)
deps: ["laiath/**", "workloads/**"]        # paths whose changes can stale a case's result
deps_exclude: ["doctor/**", "**/*.md"]  # floor: plan always seeds at least these 2; a task may add more, never remove them
coverage:                       # feature aspect -> case ids (every aspect >=1 tier0 case)
  - {aspect: "A1 <text>", cases: [C01]}
change_class: extension        # extension | algorithm (plan judges from scope/GGUF facts); algorithm needs a case with `design:`
change_evidence: "<scope/GGUF facts cited by plan>"
mandatory:                      # per §2 rule -> case ids, or {waived|not_included: "<reason >= 15 chars>", user_quote: "<verbatim, FE/PO>"}
  perf_sweep: [C07, C08]        # waiver shape: {not_included: "<reason>", user_quote: "<verbatim>"} (`waived` also accepted)
  features:                     # FE/ME/PO: every Level-1 id -> case id(s) or {not_applicable: "<reason >= 15 chars>"}
    thinking: C03
    tool_call: {not_applicable: "supports_tools_for(arch)=false, 422 tools_unsupported_for_model"}
  guards:                       # ME / own-weights FE: every applicable catalog guard (acceptance_catalog.py guards; model-bound guards in the first stage only) -> case id, or not_applicable with a reason (guard-uncovered, guard-na-reason; agents/plan.md Step 3b)
    g-render: C09
epic_items:                     # only when task.json meta.epic_tests exists (epic child); see docs/architecture/epic-summary.md
  quality-me-2a: [V03]                                   # run here -> case ids
  u-long-ctx: {deferred_to: "S3/quality", light: [V05]}  # deferrable items only (bind.value); light cases: rung canary|cheap or scale_of
cases:
  - id: C01
    title: <text>
    provenance:
      pool: catalog|perf-sweep|bfcl|playback|modelenable|conformance|new
      pid: <provenance id, §4>
      anchors: [<file>:<line>, ...]   # catalog row line + stage/script line (or script:line)
    new: false
    prompt_source: <path>#<key>       # REQUIRED if new: true ("new — <why no reuse>" only as last resort)
    value_source: user|baseline|reference|first-run   # new cases only; first-run needs `no threshold set` in `pass`
    threshold: <number or text>       # new cases only, the pass value value_source names
    design: <doc>#<anchor>            # design record this case guards (change_class: algorithm needs one)
    tier: prep|tier0|tier1|tier2      # prep = one-shot, before the tier0 sweep, needs wp: (lint prep-wp, §5c); tier0 = e2e only (§5c); tier2 = heavy (lint tier-declared); ULT never a case
    est_min: <n>                      # incl. server boot
    requires: {gpu_visible_bytes: <int>, free_mem_mb: <int>}   # OPTIONAL; box memory the case needs (GPU-visible bytes, free host MB); `validation_status.py probe` prints it, the box read is not automated; lint `requires-shape`
    cost: heavy                       # OPTIONAL; a heavy tier2 case (also est_min >= 20 or a suite/perf pid) is deferred from --stale (§1 rule 9)
    passes: 2                         # OPTIONAL, default 1; 2 requires passes_reason (lint passes-invalid); a heavy case is 1 (lint passes-heavy)
    passes_reason: "<token>: <detail>" # token: sampling|concurrency|perf|known-flaky|cache-reuse|external-service; detail >= 10 chars
    latency_reason: "<R id | spec § | doc: | #issue> what only this long run covers"   # required when est_min > 2 (local) / 10 (GPU)
    rung: canary|cheap|scaled|full    # v2, §5a. Required (lint R1) on every GPU E2E (with API) case in strict testsets.
    after: [C20, C21]                 # OPTIONAL, v2. Prerequisites; `run` sweeps refuse (exit 5, BLOCKED) until each is fresh+PASS; a single named `run <task> <id>` ignores it only in fix context (§7b).
    scale_of: C22                     # OPTIONAL, v2, rung: scaled only — the full-size case this case shrinks (§5a).
    wp: [WP3]                         # OPTIONAL, v2. Work package(s) that produce this case; required (lint P1) for `new: true` local (non-GPU-E2E) cases in strict testsets.
    server:                           # v2. Required (lint R1) on every GPU E2E (with API) case in strict testsets; see §5a.
      profile: <ci-profile|none>
      argv: ["--max-concurrent", "2", "--max-ctx", "4096", "--pool-blocks", "160"]  # EFFECTIVE argv after profile merge (§5a)
      env: {LAIATH_EXAMPLE_KNOB: "67108864"}
      formula:                        # memory-formula (S-578) non-interactive output; required sub-fields: page_size, max_ctx, pool_blocks
        page_size: 64
        max_ctx: 4096
        pool_blocks: 160
        max_concurrent: 2
        live_reserve_blocks: 128      # OPTIONAL
        block_bytes: 4194304          # OPTIONAL
        kv_pool_bytes: 671088640      # OPTIONAL, must == pool_blocks*block_bytes (lint S6)
        gdn_snapshot_slots: 5         # OPTIONAL pair; slots - reserved_live >= 1 (lint S5)
        gdn_reserved_live: 3
        pin_budgets: [{name: soft, bytes: 67108864, must_cover_bytes: 55000000}]  # OPTIONAL; bytes >= must_cover_bytes (lint S7)
    run: {skill: <S-ID ref>, args: "...", cmd: "<exact shell command — required for validation_status.py run>"}
    drivers: ["<path>", ...]          # OPTIONAL. Task-dir files this case's driver key covers, in addition to
      # the files its run cmd names. Omitting `drivers:` = auto discovery: cmd-named files, script references and
      # Python sibling imports are followed 3 levels, dispatchers are narrowed to the selected arm; an
      # undeterminable reference, or a declared path that does not exist (lint `drivers-missing-file`), falls back
      # to the whole `<task>/scenarios/` tree. A case declaring `drivers:` must declare every helper its keyed
      # drivers import (lint `driver-helper-uncovered`). Not part of def_hash.
    deps: ["<glob>", ...]             # OPTIONAL. Replaces the task-level deps for THIS case's
      # staleness diff + fingerprint (§7b); deps_exclude here is ADDED to the task-level list.
      # Omit to use the task-level deps. Not part of def_hash.
      # Per-case rule: list the files THIS case's run reads (one driver arm or file per tier); never one
      # whole-directory dep (e.g. `scenarios/**`) shared by every case, and replace the `laiath/**` default
      # with real deps. The lint `deps-catch-all` (a warning; an error when 2+ cases are `machine: gpu`) fires when every case shares one directory glob.
      # `test-only:` pin: a changed Rust test-only path (`crates/*/tests/**`, `crates/*/benches/**`) is listed
      # in `ignored_paths` as `test-only:<path>` and never stales a case unless that path is in the case's own
      # `deps` (name it there to pin it). A task-dir path in `deps` adds nothing to the tree key (task dirs are
      # gitignored, `.laiath/.gitignore:27`); a task-dir driver is keyed by its driver hash (arm-level: only the
      # case-selected arm of a `case $1 in` driver, plus shared text).
    deps_exclude: ["<glob>", ...]     # OPTIONAL, see deps
    # Staleness normalisation: `.py` compares normalised ASTs, `.rs` comment-stripped text and C/C++ (`.c/.cc/.cpp/.cxx/.h/.hh/.hpp/.hxx`) comment-stripped text with line structure kept (doc comments kept when the cmd
      # runs doctests, else only their text is ignored: adding/removing/moving one stays stale; whole `.rs`/C/C++ raw for fmt/clippy/doc/clang-format/clang-tidy cmds and include_str targets). Comment-only fresh paths are listed
      # in `normalized_paths` and verified by the check gate checklist. A wrapper script that runs cargo test/fmt hides the
      # mode — call cargo directly in `run.cmd`. For a `machine: gpu` case a changed non-engine path (under `.laiath/ .claude/ .harness/ docs/`, or `.md/.sh/.yaml/.yml/.toml`, not a Cargo/toolchain/`.cargo` file and not named in the engine sources) never stales it and is listed in `ignored_paths`. Files outside the repo are not pinned; a testset with absolute deps prints `ABS-DEPS-UNPINNED <n>`. To pin a non-engine file, name it in `run.cmd` or list its exact path in the case's own `deps` (a glob never pins).
    pass: "<tool-emitted verdict and/or numeric threshold + baseline source>"
    baseline: <PASS|FAIL@sha|n/a>
    machine: gpu|local|any            # OPTIONAL — see §2a. Defaults from taxonomy
      # bucket (§7b) + run.cmd's gpu signature when omitted; `validation_status.py
      # build` also treats an explicit value that contradicts the bucket/signature
      # as a `machine_error` (§7b), blocking `gate_ready`. Included in the case's
      # def_hash, so changing it staleness-invalidates prior PASS runs.
    required_by: [<R id | spec §n | doc:<path>#<anchor>>]  # FE/ME/BF/PO non-exempt new cases (§5b); never an RT id
    lands_at: <repo path> | none    # FE/ME/BF/PO non-exempt `new: true` case; `none` needs `landing_reason`
    enroll: ci | nightly | todo-nightly  # catalog `suite` (`CI` / `Nightly`) when `lands_at` is a path; todo-nightly = no nightly quality job runs it yet
    todo: <text>                    # >= 15 chars, with `enroll: todo-nightly`
    landing_reason: <text>          # >= 15 chars, with `lands_at: none`
    evidence_required: [{pattern: <regex>, why: <text>, expect: {value: <n>, tol_pct: <n>}}, ...]  # OPTIONAL. `validation_status.py run`
      # greps the case's own run log for every pattern; an exit-0 PASS whose log
      # is missing any pattern is downgraded to INCONCLUSIVE (§7b/§9) instead of
      # PASS — guards against a case that exits 0 without actually exercising
      # the behaviour it claims to check. Also included in the case's def_hash
      # (§7b), so editing this list staleness-invalidates prior PASS runs.
      # `expect` (v2, §5a): pattern must have a named group `v`; out-of-tolerance
      # match => FAIL + `metric_failures` (§7b/§7c) instead of PASS.
    acs: [AC1, AC2]                    # OPTIONAL. Links this case to the issue/PRD's
      # "Acceptance criteria" bullets, in order (AC1 = first bullet). Linkage
      # only, not part of the def_hash — the harness report uses declared `acs`
      # to render per-AC verdicts authoritatively; falls back to an LLM
      # coverage pass when absent.
tier0: {rationale: "<why these>", est_total_min: <n>}   # informational; read by nothing (the legacy `smoke:` / `full:` mapping keys are still accepted)
all: {est_total_min: <n>}
fail_followup: "tier0 fail -> debug (raw artifacts; its NEXT: decides) -> rerun --tier tier0; tier1/tier2 fail -> debug -> run <id> -> run --stale --target, one tier1 then tier2 pass at the end (S-591 §8)"
gate: {commit: <sha>, verdict: PASS|FAIL, by: check, at: <iso>}  # single terminal marker, written once by check — not per-run history
```

Scripts under the task dir are hashed per run; editing one stales the case (`driver`); `.py`/`.rs`/C/C++ drivers are hashed in a comment/blank-line-normalised form (so a comment-only edit does not stale the case) and every other driver (including `.sh`) raw.

Provenance/coverage example, schema v1 (hypothetical FE "Qwen3.6-35B-A3B
TurboQuant k3v4 KV on the 2-session concurrent path"; catalog line numbers
verified by `plan` against `workloads/tests_catalog.csv`; GPU E2E (with
API) cases additionally need `rung`/`server` in v2 — see §5a and the
compact v2 ladder example in `validation-testset-a-gating-and-design.md`):

```yaml
schema: validation-testset/v1
task: 10-02-tq-concurrent
task_type: [FE]
# Windows path below; on Linux the model directory is $LAIATH_MODEL_DIR.
target: {model: Qwen3.6-35B-A3B, gguf: $LAIATH_MODEL_DIR/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf,
         profiles: [Q4_K_M-RADIX-MTP-TQ, Q4_K_M-RADIX-MTP-TQ-CONCURRENT, Q4_K_M-RADIX-MTP-TQ-PERF, Q4_K_M-RADIX-MTP-PERF]}
deps: ["laiath/crates/laiath-cache/**", "laiath/crates/laiath-engine/**", "workloads/**"]
deps_exclude: ["doctor/**", "**/*.md"]
coverage:
  - {aspect: "A1 TQ block alloc/free/refcount in BlockPool", cases: [C01]}
  - {aspect: "A2 TQ decode correct single-session 32K/64K", cases: [C03, C04]}
  - {aspect: "A3 TQ under 2-session concurrency + radix release", cases: [C05]}
  - {aspect: "A4 output quality unchanged", cases: [C11]}
  - {aspect: "A5 TQ long-ctx decode perf", cases: [C06, C10]}
  - {aspect: "A6 no perf regression on bf16 path", cases: [C07, C08, C09]}
mandatory: {perf_sweep: [C06, C07, C08, C09, C10], t1_unit: [C01]}
cases:
  - id: C01
    title: laiath-cache unit
    provenance: {pool: catalog, pid: "ci/t1-unit/rust/laiath-cache",
                 anchors: ["workloads/tests_catalog.csv:18"]}
    new: false
    tier: tier0
    est_min: 3
    run: {cmd: "cargo test -p laiath-cache --lib"}
    pass: "cargo test exit 0"
    baseline: PASS
  - id: C03
    title: "chat-template tool-call render+extract under TQ"
    provenance: {pool: catalog, pid: "ci/api-test/e2e/test_chat_template_minijinja.py::test_tool_call_renders_and_extracts_via_minijinja@Q4_K_M-RADIX-MTP-TQ",
                 anchors: ["workloads/tests_catalog.csv:39", "workloads/tests_e2e/test_chat_template_minijinja.py:98"]}
    new: false
    tier: tier0
    est_min: 6
    run: {skill: run-case-local, args: "\"e2e/test_chat_template_minijinja.py::test_tool_call_renders_and_extracts_via_minijinja\" --profile Q4_K_M-RADIX-MTP-TQ"}
    pass: "pytest PASS"
    baseline: PASS
  - id: C04
    title: "Gemma4 thinking capability gate under TQ"
    provenance: {pool: catalog, pid: "ci/api-test/e2e/test_chat_template_minijinja.py::test_gemma4_thinking_capability_gate@Q4_K_M-RADIX-MTP-TQ",
                 anchors: ["workloads/tests_catalog.csv:40", "workloads/tests_e2e/test_chat_template_minijinja.py:144"]}
    new: false
    tier: tier1
    est_min: 8
    run: {skill: run-case-local, args: "\"e2e/test_chat_template_minijinja.py::test_gemma4_thinking_capability_gate\" --profile Q4_K_M-RADIX-MTP-TQ"}
    pass: "pytest PASS"
  - id: C05
    title: "dflash2 4-session radix sweep (concurrent)"
    provenance: {pool: catalog, pid: "suite/t3-e2e/e2e/test_perf_sweep.py::test_perf_sweep_qwen38_dflash2_cb4_radix@Q4_K_M-PERF-QWEN38-27B-DFLASH2-CB4-RADIX",
                 anchors: ["workloads/tests_catalog.csv:37"]}
    new: false
    tier: tier0
    est_min: 8
    run: {skill: run-case-local, args: "\"e2e/test_perf_sweep.py::test_perf_sweep_qwen38_dflash2_cb4_radix\""}
    pass: "pytest PASS"
  - id: C06
    title: "perf-sweep TQ 64K"
    provenance: {pool: perf-sweep, pid: "suite/perf/e2e/test_perf_sweep.py::test_perf_sweep_tq[64k]@Q4_K_M-RADIX-MTP-TQ-PERF",
                 anchors: ["workloads/tests_catalog.csv:8", "workloads/tests_e2e/test_perf_sweep.py:838"]}
    new: false
    tier: tier2
    est_min: 8
    run: {skill: run-case-local, args: "\"e2e/test_perf_sweep.py::test_perf_sweep_tq[64k]\""}
    pass: "pytest PASS; phase5 decode_tps >= 0.97 x base-commit local run (same box)"
  - id: C07
    title: "perf-sweep bf16 1K"
    provenance: {pool: perf-sweep, pid: "suite/perf/e2e/test_perf_sweep.py::test_perf_sweep_bf16[1k]@Q4_K_M-RADIX-MTP-PERF",
                 anchors: ["workloads/tests_catalog.csv:2"]}
    new: false
    tier: tier2
    est_min: 7
    run: {skill: run-case-local, args: "\"e2e/test_perf_sweep.py::test_perf_sweep_bf16[1k]\""}
    pass: "PASS; ttft/decode within 3% of base"
  - id: C08
    title: "perf-sweep bf16 8K"
    provenance: {pool: perf-sweep, pid: "suite/perf/e2e/test_perf_sweep.py::test_perf_sweep_bf16[8k]@Q4_K_M-RADIX-MTP-PERF",
                 anchors: ["workloads/tests_catalog.csv:5"]}
    new: false
    tier: tier0
    est_min: 7
    run: {skill: run-case-local, args: "\"e2e/test_perf_sweep.py::test_perf_sweep_bf16[8k]\""}
    pass: "PASS; within 3% of base"
  - id: C09
    title: "perf-sweep bf16 32K (a real set lists 2k/4k/16k too, one entry each)"
    provenance: {pool: perf-sweep, pid: "suite/perf/e2e/test_perf_sweep.py::test_perf_sweep_bf16[32k]@Q4_K_M-RADIX-MTP-PERF",
                 anchors: ["workloads/tests_catalog.csv:7"]}
    new: false
    tier: tier2
    est_min: 8
    run: {skill: run-case-local, args: "\"e2e/test_perf_sweep.py::test_perf_sweep_bf16[32k]\""}
    pass: "PASS; within 3% of base"
  - id: C10
    title: "NEW perf-sweep TQ 32K point"
    provenance: {pool: new, pid: "new/suite/perf/e2e/test_perf_sweep.py::test_perf_sweep_tq[32k]@Q4_K_M-RADIX-MTP-TQ-PERF",
                 anchors: []}       # implement fills csv line after S-584
    new: true
    prompt_source: "workloads/perf-sweep/prompts.json#32K"
    tier: tier2
    covered_early_by: [C11]
    # modes: [ar, spec, "spec+batch"]        # optional; expands to instances <id>@<combo> (testset_modes.py); a driver declares MODES_SUPPORTED
    # mode_args: {spec: ["--dspark-draft", "<p>"]}  # optional; argv appended to server.argv per mode of the combo
    est_min: 8
    run: {skill: run-case-local, args: "\"e2e/test_perf_sweep.py::test_perf_sweep_tq[32k]\""}
    pass: "PASS; record as new baseline (capture-mode: expect decode_tps same order as C06; <50% of bf16 32K = investigate)"
  - id: C11
    title: "Row 5 baseline check under TQ KV"
    provenance: {pool: modelenable, pid: "me/row5/tripwire@Qwen3.6-35B-A3B+kv=turboquant_k3v4",
                 anchors: ["workloads/modelenable/me_baseline.py", "skills/test/modelenable-tier-run.md"]}
    new: false
    tier: tier0
    est_min: 3
    run: {skill: modelenable-tier-run, args: "workloads/modelenable/me_baseline.py check --model <m> --from <out dir>"}
    pass: "ME_ROW5 PASS"
tier0: {rationale: "1 case per aspect A1-A4,A6; A5 covered functionally by C03; perf class via 8K (smallest multi-chunk)",
        est_total_min: 4}
all: {est_total_min: 86}
fail_followup: "per S-591 §8"
gate: {commit: <sha>, verdict: PASS, by: check, at: "2026-09-26T00:00:00Z"}
```

### 7b. `validation-status.json` (derived, rebuilt by `validation_status.py build`)

Regenerated after every dispatch from `validation-testset.yaml` + `validation-runs.jsonl`;
never hand-edited. It is the committed view: only records whose `tree` matches committed code count, and each
case entry carries `verified_tree`. A committed PASS also requires the promoted key: a case whose testset definition or
driver files differ from the key recorded in `validation-keys.json` has `key_edits` (still a fresh PASS), and keeps `gate_ready` false until `promote` records the key; `stale` with reason `driver` /
`def` in the committed view means the case's newest record was made on a key other than the promoted key. The working-tree view lives in `validation-status.verify.json`
(scratch copy, never gates). Cases are grouped 2-level: top taxonomy bucket, then
stage-slug (or BFCL category for the one pool).

| Bucket | Stage-slugs |
|---|---|
| `ult/kernel` | `ci/t1-unit`, `suite/t2-mock`, `conf/s586/renderer` |
| `GPU E2E (with API)` | `ci/gpu-smoke`, `ci/api-test`, `suite/t3-e2e`, `suite/perf`, `bfcl/<category>`, `me/2a`, `me/2b`, `me/2c`, `me/row5`, `conf/s586/tierA`, `conf/s586/tierB` |
| `unclassified` | `catalog/none` and anything with no recognized stage-slug — surfaced, never force-bucketed; `plan`/`implement` must assign a real stage-slug before the task's tier1/tier2 run can gate |

`nightly/<x>` pids from older testsets are read as `suite/<x>` (`validation_lint.canon_pid`).

```jsonc
{
  "schema": "validation-status/v1",
  "task": "<task-slug>",
  "generated_at": "<iso>",
  "head_commit": "<sha>",
  "taxonomy": {
    "<bucket>": {
      "<stage-slug>": [
        {
          "id": "C01", "title": "<text>", "tier": "prep|tier0|tier1|tier2",
          "state": "fresh|stale|not_run",
          "stale_reasons": ["code", "def", "driver", "diff-error: <msg>", "remote"],   // present when state=stale; "remote" = last run's remote_commit != run_commit; "driver" = a task-dir script the cmd names changed since the run
          "from_pending": true,   // optional: latest record is a pending run whose tree equals HEAD on the case's paths
          "changed_paths": ["<path>", "..."],               // capped at 5
          "ignored_paths": ["<path>"],         // optional, uncapped, GPU cases only: non-engine paths that did not stale the case
          "normalized_paths": ["<path>.py"],                // optional, uncapped: `.py`/`.rs`/C/C++ files that differ only in comments/docstrings/whitespace and were judged fresh
          "passes_needed": 2, "est_low": 0.9,               // proof runs this case needs (1 by default, 2 for `passes: 2` or after a same-code FAIL); est_low (measured minutes) present only when the last run took > 2x est_min; status top-level "est_low": [<id>...]
          "fresh_pass_count": 2,                            // consecutive latest PASS runs sharing the same commit, fingerprint, AND case def_hash; only meaningful when state=fresh
          "last_outcome": "PASS|FAIL|INCONCLUSIVE", "last_commit": "<sha>", "last_run_at": "<iso>",
          "machine_required": "gpu|local|any",              // resolved per §2a (declared or defaulted)
          "machine": "<gpu or LAIATH_GPU_MACHINE label>|local|any", "device": "<or null>", // as recorded by the last run (§7c), null until a run has happened
          "inconclusive_reason": "<from the latest run, only when last_outcome=INCONCLUSIVE>",
          "blocked_by": ["C20:not_run", "C21:FAIL"],         // v2, §5a/R3; non-empty iff any `after:` id is not fresh+PASS; omitted when empty
          "metric_failures": ["example_metric_bytes=(?P<v>\\d+): got 104857 expected 67108864±5%"],  // v2; present only when an `expect` mismatched
          "phases": {"phase1": 12.3, "phase5": 41.0},        // present once a run has echoed >=1 `PHASE` line (§5a/§7c)
          // Passthrough from the yaml case (present only when set there; §7a):
          "pid": "<provenance.pid>", "run": {"cmd": "..."}, "pass": "<text>",
          "evidence_required": [{"pattern": "...", "why": "..."}], "prompt_source": "<text>",
          "new": true, "baseline": "<PASS|FAIL@sha|n/a>", "est_min": 3, "acs": ["AC1"],
          "rung": "canary|cheap|scaled|full", "after": ["C20"], "scale_of": "C22",  // v2, present only when set on the case
          // D4 perf (only when at least one run has happened; always a list, never absent
          // once a run recorded one — see the PERF_RATIO contract below):
          "perf": [{"metric": "decode_tps", "value": 24.6, "base": 24.5, "ratio": 1.0041}]
        }
      ]
    }
  },
  "unclassified_case_ids": ["C02"],
  "machine_errors": ["C05: explicit machine: local on a run.cmd matching the gpu signature"],
  "lint_errors": ["S2 C22: pool_blocks * page_size < max_ctx"],     // v2 (or strict v1), §7d; from validation_lint.lint_testset
  "lint_warnings": ["W1 -: schema is v1"],
  "task_type": ["FE"], "coverage": [{"aspect": "A1 ...", "cases": ["C01"]}], "mandatory": {"perf_sweep": ["C06"]},
  "summary": {
    "total_cases": 11, "fresh": 10, "stale": 0, "not_run": 1,
    "gate_ready": false   // true iff every case fresh+PASS, every case has fresh_pass_count>=passes_needed (1 by default, 2 for `passes: 2` or after a same-code FAIL), unclassified_case_ids is empty, machine_errors is empty, AND lint_errors is empty
  }
}
```

`summary.repo_ult` (`green`, `exempt`, `fail`, `not_green` or `missing`) is the HEAD-keyed repo-wide ULT state read from `<task>/repo-ult-runs.jsonl` (§8 rule 11); `summary.gate_clear` requires it green or exempt in addition to `gate_ready`, unless `repo_ult.REPO_ULT_SKIPPED` is True (the default) or the testset is lite (`gate_clear = gate_ready and integrity_pending == 0 and (repo_ult in (green, exempt) or summary.lite or repo_ult.REPO_ULT_SKIPPED)`). The top-level `repo_ult` key holds the latest record at HEAD.

`INCONCLUSIVE` (see §7a `evidence_required`) counts as `last_outcome !=
"PASS"` throughout — it never contributes to `fresh_pass_count` and blocks
`gate_ready` exactly like `FAIL`.

**PERF_RATIO contract (D4).** A perf case that compares HEAD against a
baseline prints one line per metric, as plain decimals at the start of a
line: `PERF_RATIO <metric>=<head> base=<base> ratio=<head/base>` (e.g.
`PERF_RATIO decode_tps=24.60298523290649 base=24.574969546104548
ratio=1.0011`). `validation_status.py run` parses every such line from the
case's own run log (regardless of PASS/FAIL/timeout) into the run record's
`perf` list and copies the latest run's `perf` onto the status entry;
`append` callers may supply `perf` themselves and it passes through
verbatim. The pass/fail threshold stays in `evidence_required`/`pass` — the
ratio is shown by the harness report's §8.2, not re-judged from it. A case
with no such line still gets `perf: []`, distinguishing "checked, no ratio
lines" from "never run" (no `perf` key at all).
A driver that records a baseline on the base run and compares on the HEAD run keys that choice on `$LAIATH_VALIDATION_ROLE` (`base`/`head`), never on a hard-coded sha.

A perf-sweep case (`provenance.pool: perf-sweep`, catalog `PERF-SWEEP`) does not carry a task-written perf driver: its `run.cmd` runs the harness-owned `.laiath/scripts/perf_vs_base.py` (lint `perf-sweep-runner`, §7d), which picks head or base from `$LAIATH_VALIDATION_ROLE`, builds offline (a fetch failure is one `INFRA crate-fetch` line), launches the server with the `workloads/tests_e2e/server_echo.py` helpers, runs the unmodified `workloads/tests_e2e/test_perf_sweep.py` and prints the `PERF_RATIO` contract above. On `run --at-base` the tool inlines the HEAD runner into the cmd, so the base tree needs no runner file and no base-tree preparation by a task driver. Its tier is tier2 (§5 rule 9). `run --at-base` is refused (exit 6) in an epic perf session (`meta.session: perf`), which runs no base-commit run (its baseline is the first measurement at the session's start HEAD), except a debug experiment (`--experiment <graph>#<exp id>`); a perf-sweep need there is a roofline case printing `PERF_RATIO roofline.<id>`.

**`summary` contract (R9, character-identical to the PERF_RATIO line
above).** `validation_status.py summary <task-dir>` is read-only — it never
writes `validation-status.json` or appends a run — and prints exactly one
line: `VALIDATION_SUMMARY {json}` where the json has `task, head,
gate_ready, lint_errors` (count) and `tier0`/`tier1`/`tier2`/`all` objects each with
`{total, pass, fail, stale, not_run, blocked}` (tier0, tier1, tier2 = the cases of
that tier; all = every case; the legacy `smoke`/`full` keys are no longer written). A headless launcher
parses this exact line to print its own console status block (prd.md R9) — do not reformat or wrap it.

`gate_ready` on that line is the file's value (the `validation-status.json` as last written by `build`). `summary` also recomputes once, with the same call `repo-ult` makes, and adds keys (the line keeps every key above): `gate_ready_now` (the recompute; this is the value `repo-ult` judges), `file_current` (true when the file was read and `outdated` is empty), `outdated` (list: `head`, `gate_ready`, `cases:<ids>`). A non-empty `outdated` prints one stderr line `SUMMARY-FILE-OUTDATED <items> gate_ready=<file> gate_ready_now=<now> file_head=<12> head=<12>: run validation_status.py build <task> to rewrite the file`; `summary` still writes nothing. A caller that must decide on freshness reads `gate_ready_now`, not `gate_ready`.

### 7c. `validation-runs.jsonl` (append-only, one line per execution-agent dispatch per case)

Each record carries a `"tree"` field (the tree the case ran against). A run on an uncommitted case scope is
recorded in `validation-pending.jsonl` (not here) and feeds `validation-status.verify.json`; so is a run made after an
unpromoted testset-case or driver edit (the run line ends `(uncommitted: pending) reason=...`; each pending record carries
`pending_reason`, a list of `code` / `driver` / `def`). R15 credit counts only on the promoted key; `promote` writes the
key to `validation-keys.json` and drops pending records made on another key with reason `other-key`, and prints `PROMOTED-KEYS <ids whose key changed | ->`.
`validation_status.py impact <task> --target <ids>` lists the cases to re-run; `promote <task> --target <ids>`
moves the pending records made on the current tree into the committed files once targets pass, every affected case is re-run and nothing regresses — commit them with the code. A pending record whose tree equals HEAD on the case's paths also counts in the committed view after you commit (entry `from_pending: true`), so committing without `promote` loses no pass; `promote` is still the no-regression check. `promote` appends the pending records it does not move (superseded, or made on another tree) to `validation-pending-history.jsonl` with `dropped_at` / `dropped_reason`; `validation_status integrity` reads it as a reference source for `driver:` / `def:` items, so never delete or edit it. A task dir with no `validation-keys.json` (pre-upgrade) takes each case's newest committed record as its promoted key, so a driver/testset edit already recorded committed by the old routing counts as promoted; the `driver:` / `def:` integrity item (earliest record with the field) still shows it to the key review.

```jsonc
{"case": "C01", "outcome": "PASS", "artifact": "<scratch dir / report path>",
 "commit": "<sha>", "fingerprint": "<sha256 of the deps-scoped diff>",
 "tier": "tier0", "def_hash": "<sha256 of the case's pid+run+evidence_required+machine fields>",
 "machine": "<gpu (or the LAIATH_GPU_MACHINE label, §2a)|local|any>", "device": "<probed device string, or null>",
 "remote_commit": "<sha the GPU machine actually built/ran at, or HEAD for machine: local/any>",
 "inconclusive_reason": "<no-gpu-exec|no-gpu|gpu-skipped|env-skipped|remote-stale|target-down|gpu-unverified|no-positive-evidence|no-argv-echo|argv-mismatch|driver-inconclusive, only when outcome=INCONCLUSIVE; driver-inconclusive = the driver exited 75 (§1 rule 10); target-down = the GPU target was unreachable and built-in recovery did not finish>",
 "metric_failures": ["<pattern>: got <v> expected <value>±<tol_pct>%"],  // v2; present only when an `expect` (§7a) mismatched — outcome forced to FAIL
 "phases": {"phase1": 12.3},   // present once the run log has >=1 `PHASE <name> <seconds>s` line (§5a)
 "timestamp": "<iso>"}
```

`device` is only populated when `validation_status.py run` actually drove a
`machine: gpu` case through the probe-then-sync-then-exec protocol (§2a); for
`machine: local`/`any` cases `device` stays `null`. `remote_commit` is always
recorded — the sha the GPU machine actually built/ran at for `machine: gpu`
cases, or HEAD (same as `commit`) for `machine: local`/`any` cases where
nothing remote was involved. A `machine: gpu` case whose run record has no
`device` is downgraded from `PASS` to `INCONCLUSIVE(gpu-unverified)` by
`append` — a GPU case can never gate on an unverified device.

`commit`/`fingerprint`/`tier`/`def_hash` are auto-filled by
`validation_status.py append` from the last `stamp` and the case's yaml
definition — an execution-agent dispatch only needs to report `case`, `outcome`,
and `artifact`. If the case has `evidence_required` patterns and a reported
`outcome: PASS` is not backed by a matching run log (e.g. a manually-appended
record with no `validation_status.py run` log file behind it), `append`
downgrades the stored `outcome` to `INCONCLUSIVE` and notes it on stderr.

For a case with `server.argv` (v2), `run` also checks the driver's
`SERVER_ARGV` echo (§5a) against the declared argv when the outcome would
otherwise be PASS: no `^SERVER_ARGV ` line at all -> `INCONCLUSIVE(no-argv-
echo)`; a duplicate flag, or a flag->value map that differs from the
declared one (`"*"` in the declared value matches any actual value) ->
`INCONCLUSIVE(argv-mismatch)`, with the mismatch detail on stderr.
`--gguf`/`--host`/`--port` are dropped from this comparison when the case
does not declare them (§5a), but a duplicate among them in the echoed argv
still trips `argv-mismatch` — the duplicate check runs on the full echoed
argv before the ignore-rule filtering.
A `new: false` case whose HEAD server takes a flag that does not exist at the base lists it in
`server.head_only_flags` (a list of flags of `server.argv`, lint G4): on `run --at-base` those flags
leave the declared map, so the base server must start without them and every other declared flag and
value is still compared; a HEAD run compares the full `server.argv` (HG-009).

### 7d. Lint rules (`validation_lint.RULES`; ids are the test + doc anchor)

`validation_status.py lint <task-dir>` runs `validation_lint.lint_testset`
and prints `[TESTSET LINT] <error|warning> <id> <case>: <msg>` per finding,
exit 1 iff any error; `build` stores findings in `lint_errors`/
`lint_warnings` (§7b) and `gate_ready` also requires `lint_errors == []`;
`run` refuses (**exit 6**, `config-lint: ...`) to execute a case with a
`G1`/`G4`/`S*` error unless `--force` is given; `validation_status.py probe <task-dir>` writes `<task>/probe.json` (key = sha256 of testset + drivers + Cargo.lock + the ci-profiles named by `server.profile`; checks: python3, cargo, `cargo fetch --locked --offline`, `-sys` pkg-config, model paths (from each case's `server:` block: `model_path`, argv model, else the ci-profile's `${LAIATH_MODEL_DIR:-}/<model_dir>/<gguf>`; driver text is scanned only for GPU cases without `server:`), `LAIATH_*` vars; plus `py:<module>` report lines, see below) and runs no product code; `run` refuses (exit 6) a `new: true` GPU case with no clean probe at the current key unless `--force` (recorded `forced: true`, `probe_key`, `probe_failed`) or the case carries `probe: skip` + `probe_reason` (>= 15 chars). `run --at-base` runs a `new: false` case at the resolved base (`validation_status.py base <task>`: `--base`, then `$LAIATH_VALIDATION_BASE`, then the task's recorded base) (record `at_base: true`, never feeds the HEAD gate; the tier0-red and `after` gates do not apply to `--at-base` (no `--force` needed); the base run is judged on exit code and the argv echo; `evidence_required` and `expect` describe the HEAD run and are recorded, not judged, at base); a `new: true` case never runs at base (exit 6, `--force` does not apply); in an epic perf session (`meta.session: perf`) `--at-base` is refused (exit 6) except a debug experiment (`--experiment <graph>#<exp id>`: this task's `debug-graph*.json`, entry `running`, its command names `--at-base` and the case, one use). An `expect` value carries `formula_ref: <file>:<line>`. The `post-testset-lint` hook appends the same findings to its `[TESTSET LINT]` message at write time.

`guard-*` rules are errors for a task created after `GUARDS_SINCE` (validation_lint.py) and warnings before.

Probe python modules and the interpreter pick (R4). `probe` also checks the third-party python modules the case drivers import (static, via `_py_imports` over the driver files a case cmd reaches, plus `python -m <module>`; stdlib and repo-local modules excluded) by running `<python> -c "import <module>"` on the GPU box, and prints one `PROBE-REPORT py:<module> ok|missing` line per module (stored under the `report` key of `probe.json`). The `py:` lines are report only: a miss never changes a case's run eligibility and never counts as a failed probe check. A missing module is obtained through a plan WP or `debug` and recorded as a skill (upstream 97ad5fa89); the probe only reports it early, before the first GPU run. An interpreter is chosen by running it, never by `command -v` (on a Windows host the Store alias stub `python3` is on PATH but exits 9009): `python3` when `python3 -V` exits 0, else `python`. A GPU case cmd that must run where only `python` exists spells the interpreter with the portable form `"$(python3 -V >/dev/null 2>&1 && echo python3 || echo python)"` (the constant `PY_PORTABLE` in `validation_lint.py`, copied verbatim); lint `gpu-bare-python` does not flag it (its first words are `"$`, `python3`, `echo`, never bare `python`). `probe` picks its own interpreter the same way and requires the `python3` check only when some GPU cmd names `python3` literally, else it requires `python`.

Design-time lint severity (`DESIGN_LINTS_SINCE`, `scope_validate.py`): the findings of `cargo-evidence-per-test`, `perf-sweep-runner` and the new `run.cmd path` / replay `--output` findings of `drivers-missing-file` are errors for a task created after `DESIGN_LINTS_SINCE` (or when lint gets no task dir) and warnings for an older task, same rule id, so an in-flight task is not blocked by a rule it was designed before.

Request-stated environment preconditions (a host helper, permission, limit, device) are probed too: the host publishes the capability line `HOST_HELPERS v=<V> ok=<names|none> missing=<name>:<reason>,...|none` (space-separated) in `$LAIATH_HOST_HELPERS`. `validation_status.py probe` does not parse it; a canary case or probe item checks that the helper name is in the ok= list (not merely that the variable is set). A case that needs the helper runs its cmd as `host-helper <name> <args> -- <cmd>` (leading the cmd, after optional `export ...; ` statements; the exec wrapper and `validation_status.py` on this machine both honor it with the same contract) and `after:` that canary; a missing helper exits 75 (INCONCLUSIVE), never a PASS branch. That INCONCLUSIVE goes to `debug`, which obtains the tool or capability (debug.md), so it is not a final result. A helper applies only on a target OS where it exists (machine-facts `target_os` in the `engine` fact, and the `helpers` summary): on another OS no case wraps it in `host-helper`, no canary or `after:` checks it, and the case runs without it (lint `machine-facts`).
"strict" = schema v2 AND `task_type` intersects {FE, ME}.

| Id | Severity | Rule |
|---|---|---|
| G1 | error (all) | `after`/`scale_of` id not a case in the testset |
| G2 | error (all) | `after` cycle |
| G3 | error (all) | tier0 case has a tier1/tier2 case in its `after` closure (deadlocks with tier0-red, exit 4) |
| G4 | error (all) | malformed field type (case entry, `after`/`scale_of`, `server`/`argv`/`env`/`formula`, budget/`est_min`, `evidence_required`) — `lint_testset` never raises; the malformed case/field is skipped instead |
| ult-in-tier | error (FE/ME/BF/PO) | a testset case whose pid is a ULT slug (`ci/t1-unit`, `suite/t2-mock`, `conf/s586/renderer`): unit/integration belongs in a WP `## ULT` row (§5c) |
| smoke-not-e2e | error (FE/ME/BF/PO) | `tier: tier0` case outside the `GPU E2E (with API)` bucket (not already `ult-in-tier`): tier0 is e2e only (§5c) |
| lite-type-mismatch | error (FL/DL) | lite testset (`FL`/`DL` in `task_type`): the list is not exactly one lite token, or the task's recorded type is neither that token's type (`FL` = feature-lite, `DL` = debug) nor `general` (a `general` task may carry either token) |
| lite-tier | error (FL/DL) | lite testset: a case whose tier is not tier0 (prep counts as not tier0) |
| lite-cases | error (FL/DL) | lite testset: more than 10 cases |
| lite-time-cap | error (FL/DL) | lite testset: `time_cap` missing or not a mapping, `case_min` not an int in 1..15, `total_min` not an int in 1..30, a case `est_min` over `case_min`, or the `est_min` sum over `total_min` |
| lite-perf | error (FL/DL) | lite testset: a perf-sweep pool case, a perf pid case or a `cost: heavy` case |
| lite-not-e2e | error (FL) | FL testset case is not a GPU E2E function case: a cargo test or ULT-bucket case (belongs in WP-BUILD-ULT), a pid outside the GPU-E2E bucket and harness/unit, a GPU-E2E case not on machine: gpu, or a harness/unit case with a laiath/ dep |
| bound-untagged | error (epic child, after rule date) / warn | epic child: a `meta.epic_tests.bound` run item maps no non-light case with an `acs:` tag naming an AC id that exists in prd.md or the plan item (error for tasks created after the rule date, else warning) |
| tier-declared | error (all) | `tier` is not one of `prep`/`tier0`/`tier1`/`tier2` (legacy `smoke`/`full` values are read and never trip it), or a declared `tier1` case is heavy, or a declared `tier2` case is not heavy (heavy = perf pid, `cost: heavy`, or `est_min` >= 20; §1 Tier ladder) |
| B4 | error strict / warn v2 | tier0 case est_min > 5 (§5 rule 7) |
| covered-early-by | warn (FE/ME/BF/PO) | a heavy `tier: tier2` case with an empty or missing `covered_early_by:`, or a token that is neither a tier0 case id of this testset nor a resolvable `<stem>/U<n>` (§5c); also `ult-only` (a list of only `<stem>/U<n>` tokens), `not-own-driver` (no tier0 token's run reaches a driver file of the heavy case) and `pre-run-too-long` (the own-driver tier0 token has `est_min` >= 5) |
| regression-per-test | warn | a `new: true` case cmd runs a whole package (`cargo test` with no test name, `ctest` with no `-R`, pytest on a directory or with no path) and does not run the shared per-test driver (`per_test_run.py` or `-m per_test_run`, §5b) |
| pid-slug-unknown | error (all) | a case `provenance.pid` (missing, non-string, `catalog/none` or an off-table slug) classifies as `unclassified` and blocks `summary.gate_ready` with no other message; use a known stage slug, `bfcl/<category>` |
| pytest-q-cancels-driver-v | error | a `per_test_run ... --kind pytest -- <pytest call>` carries `-q`, `-qq`, `--quiet`, `PYTEST_ADDOPTS=-q` or `-o addopts=-q`, so effective verbosity stays below 1, per_test_run adds no `-v`, no per-test line is parsed and the case prints `total=0 verdict=FAIL`; drop `-q` |
| wp-id-unknown | error (task after DESIGN_LINTS_SINCE) / warn | a case `wp:` id names no `<task>/wp/<id>.md` brief, or names a split parent (`SPLIT ->`) instead of its children (an existing brief main never registered is accepted: plan.md §K13a) |
| driver-kill-no-capture | warn | a task driver file has a wall-clock kill (`timeout <n>`, `subprocess` `timeout=`, `.kill()`, `kill -9`, `TerminateProcess`, `taskkill`) and no `proc_snapshot` call (§5a) |
| driver-timeout-line | warn | a task-dir or `scenarios/` driver file named in a case `run.cmd` handles a timeout (`TimeoutExpired`, `TimeoutError`, `socket.timeout`, `requests.exceptions.Timeout`, `asyncio.TimeoutError`) and has no `[case] TIMEOUT` literal (§5a, Driver timeout line) |
| passes-invalid | error | `passes` is not the integer 1 or 2, or `passes: 2` lacks a `passes_reason` of the form `<token>: <detail>` (tokens: `sampling`, `concurrency`, `perf`, `known-flaky`, `cache-reuse`, `external-service`; detail >= 10 chars) |
| spec-mode-no-support | warning | a case whose name or cmd selects a speculative mode (dflash2, mtp, spec) cites no support-matrix line (`support:` or `note:` naming `<doc>.md:<line>`) |
| driver-env-unset | warning | a task-dir driver reads a `LAIATH_*` env var that the case `cmd` does not set and no plan.md `## Runtime assumptions` row names |
| passes-heavy | error | a heavy case (`cost: heavy` or est_min >= 20) declares `passes: 2`; a heavy case runs once (`.claude/rules/validation-and-fix-loop.md`) |
| driver-carry-shape | error | a case `driver_carry:` is not `{paths: [<dep path>...], proof: <non-empty cmd>}`, or a path is not listed verbatim in the case's own `deps`, does not end in `.py`, or starts with `laiath/` |
| passes-signal-single | warn | 1 pass but a flakiness signal (perf pid, non-zero temperature/do_sample, client-side concurrency, `flaky: true`); declare `passes: 2` + `passes_reason`, or `passes: 1` + a >= 15 char `passes_reason`; not raised for a heavy case |
| passes-legacy-testset | warn | v2 testset without `pass_policy: explicit` has tier0 cases with neither `passes` nor a true `deterministic` flag: they now get 1 pass (were 2) |
| deterministic-deprecated | warn | `deterministic` is a no-op (default is 1 pass); remove it, use `passes: 2` where repeats are needed |
| case-without-est | warn -> error after red-team | no numeric `est_min` > 0 |
| case-latency-unjustified | warn -> error after red-team | `est_min` > 2 (local) / 10 (GPU) without a `latency_reason` of >= 15 chars naming an R id, `spec §`, `doc:` or `#issue` |
| whole-suite-run | warn | `est_min` >= 1, no `latency_reason`, not in `mandatory.neighbours.cases`, and a cmd segment runs `_test_*.py` with no suite name (`--skip=` is not a name) or `pytest` on a directory / 2+ files without `-k`/`::` |
| P1 | error strict / warn v2 | local (non-GPU-E2E) new: true case has no `wp` work-package mapping |
| S1 | error (all, if `server`) | duplicate flag in `server.argv` (#1490 layer 6) |
| S2 | error | `pool_blocks * page_size < max_ctx` (#1490 layer 7; engine hard gate) |
| S3 | error | argv `--max-ctx`/`--pool-blocks`/`--max-concurrent` or env `LAIATH_POOL_BLOCKS` != formula value |
| S4 | error | `live_reserve_blocks` given and `pool_blocks - live_reserve_blocks <= 0` |
| S5 | error | `gdn_snapshot_slots - gdn_reserved_live < 1` (both given) |
| S6 | error | `kv_pool_bytes != pool_blocks * block_bytes` (all given) |
| S7 | error | any `pin_budgets[i].bytes < must_cover_bytes` |
| S8 | error v2 | `server` present but `formula` lacks `page_size`/`max_ctx`/`pool_blocks` |
| R1 | error strict | GPU-E2E-bucket case missing `rung` or `server`; `rung` not in enum (all schemas) |
| R2 | error strict | testset has GPU E2E cases but no `rung: canary` case |
| R3 | error v2 | non-canary rung case whose `after` closure lacks a case of the next-lower rung present in the testset (canary<cheap<scaled<rung full) |
| R4 | error strict / warn v2 | `rung: full` case with `tier: tier0` |
| R5 | error strict | `rung: full` case with no `rung: scaled` case whose `scale_of` names it |
| W1 | warn | `schema` is v1 ("new testsets must use validation-testset/v2") |
| W2 | warn v2 | case with `server` has no `evidence_required` item carrying `expect` |
| gpu-bare-python | error | GPU case (`machine: gpu` or GPU-E2E pid) `run.cmd` invokes bare `python` (GPU box only has `python3`) |
| cargo-evidence-feature-gated | error | `cargo test -p <crate>` case whose `evidence_required` test fn is compiled out by a `cfg(feature)` / `required-features` gate the command does not enable |
| cargo-evidence-per-test | error / warn | `new: true` `cargo test` case: an `evidence_required` pattern of the per-test form `<name> \.\.\. ok` (error when the cmd runs serial or uncaptured: `--test-threads=1`, `RUST_TEST_THREADS=1`, `--nocapture`, where libtest splits the line; else warning), or a `-- <names> --exact` cmd whose evidence is not ONE `test result: ok\. N passed; 0 failed` pattern with N = the number of named tests. Accepted form: name the tests in the cmd (`-- <names> --exact`) and match `test result: ok\. N passed; 0 failed`. Error for a task created after `DESIGN_LINTS_SINCE`, warning before |
| perf-sweep-runner | error / warn | a case with `provenance.pool: perf-sweep` whose `run.cmd` does not run the shared perf-vs-base runner `.laiath/scripts/perf_vs_base.py` (any interpreter prefix, `PY_PORTABLE` included); no task-written perf driver. Error for a task created after `DESIGN_LINTS_SINCE`, warning before |
| perf-session-base-runner | error | a task whose `task.json` has `meta.session: perf` with a `provenance.pool: perf-sweep` case, or `.laiath/scripts/perf_vs_base.py` in any case command or task-local driver text (a perf session runs no base-commit run; use a roofline case printing `PERF_RATIO roofline.<id>`); no date cutoff. In path mode (`path-handoff.json`, FE single session) the rule keys on case ownership, not on the cursor: only a case owned by a perf session (`task_types.case_session`, a `WP-<sid>p<n>` or `WP-BUILD-ULT-<sid>p` brief in `wp:`) is checked, so a quality session may carry perf-sweep cases |
| path-future-case | error | in a path-mode task (`path-handoff.json`), a case whose owning session (`task_types.case_session`) is a pending entry after the cursor |
| path-case-unowned | error | in a path-mode task (`path-handoff.json`), a case whose `wp:` has no session-named id (`WP-<sid><q|p><n>`, `WP-BUILD-ULT-<sid><q|p>`, `WP-V<sid><q|p><n>`) |
| pipe-no-pipefail | error | any case `cmd` containing a pipe (`|`, `|&`; not `||`, not inside quotes) without `set -o pipefail` before the first pipe |
| bin-without-build | error | `new: true` GPU case executes `target/{release,debug}/<bin>` but neither `run.cmd` nor its scenario builds it |
| model-id-unserved | error | `new: true` GPU case driver requests a `"model"` literal the server does not serve |
| expect-no-formula-ref | warn | `new: true` GPU case `evidence_required` `expect` lacks `formula_ref: <file>:<line>` |
| expect-key-unknown | error | `evidence_required` `expect` has a key outside `{value, tol_pct}` or a non-numeric `value` (the run reads only those) |
| server-argv-no-echo | error | case with a non-empty `server.argv` whose reachable `.py` drivers never mention `SERVER_ARGV` / `echo_server_argv` |
| argv-placeholder | error | a `server.argv` item that is exactly `<...>` or contains an unfilled `$1`..`$4` placeholder |
| gpu-cargo-no-positive-evidence | error | `machine: gpu` case runs `cargo test` and no evidence pattern asserts `... ok` / `test result: ok` |
| probe-skip-reason | error | `probe: skip` without a `probe_reason` of at least 15 characters |
| perf-in-smoke | warn | a `suite/perf` pid with `tier: tier0` (§5 rule 9) |
| bin-feature-gate | error | `new: true` GPU case builds or runs a binary whose entry point is compiled out by a cargo feature the build command does not enable |
| driver-without-replay-case | error | `new: true` non-local case (`machine` not `local`) whose cmd names a `scenarios/` driver script while no local case cmd contains `replay` + that case id, unless `replay: skip` + `replay_reason` >= 15 chars (§6) |
| driver-without-selftest | error | `new: true` scenarios driver/checker of a non-local case with no local `--selftest` case, unless `selftest: skip` + `selftest_reason` >= 15 chars; also when the driver or a script it names uses an HTTP client (`urllib.request`, `http.client`, `requests.`, `curl`) and none of them starts a stub server (`http.server`/`HTTPServer`/`socketserver`) (§6) |
| testset-over-budget | error | case count exceeds `max_cases - reserve_rt` before red-team (no `testset-redteam*.md`) or `max_cases` after; defaults 20/1; applies when `budget:` is present or task_type has FE/ME/BF/PO; a malformed `budget` is the same error (Budget paragraph, §5b) |
| case-without-required-by | warn / error | FE/ME/BF/PO non-exempt case lacks a valid `required_by` (R id in prd.md/plan.md, `spec §n`, or `doc:<path>#<anchor>` naming a heading of an existing file in the task dir or under `docs/`; never `RT-`); warning before a `testset-redteam*.md` exists, error after; exempt: `new` is not true (except a repeated perf-sweep point), `rung: canary`, a local driver `--selftest`/`replay` case |
| case-text-verbose | warn | case has more than 16 `evidence_required` items or a `why` containing an RT id (`RT-<n>`) |
| deps-catch-all | warn (error when 2+ cases are `machine: gpu`) | testset has >= 2 cases and every case's effective deps are one identical directory glob or the bare default: any edit under it stales every case |
| new-case-without-landing | warn / error | FE/ME/BF/PO non-exempt `new: true` case lacks `lands_at` (repo path under `laiath/crates/<c>/tests\|src` or `workloads/`, or `none` + `landing_reason`) or `enroll: ci\|nightly\|todo-nightly` (+ `todo` for `todo-nightly`), or `none` whose reason describes a CI gap, or a crate landing no quality-suite job runs; same staging as `case-without-required-by` |
| evidence-test-not-found | warn | `cargo test` case `evidence_required` names a test fn not found in the crate sources |
| gguf-analysis | error | `<task>/gguf-analysis.md` is missing or lacks a required heading (GGUF-ANALYSIS spawn, plan agent Step 0), when the rule applies: new tasks (created after `GGUF_STAGE_SINCE`): the input names a `.gguf` file or a `-GGUF` repo id, or scope marked the task (ME or `target.feature_gguf` also fire; an unmarked one is routed to "GGUF-ANALYSIS spawn, then re-run scope"); older tasks: ME or `target.feature_gguf`; only when lint gets the task dir |
| scope-decisions-missing | error | FE/ME/BF/PO with `scope/scope.json` and `plan.md` in the task dir: plan.md has no `Scope decisions` section with `\| C<n> \| include -> R.. / exclude \|` rows |
| scope-component-uncited | error | a scope.json component `C<n>` has no Scope decisions row |
| scope-decision-flipped | error | a Scope decisions row's include/exclude differs from the scope.json `decision` of that component |
| config-dimension-uncited | error | FE/ME/BF/PO with plan.md: a `config_candidates.py` CANDIDATE id has no `Config matrix` row (`\| <candidate id> \| <case ids> or n/a: <reason> \|`) |
| scope-json-missing | error | FE/ME/BF/PO plan.md has `C<n>` Scope decisions rows but the task has no `scope/scope.json` (no scope.json and no `C<n>` rows: silent, legacy task) |
| scope-deliverable-uncited | error | a deliverable `D<n>` of a scope.json include component is cited by no ledger R row as `D<n>: <what>` (normalised substring of its `what`), or the citing row's Cases cell names no testset case (C-LEDGER); path mode waives the case only for a deliverable of a later stage, or, while the cursor is a quality session whose stage keeps its perf session, for a deliverable that names that stage and whose every citing row's WP cell names only that perf session (`<sid>/perf` or `WP-<sid>p<n>`) |
| registry-proposal-unlanded | error | a scope.json `registry_proposals` `P<n>` has no ledger cell `P<n>: land <id> in <path>`, or that row's Cases cell names no case whose `deps` include `<path>` |
| reference-finding-undispositioned | error | a scope.json `reference_findings` `F<n>` with `borrowable: yes\|partial` has no plan.md `Reference borrow` row `\| F<n> \| adopt -> WP<n> \|` or `\| F<n> \| reject: <reason> \|` (C-BORROW) |
| reference-conclusion-uncopied | error | scope.json has a `conclusions` chapter and plan.md's `Reference conclusion` section lacks the `\| F<n> \| use -> WP<n> \|` row of a used finding, or (nothing used) the `\| none \| <chapter conclusion> \|` row |
| reference-conclusion-flipped | error | plan.md `Reference conclusion` has a row for a finding the chapter does not use, or a `none` row while the chapter uses a finding |
| scope-deferred-unsettled | error | a `conclusions.deferred` item has no `plan_decision`, a `plan_decision.revision` different from the scope.json `revision`, or no `Deferred decisions` row in plan.md |
| scope-deferred-mismatch | error | a `Deferred decisions` row's choice, basis, outcome or `by` differs from the item's `plan_decision`, an include row names an R id absent from the ledger, an include outcome is cited by no ledger row, or the Scope decisions row of the deferred component is not `deferred -> Q<n>` |
| scope-not-done-planned | error | a not-done component id of the conclusions chapter appears in a plan ledger row, a wp brief Goal/Files section, or a testset case title / required_by |
| config-unmapped-unreviewed | error | the plan touches files under an engine root, `config_candidates.py` reports UNMAPPED-FEATURES > 0, and `Config matrix` has no `\| unmapped \| <case ids> or n/a: <reason> \|` row |
| da-invariant-test | error | a design-alignment.md row tagged `[invariant]` cites no case that exists, is `machine: local` (or `machine: gpu` with a `cargo test` command: a device-dependent repo test, §2a D4) and whose `run.cmd` avoids `scenarios/` (a product test, not a task-local driver) |
| da-invariant-missing | warn | FE/ME/BF/PO with design-alignment.md and no row tagged `[invariant]` |
| level1-feature-uncovered | error (warn for a task created before 2026-10-28T07:15:22Z or without task_dir) | FE/ME/PO: a Level-1 feature id (thinking, chat_template, tokenizer, eos_stop, streaming, tool_call, ar_vs_hf, smoke, longbench) has no existing case id in `mandatory.features` and no `{not_applicable: <reason>}` |
| level1-na-noreason | error (warn, same cutoff) | FE/ME/PO: `mandatory.features.<id>` is `{not_applicable: <reason>}` with a reason under 15 characters |
| acceptance-perf-quality-missing | error (warn, same cutoff) | FE/ME/PO: no perf case (pool `perf-sweep`, pid `suite/perf*`, or `PERF_RATIO` evidence) or quality case (pool bfcl/conformance/modelenable, or a `mandatory.features` map) and no waiver `{not_included: <reason >= 15 chars>}` (or `{waived: ...}`) under `mandatory.perf_sweep` / `mandatory.quality`; FE/PO also need `user_quote` verbatim in prd.md or scope/request.md |
| value-source-first-run | error | a `new: true` case has `value_source: first-run` and its `pass` text lacks `no threshold set` |
| value-source-missing | warn | a `new: true` perf case has no `value_source` (user, baseline, reference or first-run) |
| algorithm-no-design-case | error | header `change_class: algorithm` and no case carries `design: <doc>#<anchor>` |
| driver-helper-uncovered | error (warning in auto mode, i.e. no `drivers:`) | a key `.py` imports a sibling `X` with `scenarios/X.py` outside the key, or a key file references a script outside the key |
| drivers-missing-file | error | a path in a case's `drivers:` does not exist (the key falls back to the whole `<task>/scenarios/` tree); also (message prefix `run.cmd path` / `replay --output`) a literal repo path in a case `run.cmd`, or the `--output` fixture of a `validation_status.py replay` cmd (an input, it must exist), that does not exist in the head tree. Skipped: dynamic tokens, output positions and paths produced earlier in the same cmd, `target/`, runtime outputs under `<task>/runs/`. Head tree only (a base-tree path is covered by the shared perf runner). The `run.cmd` / `--output` findings are errors for a task created after `DESIGN_LINTS_SINCE`, warnings before |
| prep-wp | error (all) | a `tier: prep` case declares no `wp:` (§1 Tier ladder) |
| prep-after | error (all) | a `tier: prep` case is `after:` a tier0, tier1 or tier2 case (a higher tier may be `after:` a prep case; §5c) |
| machine-facts | error | `<task>/scope/machine-facts.json` exists and: it is unreadable or not schema `laiath.machine-facts/v1`; or plan.md's `Machine facts` section has no `\| <fact id> \| <cell containing the fact summary> \|` row for a fact in the file (`memory_reading`, `gpu`, `gpu_memory`, `pages_limit`: the row only, their summaries carry a reading that changes on regeneration); or a case's `run.cmd` / `server` block sets `ONEAPI_DEVICE_SELECTOR=level_zero:<n>` or `ZE_AFFINITY_MASK=<n>` with n != the known device `l0_index`, or `--device <n>` / `LAIATH_GPU=<n>` with n != its `index` (plain integers only; `level_zero:gpu`, `0.1` / `0,1` forms and `LAIATH_GPU_EXEC=` never match); or the known `engine` fact's `target_os` is `windows` and a case cmd runs `host-helper ` (helpers are Linux-only). Silent without the file, except: a case cmd has `host-helper ` other than at its start after optional `export ...; ` statements. |
| gate-record | error | a case or RA `gate:` mapping, or a brief `## ULT` design-cell `gate: at=<file:line> fact=<id> skip=/<regex>/`, is not a record with `at` = `<path>:<line>` (path exists in the repo), a non-empty `needs`, `fact` = a machine-facts id (optionally `.<field>`), `RA-<n>` or `none`, and, when set, a non-empty `skip` that compiles as a Python regex (§2a **Capability gate (gate:).**) |
| requires-shape | error | a case `requires:` is not a mapping with only the keys `gpu_visible_bytes` and `free_mem_mb`, each a positive integer (§7a) |
| gate-fact-unknown | error | a case `gate.fact` names a machine fact recorded `unknown` in `<task>/scope/machine-facts.json` and the case lists no `ra:` that reads it (§2a **Capability gate (gate:).**) |
| skip-unobservable | error | a gate with `skip:` whose command cannot show the skip print to the classifier: `cargo test` without `--nocapture`/`--show-output`, or a `grep` filter keeping neither `SKIP` nor the skip text (cases, RA rows and brief ULT rows) |
| guard-uncovered | error | an applicable guard (catalog tags: type, include caps, arch) has no `mandatory.guards` case, an unknown case, a `run.cmd` without the catalog test filter, or no `evidence_required` pattern matching the instantiated marker (and rejecting rows=0, and not matching a GUARD-SKIPPED line); `why` is never read |
| guard-target-missing | error | ME type, `target.feature_gguf` or a gguf_analysis mark, but the testset has no `target.guard` with arch and registry_key |
| guard-unknown-id | error | a `mandatory.guards` key is not in the acceptance catalog, or not applicable for the type, this stage's capabilities and arch |
| guard-na-reason | error | `mandatory.guards.<id>` not_applicable with a reason under 15 characters, a user_quote not verbatim in prd.md / scope/request.md, or a capability-bound guard whose capability is include |
| guard-stage-unresolved | error | stage child whose id is not in the parent scope roadmap, or whose parent scope.json is unreadable: no guards are selected |
| epic-item-unmapped | error | epic child: an item in `meta.epic_tests.run` (or a mandatory item applicable here and not deferred) has no case list in `epic_items` |
| epic-defer-mismatch | error | epic child: an `epic_items` `deferred_to` that `meta.epic_tests.defer` does not carry, or a run item marked deferred |
| epic-light-rung | error | epic child: a `light` case lacks `rung: canary\|cheap` and `scale_of`, or `light: none` where the frozen defer says `light: run` |
| epic-waive-forbidden | error | epic child: a frozen mandatory item under `mandatory.*` carries `waived` or `not_included` |
| epic-tier-scope | error | epic child: a case `tier` outside `meta.epic_tests.tiers` (prep always allowed) |
| epic-bound-light | error | epic child: a `meta.epic_tests.bound` run item maps only light (canary/cheap/scale_of) cases |
| guard-key-points-missing | error | gate on and plan.md exists, but it has no `## Guard key points` heading or a table row without `file:line` or `none found: read <files>` |
| mode-unknown | error | a case `modes:` entry names a mode absent from `modes` of `docs/features/feature-obligation-catalog.yaml` |
| mode-conflict | error | an instance `<id>@<combo>` expanded from `modes:` has a catalog `conflicts.argv` token in `server.argv` or in an exported `*_ARGV` value of `run.cmd` (e.g. an inherited `--no-mtp`), or a `conflicts.request` word in `run.cmd` |
| mode-unsupported | warn | a `modes:` combo is not declared in `MODES_SUPPORTED` of a driver the case reaches (or no driver declares it); the combo is not expanded |
