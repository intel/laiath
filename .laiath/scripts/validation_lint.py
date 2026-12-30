#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""S-591 validation-testset static lint rules (plan.md `09-28-validation-ladder-debug-roi` §3/§4).

Pure module, no filesystem/CLI of its own: `lint_testset(testset) -> (errors,
warnings)`. `testset` is the already-parsed validation-testset.yaml dict.
Each item is a `(rule_id, case_id, msg)` tuple (`case_id` is `""` for a
testset-level finding, e.g. a testset-level schema finding). `RULES` maps every rule id to
a one-line description; it is the doc anchor cross-checked by
validation-testset.md §7d and `_test_harness_docs_contract.py`.

Consumed by `validation_status.py` (`lint`/`build`/`run` subcommands) and by
`.claude/hooks/post-testset-lint.py`.

Schema/strictness (D1): `schema: validation-testset/v2` opts a testset into
the v2 rules; `strict` additionally requires `task_type` to intersect
{FE, ME}. v1 testsets (the default when `schema` is absent/anything else)
only trip the `error (all)` rules (G1-G3) plus warnings, so pre-existing
testsets keep parsing/building without new hard failures.

Bucket classification for R1/R2/R4/R5 ("is this a GPU E2E / server-launching
case?") mirrors validation_status.py's `_classify_pid` GPU-E2E-bucket slug
set. It is intentionally duplicated here (not imported) rather than sharing
`_classify_pid` directly: validation_status.py also imports this module, and
this file is executed directly as `__main__` by its own CLI, so an import
cycle would otherwise register two independent copies of both modules in
sys.modules. Keep `_GPU_E2E_SLUGS` in sync with validation_status.py's
`_SLUG_BUCKETS` "GPU E2E (with API)" entries if that table changes.
"""

from __future__ import annotations

import ast
import fnmatch
import json
import os
import posixpath
import re
import shlex
from pathlib import Path, PurePosixPath

import acceptance_catalog  # noqa: E402
import config_candidates  # noqa: E402
import machine_facts  # noqa: E402  (FACT_IDS only)
import scope_validate  # noqa: E402
from scope_validate import _norm_quote  # noqa: E402  (scope.json quote normaliser)

# C-RUNNER-TOKEN: the lint and the at-base inline in validation_status.py key on this literal.
PERF_RUNNER_TOKEN = ".laiath/scripts/perf_vs_base.py"

# C-PYPORT: case-cmd interpreter pick by running it, never `command -v` (a Windows Store `python3` stub is on PATH
# but exits 9009): `python3` when `python3 -V` exits 0, else `python`. Single source for lint, probe, docs and tests.
PY_PORTABLE = '"$(python3 -V >/dev/null 2>&1 && echo python3 || echo python)"'

LITE_MAX_CASES = 10

def _task_repo(task_dir: "Path | str | None") -> Path:
    """Repo root for path-existence checks of a task: the task's own worktree (`task.json` `meta.worktree.path`) when
    that directory exists, else the checkout holding this script."""
    default = Path(__file__).resolve().parents[2]
    if task_dir is None:
        return default
    try:
        meta = json.loads((Path(task_dir) / "task.json").read_text(encoding="utf-8")).get("meta")
        wt = meta.get("worktree") if isinstance(meta, dict) else None
        wp = wt.get("path") if isinstance(wt, dict) else None
    except (OSError, ValueError, AttributeError):
        return default
    return Path(wp) if isinstance(wp, str) and wp and Path(wp).is_dir() else default

# Each rule id and its text here has a mirror row in the rule table of
# `.claude/commands/laiath/references/validation-testset-b-schema-and-lints.md`; a test enforces the match.
RULES: dict[str, str] = {
    "epic-item-unmapped": "epic child (task.json `meta.epic_tests`): a run item has no `epic_items` case list of existing case ids",
    "epic-defer-mismatch": "epic child: an `epic_items` `deferred_to` that the frozen `meta.epic_tests.defer` does not carry, or a run item marked deferred",
    "epic-light-rung": "epic child: a `light` case lacks `rung: canary|cheap` or `scale_of`, or `light` is not a case list where the frozen defer says `light: run`",
    "epic-waive-forbidden": "epic child: a mandatory item of the stage scope is waived / not_included under `mandatory.*`; deferral is allowed, a waiver is not",
    "epic-tier-scope": "epic child: a run item's case has a `tier` outside `meta.epic_tests.tiers` (prep always allowed)",
    "epic-bound-light": "epic child: a `meta.epic_tests.bound` run item maps only light (canary/cheap/scale_of) cases",
    "bound-untagged": "epic child: a `meta.epic_tests.bound` run item maps no non-light case with an `acs:` tag naming an AC id that exists in prd.md or the plan item (error for tasks created after the rule date, else warning)",
    "path-future-case": "path mode (path-handoff.json): a case owned (via `wp:` session-named ids) by a pending session after the cursor",
    "path-case-unowned": "path mode (path-handoff.json): a case whose `wp:` has no session-named id (`WP-<sid><q|p><n>`, `WP-BUILD-ULT-<sid><q|p>`, `WP-V<sid><q|p><n>`)",
    "level1-feature-uncovered": "FE/ME/PO: a Level-1 feature id has no case in `mandatory.features` (error for tasks created after the rule date, else warning)",
    "guard-uncovered": "an applicable guard (catalog tags: type, include caps, arch) has no `mandatory.guards` case, an unknown case, a `run.cmd` without the catalog test filter, or no `evidence_required` pattern matching the instantiated marker (and rejecting rows=0, and not matching a GUARD-SKIPPED line); `why` is never read",
    "guard-target-missing": "ME type, `target.feature_gguf` or a gguf_analysis mark, but the testset has no `target.guard` with arch and registry_key",
    "guard-unknown-id": "a `mandatory.guards` key is not in the acceptance catalog, or (gate on) not applicable for the type, this stage's capabilities and arch",
    "guard-na-reason": "`mandatory.guards.<id>` not_applicable with a reason under 15 characters, a user_quote not verbatim in prd.md / scope/request.md, or a capability-bound guard whose capability is include",
    "guard-stage-unresolved": "stage child whose id is not in the parent scope roadmap, or whose parent scope.json is unreadable: no guards are selected",
    "mode-unknown": "a case `modes:` entry names a mode that the feature obligation catalog (`docs/features/feature-obligation-catalog.yaml`) does not list under `modes` (error)",
    "mode-conflict": "an instance expanded from a case `modes:` combo carries a catalog conflict for one of its modes: a `conflicts.argv` token in `server.argv` or in an exported `*_ARGV` value of `run.cmd`, or a `conflicts.request` word in `run.cmd` (error)",
    "mode-unsupported": "a case `modes:` combo is not declared in the `MODES_SUPPORTED` of a driver the case reaches, or no reachable driver declares it; the combo is not expanded (warning)",
    "guard-key-points-missing": "gate on and plan.md exists, but it has no `## Guard key points` heading or a table row without `file:line` or `none found: read <files>`",
    "level1-na-noreason":"FE/ME/PO: `mandatory.features.<id>` is `{not_applicable: <reason>}` with a reason under 15 characters",
    "acceptance-perf-quality-missing": "FE/ME/PO: no perf case (perf-sweep pool, suite/perf pid, PERF_RATIO evidence) or quality case (bfcl/conformance/modelenable pool, or a features map) and no valid waiver; FE/PO waiver needs a verbatim `user_quote`",
    "value-source-first-run": "new case with `value_source: first-run` whose `pass` text lacks `no threshold set`",
    "value-source-missing": "new perf case without `value_source`",
    "algorithm-no-design-case": "`change_class: algorithm` and no case carries `design: <doc>#<anchor>`",
    "G1": "`after`/`scale_of` id is not a case in this testset",
    "G2": "`after` chain contains a cycle",
    "G3": "tier0 case has a tier1/tier2 case in its `after` closure (deadlocks with tier0-red); a tier0/tier1/tier2 case may be `after:` a prep case",
    "ult-in-tier": "FE/ME/BF/PO testset case is a ULT-bucket case (unit/integration belongs in a WP `## ULT` row, skill §5c)",
    "smoke-not-e2e": "FE/ME/BF/PO tier: tier0 case is not a GPU-E2E-bucket case (tier0 is e2e only, skill §5c)",
    "tier-declared": "`tier` is not one of prep/tier0/tier1/tier2 (legacy smoke/full read as tier0 / tier1-or-tier2), or a declared tier1 case is heavy, "
                     "or a declared tier2 case is not heavy (heavy = perf pid, `cost: heavy`, or est_min >= 20)",
    "B4": "tier0 case est_min exceeds 5 (skill §5 rule 7, per-case limit)",
    "covered-early-by": "heavy tier2 case has no `covered_early_by:` list, or a token is not a tier0 case id / resolvable `<stem>/U<n>` (skill §5c), "
                        "or the list holds only `<stem>/U<n>` ULT tokens (`ult-only`), or a tier0 token's run reaches no driver file of the "
                        "heavy case (`not-own-driver`) or its est_min is >= 5 (`pre-run-too-long`)",
    "regression-per-test": "new: true case cmd runs a whole package (`cargo test` with no test name, `ctest` with no `-R`, `pytest` on a "
                           "directory or with no path) without the shared per-test driver (`per_test_run.py` or `-m per_test_run`) "
                           "(warning; an absolute exit-0 over a whole package hides per-test regressions vs base)",
    "driver-kill-no-capture": "a task-dir `scenarios/` driver has a wall-clock kill (`timeout <n>`, `subprocess... timeout=`, `.kill()`, "
                              "`kill -9`, `TerminateProcess`, `taskkill`) and no `proc_snapshot` call (warning; capture the stacks before a kill)",
    "driver-timeout-line": "a task-dir driver of a `new: true` case handles a timeout (`TimeoutExpired`, `TimeoutError`, `socket.timeout`, "
                           "`requests.exceptions.Timeout`, `asyncio.TimeoutError`) and has no `[case] TIMEOUT` line literal "
                           "(warning; the harness TIMEOUT-SIGNAL reads only that structured line, never prose)",
    "wp-id-unknown": "a case `wp:` id names no `<task>/wp/<id>.md` brief, or names a split parent (`SPLIT ->`) instead of its children "
                     "(C-CUT: error for a task created after DESIGN_LINTS_SINCE, else warning)",
    "pid-slug-unknown": "a case `provenance.pid` (missing, non-string, `catalog/none` or an off-table slug) classifies as `unclassified` in "
                        "validation_status._classify_pid and blocks `summary.gate_ready` with no other message; use a known stage slug, "
                        "`bfcl/<category>`",
    "pytest-q-cancels-driver-v": "a `per_test_run ... --kind pytest -- <pytest call>` leaves effective verbosity max(v,1)-q below 1 (`-q`, `-qq`, "
                                 "`--quiet`, `PYTEST_ADDOPTS=-q`, `-o addopts=-q`): per_test_run adds `-v` only when none is present, so no "
                                 "per-test line is parsed and the case prints `total=0 verdict=FAIL`",
    "P1": "local (non-GPU-E2E) new: true case has no `wp` work-package mapping",
    "S1": "duplicate flag in server.argv (#1490 layer 6)",
    "S2": "server.formula: pool_blocks * page_size < max_ctx (#1490 layer 7; engine hard gate)",
    "S3": "server.argv/env pool/ctx/concurrency value disagrees with server.formula",
    "S4": "server.formula: live_reserve_blocks leaves pool_blocks - live_reserve_blocks <= 0",
    "S5": "server.formula: gdn_snapshot_slots - gdn_reserved_live < 1",
    "S6": "server.formula: kv_pool_bytes != pool_blocks * block_bytes",
    "S7": "server.formula: a pin_budgets[i].bytes < its must_cover_bytes",
    "S8": "server present but server.formula lacks page_size/max_ctx/pool_blocks",
    "lite-type-mismatch": "lite testset (`FL`/`DL` in `task_type`): the list is not exactly one lite token, or the task's recorded type is neither that token's type (`FL` = feature-lite, `DL` = debug) nor `general` (a `general` task may carry either token)",
    "lite-tier": "lite testset: a case whose tier is not tier0 (prep counts as not tier0)",
    "lite-cases": "lite testset: more than 10 cases",
    "lite-time-cap": "lite testset: `time_cap` missing or not a mapping, `case_min` not an int in 1..15, `total_min` not an int in 1..30, a case `est_min` over `case_min`, or the `est_min` sum over `total_min`",
    "lite-perf": "lite testset: a perf-sweep pool case, a perf pid case or a `cost: heavy` case",
    "lite-not-e2e": "FL testset case is not a GPU E2E function case: a cargo test or ULT-bucket case (belongs in WP-BUILD-ULT), a pid outside the GPU-E2E bucket and harness/unit, a GPU-E2E case not on machine: gpu, or a harness/unit case with a laiath/ dep",
    "R1": "GPU-E2E-bucket case missing rung or server; or rung not in the enum",
    "R2": "testset has GPU E2E cases but no rung: canary case",
    "R3": "non-canary rung case's `after` closure lacks a case of the next-lower rung",
    "R4": "rung: full case has tier: tier0",
    "R5": "rung: full case has no rung: scaled case naming it via scale_of",
    "W1": "schema is v1 (new testsets must use validation-testset/v2)",
    "W2": "case with server has no evidence_required item carrying `expect`",
    "G4": "malformed field type (case entry, `after`/`scale_of`, `server`/argv/env/"
          "formula, budget/est_min, evidence_required) — field/case skipped instead of raising",
    "gpu-bare-python": "GPU case run.cmd invokes bare `python` (GPU box only has `python3`; exit 127)",
    "pipe-no-pipefail": "cmd pipes (`|`) without `set -o pipefail` before the first pipe "
                        "(pipeline exit = last stage's; a failing suite exits 0)",
    "cargo-evidence-feature-gated": "cargo test case whose evidence_required test is compiled out by a "
                                    "cfg(feature)/required-features gate the command does not enable",
    "evidence-test-not-found": "cargo test case evidence_required names a test fn not found in the crate (warning)",
    "cargo-evidence-per-test": "new: true cargo test case: per-test `<name> \\.\\.\\. ok` evidence (error when the run is "
                               "serial/uncaptured: --test-threads=1, RUST_TEST_THREADS=1, --nocapture; else warning), "
                               "or `-- <names> --exact` with other than ONE `test result: ok\\. N passed; 0 failed` "
                               "pattern where N = the number of names",
    "perf-sweep-runner": "a `provenance.pool: perf-sweep` case whose run.cmd does not run the shared "
                         "`.laiath/scripts/perf_vs_base.py` (the harness-owned perf-vs-base runner; any interpreter prefix)",
    "perf-session-base-runner": "an epic perf session task (`task.json` `meta.session: perf`) with a `provenance.pool: "
                                "perf-sweep` case, or `.laiath/scripts/perf_vs_base.py` in any case command or "
                                "task-local driver text (a perf session runs no base-commit run)",
    "bin-without-build": "new: true GPU case executes target/{release,debug}/<bin> but neither run.cmd nor its "
                         "scenario drivers contain a `cargo build` producing it (for laiath-api: also the "
                         "laiath-engine cdylib it loads)",
    "model-id-unserved": "new: true GPU case driver requests a `\"model\"` literal the server does not serve "
                         "(error; warning when the served id cannot be determined statically)",
    "expect-no-formula-ref": "new: true GPU case evidence_required `expect` lacks `formula_ref: <file>:<line>` "
                             "or its anchor file is missing (warning)",
    "expect-key-unknown": "evidence_required `expect` dict has a key outside {value, tol_pct} or a non-numeric `value` "
                          "(validation_status reads only those; error)",
    "server-argv-no-echo": "case with a non-empty `server.argv` whose reachable `.py` drivers never mention `SERVER_ARGV` "
                           "or `echo_server_argv` (the run-time argv check cannot match; error)",
    "argv-placeholder": "case `server.argv` item that is exactly `<...>` or carries an unfilled `$1`..`$4` placeholder "
                        "(error; the server would start with a literal placeholder)",
    "gpu-cargo-no-positive-evidence": "`machine: gpu` case runs `cargo test` and no evidence pattern asserts a positive "
                                      "result (`... ok` / `test result: ok`; error)",
    "bin-feature-gate": "GPU case runs target/{release,debug}/<bin> built by `cargo build|run -p <crate> "
                        "--features F` whose `fn main` cfg gate F does not satisfy (names the missing feature(s))",
    "deps-catch-all": "testset has >= 2 cases and every case's effective deps are one identical directory glob or the bare "
                      "default: any edit under it stales every case (warning; error when 2+ cases are `machine: gpu`)",
    "perf-in-smoke": "suite/perf-provenance case has tier: tier0 (perf sweeps belong in tier2; warning)",
    "driver-without-replay-case": "new: true non-local case names a scenarios/ driver but no `machine: local` case "
                                  "replays it (`replay` + the case id in its cmd) and no `replay: skip` + `replay_reason`",
    "driver-without-selftest": "new: true non-local case names a scenarios/ driver but no `machine: local` case runs it "
                               "with `--selftest` (or `selftest: skip` + `selftest_reason`); an HTTP-client driver's "
                               "selftest must use a local stub server",
    "testset-over-budget": "testset has more cases than its budget allows (`budget: {max_cases, reserve_rt}`; "
                           "default 20/1 for FE/ME/BF/PO)",
    "case-without-required-by": "FE/ME/BF/PO non-exempt case lacks a valid `required_by:` (PRD/plan R id, `spec §n`, or `doc:<path>#<anchor>`, never an "
                               "RT id); warning until a `testset-redteam*.md` exists, error after",
    "case-text-verbose": "FE/ME/BF/PO case has more than 16 evidence_required items or a `why` containing an `RT-<n>` id "
                         "(warning; RT traceability belongs in plan.md's disposition table)",
    "new-case-without-landing": "FE/ME/BF/PO non-exempt new: true case lacks `lands_at:` (a laiath/crates/<c>/tests|src or "
                                "workloads/ path, or `none` + `landing_reason`, `none` is one-off only) and `enroll: ci|nightly|todo-nightly` (+ `todo`); same staging as "
                                "case-without-required-by",
    "probe-skip-reason": "`probe: skip` without a `probe_reason` of at least 15 characters",
    "case-without-est": "case has no numeric `est_min` > 0 (R22a; phase sink: warning until a `testset-redteam*.md` exists)",
    "case-latency-unjustified": "case est_min above 2 (local) / 10 (gpu) without a `latency_reason` naming an R id, "
                                "`spec §`, `doc:` or an issue (R22b; phase sink)",
    "whole-suite-run": "case with est_min >= 1 runs a whole test collection without selecting suites (warning; R22b)",
    "passes-invalid": "`passes` is not the integer 1 or 2, or `passes: 2` lacks a `passes_reason` of the form `<token>: <detail>` "
                      "(token in sampling|concurrency|perf|known-flaky|cache-reuse|external-service, detail >= 10 chars); always an error",
    "spec-mode-no-support": "case whose name or cmd selects a speculative mode (dflash2, mtp, spec) cites no support-matrix line "
                            "(a `support:` or `note:` field naming `<doc>.md:<line>`) (warning)",
    "driver-env-unset": "case driver reads a LAIATH_* env var that its `cmd` does not set and no `## Runtime assumptions` "
                        "row of plan.md names (warning)",
    "passes-heavy": "a heavy case (`cost: heavy` or est_min >= 20) declares `passes: 2`; a heavy case runs once "
                    "(validation-and-fix-loop.md § Heavy cases run once); always an error",
    "passes-signal-single": "case runs 1 pass but shows a flakiness signal (perf pid, non-zero temperature/do_sample, client-side "
                            "concurrency, `flaky: true`); declare `passes: 2` + `passes_reason`, or `passes: 1` + a >= 15 char "
                            "`passes_reason` (warning)",
    "passes-legacy-testset": "v2 testset without `pass_policy: explicit` has tier0 cases without `deterministic: true` or `passes`: they now get "
                             "1 pass (were 2); declare `passes: 2` where needed and add `pass_policy: explicit` (warning)",
    "deterministic-deprecated": "`deterministic` is a no-op (default is now 1 pass); remove it and use `passes: 2` where repeat "
                                "runs are needed (warning)",
    "gguf-analysis": "ME task or `target.feature_gguf` set, and `<task>/gguf-analysis.md` is missing or lacks a required heading "
                     "(plan agent Step 0); only when lint gets the task dir",
    "scope-decisions-missing": "a task with `scope/scope.json` and plan.md: plan.md has no `Scope decisions` section with `| C<n> | include -> R.. / exclude |` rows (C-ROW)",
    "scope-component-uncited": "a scope.json component `C<n>` has no Scope decisions row (an include row lists R ids that exist in the ledger)",
    "scope-decision-flipped": "a Scope decisions row's include/exclude differs from the scope.json `decision` of that component",
    "scope-deliverable-uncited": "an include deliverable `D<n>` of scope.json is cited by no ledger R row as `D<n>: <what>` (normalised substring of its `what`), or the citing row's Cases cell names no testset case (C-LEDGER)",
    "scope-json-missing": "FE/ME/BF/PO plan.md has `C<n>` Scope decisions rows but the task has no `scope/scope.json`",
    "config-dimension-uncited": "a `config_candidates.py` CANDIDATE (feature-registry / platform-properties code_refs overlapping the plan's touched files) has no `Config matrix` row `| <id> | <case ids> or n/a: <reason> |` in plan.md",
    "config-unmapped-unreviewed": "the plan touches files under an engine root, registry rows have no existing code_refs (`config_candidates.py` UNMAPPED-FEATURES > 0), and `Config matrix` has no `| unmapped | <case ids> or n/a: <reason> |` row",
    "reference-conclusion-uncopied": "scope.json has a conclusions chapter and plan.md's `Reference conclusion` section lacks the `| F<n> | use -> WP<n> |` row of a used finding, or (nothing used) the `| none | <chapter conclusion> |` row with the verbatim text",
    "reference-conclusion-flipped": "plan.md `Reference conclusion` has a row for a finding the chapter does not use, or a `none` row while the chapter uses a finding",
    "scope-not-done-planned": "a not-done component id of the conclusions chapter appears in a plan ledger row, a wp brief Goal/Files section, or a testset case title / required_by",
    "scope-deferred-unsettled": "a scope.json `conclusions.deferred` item `Q<n>` has no `plan_decision`, a `plan_decision.revision` != scope `revision`, or no `| Q<n> | <choice> | include -> R.. / exclude | by: .. | <basis> |` row in plan.md `Deferred decisions` (C-SETTLE)",
    "scope-deferred-mismatch": "a `Deferred decisions` row differs from scope.json `plan_decision` (choice, basis after `_norm_quote`, outcome, by), an include row names no ledger R id or its `C<n>` is cited by no ledger row with a case, or the deferred component's Scope decisions row is not `deferred -> Q<n>`",
    "registry-proposal-unlanded": "a scope.json `registry_proposals` `P<n>` has no ledger cell `P<n>: land <id> in <path>`, or the row's Cases cell names no case whose `deps` include `<path>`",
    "reference-finding-undispositioned": "(scope.json without a conclusions chapter only) a scope.json `reference_findings` `F<n>` with `borrowable` yes/partial has no `Reference borrow` row `| F<n> | adopt -> WP<n> |` or `| F<n> | reject: <reason> |`",
    "da-invariant-test": "a design-alignment.md row tagged `[invariant]` cites no case that exists, is `machine: local` (or `machine: gpu` running `cargo test`) and runs a product test (not `scenarios/`)",
    "drivers-missing-file": "a case's `drivers:` lists a path that does not exist under `<task>/scenarios/`, the task dir or the repo, or its `run.cmd` names a repo path (incl. a `validation_status.py replay --output <fixture>`, which is an input) that does not exist and is not written earlier in the same cmd (head tree; warning for a task created before DESIGN_LINTS_SINCE)",
    "driver-carry-shape": "a case `driver_carry:` is not `{paths: [<dep path>...], proof: <non-empty cmd>}`, or a path is not listed verbatim in the case's own `deps`, does not end in `.py`, or starts with `laiath/` (error)",
    "driver-helper-uncovered": "a file in a case's driver key imports or references a task-dir script outside that key (error with `drivers:`, warning in auto mode)",
    "da-invariant-missing": "FE/ME/BF/PO with design-alignment.md and no row tagged `[invariant]` (warning)",
    "prep-wp": "a `tier: prep` case has no `wp:` (missing or empty): a prep case runs once every WP it names has a completed implement item",
    "prep-after": "a `tier: prep` case has a tier0/tier1/tier2 case in its `after` closure (prep runs before tier0; only a higher tier may be `after:` a prep case)",
    "gate-record": "a case `gate:` (or a brief `## ULT` design-cell `gate: at=<file:line> fact=<id> skip=/<regex>/`) is not a mapping/record with `at` = "
                   "`<path>:<line>` whose path exists in the repo, a non-empty `needs`, `fact` = a machine-facts id (optionally `.<field>`), `RA-<n>` or `none`, "
                   "and, when set, a non-empty `skip` that compiles as a Python regex (error)",
    "gate-fact-unknown": "a case `gate.fact` names a machine fact recorded `unknown` in `<task>/scope/machine-facts.json` and the case lists no `ra:` that reads it (error)",
    "requires-shape": "a case `requires:` is not a mapping with only the keys `gpu_visible_bytes` and `free_mem_mb`, each a positive integer (error)",
    "skip-unobservable": "a gate with `skip:` whose command cannot show the skip print to the classifier: `cargo test` without `--nocapture`/`--show-output`, "
                         "or a `grep` filter keeping neither `SKIP` nor the skip text (error; for cases, RA rows and brief ULT rows)",
    "machine-facts": "`<task>/scope/machine-facts.json` exists and: it is unreadable or not schema `laiath.machine-facts/v1`; or plan.md's `Machine facts` section has no `| <fact id> | <cell containing the fact summary> |` row for a fact (memory_reading, gpu, gpu_memory, pages_limit: row presence only); or a case sets `ONEAPI_DEVICE_SELECTOR=level_zero:<n>` / `ZE_AFFINITY_MASK=<n>` other than the known device `l0_index`, or `--device <n>` / `LAIATH_GPU=<n>` other than its `index`; or the known `engine` fact's `target_os` is `windows` and a case cmd runs `host-helper ` (helpers are Linux-only); with or without the file, a case cmd has `host-helper ` other than at its start after optional `export ...; ` statements",
}

SCOPE_ROW_RE = re.compile(r"^\|\s*(C\d+)\s*\|\s*(include|exclude|deferred)\b(.*?)\|?\s*$")  # C-ROW


def _section_lines(text: str, needle: str) -> list[str] | None:
    """Lines of the first section whose heading contains `needle` (case-insensitive), until a heading of <= level."""
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        m = re.match(r"^(#{1,6})\s+(.*)$", ln)
        if m and needle.lower() in m.group(2).lower():
            lvl = len(m.group(1))
            out = []
            for l2 in lines[i + 1:]:
                m2 = re.match(r"^(#{1,6})\s", l2)
                if m2 and len(m2.group(1)) <= lvl:
                    break
                out.append(l2)
            return out
    return None


def parse_scope_rows(plan_text: str) -> list[dict]:
    """Rows of plan.md's `Scope decisions` section (C-ROW): {id, kind, rest, row}."""
    sec = _section_lines(plan_text, "Scope decisions") or []
    rows = []
    for ln in sec:
        m = SCOPE_ROW_RE.match(ln.strip())
        if m:
            rows.append({"id": m.group(1), "kind": m.group(2), "rest": m.group(3), "row": ln})
    return rows


def parse_deferred_rows(plan_text: str) -> dict[str, dict]:
    """Rows of plan.md's `Deferred decisions` section (C-SETTLE): {Q id: {choice, outcome, rest, by, basis}}."""
    out: dict[str, dict] = {}
    for ln in _section_lines(plan_text, "Deferred decisions") or []:
        ln = ln.strip()
        if not ln.startswith("|"):
            continue
        cells = [c.strip() for c in ln.strip("|").split("|")]
        if len(cells) < 5 or not re.fullmatch(r"Q\d+", cells[0]):
            continue
        m = re.match(r"(include|exclude)\b(.*)$", cells[2], re.I)
        b = re.match(r"by:\s*(\S+)", cells[3], re.I)
        out.setdefault(cells[0], {"choice": cells[1], "outcome": m.group(1).lower() if m else cells[2],
                                  "rest": m.group(2) if m else "", "by": b.group(1) if b else cells[3],
                                  "basis": "|".join(cells[4:])})
    return out


def _deferred_items(scope: dict | None) -> list[dict]:
    concl = scope.get("conclusions") if isinstance(scope, dict) else None
    items = concl.get("deferred") if isinstance(concl, dict) else None
    return [i for i in items if isinstance(i, dict) and isinstance(i.get("id"), str)] if isinstance(items, list) else []


def _deferred_findings(scope: dict, plan_txt: str, ledger: list, by_id: dict | None) -> list[tuple[str, str, str]]:
    """C-SETTLE: every deferred item settled by plan and the plan rows equal the scope.json plan_decision.
    `by_id` None (implement gate, no testset read): a ledger Cases cell only has to be non-empty."""
    out: list[tuple[str, str, str]] = []
    drows = parse_deferred_rows(plan_txt)
    srows = parse_scope_rows(plan_txt)
    ledger_ids = {r["id"] for r in ledger}
    for it in _deferred_items(scope):
        qid, cid = it["id"], it.get("component")
        pd = it.get("plan_decision")
        if not isinstance(pd, dict):
            out.append(("scope-deferred-unsettled", "", f"{qid}: scope.json item has no plan_decision (plan settles it, plan.md C-SETTLE)"))
            continue
        if pd.get("revision") != scope.get("revision"):
            out.append(("scope-deferred-unsettled", "", f"{qid}: plan_decision.revision {pd.get('revision')!r} != scope revision {scope.get('revision')!r}"))
            continue
        row = drows.get(qid)
        if row is None:
            out.append(("scope-deferred-unsettled", "", f"{qid}: plan.md `Deferred decisions` has no `| {qid} | ... |` row"))
            continue
        bad: list[str] = []
        if _norm_quote(row["choice"]) != _norm_quote(str(pd.get("choice", ""))):
            bad.append(f"choice {row['choice']!r} != {pd.get('choice')!r}")
        if _norm_quote(row["basis"]) != _norm_quote(str(pd.get("basis", ""))):
            bad.append("basis differs from scope.json plan_decision.basis")
        if row["outcome"] != pd.get("outcome"):
            bad.append(f"outcome {row['outcome']!r} != {pd.get('outcome')!r}")
        if row["by"] != pd.get("by"):
            bad.append(f"by {row['by']!r} != {pd.get('by')!r}")
        if row["outcome"] == "include":
            rids = re.findall(r"R\d+", row["rest"])
            if not rids or not set(rids) <= ledger_ids:
                bad.append("include row lists no existing ledger R id")
            cited = [r for r in ledger if re.search(rf"(?<![\w-]){re.escape(str(cid))}\s*:", r["req"])]
            if by_id is None:
                has_case = any(re.search(r"[\w.-]+", r["cases"]) and r["cases"].strip().lower() != "none" for r in cited)
            else:
                has_case = any(_case_ids_in(r["cases"], by_id) for r in cited)
            if not has_case:
                bad.append(f"include outcome but no ledger row cites `{cid}:` with a case")
        mine = [r for r in srows if r["id"] == cid]
        if not mine or any(r["kind"] != "deferred" or not re.search(rf"->\s*{re.escape(qid)}\b", r["rest"]) for r in mine):
            bad.append(f"Scope decisions row of {cid} is not `| {cid} | deferred -> {qid} |`")
        for b in bad:
            out.append(("scope-deferred-mismatch", "", f"{qid}: {b}"))
    return out


def deferred_settlement_findings(td) -> list[tuple[str, str, str]]:
    """RT-30 public helper (implement gate): scope-deferred-unsettled / -mismatch / scope-plan-decision-form
    for `<td>/scope/scope.json` against `<td>/plan.md`; [] when scope.json has no deferred item."""
    td = Path(td)
    scope = scope_validate.load_scope(td) if scope_validate.scope_path(td).is_file() else None
    if not _deferred_items(scope):
        return []
    plan_f = td / "plan.md"
    plan_txt = plan_f.read_text(encoding="utf-8", errors="replace") if plan_f.is_file() else ""
    out = [(r, "", m) for r, m in scope_validate.validate(td, headless=os.environ.get("LAIATH_HEADLESS_GOAL") == "1")
           if r == "scope-plan-decision-form"]
    return out + _deferred_findings(scope, plan_txt, _ledger_rows(plan_txt), None)


def _ledger_rows(plan_text: str) -> list[dict]:
    """Rows of the first table under a heading containing `ledger` (C-LEDGER): {id, req, wp, files, cases}.

    Cells split on unescaped `|`; `\\|` is a literal pipe (GFM). Only the Requirement cell is free prose (it
    quotes scope.json `what` text verbatim, e.g. `||a(t) - v_j||`), so when a row has more cells than the
    table header, the surplus cells are re-joined into `req` (wp/files/cases are read from the row's end)."""
    sec = _section_lines(plan_text, "ledger") or []

    out = []
    width = None
    for ln in sec:
        if not ln.strip().startswith("|"):
            continue
        raw = [c.replace("\\|", "|") for c in re.split(r"(?<!\\)\|", ln.strip())]
        cells = [c.strip() for c in raw]
        if width is None and not re.fullmatch(r"R\d+", cells[1] if len(cells) > 1 else ""):
            width = len(cells)  # the header row
            continue
        if len(cells) >= 7 and re.fullmatch(r"R\d+", cells[1]):
            extra = max(0, len(cells) - (width or 7))
            out.append({"id": cells[1], "req": "|".join(raw[2:3 + extra]).strip(), "wp": cells[-4], "files": cells[-3], "cases": cells[-2]})
    return out


def _case_ids_in(cell: str, by_id: dict) -> list[str]:
    return [t for t in re.findall(r"[\w.-]+", cell) if t in by_id]


def _candidate_findings(td: Path, plan_txt: str | None) -> list[tuple[str, str, str]]:
    """Config matrix coverage of the computed candidates (needs only plan.md, not scope.json)."""
    if plan_txt is None:
        return []
    out: list[tuple[str, str, str]] = []
    touched = config_candidates.touched_files(td)
    lines = [ln.strip() for ln in _section_lines(plan_txt, "Config matrix") or []]

    def has_row(rid: str) -> bool:
        pat = re.compile(r"^\|\s*" + re.escape(str(rid)) + r"\s*\|", re.I)
        return any(pat.match(ln) for ln in lines)

    seen: set = set()
    for c in config_candidates.candidates(touched):
        if c["id"] not in seen and not has_row(c["id"]):
            out.append(("config-dimension-uncited", "",
                        f"config candidate `{c['id']}` ({c['source']}, code_ref {c['code_ref']}, touched {c['touched']}) has no `Config matrix` row"))
        seen.add(c["id"])
    roots = config_candidates.engine_roots()
    if any(t.startswith(r) for t in touched for r in roots):
        un = config_candidates.unmapped_features()
        if un and not has_row("unmapped"):
            out.append(("config-unmapped-unreviewed", "",
                        f"plan touches engine-root files and {len(un)} registry row(s) have no existing code_refs; add a `| unmapped | <cases> or n/a: <reason> |` Config matrix row"))
    return out


def _reference_conclusion_findings(plan_txt: str, concl: dict, scope_comps: list, ledger: list) -> list[tuple[str, str, str]]:
    ref = concl.get("reference") if isinstance(concl.get("reference"), dict) else {}
    used = [u.get("finding") for u in ref.get("used") or [] if isinstance(u, dict)]
    text = ref.get("conclusion") if isinstance(ref.get("conclusion"), str) else ""
    rows: dict[str, str] = {}
    for ln in _section_lines(plan_txt, "Reference conclusion") or []:
        m = re.match(r"^\|\s*(F\d+|none)\s*\|\s*(.*?)\s*\|?\s*$", ln.strip())
        if m:
            rows.setdefault(m.group(1), m.group(2))
    out: list[tuple[str, str, str]] = []
    for f in used:
        if f not in rows:
            out.append(("reference-conclusion-uncopied", "", f"used finding {f} has no `| {f} | use -> WP<n> |` row in `Reference conclusion`"))
    comp_of = {u.get("finding"): u.get("must_do") for u in ref.get("used") or [] if isinstance(u, dict)}
    for f in used:
        if f not in rows:
            continue
        m = re.search(r"use\s*->\s*(WP[\w-]+)", rows[f], re.I)
        if not m:
            out.append(("reference-conclusion-flipped", "", f"`Reference conclusion` row {f} does not read `use -> WP<n>`: {rows[f]!r}"))
            continue
        cid = comp_of.get(f)
        comp = next((c for c in scope_comps if isinstance(c, dict) and c.get("id") == cid), {}) if cid else {}
        keys = {cid} | {d.get("id") for d in comp.get("deliverables") or [] if isinstance(d, dict)}
        keys.discard(None)
        wp = m.group(1).lower()
        if not any(wp in re.findall(r"wp[\w-]+", r["wp"].lower())
                   and keys & set(re.findall(r"[\w-]+", r["req"])) for r in ledger):
            out.append(("reference-conclusion-flipped", "", f"{f} -> {m.group(1)} carries no ledger row for {cid}"))
    for f in rows:
        if f != "none" and f not in used:
            out.append(("reference-conclusion-flipped", "", f"`Reference conclusion` row {f} is not a used finding of the scope conclusions chapter"))
    if used and "none" in rows:
        out.append(("reference-conclusion-flipped", "", "`Reference conclusion` has a `none` row but the chapter uses a finding"))
    if not used and (not text or _norm_quote(rows.get("none", "")) != _norm_quote(text)):
        out.append(("reference-conclusion-uncopied", "", "`Reference conclusion` lacks the `| none | <chapter conclusion> |` row with the verbatim chapter text"))
    return out


def _not_done_planned_findings(td: Path, concl: dict, ledger: list, by_id: dict) -> list[tuple[str, str, str]]:
    ids = [n.get("component") for n in concl.get("not_done") or [] if isinstance(n, dict) and isinstance(n.get("component"), str)]
    ids += [i.get("component") for i in _deferred_items({"conclusions": concl})
            if isinstance(i.get("plan_decision"), dict) and i["plan_decision"].get("outcome") == "exclude"
            and isinstance(i.get("component"), str)]
    out: list[tuple[str, str, str]] = []
    wp_texts = []
    wp_dir = td / "wp"
    if wp_dir.is_dir():
        for f in sorted(wp_dir.glob("*.md")):
            txt = f.read_text(encoding="utf-8", errors="replace")
            wp_texts.append((f.name, "\n".join((_section_lines(txt, "Goal") or []) + (_section_lines(txt, "Files") or []))))
    for cid in ids:
        pat = re.compile(rf"(?<![\w-]){re.escape(cid)}(?![\w-])")
        where = [f"ledger row {r['id']}" for r in ledger
                 if pat.search(" ".join(str(r.get(k, "")) for k in ("id", "req", "files", "cases")))]
        where += [f"wp brief {n}" for n, t in wp_texts if pat.search(t)]
        for case_id, case in by_id.items():
            if not isinstance(case, dict):
                continue
            rb = case.get("required_by")
            blob = " ".join([str(case.get("title") or ""), " ".join(map(str, rb)) if isinstance(rb, list) else str(rb or "")])
            if pat.search(blob):
                where.append(f"testset case {case_id}")
        if where:
            out.append(("scope-not-done-planned", "", f"not-done component {cid} is planned in: {', '.join(where)}"))
    return out


def _scope_json_findings(td: Path, scope: dict | None, plan_txt: str | None, by_id: dict,
                         types: set) -> list[tuple[str, str, str]]:
    """Plan-vs-scope.json fidelity (plan.md D3): ids and deliverable text only, no wording heuristics."""
    out: list[tuple[str, str, str]] = list(_candidate_findings(td, plan_txt))
    rows = parse_scope_rows(plan_txt) if plan_txt is not None else []
    if scope is None:
        if rows and types & {"FE", "ME", "BF", "PO"}:
            out.append(("scope-json-missing", "", "plan.md has `C<n>` Scope decisions rows but the task has no scope/scope.json"))
        return out
    for rule, msg in scope_validate.validate(td, headless=os.environ.get("LAIATH_HEADLESS_GOAL") == "1"):
        out.append((rule, "", msg))
    if plan_txt is None:
        return out
    comps = [c for c in scope.get("components", []) if isinstance(c, dict) and isinstance(c.get("id"), str)]
    ledger = _ledger_rows(plan_txt)
    ledger_ids = {r["id"] for r in ledger}
    if not rows:
        out.append(("scope-decisions-missing", "", "plan.md has no `Scope decisions` section with `| C<n> | include -> R.. |` rows"))
    for c in comps:
        mine = [r for r in rows if r["id"] == c["id"]]
        if not mine:
            if rows and c.get("decision") in ("include", "exclude"):
                out.append(("scope-component-uncited", "", f"scope.json component {c['id']} has no Scope decisions row"))
            continue
        if c.get("decision") == "deferred":
            continue  # checked against the Deferred decisions rows (_deferred_findings)
        for r in mine:
            if c.get("decision") in ("include", "exclude") and r["kind"] != c["decision"]:
                out.append(("scope-decision-flipped", "", f"{c['id']}: plan row says {r['kind']}, scope.json says {c['decision']}"))
            elif r["kind"] == "include":
                rids = re.findall(r"R\d+", r["rest"])
                if not rids or not set(rids) <= ledger_ids:
                    out.append(("scope-component-uncited", "", f"{c['id']} include row lists no existing ledger R id: {r['row'].strip()[:80]}"))
    later = _later_path_stages(td)
    perf_stage = _quality_stage_with_kept_perf(td)
    stage_ids = {s.get("id") for s in scope.get("roadmap") or [] if isinstance(s, dict) and isinstance(s.get("id"), str)}
    names = {c["id"]: str(c.get("name") or "") for c in comps}
    for d in scope_validate.deliverables(scope):
        did, what = d["id"], d.get("what") or ""
        named = {sid for sid in stage_ids
                 if re.search(rf"(?<![\w-]){re.escape(sid)}(?![\w-])", what + " " + names.get(d["component"], ""))}
        future_only = bool(later) and bool(named) and named <= later
        needle = _norm_quote(f"{did}: {what}")
        cited = [r for r in ledger if re.search(rf"(?<![\w-]){re.escape(did)}\s*:", r["req"])]
        full = [r for r in cited if needle in _norm_quote(r["req"])]
        if not cited:
            out.append(("scope-deliverable-uncited", "", f"deliverable {did} ({d['component']}) is cited by no ledger R row as `{did}: <what>`"))
        elif not full:
            out.append(("scope-deliverable-uncited", "", f"deliverable {did}: ledger row {cited[0]['id']} cites it but its cell lacks the scope.json `what` text"))
        elif future_only:
            continue
        elif (perf_stage is not None and perf_stage in named
              and all(_owner_is_perf_session(r["wp"], perf_stage) for r in full)):
            continue  # measured by this stage's kept perf session: its cases are written when it starts
        elif not any(_case_ids_in(r["cases"], by_id) for r in full):
            out.append(("scope-deliverable-uncited", "", f"deliverable {did}: ledger row {full[0]['id']} Cases cell names no testset case"))
    excluded = {c["id"] for c in comps if c.get("decision") == "exclude"}
    excluded |= {n.get("component") for n in ((scope.get("conclusions") or {}).get("not_done") or [])
                 if isinstance(n, dict)}
    for p in scope.get("registry_proposals", []) or []:
        pid = p.get("id")
        pcomps = [x for x in (p.get("components") or []) if isinstance(x, str)]
        if pcomps and all(x in excluded for x in pcomps):
            continue  # scope-not-done-planned wins: an excluded component is not planned, so its proposal needs no landing row
        found = False
        for r in ledger:
            m = re.search(rf"(?<![\w-]){re.escape(str(pid))}\s*:\s*land\s+\S+\s+in\s+`?([^\s`,;|]+)", r["req"])
            if not m:
                continue
            path = m.group(1).rstrip(".")
            for cid in _case_ids_in(r["cases"], by_id):
                deps = by_id[cid].get("deps")
                if isinstance(deps, list) and any(isinstance(x, str) and (x == path or fnmatch.fnmatch(path, x)) for x in deps):
                    found = True
            break
        if not found:
            out.append(("registry-proposal-unlanded", "", f"registry proposal {pid} has no ledger row `{pid}: land <id> in <path>` with a case whose deps include that path"))
    concl = scope.get("conclusions")
    if isinstance(concl, dict):
        out.extend(_reference_conclusion_findings(plan_txt, concl, comps, ledger))
        out.extend(_deferred_findings(scope, plan_txt, ledger, by_id))
        out.extend(_not_done_planned_findings(td, concl, ledger, by_id))
        return out
    borrow = {}
    for ln in _section_lines(plan_txt, "Reference borrow") or []:
        m = re.match(r"^\|\s*(F\d+)\s*\|\s*(adopt\s*->\s*WP[\w-]+|reject:\s*\S.*?)\s*\|?\s*$", ln.strip())
        if m:
            borrow[m.group(1)] = m.group(2)
    for f in scope.get("reference_findings", []) or []:
        if f.get("borrowable") in ("yes", "partial") and f.get("id") not in borrow:
            out.append(("reference-finding-undispositioned", "", f"reference finding {f.get('id')} (borrowable: {f.get('borrowable')}) has no `Reference borrow` row"))
    return out


def _da_rows(da_text: str) -> list[tuple[str, str]]:
    return [(m.group(1), ln) for ln in da_text.splitlines() if (m := re.match(r"^\|\s*(DA-\d+)\s", ln))]


GGUF_ANALYSIS_ANCHORS = scope_validate.GGUF_ANALYSIS_ANCHORS

# B4 (skill §5 rule 7): per-case smoke limit, inclusive; no tier-total cap.
SMOKE_CASE_MAX_MIN = 5

# Tier names (task harness-tiers-debug-resume C-TIER): tier0 = short e2e gate, tier1 = other light cases,
# tier2 = heavy cases. `smoke`/`full` are legacy values, read only.
TIERS = ("prep", "tier0", "tier1", "tier2")
LEGACY_TIERS = ("smoke", "full")


def is_tier0(d: dict) -> bool:
    return d.get("tier") in ("tier0", "smoke") or d.get("smoke") is True


def is_prep(d: dict) -> bool:
    return d.get("tier") == "prep"

# R3's ladder ordering (schema §3): canary < cheap < scaled < full.
_RUNG_ORDER = ["canary", "cheap", "scaled", "full"]
_RUNG_ENUM = set(_RUNG_ORDER)

# read-only alias for records and testsets written before the rename (frozen fixture j60_keys)
_LEGACY_PID_PREFIXES = {"nightly/": "suite/"}


def canon_pid(pid) -> str:
    """Map a legacy `nightly/` pid to `suite/` (a leading `new/` is kept); nothing else changes."""
    pid = str(pid or "")
    head = "new/" if pid.startswith("new/") else ""
    rest = pid[len(head):]
    for old, new in _LEGACY_PID_PREFIXES.items():
        if rest.startswith(old):
            rest = new + rest[len(old):]
            break
    return head + rest


def perf_pid(pid) -> bool:
    core = canon_pid(pid)
    core = core[4:] if core.startswith("new/") else core
    return core == "suite/perf" or core.startswith("suite/perf/")


# See module docstring: duplicated from validation_status.py's `_SLUG_BUCKETS`
# "GPU E2E (with API)" bucket entries (bfcl matched by prefix there too).
_GPU_E2E_SLUGS = (
    "ci/gpu-smoke", "ci/api-test", "suite/t3-e2e", "suite/perf", "suite/wl11",
    "suite/wl-qwen38", "suite/linux-e2e-wl07", "suite/linux-e2e-wl13",
    "suite/replay", "me/2a", "me/2b", "me/2c", "me/row5",
    "conf/s586/tierA", "conf/s586/tierB",
)

# Mirrors the `ult/*` keys of validation_status.py's `_SLUG_BUCKETS` (a test asserts equality).
_ULT_SLUGS = ("ci/t1-unit", "suite/t2-mock", "conf/s586/renderer", "suite/linux-perf")

# Mirrors the `_SLUG_BUCKETS` keys of validation_status.py whose bucket is not `unclassified` (a test asserts equality).
_CLASSIFIED_PID_SLUGS: tuple[str, ...] = (
    "ci/t1-unit", "suite/t2-mock", "conf/s586/renderer", "suite/linux-perf",
    "ci/gpu-smoke", "ci/api-test", "suite/t3-e2e", "suite/perf", "suite/wl11", "suite/wl-qwen38",
    "suite/linux-e2e-wl07", "suite/linux-e2e-wl13", "suite/replay",
    "me/2a", "me/2b", "me/2c", "me/row5", "conf/s586/tierA", "conf/s586/tierB",
    "harness/unit",
)


def _pid_slug_known(pid: object) -> bool:
    """Mirror of validation_status._classify_pid: True iff the pid does not classify as `unclassified`."""
    if not isinstance(pid, str):
        return False
    core = pid[4:] if pid.startswith("new/") else pid
    if core.startswith("bfcl/"):
        return True
    return any(core == slug or core.startswith(slug + "/") for slug in _CLASSIFIED_PID_SLUGS)


def _is_num(x: object) -> bool:
    """True iff `x` is a real number (bool excluded — `True`/`False` are not
    valid budget/formula values even though `isinstance(True, int)`)."""
    return isinstance(x, (int, float)) and not isinstance(x, bool)


_HTTP_CLIENT_RE = re.compile(r"urllib\.request|http\.client|\brequests\.(?:get|post|put|delete|patch|head|request|Session)\b|\bcurl\s")
_GIT_RANGE_RE = re.compile(r"^[\w\-][\w./\-~^@]*\.\.\.?[\w\-~^@][\w./\-~^@]*$")  # `origin/main..HEAD`, `a...b`
_STUB_RE = re.compile(r"http\.server|HTTPServer|socketserver")
_CI_GAP_RE = re.compile(r"\b(no|not run by|not in|without)\s+(a\s+)?(ci|nightly)\b|\bgpu[- ]only\b|\bci path\b", re.I)


def _reason_ok(r: object) -> bool:
    return isinstance(r, str) and len(r.strip()) >= 15


def _hashable(x: object) -> bool:
    try:
        hash(x)
        return True
    except TypeError:
        return False


def _is_gpu_e2e_case(case: dict) -> bool:
    provenance = case.get("provenance")
    pid = provenance.get("pid") if isinstance(provenance, dict) else None
    if not isinstance(pid, str):
        return False
    core = pid[4:] if pid.startswith("new/") else pid
    if core.startswith("bfcl/"):
        return True
    return any(core == slug or core.startswith(slug + "/") for slug in _GPU_E2E_SLUGS)


_LITE_CARGO_TEST_RE = re.compile(r"\bcargo\s+(\+\S+\s+)?(test|nextest)\b")
_LITE_WORKTREE_DEP_RE = re.compile(r"^\.laiath/tmp/worktrees/[^/]+/")


def _lite_not_e2e_msg(case: dict) -> str | None:
    """`lite-not-e2e` (FL only): the first matching clause of (a)-(d), else None."""
    provenance = case.get("provenance")
    pid = provenance.get("pid") if isinstance(provenance, dict) else None
    run = case.get("run")
    cmd = run.get("cmd") if isinstance(run, dict) else None
    if (isinstance(cmd, str) and _LITE_CARGO_TEST_RE.search(cmd)) or _is_ult_case(case):
        return "unit/integration test belongs in a `wp/WP-BUILD-ULT.md` ULT row, not the FL testset"
    core = canon_pid(pid)
    core = core[4:] if core.startswith("new/") else core
    is_unit = core == "harness/unit" or core.startswith("harness/unit/")
    cc = dict(case)
    if isinstance(provenance, dict):
        cc["provenance"] = {**provenance, "pid": canon_pid(pid)}
    if _is_gpu_e2e_case(cc):
        if case.get("machine") != "gpu":
            return "GPU-E2E-bucket FL case must declare `machine: gpu`"
        return None
    if not is_unit:
        return "FL tier0 case is not a GPU-E2E-bucket case"
    deps = case.get("deps")
    for d in deps if isinstance(deps, list) else []:
        if isinstance(d, str) and _LITE_WORKTREE_DEP_RE.sub("", d).startswith("laiath/"):
            return "a case on engine code is GPU E2E (harness/unit case has a `laiath/` dep)"
    return None


def _is_ult_case(case: dict) -> bool:
    provenance = case.get("provenance")
    pid = provenance.get("pid") if isinstance(provenance, dict) else None
    if not isinstance(pid, str):
        return False
    core = pid[4:] if pid.startswith("new/") else pid
    return any(core == slug or core.startswith(slug + "/") for slug in _ULT_SLUGS)


REPEATABLE_FLAGS = frozenset({"--model-root"})


def _argv_map(argv: list) -> tuple[dict[str, str | None], list[str]]:
    """Parse a `server.argv` list into (flag -> value map, duplicate flags).

    A flag not followed by another `--flag` token takes that token as its
    value; a flag immediately followed by another flag (or at the end of the
    list) is a boolean flag with value `None`. Reused by WP2 for SERVER_ARGV
    matching."""
    flag_map: dict[str, str | None] = {}
    dups: list[str] = []
    split: list = []
    for tok in argv:
        if isinstance(tok, str) and tok.startswith("--") and "=" in tok:
            fl, _eq, val = tok.partition("=")
            split += [fl, val]
        else:
            split.append(tok)
    argv = split
    i = 0
    n = len(argv)
    while i < n:
        tok = argv[i]
        if isinstance(tok, str) and tok.startswith("--"):
            value: str | None = None
            if i + 1 < n and not (isinstance(argv[i + 1], str) and argv[i + 1].startswith("--")):
                value = argv[i + 1]
                i += 2
            else:
                i += 1
            if tok in REPEATABLE_FLAGS and tok in flag_map:
                value = "\x1f".join(str(v) for v in (flag_map[tok], value) if v is not None)
            elif tok in flag_map and tok not in dups:
                dups.append(tok)
            flag_map[tok] = value
        else:
            i += 1
    return flag_map, dups


def _after_closure(cid: str, by_id: dict) -> tuple[set[str], bool]:
    """Transitive `after` closure of `cid` (unknown ids skipped — G1's job).

    Returns `(closure_ids, cycle_detected)`."""
    closure: set[str] = set()
    visited: set[str] = set()
    stack: list[str] = []
    cycle = False

    def visit(node: str) -> None:
        nonlocal cycle
        if node in stack:
            cycle = True
            return
        if node in visited:
            return
        visited.add(node)
        case = by_id.get(node)
        if case is None:
            return
        stack.append(node)
        after_val = case.get("after")
        for ref in after_val if isinstance(after_val, list) else []:
            if _hashable(ref) and ref in by_id:
                closure.add(ref)
                visit(ref)
        stack.pop()

    visit(cid)
    return closure, cycle


def _emit(errors: list, warnings: list, is_error: bool, rule: str, cid: str, msg: str) -> None:
    (errors if is_error else warnings).append((rule, cid, msg))


# ---------------------------------------------------------------------------
# R5a/R5b helpers (pure/static; no cargo invocation)
# ---------------------------------------------------------------------------
_CMD_SPLIT_RE = re.compile(r"&&|\|\||[;|(\n]")
_ASSIGN_RE = re.compile(r"^[A-Za-z_]\w*=")


def _bare_python_in_cmd(cmd: str) -> bool:
    """True iff some simple command's word is exactly `python`/`python.exe`."""
    for part in _CMD_SPLIT_RE.split(cmd):
        toks = part.split()
        i = 0
        while i < len(toks) and (_ASSIGN_RE.match(toks[i]) or toks[i] in ("env", "exec", "time")):
            i += 1
        if i < len(toks) and toks[i] in ("python", "python.exe"):
            return True
    return False


def _python3_in_cmd(cmd: str) -> bool:
    """True iff some simple command's word is exactly `python3`/`python3.exe` (C-PYPORT: `PY_PORTABLE` is stripped first,
    so the portable form does not count as a literal `python3`)."""
    for part in _CMD_SPLIT_RE.split(cmd.replace(PY_PORTABLE, " ")):
        toks = part.split()
        i = 0
        while i < len(toks) and (_ASSIGN_RE.match(toks[i]) or toks[i] in ("env", "exec", "time")):
            i += 1
        if i < len(toks) and toks[i] in ("python3", "python3.exe"):
            return True
    return False


_QUOTED_RE = re.compile(r"'[^']*'|\"(?:\\.|[^\"\\])*\"")
_PIPEFAIL_RE = re.compile(r"\bset\b[^;&|\n]*\bpipefail\b")


def _pipe_without_pipefail(cmd: str) -> bool:
    """True iff cmd has a real pipe (not quoted, not backslash-pipe, not `||`) with no
    `set ... pipefail` before the first one."""
    s = _QUOTED_RE.sub("", cmd)
    s = s.replace("\\|", "").replace("||", "")
    p = s.find("|")
    if p < 0:
        return False
    return not _PIPEFAIL_RE.search(s[:p])


PASSES_REASON_TOKENS = ("sampling", "concurrency", "perf", "known-flaky", "cache-reuse", "external-service")
_PASSES_REASON_RE = re.compile(r"^(" + "|".join(PASSES_REASON_TOKENS) + r"):\s*(.{10,})$", re.S)
_SAMPLING_RE = re.compile(r"(?:--temperature(?:[ =]+|\"\s*,\s*\")|\btemperature\"?\s*[:=]\s*\"?|\bdo_sample\"?\s*[:=]\s*\"?)(?!(?:0(?:\.0+)?|false|False)(?![\w.]))[\w.]")


def declared_passes(case: dict) -> int:
    """1 when `passes` is absent or 1; 2 when 2; 2 for any other value (fail-safe; lint passes-invalid). Pure."""
    p = case.get("passes")
    if "passes" not in case:
        return 1
    if type(p) is int and p == 1:
        return 1
    return 2


_MF_SCHEMA = "laiath.machine-facts/v1"
# Facts whose summary carries a reading that changes on regeneration: the plan row is checked for presence only.
_MF_ROW_ONLY = ("memory_reading", "gpu", "gpu_memory", "pages_limit")
# Device facts a case may contradict (plan.md §M3 finding 3). Only a plain integer counts: `level_zero:gpu`, a
# mask/selector with `.` or `,` (sub-device / list form) and `LAIATH_GPU_EXEC=` never match.
_MF_ENV = r"(?:=|[\"']\s*:\s*)[\"']?"  # `NAME=1` in a command, or `"NAME": "1"` in the serialized server env
_MF_L0_RES = (
    ("ONEAPI_DEVICE_SELECTOR", re.compile(r"ONEAPI_DEVICE_SELECTOR" + _MF_ENV + r"level_zero:(\d+)(?![\d.,])")),
    ("ZE_AFFINITY_MASK", re.compile(r"ZE_AFFINITY_MASK" + _MF_ENV + r"(\d+)(?![\d.,])")),
)
_MF_INDEX_RES = (  # `--device 1`, `--device=1`, or the serialized argv pair `"--device", "1"`
    ("--device", re.compile(r"--device(?:\s+|=|[\"']\s*,\s*[\"'])[\"']?(\d+)(?![\d.,])")),
    ("LAIATH_GPU", re.compile(r"(?<!\w)LAIATH_GPU" + _MF_ENV + r"(\d+)(?![\d.,])")),
)


_HH_EXPORT_RE = re.compile(r"""export\s(?:[^;'"]|'[^']*'|"[^"]*")*;\s*""")


def _host_helper_misplaced(cmd: str) -> bool:
    """`host-helper ` anywhere but the start of `cmd` after its leading `export ...; ` statements."""
    pos = 0
    while (m := _HH_EXPORT_RE.match(cmd, pos)):
        pos = m.end()
    return cmd.count("host-helper ") > (1 if cmd.startswith("host-helper ", pos) else 0)


def _machine_facts_findings(td: Path, plan_txt: str | None, cases: list[dict]) -> list[tuple[str, str, str]]:
    """`machine-facts` rule (plan.md §M3): only when `<task>/scope/machine-facts.json` exists."""
    mf_path = td / "scope" / "machine-facts.json"
    if not mf_path.is_file():
        return []
    try:
        data = json.loads(mf_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [("machine-facts", "", f"scope/machine-facts.json is unreadable: {e}")]
    if not isinstance(data, dict) or data.get("schema") != _MF_SCHEMA:
        got = data.get("schema") if isinstance(data, dict) else type(data).__name__
        return [("machine-facts", "", f"scope/machine-facts.json schema is {got!r}, expected {_MF_SCHEMA!r}")]
    out: list[tuple[str, str, str]] = []
    facts = data.get("facts") if isinstance(data.get("facts"), dict) else {}
    if plan_txt is not None:
        sec = _section_lines(plan_txt, "Machine facts") or []
        rows: list[list[str]] = []
        for ln in sec:
            ln = ln.strip()
            if ln.startswith("|"):
                rows.append([c.strip() for c in ln.strip("|").split("|")])
        for fid, fact in facts.items():
            summary = fact.get("summary") if isinstance(fact, dict) else None
            want = _norm_quote(summary) if isinstance(summary, str) and fid not in _MF_ROW_ONLY else ""
            if not any(len(r) >= 2 and _norm_quote(r[0]) == str(fid).casefold()
                       and any(want in _norm_quote(c) for c in r[1:]) for r in rows):
                what = "has no row" if fid in _MF_ROW_ONLY else "has no row whose cell contains the fact summary"
                out.append(("machine-facts", "", f"plan.md `Machine facts` section {what} for fact `{fid}`"))
    dev = facts.get("device")
    val = dev.get("value") if isinstance(dev, dict) and dev.get("status") == "known" else None
    if isinstance(val, dict):
        for case in cases:
            text = "\n".join(c for _k, c in _case_cmds(case))
            if case.get("server") is not None:
                text += "\n" + json.dumps(case.get("server"), default=str)
            bad = []
            for key, group in (("l0_index", _MF_L0_RES), ("index", _MF_INDEX_RES)):
                known = val.get(key)
                if isinstance(known, bool) or not isinstance(known, int):
                    continue
                for name, rx in group:
                    for m in rx.finditer(text):
                        if int(m.group(1)) != known:
                            bad.append(f"{name}={m.group(1)} (known {key} {known})")
            if bad:
                out.append(("machine-facts", str(case.get("id", "")),
                            "case contradicts the known device in scope/machine-facts.json: " + ", ".join(sorted(set(bad)))))
    eng = facts.get("engine")
    eng_val = eng.get("value") if isinstance(eng, dict) and eng.get("status") == "known" else None
    if isinstance(eng_val, dict) and eng_val.get("target_os") == "windows":
        for case in cases:
            if any("host-helper " in c for _k, c in _case_cmds(case)):
                out.append(("machine-facts", str(case.get("id", "")),
                            "host-helper on a windows target: helpers are Linux-only (scope/machine-facts.json target_os)"))
    return out


# --- C-OBS (plan.md §19.2): one gate-record check for cases, RA rows and brief ULT design cells ---------------------
_GATE_AT_RE = re.compile(r"^(.+):(\d+)$")
_GATE_RA_RE = re.compile(r"^RA-\d+$")
_GATE_CARGO_TEST_RE = re.compile(r"\bcargo(?:\.exe)?\s+(?:\+\S+\s+)?test\b")
_ULT_ROW_RE = re.compile(r"^\|\s*(U\d+)\s*\|(.*?)\|\s*\d+(?:\.\d+)?\s*\|(.*)\|\s*$")
_ULT_GATE_RE = re.compile(r"(?<![\w-])gate:\s*(?=\S)(.*)")


def gate_record_problems(gate: object, cmd: str | None) -> list[tuple[str, str]]:
    """`(rule, msg)` pairs for one gate record: form (`gate-record`) and whether the skip print can reach the
    classifier through `cmd` (`skip-unobservable`)."""
    if not isinstance(gate, dict):
        return [("gate-record", f"gate must be a mapping {{at, needs, fact[, skip]}} (got {type(gate).__name__})")]
    out: list[tuple[str, str]] = []
    repo = Path(__file__).resolve().parents[2]
    at = gate.get("at")
    m = _GATE_AT_RE.match(at.strip()) if isinstance(at, str) else None
    if not m:
        out.append(("gate-record", f"gate.at {at!r} is not `<path>:<line>`"))
    elif not (repo / m.group(1)).is_file():
        out.append(("gate-record", f"gate.at path {m.group(1)!r} does not exist under the repo root"))
    needs = gate.get("needs")
    if isinstance(needs, (list, tuple)):
        needs_ok = any(isinstance(x, str) and x.strip() for x in needs)
    else:
        needs_ok = isinstance(needs, str) and bool(needs.strip())
    if not needs_ok:
        out.append(("gate-record", "gate.needs is empty"))
    fact = gate.get("fact")
    fid = fact.strip().split(".", 1)[0] if isinstance(fact, str) else None
    if not (isinstance(fact, str) and (fact.strip() == "none" or _GATE_RA_RE.match(fact.strip()) or fid in machine_facts.FACT_IDS)):
        out.append(("gate-record", f"gate.fact {fact!r} is not a machine-facts id[.field] ({', '.join(machine_facts.FACT_IDS)}), RA-<n> or none"))
    skip = gate.get("skip")
    skip_ok = False
    if skip is not None:
        if not isinstance(skip, str) or not skip.strip():
            out.append(("gate-record", "gate.skip is empty (it must be the regex of the gate's skip print)"))
        else:
            try:
                re.compile(skip)
                skip_ok = True
            except re.error as e:
                out.append(("gate-record", f"gate.skip is not a valid regex: {e}"))
    if skip_ok and isinstance(cmd, str):
        if _GATE_CARGO_TEST_RE.search(cmd) and "--nocapture" not in cmd and "--show-output" not in cmd:
            out.append(("skip-unobservable", "`cargo test` captures a passing test's output: add `--nocapture` (or `--show-output`) so the skip print is in the log"))
        if re.search(r"\bgrep\b", cmd) and "SKIP" not in cmd and skip not in cmd:
            out.append(("skip-unobservable", "a `grep` filter keeps neither `SKIP` nor the skip text: the skip print never reaches the log"))
    return out


def _gate_fact_findings(td: Path, cases: list[dict]) -> list[tuple[str, str, str]]:
    """`gate-fact-unknown`: a case gate reads a fact recorded `unknown` in scope/machine-facts.json and lists no `ra:`."""
    try:
        data = json.loads((td / "scope" / "machine-facts.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    facts = data.get("facts") if isinstance(data, dict) and isinstance(data.get("facts"), dict) else {}
    out: list[tuple[str, str, str]] = []
    for c in cases:
        g = c.get("gate")
        fact = g.get("fact") if isinstance(g, dict) else None
        if not isinstance(fact, str) or c.get("ra"):
            continue
        base = facts.get(fact.strip().split(".", 1)[0])
        if isinstance(base, dict) and base.get("status") == "unknown":
            out.append(("gate-fact-unknown", str(c.get("id", "")),
                        f"gate.fact {fact!r} is unknown in scope/machine-facts.json and the case lists no `ra:` that reads it"))
    return out


_REQUIRES_KEYS = ("gpu_visible_bytes", "free_mem_mb")


def _requires_findings(cases: list[dict]) -> list[tuple[str, str, str]]:
    """`requires-shape`: the optional case `requires: {gpu_visible_bytes, free_mem_mb}` box-memory requirement."""
    out: list[tuple[str, str, str]] = []
    for c in cases:
        if "requires" not in c:
            continue
        r = c["requires"]
        bad = ([] if isinstance(r, dict) else ["not a mapping"])
        if isinstance(r, dict):
            bad += [f"unknown key {k!r}" for k in r if k not in _REQUIRES_KEYS]
            bad += [f"{k} must be a positive integer" for k, v in r.items()
                    if k in _REQUIRES_KEYS and (isinstance(v, bool) or not isinstance(v, int) or v <= 0)]
            if not r:
                bad.append("empty mapping")
        if bad:
            out.append(("requires-shape", str(c.get("id", "")), "`requires:` " + "; ".join(bad)))
    return out


def _ult_gate_findings(td: Path) -> list[tuple[str, str, str]]:
    """Brief scan: each `<task>/wp/*.md` `## ULT` row whose design cell holds `gate: at=<file:line> fact=<id> skip=/<regex>/`."""
    out: list[tuple[str, str, str]] = []
    for brief in sorted((td / "wp").glob("*.md")) if (td / "wp").is_dir() else []:
        try:
            lines = brief.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        in_ult = False
        for ln in lines:
            if re.match(r"^##\s", ln):
                in_ult = bool(re.match(r"^##\s+ULT\b", ln))
                continue
            rm = _ULT_ROW_RE.match(ln.rstrip()) if in_ult else None
            gm = _ULT_GATE_RE.search(rm.group(2)) if rm else None
            if not (rm and gm):
                continue
            body = gm.group(1)

            def kv(key: str) -> str | None:
                km = re.search(r"(?<![\w-])" + key + r"=(\S+)", body)
                return km.group(1).rstrip(";,") if km else None

            sm = re.search(r"(?<![\w-])skip=/(.*?)/(?=[\s;|]|$)", body)
            gate = {"at": kv("at"), "needs": "ULT design cell", "fact": kv("fact")}
            if sm:
                gate["skip"] = sm.group(1)
            cmd = rm.group(3).replace("`", "").strip()
            for rule, msg in gate_record_problems(gate, cmd):
                out.append((rule, f"{brief.stem}:{rm.group(1)}", msg))
    return out


def _ult_cmd_findings(td: Path) -> list[tuple[str, str, str]]:
    """Static dry run of each brief `## ULT` row command: a repo path it names that exists nowhere and that no brief lists
    under `## Files` is reported (same scanner as a case `run.cmd`; the command is not executed)."""
    out: list[tuple[str, str, str]] = []
    created = _wp_created_paths(td)
    repo = _task_repo(td)
    for brief in sorted((td / "wp").glob("*.md")) if (td / "wp").is_dir() else []:
        try:
            lines = brief.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        in_ult = False
        for ln in lines:
            if re.match(r"^##\s", ln):
                in_ult = bool(re.match(r"^##\s+ULT\b", ln))
                continue
            rm = _ULT_ROW_RE.match(ln.rstrip()) if in_ult else None
            if not rm:
                continue
            cmd = rm.group(3).replace("`", "").strip()
            for msg in _cmd_path_findings(cmd, td, repo, created):
                out.append(("drivers-missing-file", f"{brief.stem}:{rm.group(1)}",
                            f"{brief.stem}:{rm.group(1)}: " + msg.replace("run.cmd path", "brief ULT command path", 1)))
    return out


def _passes_signals(case: dict) -> list[str]:
    out: list[str] = []
    pv = case.get("provenance")
    pid = pv.get("pid") if isinstance(pv, dict) else None
    if isinstance(pid, str) and perf_pid(pid):
        out.append("perf pid")
    cmds = "\n".join(c for _k, c in _case_cmds(case))
    srv = json.dumps(case.get("server"), default=str) if case.get("server") is not None else ""
    if _SAMPLING_RE.search(cmds) or _SAMPLING_RE.search(srv):
        out.append("non-zero temperature/do_sample")
    if re.search(r"(?<!max-)concurren", cmds):          # a client concurrency flag; the server flag `--max-concurrent` is not one (gap row HG-017)
        out.append("client concurrency")
    if case.get("flaky") is True:
        out.append("flaky: true")
    return out


def _passes_findings(case: dict) -> tuple[list[str], list[str]]:
    """(errors, signal-warnings) for one case. Pure."""
    errs: list[str] = []
    if "passes" in case:
        p = case["passes"]
        if type(p) is not int or p not in (1, 2):
            errs.append(f"`passes` must be the integer 1 or 2 (got {p!r})")
        elif p == 2:
            r = case.get("passes_reason")
            if not (isinstance(r, str) and _PASSES_REASON_RE.match(r.strip())):
                errs.append("`passes: 2` needs `passes_reason: \"<token>: <detail >= 10 chars>\"` with token in "
                            + "|".join(PASSES_REASON_TOKENS))
    sig: list[str] = []
    if declared_passes(case) == 1:
        r = case.get("passes_reason")
        acked = case.get("passes") == 1 and type(case.get("passes")) is int and isinstance(r, str) and len(r.strip()) >= 15
        if not acked:
            sig = _passes_signals(case)
    return errs, sig


def _whole_collection(cmd: str) -> bool:
    """R22b-3: cmd runs `_test_*.py` with no suite name, or pytest on a directory / 2+ files without -k or `::`."""
    for seg in re.split(r"&&|;|\n", cmd):
        seg = re.split(r"\s*\d*>|\|", seg)[0]
        m = re.search(r"(?:^|\s)python3?(?:\.exe)?\s+(?:-\S+\s+)*\S*_test_\w*\.py\b(.*)$", seg)
        if m and not any(not t.startswith("-") for t in m.group(1).split()):
            return True
        m = re.search(r"\bpytest\b(.*)$", seg)
        if m:
            toks = m.group(1).split()
            if "-k" in toks or any("::" in t for t in toks):
                continue
            paths = [t for t in toks if not t.startswith("-")]
            if any(not t.endswith(".py") for t in paths) or len(paths) >= 2:
                return True
    return False


def _case_cmds(node, path: str = "") -> list[tuple[str, str]]:
    """Every (key path, str) under a `cmd` key, recursive over dicts/lists."""
    out: list[tuple[str, str]] = []
    if isinstance(node, dict):
        for k, v in node.items():
            kp = f"{path}.{k}" if path else str(k)
            if k == "cmd" and isinstance(v, str):
                out.append((kp, v))
            else:
                out.extend(_case_cmds(v, kp))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            out.extend(_case_cmds(v, f"{path}[{i}]"))
    return out


_PER_TEST_DRIVER_RE = re.compile(r"per_test_run\.py|-m\s+per_test_run\b")
_PYTEST_CALL_RE = re.compile(
    r"(?:^|[\s\"'])(?:python3?(?:\.exe)?\s+(?:-\S+\s+)*-m\s+pytest|py\.test|pytest)(?=[\s\"']|$)(.*)$")
_CARGO_TEST_RE = re.compile(r"(?:^|[\s\"'/])cargo(?:\.exe)?\s+(?:\+\S+\s+)?test(?=[\s\"']|$)(.*)$")
_CTEST_RE = re.compile(r"(?:^|[\s\"'/])ctest(?:\.exe)?(?=[\s\"']|$)(.*)$")
_PYTEST_VALUE_FLAGS = {"-p", "-k", "-m", "-c", "-o", "--rootdir"}
_CARGO_VALUE_FLAGS = {"-p", "--package", "--features", "-F", "--test", "--bin", "--example", "--bench", "--manifest-path",
                      "--target", "--target-dir", "-j", "--jobs", "--profile", "--exclude", "--config", "--color",
                      "--message-format"}
_HARNESS_VALUE_FLAGS = {"--test-threads", "--skip", "--format", "--color", "--logfile", "--shuffle-seed", "--report-time"}


_PER_TEST_PYTEST_KIND_RE = re.compile(r"--kind[ =]+[\"']?pytest\b")
_PYTEST_ADDOPTS_RE = re.compile(r"PYTEST_ADDOPTS=(\"[^\"]*\"|'[^']*'|\S+)")


def _shlex_tokens(text: str) -> list[str]:
    try:
        lex = shlex.shlex(text, posix=True, punctuation_chars="();<>|&")
        lex.whitespace_split = True
        return list(lex)
    except ValueError:
        return text.split()


def _count_vq(toks: list[str]) -> tuple[int, int]:
    """(v, q) counts over pytest flag tokens: `--verbose`/`--quiet`, and the v/q letters of short clusters (`-vq`)."""
    v = q = 0
    for t in toks:
        if t == "--verbose":
            v += 1
        elif t == "--quiet":
            q += 1
        elif t.startswith("-") and not t.startswith("--") and len(t) > 1 and t[1:].isalpha() and t[1] not in "pkmcoWr":
            v += t[1:].count("v")
            q += t[1:].count("q")
    return v, q


def _verbosity_base(toks: list[str]) -> int:
    """int value of the last `--verbosity=N` / `--verbosity N` (0 when absent or not an int)."""
    base = 0
    for i, t in enumerate(toks):
        val = None
        if t.startswith("--verbosity="):
            val = t[len("--verbosity="):]
        elif t == "--verbosity" and i + 1 < len(toks):
            val = toks[i + 1]
        if val is not None:
            try:
                base = int(val)
            except ValueError:
                base = 0
    return base


def _pytest_driver_verbosity(cmd: str) -> list[tuple[str, int]]:
    """Per `per_test_run ... --kind pytest -- <pytest call>` segment of `cmd`: (flag text, effective verbosity
    max(v, 1) - q). per_test_run inserts `-v` only when none is present (per_test_run.py:122-123), so a `-q` that
    leaves the effective verbosity below 1 yields no parsed per-test line. Values of _PYTEST_VALUE_FLAGS are skipped,
    except an `-o addopts=...` value whose flags count; a `PYTEST_ADDOPTS=...` prefix on the segment counts too."""
    out: list[tuple[str, int]] = []
    for seg in re.split(r"&&|;|\n", cmd):
        if not (_PER_TEST_DRIVER_RE.search(seg) and _PER_TEST_PYTEST_KIND_RE.search(seg)):
            continue
        toks = _shlex_tokens(seg)
        if "--" not in toks:
            continue
        rest = toks[toks.index("--") + 1:]
        call = next((i for i, t in enumerate(rest) if t in ("pytest", "py.test") or t.endswith(("/pytest", "\\pytest"))), None)
        if call is None:
            continue
        flags: list[str] = []
        extra: list[str] = []
        i = call + 1
        while i < len(rest):
            t = rest[i]
            if t and all(ch in "();<>|&" for ch in t):
                break
            if t == "--verbosity" and i + 1 < len(rest):
                flags.append("--verbosity=" + rest[i + 1])
                i += 2
                continue
            if t in _PYTEST_VALUE_FLAGS:
                if t == "-o" and i + 1 < len(rest) and rest[i + 1].startswith("addopts="):
                    extra += _shlex_tokens(rest[i + 1][len("addopts="):])
                i += 2
                continue
            if t.startswith("-"):
                flags.append(t)
            i += 1
        for m in _PYTEST_ADDOPTS_RE.finditer(seg):
            extra += _shlex_tokens(m.group(1).strip("\"'"))
        v, q = _count_vq(flags + extra)
        out.append((" ".join(flags + extra), _verbosity_base(flags + extra) + v + (1 if v == 0 else 0) - q))
    return out


def _whole_package(cmd: str) -> bool:
    """K4 `regression-per-test`: cmd runs a whole package without per-test reporting: `cargo test` with no test name,
    `ctest` with no `-R`, `pytest` with a directory argument or no path argument (values of -p/-k/-m/-c/-o/--rootdir
    are not paths; `-k` or a `::` node id selects named tests). A cmd through the shared per-test driver is exempt."""
    if _PER_TEST_DRIVER_RE.search(cmd):
        return False
    for seg in re.split(r"&&|;|\n", cmd):
        seg = re.split(r"\s*\d*>|\|", seg)[0]
        if re.search(r"\binstall\b", seg):
            continue
        m = _PYTEST_CALL_RE.search(seg)
        if m:
            toks = [t.strip("\"'") for t in m.group(1).split()]
            if "-k" not in toks and not any("::" in t for t in toks):
                paths, i = [], 0
                while i < len(toks):
                    if toks[i] in _PYTEST_VALUE_FLAGS:
                        i += 2
                        continue
                    if not toks[i].startswith("-") and toks[i]:
                        paths.append(toks[i])
                    i += 1
                if not paths or any(not p.endswith(".py") for p in paths):
                    return True
        m = _CARGO_TEST_RE.search(seg)
        if m:
            toks = [t.strip("\"'") for t in m.group(1).split()]
            named, after, i = False, False, 0
            while i < len(toks):
                t = toks[i]
                if t == "--" and not after:
                    after = True
                elif t in (_HARNESS_VALUE_FLAGS if after else _CARGO_VALUE_FLAGS):
                    i += 1
                elif t and not t.startswith("-"):
                    named = True
                i += 1
            if not named:
                return True
        m = _CTEST_RE.search(seg)
        if m:
            toks = [t.strip("\"'") for t in m.group(1).split()]
            if not any(t in ("-R", "--tests-regex") or (t.startswith("-R") and len(t) > 2)
                       or t.startswith("--tests-regex=") for t in toks):
                return True
    return False


_KILL_LINE_RES = (
    re.compile(r"(?:^|[;&|(`]|\$\(|\bthen\b|\bdo\b|\belse\b)\s*(?:sudo\s+)?timeout\s+(?:-\S+\s+(?:[A-Z]+\s+)?)*[\d$\"]"),
    re.compile(r"\.kill\("),
    re.compile(r"\bkill\s+-(?:9|KILL|s\s+KILL)\b"),
    re.compile(r"TerminateProcess|taskkill"),
)
_KILL_TIMEOUT_KW_RE = re.compile(r"\btimeout\s*=\s*(?!None\b)[\w.$({\[]")
_NOT_PROC_TIMEOUT_RE = re.compile(r"urlopen|requests\.|http|socket|create_connection|ConnectTimeout")


def _has_driver_kill(body: str) -> bool:
    """K4 `driver-kill-no-capture`: a wall-clock kill in a driver text (`timeout <n>`, `subprocess... timeout=`, `.kill()`,
    `kill -9`, `TerminateProcess`, `taskkill`); comment lines and HTTP/socket `timeout=` are not kills."""
    for line in body.splitlines():
        s = line.lstrip()
        if s.startswith("#") or s.startswith("//"):
            continue
        if any(r.search(line) for r in _KILL_LINE_RES):
            return True
        if _KILL_TIMEOUT_KW_RE.search(line) and not _NOT_PROC_TIMEOUT_RE.search(line):
            return True
    return False


_EVIDENCE_NAME_RE = re.compile(r"^\^?([A-Za-z_]\w*(?:::\w+)*)(?:\s|\\s[+*]?)+\\\.\\\.\\\.")


def evidence_test_names(pattern: str) -> list[str]:
    r"""Contract C6: the test fn name an evidence pattern like `name \.\.\. ok`
    asserts (last `::` segment), or [] when the pattern has no leading Rust-path
    identifier followed by `...` (e.g. `test result: ok\. [1-9]`)."""
    if not isinstance(pattern, str):
        return []
    m = _EVIDENCE_NAME_RE.match(pattern)
    return [m.group(1).split("::")[-1]] if m else []


_EXACT_VALUE_FLAGS = ("--test-threads", "--skip", "--format", "--color", "--report-time", "--logfile")
_SPLIT_PRONE_RE = re.compile(r"--test-threads[ =]+1(?![\w.])|RUST_TEST_THREADS=1(?![\w.])|--nocapture|RUST_TEST_NOCAPTURE")
_TEST_RESULT_N_RE = re.compile(
    r"test result:(?:\s|\\s[+*]?)+ok\\?\.(?:\s|\\s[+*]?)+(\d+)(?:\s|\\s[+*]?)+passed;(?:\s|\\s[+*]?)+0(?:\s|\\s[+*]?)+failed")


def cargo_exact_names(cmd: str) -> list[str]:
    """Contract C-EXACT: the test names a `cargo test ... -- <names> --exact` cmd runs: the non-flag words after the
    `--` token of the first `cargo test` segment when it carries `--exact` (values of `--test-threads`/`--skip` are
    not names; a filter before `--` is not a name); [] otherwise."""
    if not isinstance(cmd, str):
        return []
    m = re.search(r"cargo test\b([^;|&>\n]*)", cmd)
    if not m:
        return []
    toks = re.sub(r"\s\d+$", "", m.group(1)).split()
    if "--" not in toks:
        return []
    toks = toks[toks.index("--") + 1:]
    if "--exact" not in toks:
        return []
    names: list[str] = []
    skip = False
    for t in toks:
        if skip:
            skip = False
        elif t in _EXACT_VALUE_FLAGS:
            skip = True
        elif not t.startswith("-"):
            names.append(t.strip("'\""))
    return names


def cargo_split_prone(cmd: str) -> bool:
    """True when libtest output of this cmd can split the per-test `name ... ok` line (serial or uncaptured run)."""
    return isinstance(cmd, str) and bool(_SPLIT_PRONE_RE.search(cmd))


def _cfg_expr_of(attr: str) -> str | None:
    m = re.match(r"^#!?\[\s*cfg\s*\((.*)\)\s*\]", attr.strip())
    return m.group(1) if m else None


def _cfg_gate(expr: str) -> tuple[bool, list[str]]:
    """(any_mode, features) for a cfg expression; `not(...)` spans dropped."""
    kept = expr
    while True:
        m = re.search(r"not\s*\(", kept)
        if not m:
            break
        j, d = m.end() - 1, 0
        while j < len(kept):
            d += kept[j] == "("
            d -= kept[j] == ")"
            j += 1
            if d == 0:
                break
        kept = kept[:m.start()] + kept[j:]
    feats = re.findall(r'feature\s*=\s*"([^"]+)"', kept)
    return kept.strip().startswith("any("), feats


def _code_braces(line: str) -> int:
    """Net `{`-`}` count outside `//` comments and string literals."""
    n, i, ins = 0, 0, False
    while i < len(line):
        ch = line[i]
        if ins:
            if ch == "\\":
                i += 1
            elif ch == '"':
                ins = False
        elif ch == '"':
            ins = True
        elif ch == "/" and line[i:i + 2] == "//":
            break
        elif ch == "{":
            n += 1
        elif ch == "}":
            n -= 1
        i += 1
    return n


_MOD_OPEN_RE = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+(\w+)\s*\{")


def _fn_gates(text: str, fn: str) -> list[tuple[str, int]] | None:
    """cfg exprs gating `fn <fn>` in `text` (file-level `#![cfg]` + attrs of
    enclosing inline mods). None if the fn is not found. Items: (expr, line_no)."""
    fn_re = re.compile(rf"\bfn\s+{re.escape(fn)}\b")
    lines = text.splitlines()
    file_level = [(e, 1) for ln in lines if ln.startswith("#![cfg(") and (e := _cfg_expr_of(ln))]
    stack: list[tuple[int, list[tuple[str, int]]]] = []
    attrs: list[tuple[str, int]] = []
    depth = 0
    for no, line in enumerate(lines, 1):
        st = line.strip()
        if st.startswith("#["):
            e = _cfg_expr_of(st)
            if e is not None:
                attrs.append((e, no))
            continue
        if fn_re.search(line):
            return file_level + [g for _, gs in stack for g in gs]
        m = _MOD_OPEN_RE.match(line)
        before = depth
        depth += _code_braces(line)
        if m:
            stack.append((before, attrs))
        while stack and depth <= stack[-1][0]:
            stack.pop()
        if st:
            attrs = []
    return None


def _decl_gates(src_file: Path, src_root: Path) -> list[tuple[str, int]]:
    """cfg exprs on the `mod <stem>;` declarations chaining `src_file` up to lib.rs/main.rs."""
    gates: list[tuple[str, int]] = []
    cur = src_file
    for _ in range(8):
        if cur.parent == src_root and cur.name in ("lib.rs", "main.rs"):
            break
        stem = cur.parent.name if cur.name == "mod.rs" else cur.stem
        base = cur.parent.parent if cur.name == "mod.rs" else cur.parent
        if base == src_root:
            cands = [base / "lib.rs", base / "main.rs"]
        else:
            cands = [base / "mod.rs", base.parent / f"{base.name}.rs"]
        decl = re.compile(rf"^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+{re.escape(stem)}\s*;")
        found = None
        for cand in cands:
            if not cand.is_file():
                continue
            lines = cand.read_text(encoding="utf-8", errors="replace").splitlines()
            for i, ln in enumerate(lines):
                if decl.match(ln):
                    j = i - 1
                    while j >= 0 and lines[j].strip().startswith("#["):
                        e = _cfg_expr_of(lines[j])
                        if e is not None:
                            gates.append((e, j + 1))
                        j -= 1
                    found = cand
                    break
            if found:
                break
        if not found:
            break
        cur = found
    return gates


def _required_features(cargo_toml: Path, rs: Path) -> list[str]:
    if not cargo_toml.is_file():
        return []
    feats: list[str] = []
    for block in re.split(r"(?m)^(?=\[\[)", cargo_toml.read_text(encoding="utf-8", errors="replace")):
        if not block.startswith("[[test]]"):
            continue
        name = re.search(r'name\s*=\s*"([^"]+)"', block)
        path = re.search(r'path\s*=\s*"([^"]+)"', block)
        if (name and name.group(1) == rs.stem) or (path and path.group(1).replace("\\", "/").endswith(rs.name)):
            m = re.search(r"required-features\s*=\s*\[([^\]]*)\]", block)
            if m:
                feats += re.findall(r'"([^"]+)"', m.group(1))
    return feats


def _cmd_features(cmd: str) -> tuple[bool, set[str]]:
    if "--all-features" in cmd:
        return True, set()
    feats: set[str] = set()
    for m in re.finditer(r"(?:--features|-F)[ =]+([^\s;&|]+)", cmd):
        feats.update(f for f in re.split(r"[,\s]+", m.group(1)) if f)
    return False, feats


_RS_CACHE: dict[Path, str] = {}


def _read_rs(f: Path) -> str:
    if f not in _RS_CACHE:
        try:
            _RS_CACHE[f] = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            _RS_CACHE[f] = ""
    return _RS_CACHE[f]


def _cargo_evidence_findings(case: dict, crates_root: Path) -> tuple[list[str], list[str]]:
    """(gated messages, not-found test names) for a `cargo test -p <crate>` case."""
    run = case.get("run")
    cmd = run.get("cmd") if isinstance(run, dict) else None
    if not isinstance(cmd, str) or "cargo test" not in cmd:
        return [], []
    pm = re.search(r"(?:-p|--package)[ =]+([\w-]+)", cmd)
    evs = case.get("evidence_required")
    if not pm or not isinstance(evs, list):
        return [], []
    crate = crates_root / pm.group(1)
    if not crate.is_dir():
        return [], []
    all_feats, enabled = _cmd_features(cmd)
    names: list[str] = []
    for ev in evs:
        pat = ev.get("pattern") if isinstance(ev, dict) else ev
        for n in evidence_test_names(pat):
            if n not in names:
                names.append(n)
    for n in cargo_exact_names(cmd):  # D20: names the cmd runs with --exact
        n = n.split("::")[-1]
        if n and n not in names:
            names.append(n)
    files = sorted((crate / "src").rglob("*.rs")) + sorted((crate / "tests").glob("*.rs"))
    gated: list[str] = []
    missing: list[str] = []
    for name in names:
        hit = None
        for f in files:
            text = _read_rs(f)
            if name not in text:  # cheap necessary condition before the line scan
                continue
            gs = _fn_gates(text, name)
            if gs is not None:
                hit = (f, gs)
                break
        if hit is None:
            missing.append(name)
            continue
        f, gs = hit
        if (crate / "src") in f.parents:
            gs = gs + _decl_gates(f, crate / "src")
        need_sets: list[tuple[bool, list[str]]] = [_cfg_gate(e) for e, _ in gs]
        rf = _required_features(crate / "Cargo.toml", f)
        if rf:
            need_sets.append((False, rf))
        if all_feats:
            continue
        for any_mode, feats in need_sets:
            if not feats:
                continue
            ok = any(x in enabled for x in feats) if any_mode else all(x in enabled for x in feats)
            if not ok:
                lack = sorted(set(feats) - enabled)
                gated.append(
                    f"evidence test `{name}` ({f.relative_to(crates_root).as_posix()}) is compiled out "
                    f"without feature(s) {','.join(lack)}; add `--features {','.join(sorted(set(feats) | enabled))}` to run.cmd"
                )
                break
    return gated, missing


_SCRIPT_REF_RE = re.compile(r"(?:^|[\s\"'/=])((?:[\w.\-]+/)*[\w.\-]+\.(?:sh|py))")
_BIN_RE = re.compile(r"target/(?:release|debug)/([A-Za-z_][\w\-]*)(?![\w./\-])")
_MODEL_LIT_RE = re.compile(r"[\"']model[\"']\s*:\s*[\"']([^\"']+)[\"']")
_SERVED_LIT_RE = re.compile(r"--(?:served-model-name|model)[ =][\"']?([\w./:\-]+)")
_MODEL_AUTO_DEFAULT_RE = re.compile(r"--model[\"'][^\n]*default\s*=[^\n]*[\"']auto[\"']")


def _strip_py_docstrings(text: str) -> str:
    """`text` with the lines of its Python docstrings (module, class, function) blanked.

    A docstring documents a schema or an example; it is never a request body, so a
    `"model": "<id>"` in one is not a request literal. Other strings stay; text that
    does not parse as Python (a shell command) is returned unchanged."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return text
    lines = text.split("\n")
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        body = node.body
        if (body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str) and body[0].end_lineno is not None):
            for i in range(body[0].lineno - 1, body[0].end_lineno):
                lines[i] = ""
    return "\n".join(lines)


_ABS_SCRIPT_REF_RE = re.compile(r"(?:^|[\s\"'=])((?:[A-Za-z]:)?/(?:[\w.\-]+/)*[\w.\-]+\.(?:sh|py))")


def _driver_texts(cmd: str, task_dir: Path | None, paths: list[Path] | None = None,
                  imports: bool = False, sys_path: bool = False) -> list[str]:
    """`cmd` plus the text of scripts it names (resolved in `<task_dir>/scenarios/` or by
    repo-relative path, or by an absolute path under the repo root or `task_dir`), following script
    references up to 3 levels. `task_dir=None` -> cmd only.
    `imports=True` also follows a Python driver's imports of sibling modules (the importing script's
    own directory, or `<task_dir>/scenarios/`). `sys_path=True` (with `imports`) also looks in the
    directories the importing script adds to `sys.path` under the repo root or `task_dir`
    (`_sys_path_dirs`, HG-007). Only a rule that asks whether any code the run reaches contains a line
    (`server-argv-no-echo`) sets it: rules that compare a case's own driver files (`covered-early-by`)
    must not count the shared helpers this reaches."""
    texts = [cmd]
    if task_dir is None:
        return texts
    repo = _task_repo(task_dir)
    roots = [repo.resolve(), Path(task_dir).resolve()]
    seen: set[Path] = set()
    frontier: list[tuple[str, Path | None]] = [(cmd, None)]  # (text, the file it was read from | None for cmd)
    for _ in range(3):
        nxt: list[tuple[str, Path | None]] = []
        for t, src in frontier:
            own_dir = src.parent if src is not None else None
            refs = _SCRIPT_REF_RE.findall(t)
            cands_by_ref: list[tuple[str, list[Path]]] = []
            for ref in refs:
                name = ref.split("/")[-1]
                cands_by_ref.append((ref, [task_dir / "scenarios" / name, task_dir / ref, repo / ref]))
            for ref in _ABS_SCRIPT_REF_RE.findall(t):
                try:
                    rp = Path(ref).resolve()
                except OSError:
                    continue
                if any(rp.is_relative_to(r) for r in roots):
                    cands_by_ref.append((ref, [rp]))
            if imports and src is not None:
                extra = ([d for d in _sys_path_dirs(t, src) if any(d.is_relative_to(r) for r in roots)]
                         if sys_path else [])
                dirs = [own_dir] + extra + [task_dir / "scenarios"]
                for m in _py_imports(t):
                    cands = [d / f"{m}.py" for d in dirs]
                    if any(c.is_file() for c in cands):
                        cands_by_ref.append((m + ".py", cands))
            for _ref, cands in cands_by_ref:
                for cand in cands:
                    if cand.is_file() and cand.resolve() not in seen:
                        seen.add(cand.resolve())
                        try:
                            body = cand.read_text(encoding="utf-8", errors="replace")
                        except OSError:
                            continue
                        texts.append(body)
                        if paths is not None:
                            paths.append(cand.resolve())
                        nxt.append((body, cand.resolve()))
                        break
        frontier = nxt
    return texts


_SYS_PATH_SAME = frozenset({"Path", "pathlib.Path", "str", "os.fspath", "os.path.abspath", "os.path.realpath"})


def _dotted(node: ast.expr) -> str:
    """`a.b.c` for a Name/Attribute chain, else ''."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        head = _dotted(node.value)
        return f"{head}.{node.attr}" if head else ""
    return ""


def _sys_path_dirs(text: str, src: Path) -> list[Path]:
    """Existing directories the Python text read from `src` adds with `sys.path.insert(i, X)` / `sys.path.append(X)`,
    where X is built statically from `__file__`: `Path(__file__)`, `.resolve()`, `.absolute()`, `.parent`,
    `.parents[N]`, `os.path.dirname/abspath/realpath`, `str()`, `/ "lit"`, `os.path.join(.., "lit")`, or a name
    assigned exactly once to such an expression (`HERE = Path(__file__).resolve().parent; ME = HERE.parent`).
    The text is parsed with `ast`, never executed; any other form (cwd-relative, env, a rebound name) is skipped."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return []
    binds: dict[str, ast.expr | None] = {}
    args: list[ast.expr] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            binds[name] = None if name in binds else node.value  # a name bound twice is ambiguous
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and _dotted(node.func.value) == "sys.path" and not node.keywords
              and len(node.args) == {"insert": 2, "append": 1}.get(node.func.attr)):
            args.append(node.args[-1])

    def ev(e: ast.expr | None, depth: int = 0) -> Path | str | None:
        """Path (anchored at `src`), str literal, or None when not static."""
        if e is None or depth > 8:
            return None
        if isinstance(e, ast.Constant):
            return e.value if isinstance(e.value, str) else None
        if isinstance(e, ast.Name):
            return src if e.id == "__file__" else ev(binds.get(e.id), depth + 1)
        if isinstance(e, ast.Attribute) and e.attr == "parent":
            p = ev(e.value, depth + 1)
            return p.parent if isinstance(p, Path) else None
        if (isinstance(e, ast.Subscript) and isinstance(e.value, ast.Attribute) and e.value.attr == "parents"
                and isinstance(e.slice, ast.Constant) and type(e.slice.value) is int):
            p = ev(e.value.value, depth + 1)
            n = e.slice.value
            return p.parents[n] if isinstance(p, Path) and 0 <= n < len(p.parents) else None
        if isinstance(e, ast.BinOp) and isinstance(e.op, ast.Div):
            p, part = ev(e.left, depth + 1), ev(e.right, depth + 1)
            return p / part if isinstance(p, Path) and isinstance(part, str) else None
        if isinstance(e, ast.Call) and not e.keywords:
            f = _dotted(e.func)
            if isinstance(e.func, ast.Attribute) and e.func.attr in ("resolve", "absolute") and not e.args:
                p = ev(e.func.value, depth + 1)
                return p if isinstance(p, Path) else None
            if f in _SYS_PATH_SAME and len(e.args) == 1:
                p = ev(e.args[0], depth + 1)
                return p if isinstance(p, Path) else None
            if f == "os.path.dirname" and len(e.args) == 1:
                p = ev(e.args[0], depth + 1)
                return p.parent if isinstance(p, Path) else None
            if f == "os.path.join" and e.args:
                p = ev(e.args[0], depth + 1)
                parts = [ev(a, depth + 1) for a in e.args[1:]]
                if isinstance(p, Path) and all(isinstance(s, str) for s in parts):
                    return p.joinpath(*parts)
        return None

    out: list[Path] = []
    for a in args:
        p = ev(a)
        if isinstance(p, Path) and p.is_dir():
            p = p.resolve()
            if p not in out:
                out.append(p)
    return out


_DYN_CHARS_RE = re.compile(r"[$`{}*?%]")
_SCRIPT_TOKEN_RE = re.compile(r"\.(?:sh|py)(?![\w])")
_SCRIPT_CONCAT_RE = re.compile(r"\+\s*[\"'][^\"']*\.(?:sh|py)\b|\.(?:sh|py)[\"']\s*\+")
_UNREADABLE_RUN_RE = re.compile(r"\beval\s|-c\s+\"\$|shell\s*=\s*True|shlex\.split\(\s*[^\"'\s)]")
_PY_IMPORT_LINE_RE = re.compile(r"^\s*import\s+([^#\n]+)", re.M)
_PY_FROM_RE = re.compile(r"^\s*from\s+(\.*)(\w*)\s+import\s+\(?([^#\n]+)", re.M)


def _py_imports(text: str) -> list[str]:
    """Module names a Python text imports: `import a, b`, `from a import x`, `from . import x`, `from .a import y`."""
    out = []
    for m in _PY_IMPORT_LINE_RE.findall(text):
        out += [n.strip().split(".")[0].split()[0] for n in m.split(",") if n.strip()]
    for dots, mod, names in _PY_FROM_RE.findall(text):
        if mod:
            out.append(mod)
        elif dots:
            out += [n.strip().split()[0] for n in names.replace(")", "").split(",") if n.strip()]
    return out


def _dynamic_script_ref(text: str) -> str | None:
    """The first `.sh`/`.py` token of `text` that is not a literal path (variable, glob, brace, concatenation)."""
    for tok in text.split():
        if _SCRIPT_TOKEN_RE.search(tok) and _DYN_CHARS_RE.search(tok):
            return tok
    m = _SCRIPT_CONCAT_RE.search(text)
    return m.group(0) if m else None


def _case_key_files(case: dict, task_dir: Path, narrow=None) -> tuple[list[Path], str | None]:
    """(resolved task-dir files a case's driver key covers, fallback reason | None).

    `drivers:` present -> declared files + the files the cmds name directly (no closure). Absent -> the cmds' script
    references followed 3 levels (script refs + Python sibling imports); `narrow(path, data, cmds_naming_it)` may return
    the text a cmd-named dispatcher is scanned on (its non-arm text + the selected arm) or None = the whole file.
    Fallback = the whole `<task>/scenarios/` tree (minus `__pycache__`) when a reference cannot be determined."""
    root = task_dir.resolve()
    scen = task_dir / "scenarios"
    repo = _task_repo(task_dir)

    def whole(reason: str) -> tuple[list[Path], str | None]:
        out = [p for p in found if root in p.parents]
        if scen.is_dir():
            for p in sorted(scen.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:
                    rp = p.resolve()
                    if root in rp.parents and rp not in out:
                        out.append(rp)
        return out, reason

    def resolve(ref: str) -> Path | None:
        for cand in (scen / ref.split("/")[-1], task_dir / ref, repo / ref):
            if cand.is_file():
                return cand.resolve()
        return None

    cmds = [c for _kp, c in _case_cmds(case)]
    found: dict[Path, None] = {}
    named: dict[Path, list[str]] = {}
    for c in cmds:
        for ref in _SCRIPT_REF_RE.findall(c):
            p = resolve(ref)
            if p is not None:
                found.setdefault(p)
                named.setdefault(p, []).append(c)
    for c in cmds:
        tok = _dynamic_script_ref(c)
        if tok:
            return whole(f"non-literal script reference `{tok}` in a cmd")
    declared = case.get("drivers")
    if declared:
        for d in ([declared] if isinstance(declared, str) else list(declared)):
            p = resolve(str(d))
            if p is None:
                return whole(f"declared drivers: path `{d}` does not exist")
            found.setdefault(p)
    texts: dict[Path, str] = {}
    if declared:
        for p in found:
            try:
                data = p.read_bytes()
            except OSError:
                continue
            full = data.decode("utf-8", "replace")
            texts[p] = (narrow(p, data, named[p]) or full) if narrow is not None and p in named else full
    else:
        frontier = list(found)
        for level in range(3):
            nxt: list[Path] = []
            for p in frontier:
                try:
                    data = p.read_bytes()
                except OSError:
                    continue
                full = data.decode("utf-8", "replace")
                text = full
                if level == 0 and narrow is not None and p in named:
                    text = narrow(p, data, named[p]) or full
                texts[p] = text
                refs = [resolve(r) for r in _SCRIPT_REF_RE.findall(text)]
                if p.suffix == ".py":
                    refs += [resolve(m + ".py") for m in _py_imports(text) if (scen / f"{m}.py").is_file()]
                for q in refs:
                    if q is not None and q not in found:
                        found[q] = None
                        nxt.append(q)
            frontier = nxt
    for p, text in texts.items():
        if root not in p.parents:
            continue
        tok = _dynamic_script_ref(text)
        if tok:
            return whole(f"non-literal script reference `{tok}` in {p.name}")
        if _UNREADABLE_RUN_RE.search(text):
            return whole(f"{p.name} runs a command string the resolver cannot read")
    return [p for p in found if root in p.parents], None


def _lint_driver_carry(case: dict, cid: str, errors: list) -> None:
    """`driver-carry-shape`: the opt-in `driver_carry: {paths, proof}` of a heavy case (harness-carry-design 2.1)."""
    dc = case.get("driver_carry")
    if dc is None:
        return
    if not isinstance(dc, dict):
        errors.append(("driver-carry-shape", cid, "driver_carry must be a mapping {paths: [...], proof: <cmd>}"))
        return
    paths = dc.get("paths")
    if not isinstance(paths, list) or not paths:
        errors.append(("driver-carry-shape", cid, "driver_carry.paths must be a non-empty list"))
        paths = []
    deps = case.get("deps") or []
    for p in paths:
        if not isinstance(p, str) or p not in deps:
            errors.append(("driver-carry-shape", cid, f"driver_carry path `{p}` is not listed verbatim in the case's own deps"))
        elif not p.endswith(".py"):
            errors.append(("driver-carry-shape", cid, f"driver_carry path `{p}` does not end in .py"))
        elif p.startswith("laiath/"):
            errors.append(("driver-carry-shape", cid, f"driver_carry path `{p}` is under laiath/ (engine code is never driver-class)"))
    proof = dc.get("proof")
    if not isinstance(proof, str) or not proof.strip():
        errors.append(("driver-carry-shape", cid, "driver_carry.proof must be a non-empty command string"))


def _lint_driver_key(case: dict, cid: str, task_dir: Path, errors: list, warnings: list) -> None:
    """plan §H item 7: `drivers-missing-file` (a declared `drivers:` path does not exist) and
    `driver-helper-uncovered` (a key file imports a `scenarios/X.py` or references a task-dir script outside the case's
    driver key; error with `drivers:`, warning in auto mode where only a ref past the 3-level closure can be uncovered).
    Scans cmd-named dispatchers on the same arm-narrowed text the status key uses."""
    scen = task_dir / "scenarios"
    repo = _task_repo(task_dir)
    declared = case.get("drivers")
    names = [declared] if isinstance(declared, str) else list(declared) if isinstance(declared, list) else []
    missing = False
    for d in names:
        if not any(p.is_file() for p in (scen / str(d).split("/")[-1], task_dir / str(d), repo / str(d))):
            errors.append(("drivers-missing-file", cid, f"declared drivers: path `{d}` does not exist"))
            missing = True
    if missing:
        return
    try:
        from validation_status import _driver_narrow as narrow
    except ImportError:
        narrow = None
    files, _why = _case_key_files(case, task_dir, narrow)
    key = set(files)
    root = task_dir.resolve()
    cmds = [c for _kp, c in _case_cmds(case)]
    for p in files:
        try:
            data = p.read_bytes()
        except OSError:
            continue
        text = data.decode("utf-8", "replace")
        naming = [c for c in cmds if any(r.split("/")[-1] == p.name for r in _SCRIPT_REF_RE.findall(c))]
        if narrow is not None and naming:
            text = narrow(p, data, naming) or text
        refs = list(_SCRIPT_REF_RE.findall(text))
        if p.suffix == ".py":
            refs += [m + ".py" for m in _py_imports(text) if (scen / f"{m}.py").is_file()]
        for ref in dict.fromkeys(refs):
            for cand in (scen / ref.split("/")[-1], task_dir / ref, repo / ref):
                if cand.is_file():
                    q = cand.resolve()
                    if root in q.parents and q not in key:
                        msg = f"{p.name} references {ref}, which is outside the driver key of this case"
                        (errors if names else warnings).append(("driver-helper-uncovered", cid, msg))
                    break


# R3 (plan D21-D25, D50, D51): repo paths a `run.cmd` names, and the `--output` fixture of a `validation_status.py replay`
# (an input), must exist in the head tree. Dynamic tokens, quoted `-c` code, output positions and anything written
# earlier in the same cmd are skipped; `cd <dir>` and a one-level `bash -c` payload are followed.
_CMD_INTERP = {"python", "python3", "python.exe", "python3.exe", "py", "py.exe"}
_CMD_SHELLS = {"bash", "sh", "zsh", "dash"}
_CMD_CTRL = {"do", "then", "else", "elif", "if", "while", "until", "!", "time", "{", "exec",
             "export", "local", "readonly", "declare"}
_CMD_SKIP_CMDS = {"echo", "printf", "test", "[", "[[", "which", "command", "type", "mkdir", "rm", "rmdir"}
_CMD_OUT_CMDS = {"touch", "tee"}
_CMD_LAST_OUT = {"cp", "mv", "ln"}
_CMD_ABS_RE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\|/|~)")
_CMD_PATH_CHARS_RE = re.compile(r"^[\w.\-/]+$")
_CMD_EXT_RE = re.compile(r"\.[A-Za-z][A-Za-z0-9]{0,7}$")
_CMD_OUT_FLAG_RE = re.compile(r"^(?:-o|--[\w\-]*(?:out|log|report|dump)[\w\-]*)$")
_CMD_VAR_RE = re.compile(r"\$(?:\{(\w+)\}|(\w+))")
_CMD_HEREDOC_RE = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_]\w*)\1")
_CMD_TASK_PREFIX_RE = re.compile(r"^\.laiath/tasks/[^/]+/(.+)$")


def _cmd_rel_path(tok: str) -> str | None:
    """C-WINPATH: a relative path token with `\\` turned into `/`; None for an absolute (`/x`, `C:\\x`, `C:/x`, `\\\\h`,
    `~`) or dynamic (`$ ` backtick `{}*?%`) token, or one whose backslash is not a path separator (a regex escape)."""
    if not tok or _DYN_CHARS_RE.search(tok) or _CMD_ABS_RE.match(tok):
        return None
    if re.search(r"\\(?![A-Za-z0-9_])", tok):
        return None
    return tok.replace("\\", "/")


def _cmd_open_quote(line: str, q: str = "") -> str:
    """Quote char still open at the end of `line` (`q` = state carried in), '' when balanced."""
    i = 0
    while i < len(line):
        ch = line[i]
        if q:
            if ch == q:
                q = ""
            elif ch == "\\" and q == '"':
                i += 1
        elif ch in "'\"":
            q = ch
        elif ch == "\\":
            i += 1
        elif ch == "#" and (i == 0 or line[i - 1].isspace()):
            break
        i += 1
    return q


def _cmd_heredoc_delim(line: str) -> str | None:
    q = ""
    for i, ch in enumerate(line):
        if q:
            if ch == q:
                q = ""
        elif ch in "'\"":
            q = ch
        elif line.startswith("<<", i) and line[i - 1:i] != "<" and line[i + 2:i + 3] != "<":
            m = _CMD_HEREDOC_RE.match(line, i)
            if m:
                return m.group(2)
    return None


def _cmd_lines(cmd: str) -> list[str]:
    """Logical lines of `cmd`: a line break inside an open quote does not split, heredoc bodies are dropped."""
    lines: list[str] = []
    buf, q, delim = "", "", None
    for ln in re.sub(r"\\\r?\n", " ", cmd).replace("\r\n", "\n").split("\n"):
        if delim is not None:
            if ln.strip() == delim:
                delim = None
            continue
        buf = f"{buf}\n{ln}" if buf else ln
        q = _cmd_open_quote(ln, q)
        if q:
            continue
        delim = _cmd_heredoc_delim(ln)
        lines.append(buf)
        buf = ""
    if buf:
        lines.append(buf)
    return lines


def _cmd_tokens(seg: str) -> list[str]:
    try:
        lex = shlex.shlex(seg, posix=True, punctuation_chars=True)
        lex.whitespace_split = True
        lex.commenters = ""
        lex.escape = ""  # a backslash is a Windows path separator here, not an escape
        return list(lex)
    except ValueError:
        return [t.strip("\"'") for t in seg.split()]


def _cmd_expand(tok: str, st: dict) -> list[str]:
    """`$NAME`/`${NAME}` replaced by the literal assignment (one value) or the `for` loop words (one result per word)."""
    outs = [tok]
    for _ in range(6):
        changed, nxt = False, []
        for o in outs:
            m = _CMD_VAR_RE.search(o)
            name = (m.group(1) or m.group(2)) if m else None
            vals = [st["vars"][name]] if name in st["vars"] else st["loops"].get(name) if m else None
            if not vals:
                nxt.append(o)
                continue
            changed = True
            nxt += [o[:m.start()] + v + o[m.end():] for v in vals]
        outs = nxt[:500]
        if not changed:
            break
    return outs


def _cmd_scan(text: str, st: dict, depth: int) -> None:
    for line in _cmd_lines(text):
        for seg in _shell_segments(line):
            toks = _cmd_tokens(seg)
            if toks:
                _cmd_scan_segment(toks, st, depth)


def _cmd_scan_segment(toks: list[str], st: dict, depth: int) -> None:
    if toks[0] == "for" and len(toks) >= 3 and toks[2] == "in":
        words = [w for t in toks[3:] for w in _cmd_expand(t, st)]
        if words and not any(_DYN_CHARS_RE.search(w) for w in words):
            st["loops"][toks[1]] = words
        else:
            st["loops"].pop(toks[1], None)
        return
    assigns: list[str] = []
    while toks:
        t = toks[0]
        if t in _CMD_CTRL or set(t) <= set("({$"):
            toks = toks[1:]
        elif _ASSIGN_RE.match(t):
            assigns.append(t)
            toks = toks[1:]
        else:
            break
    if not toks:
        for a in assigns:
            name, _eq, val = a.partition("=")
            vals = _cmd_expand(val, st)
            if len(vals) == 1 and not _DYN_CHARS_RE.search(vals[0]):
                st["vars"][name] = vals[0]
            else:
                st["vars"].pop(name, None)
        return
    cmd0 = posixpath.basename(toks[0].replace("\\", "/")).lower()
    if cmd0 == "cd":
        for d in (_cmd_expand(toks[1], st) if len(toks) > 1 else []):
            rel = _cmd_rel_path(d)
            if rel and not rel.startswith("-"):
                st["cds"].append(posixpath.normpath(rel))
        return
    replay = "replay" in toks and any(posixpath.basename(t) == "validation_status.py" for t in toks)
    args: list[tuple[str, list[str]]] = []  # (kind, expansions): arg | out | replay
    k = 1
    while k < len(toks):
        t = toks[k]
        prev = posixpath.basename(toks[k - 1].replace("\\", "/")).lower()
        k += 1
        if set(t) <= _SHELL_OPS:
            if ">" in t and k < len(toks):  # redirect target is an output
                args.append(("out", _cmd_expand(toks[k], st)))
                k += 1
            continue
        if t == "-c" and prev in _CMD_INTERP:
            k += 1  # quoted python code
            continue
        if prev in _CMD_SHELLS and re.fullmatch(r"-[a-z]*c", t):
            if depth < 1 and k < len(toks):  # `bash -c '<payload>'`: scanned one level deep, cd stays local
                child = {"vars": dict(st["vars"]), "loops": dict(st["loops"]), "cds": list(st["cds"]),
                         "outs": st["outs"], "cands": st["cands"]}
                _cmd_scan(toks[k], child, depth + 1)
            k += 1
            continue
        if t.startswith("-") and len(t) > 1:
            name, eq, val = t.partition("=")
            is_replay = replay and name == "--output"
            is_out = bool(_CMD_OUT_FLAG_RE.match(name)) and not is_replay
            if eq:
                tgt = val
            elif is_out or is_replay:
                if k >= len(toks):
                    continue
                tgt = toks[k]
                k += 1
            else:
                continue
            args.append(("out" if is_out else "replay" if is_replay else "arg", _cmd_expand(tgt, st)))
            continue
        args.append(("arg", _cmd_expand(t, st)))
    outs = [e for kind, exps in args if kind == "out" for e in exps]
    positional = [exps for kind, exps in args if kind == "arg"]
    cands = [(e, "replay --output") for kind, exps in args if kind == "replay" for e in exps]
    if cmd0 in _CMD_OUT_CMDS:
        outs += [e for exps in positional for e in exps]
        positional = []
    elif cmd0 in _CMD_LAST_OUT and positional:
        outs += positional[-1]
        positional = positional[:-1]
    elif cmd0 in _CMD_SKIP_CMDS:
        positional = []
    cands += [(e, "run.cmd path") for e in (_cmd_expand(toks[0], st) if cmd0 not in _CMD_SKIP_CMDS else [])]
    cands += [(e, "run.cmd path") for exps in positional for e in exps]
    for e in outs:
        rel = _cmd_rel_path(e)
        if rel:
            st["outs"].append(posixpath.normpath(rel))
    for e, kind in cands:
        if posixpath.basename(e.replace("\\", "/")).lower() in _CMD_INTERP:
            continue
        if _GIT_RANGE_RE.match(e):
            continue
        rel = _cmd_rel_path(e.split("::", 1)[0])
        if rel is None or "/" not in rel or not _CMD_PATH_CHARS_RE.match(rel) or not _CMD_EXT_RE.search(rel):
            continue
        st["cands"].append((posixpath.normpath(rel), kind, tuple(st["cds"])))


_FILES_PATH_RE = re.compile(r"[\w.\-]+(?:/[\w.\-]+)+|[\w\-]+\.[A-Za-z0-9]{1,5}\b")


def _wp_created_paths(task_dir: Path | None) -> frozenset[str]:
    """Paths named in the `## Files` section of any `<task>/wp/*.md` brief: files a work package creates or edits, so a
    command naming one before the package has run is not a missing path."""
    out: set[str] = set()
    wp_dir = Path(task_dir) / "wp" if task_dir is not None else None
    for f in sorted(wp_dir.glob("*.md")) if wp_dir is not None and wp_dir.is_dir() else []:
        try:
            txt = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for ln in _section_lines(txt, "Files") or []:
            out.update(m.group(0).lstrip("./") for m in _FILES_PATH_RE.finditer(ln))
    return frozenset(out)


def _is_created(ref: str, created: frozenset[str]) -> bool:
    rel = ref.lstrip("./")
    return any(rel == c or rel.endswith("/" + c) or c.endswith("/" + rel) for c in created)


def _cmd_path_findings(cmd: str, task_dir: Path, repo: Path, created: frozenset[str] = frozenset()) -> list[str]:
    """Messages for repo paths in `cmd` that exist neither in the task dir nor in the repo (head tree, no git).
    A path a work package brief lists under `## Files` (`created`) is accepted."""
    st: dict = {"vars": {}, "loops": {}, "cds": [], "outs": [], "cands": []}
    _cmd_scan(cmd.replace(PY_PORTABLE, "python3"), st, 0)
    produced = set(st["outs"])
    msgs: list[str] = []
    for ref, kind, cds in st["cands"]:
        m = _CMD_TASK_PREFIX_RE.match(ref)
        rel = m.group(1) if m else ref
        if re.search(r"(?:^|/)target/", ref) or rel.startswith("runs/"):
            continue
        if ref in produced or any(ref.startswith(p + "/") for p in produced):
            continue
        if _is_created(ref, created):
            continue
        bases = ([task_dir / rel] if m else []) + [task_dir / ref, repo / ref] + [repo / c / ref for c in cds]
        if any(b.exists() for b in bases):
            continue
        if kind == "replay --output":
            msg = (f"replay --output `{ref}` does not exist (replay reads it as an input: commit the fixture under the "
                   "task dir, or write it earlier in the same cmd)")
        else:
            msg = f"run.cmd path `{ref}` does not exist in the task dir or the repo"
        if msg not in msgs:
            msgs.append(msg)
    return msgs


_BIN_PATHLIB_RE = re.compile(r"[\"']target[\"']\s*/\s*[\"'](?:release|debug)[\"']\s*/\s*[\"']([A-Za-z_][\w\-]*)[\"']")
_CARGO_BUILD_RE = re.compile(r"cargo build([^\n;&|)]*)")


def _bin_source(crate_dir: Path, bin_name: str) -> Path | None:
    """Source file of `bin_name`: `[[bin]] path`, else src/bin/<bin>.rs, else src/main.rs only
    when `bin_name` is the package's own name (Cargo's implicit bin). None if unresolvable."""
    pkg = crate_dir.name
    toml = crate_dir / "Cargo.toml"
    if toml.is_file():
        text = toml.read_text(encoding="utf-8", errors="replace")
        pm = re.search(r'(?ms)^\[package\].*?^name\s*=\s*"([^"]+)"', text)
        pkg = pm.group(1) if pm else pkg
        for block in re.split(r"(?m)^(?=\[\[)", text):
            if not block.startswith("[[bin]]"):
                continue
            name = re.search(r'name\s*=\s*"([^"]+)"', block)
            path = re.search(r'path\s*=\s*"([^"]+)"', block)
            if name and name.group(1) == bin_name and path and (crate_dir / path.group(1)).is_file():
                return crate_dir / path.group(1)
    cand = crate_dir / "src" / "bin" / f"{bin_name}.rs"
    if cand.is_file():
        return cand
    cand = crate_dir / "src" / "main.rs"
    return cand if bin_name == pkg and cand.is_file() else None


def _main_gates(text: str) -> list[tuple[str, int]] | None:
    """cfg exprs gating `fn main`: file/mod-level (`_fn_gates`) plus the own attributes of EVERY `fn main`
    (a `not(...)` stub main contributes no feature: `_cfg_gate` drops it)."""
    gs = _fn_gates(text, "main")
    if gs is None:
        return None
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        if re.search(r"\bfn\s+main\b", ln):
            j = i - 1
            while j >= 0 and lines[j].strip().startswith("#["):
                e = _cfg_expr_of(lines[j].strip())
                if e is not None:
                    gs = gs + [(e, j + 1)]
                j -= 1
    return gs


_CARGO_SUB_RE = re.compile(r"\bcargo(?:\.exe)?\s+(?:\+\S+\s+)?(build|run)\b")
_SHELL_OPS = set("();&|<>")


def _shell_segments(line: str) -> list[str]:
    """Split one line at unquoted `;`, `&&`, `||`, `|`; text from an unquoted `#` (at a word start) is dropped."""
    segs: list[str] = []
    cur: list[str] = []
    q = ""
    i = 0
    while i < len(line):
        ch = line[i]
        if q:
            cur.append(ch)
            if ch == q:
                q = ""
            elif ch == "\\" and q == '"' and i + 1 < len(line):
                i += 1
                cur.append(line[i])
        elif ch in "'\"":
            q = ch
            cur.append(ch)
        elif ch == "\\" and i + 1 < len(line):
            cur.append(ch + line[i + 1])
            i += 1
        elif ch == "#" and (not cur or cur[-1].isspace()):
            break
        elif ch in ";|&":
            if ch != "&" or line[i + 1:i + 2] == "&":
                segs.append("".join(cur))
                cur = []
                if line[i + 1:i + 2] == ch:
                    i += 1
            else:
                cur.append(ch)
        else:
            cur.append(ch)
        i += 1
    segs.append("".join(cur))
    return segs


def _cargo_invocations(blob: str) -> list[dict]:
    """`cargo build|run` invocations in `blob`: {sub, crates, bins, all, feats, unresolved}.
    Per-line shlex; each line is split into shell segments (`;` `&&` `||` `|`); a comment tail and
    segments whose first word is echo/printf are skipped, other segments are judged on their own."""
    out: list[dict] = []
    for raw_line in re.sub(r"\\\r?\n", " ", blob).splitlines():
      for line in _shell_segments(raw_line):
        if re.match(r"\s*[({]*\s*(?:echo|printf)\b", line):
            continue
        for m in _CARGO_SUB_RE.finditer(line):
            try:
                lex = shlex.shlex(line[m.end():], posix=True, punctuation_chars=True)
                lex.whitespace_split = True
                lex.commenters = "#"
                toks = list(lex)
            except ValueError:  # an unbalanced quote: the command sits inside a string or list literal (`...", "x"]`)
                toks = [t.strip("\"'[](),") for t in line[m.end():].split()]
            cut = next((k for k, t in enumerate(toks) if t and set(t) <= _SHELL_OPS), len(toks))
            toks = toks[:cut]
            inv = {"sub": m.group(1), "crates": [], "bins": [], "all": False, "feats": [], "unresolved": False}
            k = 0
            while k < len(toks):
                t = toks[k]
                key, val = t, None
                if t.startswith("--") and "=" in t:
                    key, val = t.split("=", 1)
                elif t in ("-p", "-F", "--package", "--bin", "--features", "--feature"):
                    if k + 1 < len(toks):
                        val = toks[k + 1]
                        k += 1
                elif re.match(r"^-[pF]=?.+", t):
                    key, val = t[:2], t[2:].lstrip("=")
                k += 1
                if key == "--all-features":
                    inv["all"] = True
                elif val is None:
                    continue
                elif key in ("-p", "--package"):
                    inv["crates"].append(val)
                elif key == "--bin":
                    inv["bins"].append(val)
                elif key in ("-F", "--features", "--feature"):
                    if "$" in val or "`" in val:
                        inv["unresolved"] = True
                    for f in re.split(r"[,\s]+", val):
                        if f:
                            inv["feats"] += [f, f.rsplit("/", 1)[-1]]
            out.append(inv)
    return out


def _bin_feature_findings(blob: str, crates_root: Path) -> list[str]:
    """Messages for bins run by `blob` whose `fn main` cfg gate the `cargo build|run --features` lacks."""
    blob_bins = sorted(set(_BIN_RE.findall(blob)) | set(_BIN_PATHLIB_RE.findall(blob)))
    out: list[str] = []
    for inv in _cargo_invocations(blob):
        if inv["all"] or inv["unresolved"]:
            continue
        enabled = set(inv["feats"])
        for crate in inv["crates"]:
            crate_dir = crates_root / crate
            bins = blob_bins if inv["sub"] == "build" else (inv["bins"] or [crate])
            for b in bins:
                src = _bin_source(crate_dir, b) if crate_dir.is_dir() else None
                gs = _main_gates(_read_rs(src)) if src else None
                if not gs:
                    continue
                for any_mode, feats in (_cfg_gate(e) for e, _ in gs):
                    if not feats:
                        continue
                    ok = any(x in enabled for x in feats) if any_mode else all(x in enabled for x in feats)
                    if not ok:
                        lack = ",".join(sorted(set(feats) - enabled))
                        want = ",".join(list(dict.fromkeys(feats)) + sorted(enabled - set(feats)))
                        msg = (f"`cargo {inv['sub']} -p {crate}` runs target/*/{b} but its `fn main` is gated on "
                               f"feature(s) {lack} that --features does not enable"
                               f" | exit: build with cargo build -p {crate} --release --features {want}")
                        if msg not in out:
                            out.append(msg)
                        break
    return out


def _lint_new_gpu_case(c: dict, cmd: str, task_dir: Path | None, errors: list, warnings: list) -> None:
    cid = c.get("id", "")
    texts = _driver_texts(cmd, task_dir, imports=True)
    blob = chr(10).join(texts)
    # C2 rule 1: bin-without-build
    bins = _BIN_RE.findall(blob) + _BIN_PATHLIB_RE.findall(blob)
    if bins and "cargo build" not in blob:
        _emit(errors, warnings, True, "bin-without-build", cid,
              f"executes target/<profile>/{bins[0]} but no `cargo build` in run.cmd or its drivers; "
              "add a build step (e.g. ensure_build.sh) before running it")
    elif "laiath-api" in bins and not any(inv["sub"] == "build" and (not inv["crates"] or "laiath-engine" in inv["crates"])
                                          for inv in _cargo_invocations(blob)):
        # laiath-api loads the engine cdylib at boot (laiath-api.rs: engines.toml -> engine DLL)
        _emit(errors, warnings, True, "bin-without-build", cid,
              "runs laiath-api but no `cargo build` builds the engine cdylib it loads at boot; "
              "add `cargo build --release -p laiath-engine --features sycl` (or a workspace build)")
    # C2 rule 2: model-id-unserved
    served: set[str] = set()
    srv = c.get("server")
    argv = srv.get("argv") if isinstance(srv, dict) else None
    explicit_alias = False
    if isinstance(argv, list):
        fm, _ = _argv_map(argv)
        for fl in ("--served-model-name", "--model", "--gguf"):
            if isinstance(fm.get(fl), str):
                served.add(fm[fl])
                # laiath-api serves the gguf path's file stem (laiath-api.rs `model_id`).
                served.update({PurePosixPath(fm[fl]).name, PurePosixPath(fm[fl]).stem})
        for i, a in enumerate(argv[:-1]):
            if a == "--model-alias" and isinstance(argv[i + 1], str) and "=" in argv[i + 1]:
                explicit_alias = True
                served.add(argv[i + 1].split("=", 1)[0])
    served.update(_SERVED_LIT_RE.findall(blob))
    if _MODEL_AUTO_DEFAULT_RE.search(blob) and "/v1/models" not in blob:
        _emit(errors, warnings, True, "model-id-unserved", cid,
              "driver defaults --model to \"auto\" but never resolves it from GET /v1/models; "
              "the server answers 404 model_not_found for an unserved id")
    code_blob = chr(10).join(_strip_py_docstrings(t) for t in texts)
    for lit in sorted(set(_MODEL_LIT_RE.findall(code_blob))):
        if lit in served or (not explicit_alias and lit.startswith("claude-")):  # default_aliases (state.rs)
            continue
        _emit(errors, warnings, bool(served), "model-id-unserved", cid,
              f"request literal \"model\": \"{lit}\" is not a served id"
              + (f" (served: {sorted(served)})" if served else " (served id comes only from env; cannot verify)"))
    # C2 rule 3: expect-no-formula-ref
    evs = c.get("evidence_required")
    repo = _task_repo(task_dir)
    for ev in evs if isinstance(evs, list) else []:
        if not (isinstance(ev, dict) and "expect" in ev):
            continue
        ref = ev.get("formula_ref")
        m = re.match(r"^(.+):(\d+)$", ref) if isinstance(ref, str) else None
        if m is None or not any((b / m.group(1)).is_file() for b in ([repo] + ([task_dir] if task_dir else []))):
            _emit(errors, warnings, False, "expect-no-formula-ref", cid,
                  f"evidence `{ev.get('pattern', '?')}` has `expect` without a valid `formula_ref: <file>:<line>`")


_GPU_POSITIVE_EVIDENCE_HINT_RE = r"(?:\\?\.){3}\s*ok|test result:\s*ok"  # copy of validation_status.py (suite row asserts equality)


def _lint_expect_and_argv(c: dict, cmd: str, task_dir: Path | None, errors: list) -> None:
    """WP12: `expect-key-unknown`, `server-argv-no-echo`, `gpu-cargo-no-positive-evidence`."""
    cid = c.get("id", "")
    evs = c.get("evidence_required")
    for ev in evs if isinstance(evs, list) else []:
        exp = ev.get("expect") if isinstance(ev, dict) else None
        if not isinstance(exp, dict):
            continue
        bad = sorted(str(k) for k in exp if k not in ("value", "tol_pct"))
        val = exp.get("value")
        if bad or isinstance(val, bool) or not isinstance(val, (int, float)):
            errors.append(("expect-key-unknown", cid,
                           f"evidence `{ev.get('pattern', '?')}` expect has "
                           + (f"unknown key(s) {bad}" if bad else "no numeric `value`")
                           + "; only `value` (int/float) and `tol_pct` are read | exit: use expect: {value: N, tol_pct: P}"))
    srv = c.get("server")
    argv = srv.get("argv") if isinstance(srv, dict) else None
    if isinstance(argv, list) and argv and task_dir is not None:
        paths: list[Path] = []
        texts = _driver_texts(cmd, task_dir, paths=paths, imports=True, sys_path=True)[1:]
        py = [t for p, t in zip(paths, texts) if p.suffix == ".py"]
        if py and not any("SERVER_ARGV" in t or "echo_server_argv" in t for t in py):
            errors.append(("server-argv-no-echo", cid,
                           "case has `server.argv` but none of its .py drivers mentions `SERVER_ARGV` or `echo_server_argv`"
                           " | exit: print the SERVER_ARGV line (echo_server_argv) so the run-time argv check can match"))
    for a in argv if isinstance(argv, list) else []:
        if isinstance(a, str) and (re.fullmatch(r"<[^<>\s]+>", a.strip()) or re.search(r"\$[1-4]\b", a)):
            errors.append(("argv-placeholder", cid,
                           f"`server.argv` item `{a}` is an unfilled placeholder"
                           " | exit: write the literal flag value in the argv list"))
    if (c.get("machine") == "gpu" and re.search(r"\bcargo\s+test\b", cmd)
            and not any(isinstance(ev, dict) and re.search(_GPU_POSITIVE_EVIDENCE_HINT_RE, str(ev.get("pattern", "")))
                        for ev in (evs if isinstance(evs, list) else []))):
        errors.append(("gpu-cargo-no-positive-evidence", cid,
                       "`machine: gpu` case runs `cargo test` with no evidence pattern asserting a positive result"
                       " | exit: add evidence_required pattern `test result: ok` or `... ok`"))


_HEAVY_EST_MIN_FALLBACK = 20  # copy of validation_status.HEAVY_EST_MIN (used only when the lazy import fails)


def _declared_heavy(c: dict) -> bool:
    """Heavy test for `tier-declared`: validation_status._heavy_case (lazy import), same fallback as `_covered_early_by`."""
    try:
        from validation_status import _heavy_case as heavy
    except ImportError:
        heavy = None
    if heavy is not None:
        pv = c.get("provenance")
        pid = pv.get("pid") if isinstance(pv, dict) else None
        return bool(heavy({**c, "pid": pid}))
    est = c.get("est_min")
    return c.get("cost") == "heavy" or (_is_num(est) and est >= _HEAVY_EST_MIN_FALLBACK)


def _declared_run_once(c: dict) -> bool:
    """Run-once test for `passes-heavy`: validation_status._run_once_case (lazy import), same fallback."""
    try:
        from validation_status import _run_once_case as run_once
    except ImportError:
        est = c.get("est_min")
        return c.get("cost") == "heavy" or (_is_num(est) and est >= _HEAVY_EST_MIN_FALLBACK)
    return bool(run_once(c))


def _case_driver_paths(case: dict, task_dir: Path) -> set[Path]:
    """Resolved script files (task dir or repo) reached by any cmd of `case` (`_driver_texts`, imports followed)."""
    paths: list[Path] = []
    for _k, oc in _case_cmds(case):
        _driver_texts(oc, task_dir, paths=paths, imports=True)
    return set(paths)


def _lint_driver_kill(cid: str, cmd: str, task_dir: Path, warnings: list, seen: set) -> None:
    """K4 `driver-kill-no-capture`: each task-dir `scenarios/` driver reached by `cmd` with a wall-clock kill and no
    `proc_snapshot` call warns once per driver file."""
    scen = (task_dir / "scenarios").resolve()
    paths: list[Path] = []
    texts = _driver_texts(cmd, task_dir, paths=paths, imports=True)[1:]
    for p, body in zip(paths, texts):
        try:
            p.relative_to(scen)
        except ValueError:
            continue
        if p in seen or "proc_snapshot" in body or not _has_driver_kill(body):
            continue
        seen.add(p)
        warnings.append(("driver-kill-no-capture", cid, f"{p.name} has a wall-clock kill (timeout / .kill() / kill -9 / "
                         "TerminateProcess / taskkill) and no `proc_snapshot` call; capture the stacks first (live_capture "
                         "SKILL.md Driver deadline) or drop the kill"))


_TIMEOUT_HANDLER_RE = re.compile(
    r"\b(?:TimeoutExpired|TimeoutError|socket\.timeout|requests\.exceptions\.Timeout|asyncio\.TimeoutError)\b")


def _lint_driver_timeout_line(cid: str, cmd: str, task_dir: Path, warnings: list, seen: set) -> None:
    """D46 / RT-R5-20 `driver-timeout-line`: each task-dir driver (incl. `scenarios/`) reached by `cmd` that handles a
    timeout and holds no `[case] TIMEOUT` literal warns once per driver file (repo files are not task drivers)."""
    root = task_dir.resolve()
    paths: list[Path] = []
    texts = _driver_texts(cmd, task_dir, paths=paths, imports=True)[1:]
    for p, body in zip(paths, texts):
        try:
            p.relative_to(root)
        except ValueError:
            continue
        if p in seen or "[case] TIMEOUT" in body:
            continue
        if not any(_TIMEOUT_HANDLER_RE.search(ln) for ln in body.splitlines() if not ln.lstrip().startswith(("#", "//"))):
            continue
        seen.add(p)
        warnings.append(("driver-timeout-line", cid, f"{p.name} handles a timeout and never prints a `[case] TIMEOUT <detail>` "
                         "line; print it at the timeout so the harness emits TIMEOUT-SIGNAL (live_capture SKILL.md driver contract)"))


def _covered_early_by(cases, task_types, task_dir, warnings) -> None:
    """R12d1: heavy tier2 case must list tier0 case ids / `<stem>/U<n>` ULT rows covering it early."""
    if not (set(t for t in task_types if isinstance(t, str)) & {"FE", "ME", "BF", "PO"}):
        return
    try:
        from validation_status import _heavy_case as heavy
    except ImportError:
        heavy = None
    smoke_ids = {c.get("id") for c in cases if isinstance(c, dict) and is_tier0(c)}
    by_id = {c.get("id"): c for c in cases if isinstance(c, dict)}
    for c in cases:
        if not isinstance(c, dict) or is_tier0(c) or is_prep(c):
            continue
        cid = c.get("id", "")
        if heavy is not None:
            pv = c.get("provenance")
            pid = pv.get("pid") if isinstance(pv, dict) else None
            is_heavy = heavy({**c, "pid": pid})
        else:
            est = c.get("est_min")
            is_heavy = c.get("cost") == "heavy" or (_is_num(est) and est >= _HEAVY_EST_MIN_FALLBACK)
        if not is_heavy:
            continue
        lst = c.get("covered_early_by")
        if not isinstance(lst, list) or not lst:
            warnings.append(("covered-early-by", cid, RULES["covered-early-by"]))
            continue
        if all(isinstance(t, str) and t not in smoke_ids and re.match(r"^[\w.+-]+/U\d+$", t) for t in lst):
            warnings.append(("covered-early-by", cid, "ult-only: the list holds only `<stem>/U<n>` ULT rows; add a tier0 case "
                             "that runs this case's own driver and verdict logic (1-2 targets, under 5 min)"))
        heavy_paths = None
        for tok in lst:
            if isinstance(tok, str) and tok in smoke_ids:
                t0 = by_id.get(tok, {})
                t0_est = t0.get("est_min")
                if _is_num(t0_est) and t0_est >= 5:
                    warnings.append(("covered-early-by", cid, f"pre-run-too-long: tier0 case {tok} est_min {t0_est} >= 5; "
                                     "the early run of the driver and verdict logic must stay under 5 min"))
                if task_dir is not None:
                    if heavy_paths is None:
                        heavy_paths = _case_driver_paths(c, task_dir)
                    if heavy_paths and not (heavy_paths & _case_driver_paths(t0, task_dir)):
                        warnings.append(("covered-early-by", cid, f"not-own-driver: tier0 case {tok} runs none of the driver "
                                         "files of this case; its early run must exercise this case's own driver and verdict logic"))
                continue
            m = re.match(r"^([\w.+-]+)/U(\d+)$", tok) if isinstance(tok, str) else None
            if not m:
                warnings.append(("covered-early-by", cid, f"token {tok!r} is not a tier0 case id or `<stem>/U<n>`"))
                continue
            brief = task_dir / "wp" / f"{m.group(1)}.md" if task_dir is not None else None
            if brief is not None and brief.is_file():
                txt = brief.read_text(encoding="utf-8", errors="replace")
                if not re.search(r"^\|\s*U" + m.group(2) + r"\s*\|", txt, re.M):
                    warnings.append(("covered-early-by", cid, f"row U{m.group(2)} not found in {brief.name}"))


BOUND_UNTAGGED_SINCE = "2026-11-26T12:48:52Z"  # bound-untagged: error for a task created after this, else a warning
GUARDS_SINCE = "2026-10-28T07:15:22Z"  # error-vs-warning cutoff (task.json createdTs) for the guard and level/acceptance lints
LEVEL1_FEATURES = ("thinking", "chat_template", "tokenizer", "eos_stop", "streaming", "tool_call",
                   "ar_vs_hf", "smoke", "longbench")
_QUALITY_POOLS = ("bfcl", "conformance", "modelenable")


def _is_perf_case(c: dict) -> bool:
    prov = c.get("provenance") if isinstance(c.get("provenance"), dict) else {}
    pid = prov.get("pid")
    if prov.get("pool") == "perf-sweep" or (isinstance(pid, str) and perf_pid(pid)):
        return True
    ev = c.get("evidence_required")
    return isinstance(ev, list) and any(isinstance(e, dict) and "PERF_RATIO" in str(e.get("pattern", "")) for e in ev)


def _is_quality_case(c: dict) -> bool:
    prov = c.get("provenance")
    return isinstance(prov, dict) and prov.get("pool") in _QUALITY_POOLS


def _waiver_reason(v: object) -> tuple[bool, str | None, object]:
    """(is_waiver, reason, user_quote) for `{not_included|waived: <reason>, user_quote?}`."""
    if not isinstance(v, dict):
        return False, None, None
    for k in ("not_included", "waived"):
        if k in v:
            return True, v[k] if isinstance(v[k], str) else None, v.get("user_quote")
    return False, None, None


def _guard_test_filters(ult: str) -> list[str]:
    """Substrings run.cmd must carry for a catalog guard `ult`: the `--test <target>` name and the last token."""
    toks = ult.split()
    out = [toks[i + 1] for i, t in enumerate(toks[:-1]) if t == "--test"]
    if toks and toks[-1] not in out:
        out.append(toks[-1])
    return out


def _guard_marker_line(marker: str, key: str, arch: str) -> str:
    """Concrete line from a catalog marker: `{key}`/`{arch}` substituted, `(a|b)` alternations take their first branch."""
    line = marker.replace("{key}", key).replace("{arch}", arch)
    return re.sub(r"\(([^()|]+)(?:\|[^()]*)\)", r"\1", line)


def _guard_pattern_problem(case: dict, marker: str, key: str, arch: str) -> str | None:
    """None when some `evidence_required` `pattern` (never `why`) matches the instantiated marker line and
    rejects it with `rows=1` -> `rows=0`; else the reason."""
    if ("{key}" in marker and not key) or ("{arch}" in marker and not arch):
        return "the guard registry_key/arch the marker needs is empty"
    line = _guard_marker_line(marker, key, arch)
    zero = line.replace("rows=1", "rows=0")
    skipped = f"GUARD-SKIPPED {key} reason=env-unset family=render"
    ev = case.get("evidence_required")
    for e in ev if isinstance(ev, list) else []:
        pat = e.get("pattern") if isinstance(e, dict) else None
        if not isinstance(pat, str):
            continue
        try:
            if re.search(pat, skipped):
                return f"evidence_required pattern {pat!r} matches a GUARD-SKIPPED line (a skipped run would pass)"
            if re.search(pat, line) and (zero == line or not re.search(pat, zero)):
                return None
        except re.error:
            continue
    return (f"no evidence_required `pattern` matches the marker line {line!r}"
            + (" while rejecting rows=0" if zero != line else ""))


def _read_json_dict(p: Path) -> dict:
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def _include_caps(scope: object) -> list[str]:
    rows = scope.get("capabilities") if isinstance(scope, dict) else None
    return [r["id"] for r in rows or [] if isinstance(r, dict) and r.get("state") == "include"
            and isinstance(r.get("id"), str)]


def _guard_epic_context(task_dir) -> tuple:
    """(task type long name or None, include capability ids, is_first stage, gguf_analysis mark, problem|None).

    Single task: own scope.json capabilities with state include, first. Stage child (`meta.stage_id`): the PARENT
    scope.json roadmap row of that id gives the caps; first = the first roadmap row (list order) with no
    `depends_on`. A stage id absent from the parent roadmap or an unreadable parent scope sets `problem`."""
    import task_types
    td = Path(task_dir)
    tj = _read_json_dict(td / "task.json")
    meta = tj.get("meta") if isinstance(tj.get("meta"), dict) else {}
    long_type = task_types.task_type(td)
    own = scope_validate.load_scope(td)
    parent = tj.get("parent")
    pscope = scope_validate.load_scope(td.parent / parent) if isinstance(parent, str) and parent else None
    mark = any(isinstance(sc, dict) and sc.get("gguf_analysis") == scope_validate.GGUF_ANALYSIS_FILE
               for sc in (own, pscope))
    stage = meta.get("stage_id")
    if not isinstance(stage, str) or not stage:
        return long_type, _include_caps(own), True, mark, None
    if not isinstance(pscope, dict):
        return long_type, [], False, mark, f"stage `{stage}`: parent scope.json is unreadable"
    rm = pscope.get("roadmap")
    rows = [r for r in rm if isinstance(r, dict) and isinstance(r.get("id"), str)] if isinstance(rm, list) else []
    if not rows:  # no roadmap: the parent scope is a single task
        return long_type, _include_caps(pscope), True, mark, None
    row = next((r for r in rows if r["id"] == stage), None)
    if row is None:
        return long_type, [], False, mark, f"stage `{stage}` is not in the parent scope roadmap"
    caps = [c for c in row.get("capabilities") or [] if isinstance(c, str)]
    roots = [r for r in rows if not r.get("depends_on")]
    return long_type, caps, bool(roots) and roots[0]["id"] == stage, mark, None


def _guard_task_docs(task_dir) -> str:
    docs = ""
    for rel in ("prd.md", "scope/request.md"):
        f = Path(task_dir) / rel
        if f.is_file():
            docs += f.read_text(encoding="utf-8", errors="replace") + "\n"
    return docs


_GUARD_KEYPOINT_REF = re.compile(r"[\w./\\-]+\.\w+:\d+|none found: read \S")


def _guard_key_point_problem(plan_text: str) -> str | None:
    """None when plan.md has a `## Guard key points` section whose table rows each carry `file:line` or
    `none found: read <files>`; else the reason."""
    lines = plan_text.splitlines()
    start = next((i for i, ln in enumerate(lines) if re.match(r"^##\s+Guard key points\b", ln)), None)
    if start is None:
        return "plan.md has no `## Guard key points` heading"
    rows = []
    for ln in lines[start + 1:]:
        if re.match(r"^#{1,2}\s", ln):
            break
        if ln.lstrip().startswith("|"):
            rows.append(ln)
    for ln in rows[1:]:  # rows[0] is the table header
        if re.fullmatch(r"[\s|:-]+", ln):
            continue
        if not _GUARD_KEYPOINT_REF.search(ln):
            return f"`Guard key points` row has neither file:line nor `none found: read <files>`: {ln.strip()[:80]}"
    return None


def _epic_meta(task_dir) -> dict | None:
    """task.json `meta.epic_tests` (dict) of an epic child, else None (no epic_tests import, no finding)."""
    if task_dir is None:
        return None
    meta = _read_json_dict(Path(task_dir) / "task.json").get("meta")
    em = meta.get("epic_tests") if isinstance(meta, dict) else None
    return em if isinstance(em, dict) else None


def _epic_catalog_kinds() -> dict:
    try:
        return {e["id"]: e.get("kind") for e in acceptance_catalog.load_catalog()
                if isinstance(e, dict) and isinstance(e.get("id"), str)}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def _epic_slot(key: str, kinds: dict) -> tuple | None:
    """Lint slot an `epic_items` key stands for: g-* -> guard, l1-<x> -> LEVEL1 feature, else catalog row kind.
    None (never skips a slot) for an unmapped key."""
    if key.startswith("g-"):
        return ("guard", key)
    if key.startswith("l1-"):
        name = key[3:].replace("-", "_")
        return ("feature", name) if name in LEVEL1_FEATURES else None
    kind = kinds.get(key)
    return {"perf": ("perf_sweep",), "quality": ("quality",)}.get(kind)


def _epic_legal_defer(key: str, v: object, em: dict) -> bool:
    if not (isinstance(v, dict) and isinstance(v.get("deferred_to"), str)):
        return False
    run = em.get("run") if isinstance(em.get("run"), list) else []
    defer = em.get("defer") if isinstance(em.get("defer"), list) else []
    return key not in run and any(isinstance(d, dict) and d.get("item") == key and d.get("to") == v["deferred_to"]
                                  for d in defer)


def _epic_slot_skips(testset: dict, task_dir) -> frozenset:
    """Slots whose every present `epic_items` item is a legal `{deferred_to}`: the existing lints skip only these."""
    path_skip = _path_perf_kept_skip(task_dir)
    em = _epic_meta(task_dir)
    items = testset.get("epic_items") if isinstance(testset, dict) else None
    if em is None or not isinstance(items, dict):
        return path_skip
    kinds = _epic_catalog_kinds()
    legal: dict = {}
    for key, v in items.items():
        slot = _epic_slot(key, kinds) if isinstance(key, str) else None
        if slot is not None:
            legal[slot] = legal.get(slot, True) and _epic_legal_defer(key, v, em)
    return frozenset(s for s, ok in legal.items() if ok) | path_skip


def _path_entries(task_dir) -> list | None:
    """`stages` of `<task>/path-handoff.json` (list of dict entries) in path mode, else None."""
    if task_dir is None:
        return None
    p = Path(task_dir) / "path-handoff.json"
    if not p.is_file():
        return None
    st = _read_json_dict(p).get("stages")
    return [e for e in st if isinstance(e, dict)] if isinstance(st, list) else []


def _quality_stage_with_kept_perf(task_dir) -> str | None:
    """Path mode: the cursor's stage id when the cursor is a quality session whose stage keeps a perf session
    (entry without `skip`), else None."""
    entries = _path_entries(task_dir)
    if entries is None:
        return None
    import task_types
    cur = task_types.path_cursor(task_dir)
    if not cur or cur[1] != "quality":
        return None
    kept = any(e.get("stage") == cur[0] and e.get("session") == "perf" and not e.get("skip") for e in entries)
    return cur[0] if kept else None


def _path_perf_kept_skip(task_dir) -> frozenset:
    """Path mode, cursor is a quality session whose stage keeps a perf session (entry without `skip`):
    the perf-sweep slot belongs to that later perf session, so the quality cursor owes no perf case."""
    return frozenset({("perf_sweep",)}) if _quality_stage_with_kept_perf(task_dir) else frozenset()


def _owner_is_perf_session(wp_cell: str, stage: str) -> bool:
    """True when the ledger row's WP (owner) cell names at least one session owner and every owner it names is
    `<stage>`'s perf session: a session-named WP id (`WP-<sid>p<n>`, `WP-BUILD-ULT-<sid>p`, `WP-V<sid>p<n>`) or
    a `<sid>/perf` pair. Any other WP id (a plain numbered brief id, a quality `WP-VS2q1`) or a pair of another session makes it False."""
    import task_types
    owners = []
    for tok in re.findall(r"(?<![\w-])(WP[\w.-]*|S\d+/(?:quality|perf))(?![\w-])", wp_cell or ""):
        if "/" in tok:
            owners.append(tuple(tok.split("/", 1)))
        else:
            owners.append(task_types.brief_session(tok.rstrip(".,;") + ".md"))
    return bool(owners) and all(o == (stage, "perf") for o in owners)


def _later_path_stages(td) -> frozenset:
    """Path mode: stage ids that are pending after the cursor and differ from the cursor's stage."""
    entries = _path_entries(td)
    if entries is None:
        return frozenset()
    import task_types
    cur = task_types.path_cursor(td)
    pairs = [(e.get("stage"), e.get("session")) for e in entries]
    if cur is None or cur not in pairs:
        return frozenset()
    return frozenset(e.get("stage") for e in entries[pairs.index(cur) + 1:]
                     if e.get("status") not in task_types._FINISHED and not e.get("skip")
                     and e.get("stage") != cur[0] and isinstance(e.get("stage"), str))


def _path_case_findings(cases: list, task_dir, errors: list) -> None:
    """Path mode: `path-case-unowned` (no session-named `wp:` id) and `path-future-case` (owner is a pending
    session after the cursor)."""
    entries = _path_entries(task_dir)
    if entries is None:
        return
    import task_types
    cur = task_types.path_cursor(task_dir)
    pairs = [(e.get("stage"), e.get("session")) for e in entries]
    future: set = set()
    if cur is not None and cur in pairs:
        future = {(e.get("stage"), e.get("session")) for e in entries[pairs.index(cur) + 1:]
                  if e.get("status") not in task_types._FINISHED}
    for c in cases:
        if not isinstance(c, dict):
            continue
        cid = c.get("id", "")
        owners = task_types.case_session(c)
        if not owners:
            errors.append(("path-case-unowned", cid,
                           "path mode: `wp:` has no session-named id (WP-<sid><q|p><n>, WP-BUILD-ULT-<sid><q|p>, "
                           "WP-V<sid><q|p><n>); re-own the case to its session"))
            continue
        late = [o for o in owners if tuple(o) in future]
        if late:
            errors.append(("path-future-case", cid,
                           f"path mode: case owned by pending session {late[0][0]}/{late[0][1]} after the cursor "
                           f"{cur[0]}/{cur[1]}; write it when that session starts"))


def _epic_is_light(c) -> bool:
    return isinstance(c, dict) and bool(c.get("rung") in ("canary", "cheap") or c.get("scale_of"))


def _epic_light_ids(key: str, light: list, by_id: dict, errors: list) -> None:
    """One `epic-light-rung` error per light case id that is not an existing canary/cheap/scale_of case."""
    for cid in light:
        c = by_id.get(cid) if isinstance(cid, str) else None
        if not _epic_is_light(c):
            errors.append(("epic-light-rung", cid if isinstance(cid, str) else "",
                           f"`epic_items.{key}` light case needs `rung: canary|cheap` or `scale_of`"))


def _epic_item_text(item: str, em: dict) -> str:
    """Text of the epic plan rows that name `item` (plan_file of `meta.epic_tests`), else ''."""
    pf = em.get("plan_file")
    if not isinstance(pf, str):
        return ""
    p = Path(pf)
    plan = _read_json_dict(p if p.is_absolute() else Path(scope_validate.REPO_ROOT) / p) \
        if hasattr(scope_validate, "REPO_ROOT") else _read_json_dict(p)
    rows = [r for k in ("items", "mandatory") for r in plan.get(k) or [] if isinstance(r, (dict, str))]
    return "\n".join(json.dumps(r) if isinstance(r, dict) else r for r in rows if item in json.dumps(r))


def _epic_bound_untagged(items: dict, run: list, bound: list, by_id: dict, em: dict, task_dir,
                         errors: list, warnings: list) -> None:
    """R5: a bound run item needs a non-light case whose `acs:` names an AC present in prd.md or the plan item."""
    hard = task_dir is not None and scope_validate._created_after(Path(task_dir), BOUND_UNTAGGED_SINCE)
    sink = errors if hard else warnings
    prd = ""
    try:
        prd = (Path(task_dir) / "prd.md").read_text(encoding="utf-8")
    except (OSError, ValueError):
        pass
    for item in run:
        v = items.get(item)
        if item not in bound or not (isinstance(v, list) and v and all(isinstance(i, str) and i in by_id for i in v)):
            continue
        text = prd + "\n" + _epic_item_text(item, em)
        tagged, unknown = False, []
        for cid in v:
            c = by_id[cid]
            if _epic_is_light(c) or not isinstance(c, dict) or not isinstance(c.get("acs"), list):
                continue
            for a in c["acs"]:
                if isinstance(a, str) and re.fullmatch(r"AC\d+", a) and re.search(rf"\b{a}\b", text):
                    tagged = True
                elif a:
                    unknown.append(str(a))
        if not tagged:
            extra = f" (unknown AC id {', '.join(unknown)})" if unknown else ""
            sink.append(("bound-untagged", "", f"bound item `{item}` has no non-light case with an existing AC tag{extra}; "
                         "add `acs: [AC<n>]` to a full case of this item"))


def _mode_findings(cases: list, task_dir, errors: list, warnings: list) -> None:
    """`modes:` axis (testset_modes): unknown mode, conflict, unsupported combo. No-op without a `modes:` case."""
    if not any(isinstance(c.get("modes"), list) and c.get("modes") for c in cases):
        return
    try:
        import testset_modes as tm
        catalog = tm.load_catalog()
    except Exception:  # missing module or catalog never breaks lint of other testsets
        return
    known = set((catalog.get("modes") or {}).keys())
    for case in cases:
        cid = str(case.get("id"))
        ok_modes = []
        for combo in tm.case_modes(case):
            bad = [p for p in combo.split("+") if p not in known]
            if bad:
                errors.append(("mode-unknown", cid, f"modes entry `{combo}` names unknown mode(s) {', '.join(bad)}; "
                               f"catalog modes: {', '.join(sorted(known)) or 'none'}"))
            else:
                ok_modes.append(combo)
        if not ok_modes:
            continue
        texts: list[str] = []
        for _k, cmd in _case_cmds(case):
            texts += _driver_texts(cmd, Path(task_dir) if task_dir else None, imports=True)[1:]
        insts, fnd = tm.expand_case(dict(case, modes=ok_modes), catalog, tm.driver_modes(texts))
        for rule, fid, msg in fnd:
            warnings.append((rule, fid, msg))
        for inst in insts:
            for msg in tm.conflicts(inst, catalog):
                errors.append(("mode-conflict", inst["id"], msg))


def _epic_findings(testset: dict, cases: list, by_id: dict, task_dir, errors: list, warnings: list) -> None:
    """Epic child testset vs its frozen `meta.epic_tests` stage scope (R5): errors only, no-op without it."""
    em = _epic_meta(task_dir)
    if em is None:
        return
    items = testset.get("epic_items") if isinstance(testset.get("epic_items"), dict) else {}
    run = [r for r in em.get("run") or [] if isinstance(r, str)]
    defer = {d["item"]: d for d in em.get("defer") or [] if isinstance(d, dict) and isinstance(d.get("item"), str)}
    tiers = [t for t in em.get("tiers") or [] if isinstance(t, str)]
    kinds = _epic_catalog_kinds()
    for item in run:
        v = items.get(item)
        if not (isinstance(v, list) and v and all(isinstance(i, str) and i in by_id for i in v)):
            errors.append(("epic-item-unmapped", "", f"run item `{item}` has no `epic_items` case list of existing case ids"))
            continue
        for cid in v:
            tier = by_id[cid].get("tier") if isinstance(by_id[cid], dict) else None
            if tiers and tier != "prep" and tier not in tiers:
                errors.append(("epic-tier-scope", cid, f"case tier {tier!r} is outside this stage's tiers {tiers} (item `{item}`)"))
    bound = [b for b in em.get("bound") or [] if isinstance(b, str)]
    for item in run:
        v = items.get(item)
        if (item in bound and isinstance(v, list) and v and all(isinstance(i, str) and i in by_id for i in v)
                and all(_epic_is_light(by_id[i]) for i in v)):
            errors.append(("epic-bound-light", "", f"bound item `{item}` maps only light (canary/cheap/scale_of) cases; "
                           "a bound item must run a full case in its owning session"))
    _epic_bound_untagged(items, run, bound, by_id, em, task_dir, errors, warnings)
    for key, v in items.items():
        if isinstance(v, dict) and "deferred_to" in v:
            if not _epic_legal_defer(key, v, em):
                errors.append(("epic-defer-mismatch", "", f"`epic_items.{key}` deferred_to {v.get('deferred_to')!r} is not in "
                               "the frozen `meta.epic_tests.defer` or the item is a run item"))
            light = v.get("light")
            frozen = defer.get(key, {}).get("light")
            if isinstance(light, list):
                _epic_light_ids(key, light, by_id, errors)
            elif frozen == "run":
                errors.append(("epic-light-rung", "", f"`epic_items.{key}`: frozen defer says light: run but `light` is "
                               f"{light!r}, not a case list"))
    for key, d in defer.items():
        if d.get("light") != "run":
            continue
        v = items.get(key)
        # a dict carrying `deferred_to` is judged by the loop above (one error per item)
        if isinstance(v, dict) and "deferred_to" in v:
            continue
        if not (isinstance(v, dict) and isinstance(v.get("light"), list)):
            errors.append(("epic-light-rung", "", f"frozen defer `{key}` says light: run but `epic_items.{key}` is "
                           "absent or has no `light` case list"))
        else:
            _epic_light_ids(key, v["light"], by_id, errors)
    mandatory = testset.get("mandatory") if isinstance(testset.get("mandatory"), dict) else {}
    for key in dict.fromkeys(run + list(defer) + [k for k in items if isinstance(k, str)]):
        slot = _epic_slot(key, kinds)
        if slot is None:
            continue
        if slot[0] == "guard":
            v = (mandatory.get("guards") or {}).get(key) if isinstance(mandatory.get("guards"), dict) else None
        elif slot[0] == "feature":
            v = (mandatory.get("features") or {}).get(slot[1]) if isinstance(mandatory.get("features"), dict) else None
        else:
            v = mandatory.get(slot[0])
        if _waiver_reason(v)[0]:
            errors.append(("epic-waive-forbidden", "", f"mandatory item `{key}` is waived/not_included in the testset; "
                           "an epic may defer a mandatory case, never waive it"))


def _guard_findings(testset: dict, types: set, cases_by_id: dict, task_dir: Path | None,
                    errors: list, warnings: list, skip: frozenset = frozenset()) -> None:
    """R11: guard applicability for ONE testset from catalog tags (type, include caps, arch).
    Error only for a task created after GUARDS_SINCE, else a warning."""
    td = Path(task_dir) if task_dir is not None else None
    tj = _read_json_dict(td / "task.json") if td is not None else {}
    hard = td is not None and scope_validate._created_after(td, GUARDS_SINCE)
    ctx = _guard_epic_context(td) if td is not None else (None, [], True, False, None)
    ctx_type, caps, is_first, mark, problem = ctx
    long_type = ctx_type or ("model-enable" if "ME" in types else "feature-enable" if "FE" in types else "")
    tgt = testset.get("target") if isinstance(testset.get("target"), dict) else {}
    tg = tgt.get("guard") if isinstance(tgt.get("guard"), dict) else {}
    arch = tg.get("arch") if isinstance(tg.get("arch"), str) else ""
    key = tg.get("registry_key") if isinstance(tg.get("registry_key"), str) else ""
    gate = long_type == "model-enable" or bool(tgt.get("feature_gguf")) or bool(mark)
    if gate and td is not None and not hard:
        # fail closed: a gate-on task whose task.json has no creation date is treated as created after the cutoff
        if not any(isinstance(tj.get(k), str) and tj.get(k) for k in ("createdTs", "createdAt")):
            hard = True
    mandatory = testset.get("mandatory") if isinstance(testset.get("mandatory"), dict) else {}
    mapping = mandatory.get("guards") if isinstance(mandatory.get("guards"), dict) else {}
    try:
        cat = json.loads(Path(acceptance_catalog.CATALOG_PATH).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cat = {}
    cat_by_id = {g["id"]: g for g in (cat.get("guards") or [] if isinstance(cat, dict) else [])
                 if isinstance(g, dict) and isinstance(g.get("id"), str)}
    applicable: dict = {}
    if gate:
        if problem:
            _emit(errors, warnings, hard, "guard-stage-unresolved", "", problem + "; no guard is selected")
        else:
            applicable = {g["id"]: g for g in acceptance_catalog.guards(long_type, caps, arch or None)
                          if is_first or (g.get("applies_to") or {}).get("caps")}
        if not arch or not key:
            _emit(errors, warnings, hard, "guard-target-missing", "",
                  "ME / own-weights task needs `target.guard: {arch, registry_key}` "
                  "(draft: acceptance_catalog.py guards --type <t> --caps <caps> --arch <arch>)")
        plan = td / "plan.md" if td is not None else None
        if plan is not None and plan.is_file():
            kp = _guard_key_point_problem(plan.read_text(encoding="utf-8", errors="replace"))
            if kp:
                _emit(errors, warnings, hard, "guard-key-points-missing", "", kp)
    def _uncovered(case_col: str, gid: str) -> None:
        _emit(errors, warnings, hard, "guard-uncovered", case_col, f"mandatory.guards.{gid} names no case in this testset")

    for gid, v in mapping.items():
        if gid not in cat_by_id:
            _emit(errors, warnings, hard, "guard-unknown-id", "", f"mandatory.guards.{gid} is not a guard id in the acceptance catalog")
        elif gate and gid not in applicable:
            _emit(errors, warnings, hard, "guard-unknown-id", "",
                  f"mandatory.guards.{gid} is not applicable for type {long_type}, this stage's capabilities and arch {arch or '-'}")
        elif not gate:
            if ("guard", gid) in skip:
                continue
            ok = (isinstance(v, str) and v in cases_by_id) or (isinstance(v, dict) and "not_applicable" in v)
            if not ok:
                _uncovered(v if isinstance(v, str) else "", gid)
    docs = _guard_task_docs(td) if td is not None and gate else ""
    for gid, g in applicable.items():
        if ("guard", gid) in skip:
            continue
        v = mapping.get(gid)
        if v is None:
            _emit(errors, warnings, hard, "guard-uncovered", "", f"applicable guard `{gid}` has no mandatory.guards mapping")
            continue
        if isinstance(v, dict) and "not_applicable" in v:
            if not _reason_ok(v.get("not_applicable")):
                _emit(errors, warnings, hard, "guard-na-reason", "", f"mandatory.guards.{gid} not_applicable needs a reason of >= 15 characters")
            quote = v.get("user_quote")
            if isinstance(quote, str) and quote.strip() and docs and _norm_quote(quote) not in _norm_quote(docs):
                _emit(errors, warnings, hard, "guard-na-reason", "", f"mandatory.guards.{gid} user_quote is not verbatim in prd.md / scope/request.md")
            if (g.get("applies_to") or {}).get("caps"):
                _emit(errors, warnings, hard, "guard-na-reason", "",
                      f"mandatory.guards.{gid} is capability-bound and its capability is include: not_applicable is not allowed")
            continue
        case = cases_by_id.get(v) if isinstance(v, str) else None
        if case is None:
            _uncovered(v if isinstance(v, str) else "", gid)
            continue
        run = case.get("run")
        cmd = str(run.get("cmd", "")) if isinstance(run, dict) else str(run or "")
        missing = [f for f in _guard_test_filters(str(g.get("ult", ""))) if f not in cmd]
        if missing:
            _emit(errors, warnings, hard, "guard-uncovered", v, f"guard `{gid}`: run.cmd lacks the guard test filter {missing}")
        pp = _guard_pattern_problem(case, str(g.get("marker", "")), key, arch)
        if pp:
            _emit(errors, warnings, hard, "guard-uncovered", v, f"guard `{gid}`: {pp}")


def _acceptance_findings(testset: dict, task_types: list, cases: list, by_id: dict, task_dir: Path | None,
                         errors: list, warnings: list) -> None:
    """Level/acceptance rules (tiered acceptance R5). FE/ME/PO only (change_class and value_source rules
    are not task-type gated); an error only for a task created after GUARDS_SINCE, else a warning."""
    types = set(t for t in task_types if isinstance(t, str))
    hard = task_dir is not None and scope_validate._created_after(task_dir, GUARDS_SINCE)
    mandatory = testset.get("mandatory") if isinstance(testset.get("mandatory"), dict) else {}
    skip = _epic_slot_skips(testset, task_dir)
    _guard_findings(testset, types, by_id, task_dir, errors, warnings, skip)
    if types & {"FE", "ME", "PO"}:
        feats = mandatory.get("features")
        feats = feats if isinstance(feats, dict) else {}
        for fid in LEVEL1_FEATURES:
            if ("feature", fid) in skip:
                continue
            v = feats.get(fid)
            if isinstance(v, dict) and "not_applicable" in v:
                if not _reason_ok(v.get("not_applicable")):
                    _emit(errors, warnings, hard, "level1-na-noreason", "",
                          f"mandatory.features.{fid} not_applicable needs a reason of >= 15 characters")
                continue
            ids = [v] if isinstance(v, str) else (v if isinstance(v, list) else [])
            if not ids or not all(isinstance(i, str) and i in by_id for i in ids):
                _emit(errors, warnings, hard, "level1-feature-uncovered", "",
                      f"Level-1 feature `{fid}` has no case in mandatory.features (case ids that exist, "
                      "or {not_applicable: \"<reason>\"})")
        perf_ok = any(_is_perf_case(c) for c in cases if isinstance(c, dict))
        qual_ok = any(_is_quality_case(c) for c in cases if isinstance(c, dict)) or any(
            (isinstance(v, str) and v in by_id)
            or (isinstance(v, list) and v and all(isinstance(i, str) and i in by_id for i in v))
            for v in feats.values())
        for kind, ok, key in (("perf", perf_ok, "perf_sweep"), ("quality", qual_ok, "quality")):
            if ok or (key,) in skip:
                continue
            is_w, reason, quote = _waiver_reason(mandatory.get(key))
            problem = None
            if not is_w:
                problem = "no case and no waiver"
            elif not _reason_ok(reason):
                problem = "waiver reason shorter than 15 characters"
            elif types & {"FE", "PO"}:
                if not isinstance(quote, str) or not quote.strip():
                    problem = "FE/PO waiver needs a user_quote"
                elif task_dir is not None:
                    docs = ""
                    for rel in ("prd.md", "scope/request.md"):
                        f = Path(task_dir) / rel
                        if f.is_file():
                            docs += f.read_text(encoding="utf-8", errors="replace") + "\n"
                    if docs and _norm_quote(quote) not in _norm_quote(docs):
                        problem = "user_quote is not verbatim in prd.md / scope/request.md"
            if problem:
                _emit(errors, warnings, hard, "acceptance-perf-quality-missing", "",
                      f"{kind}: {problem} (mandatory.{key}: a {kind} case, or {{not_included: <reason>}})")
    for c in cases:
        if not isinstance(c, dict) or c.get("new") is not True:
            continue
        cid = c.get("id") if isinstance(c.get("id"), str) else ""
        vs = c.get("value_source")
        if vs == "first-run" and "no threshold set" not in str(c.get("pass", "")):
            errors.append(("value-source-first-run", cid, "value_source first-run: `pass` must say `no threshold set`"))
        if vs is None and _is_perf_case(c):
            warnings.append(("value-source-missing", cid, "new perf case has no value_source "
                             "(user|baseline|reference|first-run)"))
    cc = testset.get("change_class")
    if cc == "algorithm" and not any(isinstance(c, dict) and c.get("design") for c in cases):
        errors.append(("algorithm-no-design-case", "", "change_class: algorithm needs >= 1 case with `design: <doc>#<anchor>`"))


_SPEC_MODE_RE = re.compile(r"(?<![A-Za-z0-9])(dflash2|mtp|spec|speculative)(?![A-Za-z0-9])", re.I)
_SUPPORT_LINE_RE = re.compile(r"[\w./-]+\.md[:#]L?\d+")
_DRIVER_ENV_RE = re.compile(
    r"""(?:os\.environ(?:\.get)?\s*[\[(]|os\.getenv\s*\(|environ\.get\s*\()\s*["'](LAIATH_[A-Z0-9_]+)["']""")


def _ra_section_text(task_dir: Path | None) -> str:
    """Text of plan.md from the `## Runtime assumptions` heading to the next H2 ("" when absent)."""
    if task_dir is None:
        return ""
    try:
        text = (Path(task_dir) / "plan.md").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    m = re.search(r"^##[ \t]+(?:\d+(?:\.\d+)*\.?[ \t]+)?Runtime assumptions[ \t]*$", text, re.M | re.I)
    if not m:
        return ""
    rest = text[m.end():]
    n = re.search(r"^##[ \t]+\S", rest, re.M)
    return rest[:n.start()] if n else rest


def _spec_and_env_findings(cases: list[dict], task_dir: Path | None, warnings: list[tuple[str, str, str]]) -> None:
    """Warning-level rules `spec-mode-no-support` and `driver-env-unset` (narrow by design)."""
    ra_text = _ra_section_text(task_dir)
    for c in cases:
        cid = c.get("id", "")
        cmds = [cmd for _, cmd in _case_cmds(c)]
        selects = " ".join([str(c.get("name") or "")] + cmds)
        if _SPEC_MODE_RE.search(selects):
            support = " ".join(str(c.get(k) or "") for k in ("support", "note", "notes"))
            if not _SUPPORT_LINE_RE.search(support):
                warnings.append(("spec-mode-no-support", cid, RULES["spec-mode-no-support"]))
        if task_dir is None or not cmds:
            continue
        seen: set[str] = set()
        for cmd in cmds:
            files: list[Path] = []
            _driver_texts(cmd, task_dir, files)
            tdir = Path(task_dir).resolve()
            for f in files:  # only the case's own task-dir drivers; shared repo scripts read their own env
                if not f.is_relative_to(tdir):
                    continue
                for var in _DRIVER_ENV_RE.findall(f.read_text(encoding="utf-8", errors="replace")):
                    if var in seen:
                        continue
                    seen.add(var)
                    if not any(var in k for k in cmds) and var not in ra_text:
                        warnings.append(("driver-env-unset", cid, f"driver reads {var}: " + RULES["driver-env-unset"]))


def lint_testset(testset: object, crates_root: Path | None = None, task_dir: Path | None = None) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    """Return `(errors, warnings)`, each a list of `(rule_id, case_id, msg)`.

    `testset` is normally the already-parsed validation-testset.yaml dict,
    but a YAML file can parse to any top-level type (a list, a scalar, or
    `None` for an empty file). A non-mapping root is reported as a single
    G4 finding instead of raising `AttributeError` on the first `.get()`
    call below (`validation_status.py` build/summary/run all rely on this
    to stay crash-free)."""
    if not isinstance(testset, dict):
        return [("G4", "", f"testset root must be a mapping (got {type(testset).__name__})")], []

    errors: list[tuple[str, str, str]] = []
    warnings: list[tuple[str, str, str]] = []

    schema = testset.get("schema") or "validation-testset/v1"
    is_v2 = schema == "validation-testset/v2"
    task_types = testset.get("task_type")
    if task_types is not None and not isinstance(task_types, list):
        errors.append(("G4", "", f"`task_type` is not a list (got {type(task_types).__name__})"))
        task_types = []
    task_types = task_types or []
    strict = is_v2 and any(t in ("FE", "ME") for t in task_types)

    raw_cases = testset.get("cases")
    if raw_cases is not None and not isinstance(raw_cases, list):
        errors.append(("G4", "", f"`cases` is not a list (got {type(raw_cases).__name__})"))
        raw_cases = []
    cases: list[dict] = []
    for idx, c in enumerate(raw_cases or []):
        if not isinstance(c, dict):
            errors.append(("G4", f"cases[{idx}]", f"case entry is not a mapping (got {type(c).__name__})"))
            continue
        cid_raw = c.get("id")
        if cid_raw is not None and not _hashable(cid_raw):
            errors.append(("G4", f"cases[{idx}]", f"id is not hashable (got {type(cid_raw).__name__})"))
            continue
        cases.append(c)
    by_id = {c["id"]: c for c in cases if c.get("id") and _hashable(c.get("id"))}

    if not is_v2:
        warnings.append(("W1", "", RULES["W1"]))

    # --- G1/G2/G3: graph rules over `after`/`scale_of` (all schemas) --------
    for c in cases:
        cid = c.get("id", "")
        after_val = c.get("after")
        if after_val is not None and not isinstance(after_val, list):
            errors.append(("G4", cid, f"`after` is not a list (got {type(after_val).__name__})"))
            after_val = []
        for ref in after_val or []:
            if not _hashable(ref) or ref not in by_id:
                errors.append(("G1", cid, f"`after: {ref}` is not a case in this testset"))
        scale_of = c.get("scale_of")
        if scale_of is not None and (not _hashable(scale_of) or scale_of not in by_id):
            errors.append(("G1", cid, f"`scale_of: {scale_of}` is not a case in this testset"))

    for cid in by_id:
        _closure, cycle = _after_closure(cid, by_id)
        if cycle:
            errors.append(("G2", cid, "`after` chain reachable from this case contains a cycle"))

    for c in cases:
        cid = c.get("id", "")
        if not is_tier0(c):
            continue
        closure, _cycle = _after_closure(cid, by_id)
        full_refs = [r for r in closure if not is_tier0(by_id.get(r, {})) and not is_prep(by_id.get(r, {}))]
        if full_refs:
            errors.append((
                "G3", cid,
                f"tier0 case's `after` closure includes tier1/tier2 case(s) {full_refs} "
                "(deadlocks with tier0-red)",
            ))

    # --- prep-wp / prep-after: tier prep cases (plan.md §6.4) ------------------
    for c in cases:
        if not is_prep(c):
            continue
        cid = c.get("id", "")
        wp = c.get("wp")
        if isinstance(wp, str):
            wp_ok = bool(wp.strip())
        elif isinstance(wp, list):
            wp_ok = any(isinstance(w, str) and w.strip() for w in wp)
        else:
            wp_ok = False
        if not wp_ok:
            errors.append(("prep-wp", cid, RULES["prep-wp"]))
        closure, _cycle = _after_closure(cid, by_id)
        non_prep = sorted(str(r) for r in closure if r in by_id and not is_prep(by_id[r]))
        if non_prep:
            errors.append(("prep-after", cid, f"prep case's `after` closure includes non-prep case(s) {non_prep}"))

    # --- B4: smoke per-case limit ---------------------------------------
    smoke_block = testset.get("smoke")
    if smoke_block is not None and not isinstance(smoke_block, dict):
        errors.append(("G4", "", f"`smoke` is not a mapping (got {type(smoke_block).__name__})"))
        smoke_block = None
    smoke_block = smoke_block or {}

    # Validate every case's est_min once (bad values default to 0 and are
    # reported here so B4 below never do arithmetic on a non-numeric type).
    est_min_of: dict[str, float] = {}
    for c in cases:
        cid = c.get("id", "")
        est_min = c.get("est_min")
        if est_min is not None and not _is_num(est_min):
            errors.append(("G4", cid, f"est_min is not numeric (got {est_min!r})"))
            est_min_of[cid] = 0
        else:
            est_min_of[cid] = est_min or 0

    # --- R9: testset case-count budget --------------------------------------
    tb = testset.get("budget")
    if tb is not None or set(t for t in task_types if isinstance(t, str)) & {"FE", "ME", "BF", "PO"}:
        max_cases, reserve_rt = 20, 1
        ok_budget = True
        if tb is not None:
            if not isinstance(tb, dict):
                errors.append(("testset-over-budget", "", f"`budget` is not a mapping (got {type(tb).__name__})"))
                ok_budget = False
            else:
                for fld in ("max_cases", "reserve_rt"):
                    v = tb.get(fld, max_cases if fld == "max_cases" else reserve_rt)
                    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                        errors.append(("testset-over-budget", "", f"budget.{fld} is not a non-negative integer (got {v!r})"))
                        ok_budget = False
                if ok_budget:
                    max_cases = tb.get("max_cases", max_cases)
                    reserve_rt = tb.get("reserve_rt", reserve_rt)
        if ok_budget:
            rt = task_dir is not None and any(task_dir.glob("testset-redteam*.md"))
            limit = max_cases if rt else max_cases - reserve_rt
            if len(cases) > limit:
                sm = sum(est_min_of.get(c.get("id", ""), 0) for c in cases if is_tier0(c))
                fu = sum(est_min_of.get(c.get("id", ""), 0) for c in cases if not is_tier0(c))
                errors.append(("testset-over-budget", "",
                               f"{len(cases)} cases > limit {limit} (max_cases {max_cases}, reserve_rt {reserve_rt}, "
                               f"red-team file present: {'yes' if rt else 'no'}); est_min tier0={sm} tier1+2={fu}; "
                               "extend existing cases (rows/evidence) before adding"))

    # --- lite testset (FL/DL): type, tier0 only, <= 10 cases, time cap, no perf ---
    import task_types as _tt_mod
    _lite_present = [t for t in ("FL", "DL") if t in task_types] if isinstance(task_types, (list, tuple)) else []
    if _lite_present:
        _lite_tok = _lite_present[0]
        if task_types != [_lite_tok]:
            errors.append(("lite-type-mismatch", "", f"`task_type` {task_types!r} is not exactly one lite token"))
        elif task_dir is not None and _tt_mod.task_type(task_dir) not in (_tt_mod.LITE_TOKENS[_lite_tok], "general"):
            errors.append(("lite-type-mismatch", "",
                           f"`{_lite_tok}` needs task type {_tt_mod.LITE_TOKENS[_lite_tok]!r}, task is {_tt_mod.task_type(task_dir)!r} (a `general` task may carry either token)"))
        for c in cases:
            if not isinstance(c, dict):
                continue
            cid = c.get("id", "")
            if not is_tier0(c):
                errors.append(("lite-tier", cid, f"tier {c.get('tier')!r} is not tier0"))
            _pv = c.get("provenance") if isinstance(c.get("provenance"), dict) else {}
            _pid = _pv.get("pid")
            if _pv.get("pool") == "perf-sweep" or (isinstance(_pid, str) and perf_pid(_pid)) or c.get("cost") == "heavy":
                errors.append(("lite-perf", cid, "perf-sweep pool, perf pid or `cost: heavy` case in a lite testset"))
            if _lite_tok == "FL" and task_types == ["FL"]:
                _ne = _lite_not_e2e_msg(c)
                if _ne:
                    errors.append(("lite-not-e2e", cid, _ne))
        if len(cases) > LITE_MAX_CASES:
            errors.append(("lite-cases", "", f"{len(cases)} cases > {LITE_MAX_CASES}"))
        _tc = testset.get("time_cap")
        if not isinstance(_tc, dict):
            errors.append(("lite-time-cap", "", "`time_cap` missing or not a mapping (needs case_min 1..15, total_min 1..30)"))
        else:
            def _okint(v, hi):
                return isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= hi
            _cm, _tm = _tc.get("case_min"), _tc.get("total_min")
            _cm_ok, _tm_ok = _okint(_cm, 15), _okint(_tm, 30)
            if not _cm_ok:
                errors.append(("lite-time-cap", "", f"`time_cap.case_min` is not an int in 1..15 (got {_cm!r})"))
            if not _tm_ok:
                errors.append(("lite-time-cap", "", f"`time_cap.total_min` is not an int in 1..30 (got {_tm!r})"))
            if _cm_ok:
                for c in cases:
                    cid = c.get("id", "") if isinstance(c, dict) else ""
                    if est_min_of.get(cid, 0) > _cm:
                        errors.append(("lite-time-cap", cid, f"est_min {est_min_of.get(cid)} > case_min {_cm}"))
            if _tm_ok:
                _sum = sum(est_min_of.get(c.get("id", ""), 0) for c in cases if isinstance(c, dict))
                if _sum > _tm:
                    errors.append(("lite-time-cap", "", f"sum(est_min) {_sum} > total_min {_tm}"))

    if set(t for t in task_types if isinstance(t, str)) & {"FE", "ME", "BF", "PO"}:
        for c in cases:
            if not isinstance(c, dict):
                continue
            cid = c.get("id", "")
            if _is_ult_case(c):
                errors.append(("ult-in-tier", cid, RULES["ult-in-tier"]))
            elif is_tier0(c) and not _is_gpu_e2e_case(c):
                errors.append(("smoke-not-e2e", cid, RULES["smoke-not-e2e"]
                               + "; a unit or integration case belongs in a WP `## ULT` row: `ult-in-tier` wins over "
                               "`smoke-not-e2e` for a ULT-bucket case, which is reported only as `ult-in-tier`"))
    if is_v2:
        for c in cases:
            if not is_tier0(c):
                continue
            est_min = est_min_of.get(c.get("id", ""), 0)
            if est_min > SMOKE_CASE_MAX_MIN:
                _emit(
                    errors, warnings, strict, "B4", c.get("id", ""),
                    f"tier0 case est_min {est_min} exceeds {SMOKE_CASE_MAX_MIN}",
                )
    for c in cases:
        if "tier" not in c:
            continue
        t = c.get("tier")
        cid = c.get("id", "")
        if not isinstance(t, str) or t not in TIERS + LEGACY_TIERS:
            errors.append(("tier-declared", cid, f"tier {t!r} is not one of {', '.join(TIERS)} (legacy: {', '.join(LEGACY_TIERS)})"))
        elif t == "tier1" and _declared_heavy(c):
            errors.append(("tier-declared", cid, "tier: tier1 case is heavy (perf pid, `cost: heavy`, or est_min >= 20); declare tier2"))
        elif t == "tier2" and not _declared_heavy(c):
            errors.append(("tier-declared", cid, "tier: tier2 case is not heavy (perf pid, `cost: heavy`, or est_min >= 20); declare tier1"))
    _covered_early_by(cases, task_types, task_dir, warnings)

    # --- R21/R22: deterministic opt-in, est_min, latency, whole-suite ---
    for c in cases:
        cid = c.get("id", "")
        perr, psig = _passes_findings(c)
        for m in perr:
            errors.append(("passes-invalid", cid, m))
        run_once = _declared_run_once(c)
        if run_once and c.get("passes") == 2:
            errors.append(("passes-heavy", cid, "heavy case declares passes: 2; a heavy case runs once"))
        if psig and not run_once:
            warnings.append(("passes-signal-single", cid, "1 pass but signal: " + ", ".join(psig)))
        if "deterministic" in c:
            warnings.append(("deterministic-deprecated", cid,
                             "`deterministic` is a no-op; remove it and use `passes: 2` + `passes_reason` where repeats are needed"))
    if is_v2 and testset.get("pass_policy") != "explicit":
        legacy = [str(c.get("id", "")) for c in cases if is_tier0(c) and c.get("deterministic") is not True
                  and "passes" not in c]
        if legacy:
            warnings.append(("passes-legacy-testset", "",
                             "no `pass_policy: explicit`; now 1 pass (was 2): " + ", ".join(legacy)))
    if is_v2:
        r22_sink = errors if (task_dir is not None and any(task_dir.glob("testset-redteam*.md"))) else warnings
        neigh = (testset.get("mandatory") or {}).get("neighbours") if isinstance(testset.get("mandatory"), dict) else None
        neigh_ids = set(neigh.get("cases") or []) if isinstance(neigh, dict) and isinstance(neigh.get("cases"), list) else set()
        for c in cases:
            cid = c.get("id", "")
            est = est_min_of.get(cid, 0)
            if est <= 0:
                r22_sink.append(("case-without-est", cid, "no numeric `est_min` > 0 (minutes of wall per run)"))
                continue
            lr = c.get("latency_reason")
            lr_ok = (isinstance(lr, str) and len(lr.strip()) >= 15 and bool(
                re.search(r"\bR\d+[a-z]?\b|spec §|doc:|#\d+", lr)))
            if est > (10 if c.get("machine") == "gpu" else 2) and not lr_ok:
                r22_sink.append(("case-latency-unjustified", cid,
                                 f"est_min {est} needs a `latency_reason:` (>= 15 chars) naming an R id, `spec §`, `doc:` or #issue"))
            if est >= 1 and lr is None and cid not in neigh_ids and any(_whole_collection(oc) for _k, oc in _case_cmds(c)):
                warnings.append(("whole-suite-run", cid,
                                 "runs the whole collection; select the suites that map to its ACs or move it to neighbours"))

    # --- P1: local new:true case needs a work-package mapping ----------------
    if is_v2:
        for c in cases:
            if c.get("new") is not True or _is_gpu_e2e_case(c):
                continue
            wp = c.get("wp")
            if isinstance(wp, str):
                ok = bool(wp.strip())
            elif isinstance(wp, list):
                ok = any(isinstance(w, str) and w.strip() for w in wp)
            elif wp is None:
                ok = False
            else:
                errors.append(("G4", c.get("id", ""), f"`wp` is not a string or list (got {type(wp).__name__})"))
                continue
            if not ok:
                _emit(errors, warnings, strict, "P1", c.get("id", ""), RULES["P1"])

    # --- S1-S8: server-block arithmetic consistency -------------------------
    for c in cases:
        server = c.get("server")
        if not server:
            continue
        cid = c.get("id", "")
        if not isinstance(server, dict):
            errors.append(("G4", cid, f"server is not a mapping (got {type(server).__name__})"))
            continue

        argv = server.get("argv")
        if argv is not None and not isinstance(argv, list):
            errors.append(("G4", cid, f"server.argv is not a list (got {type(argv).__name__})"))
            argv = []
        argv = argv or []

        # head_only_flags: flags of server.argv that the base role starts without (`run --at-base`, HG-009).
        hof = server.get("head_only_flags")
        if hof is not None:
            declared_flags = set(_argv_map([t if isinstance(t, str) else str(t) for t in argv])[0])
            if not isinstance(hof, list) or not all(isinstance(f, str) for f in hof):
                errors.append(("G4", cid, f"server.head_only_flags is not a list of strings (got {hof!r})"))
            elif missing := [f for f in hof if f not in declared_flags]:
                errors.append(("G4", cid, f"server.head_only_flags names flag(s) absent from server.argv: {missing}"))

        env = server.get("env")
        if env is not None and not isinstance(env, dict):
            errors.append(("G4", cid, f"server.env is not a mapping (got {type(env).__name__})"))
            env = {}
        env = env or {}

        formula = server.get("formula")
        if formula is not None and not isinstance(formula, dict):
            errors.append(("G4", cid, f"server.formula is not a mapping (got {type(formula).__name__})"))
            formula = {}
        formula = formula or {}

        # Reads a formula value as a number; reports (once per key) and
        # returns None if the key is present but not numeric, same as if
        # the key were absent -- callers already skip the arithmetic checks
        # below when a required value is missing.
        _reported_formula_keys: set[str] = set()

        def fnum(key: str) -> float | None:
            if key not in formula:
                return None
            v = formula[key]
            if not _is_num(v):
                if key not in _reported_formula_keys:
                    errors.append(("G4", cid, f"server.formula.{key} is not numeric (got {v!r})"))
                    _reported_formula_keys.add(key)
                return None
            return v

        argv_map, dups = _argv_map(argv)
        if dups:
            errors.append(("S1", cid, f"duplicate flag(s) in server.argv: {dups}"))

        page_size, max_ctx, pool_blocks = fnum("page_size"), fnum("max_ctx"), fnum("pool_blocks")
        if page_size is not None and max_ctx is not None and pool_blocks is not None:
            if pool_blocks * page_size < max_ctx:
                errors.append((
                    "S2", cid,
                    f"pool_blocks*page_size={pool_blocks}*{page_size} < max_ctx={max_ctx}",
                ))

        for flag, key in (
            ("--max-ctx", "max_ctx"), ("--pool-blocks", "pool_blocks"),
            ("--max-concurrent", "max_concurrent"),
        ):
            if flag in argv_map and formula.get(key) is not None:
                av = argv_map[flag]
                if av is not None and av != "*" and str(av) != str(formula[key]):
                    errors.append((
                        "S3", cid, f"argv {flag}={av!r} disagrees with server.formula.{key}={formula[key]!r}",
                    ))
        if "LAIATH_POOL_BLOCKS" in env and formula.get("pool_blocks") is not None:
            ev = env["LAIATH_POOL_BLOCKS"]
            if str(ev) != str(formula["pool_blocks"]):
                errors.append((
                    "S3", cid,
                    f"env LAIATH_POOL_BLOCKS={ev!r} disagrees with server.formula.pool_blocks={formula['pool_blocks']!r}",
                ))

        live_reserve_blocks = fnum("live_reserve_blocks")
        if live_reserve_blocks is not None and pool_blocks is not None:
            if pool_blocks - live_reserve_blocks <= 0:
                errors.append((
                    "S4", cid,
                    f"pool_blocks-live_reserve_blocks={pool_blocks}-{live_reserve_blocks} <= 0",
                ))

        gdn_snapshot_slots = fnum("gdn_snapshot_slots")
        gdn_reserved_live = fnum("gdn_reserved_live")
        if gdn_snapshot_slots is not None and gdn_reserved_live is not None:
            if gdn_snapshot_slots - gdn_reserved_live < 1:
                errors.append((
                    "S5", cid,
                    f"gdn_snapshot_slots-gdn_reserved_live={gdn_snapshot_slots}-{gdn_reserved_live} < 1",
                ))

        block_bytes = fnum("block_bytes")
        if "kv_pool_bytes" in formula and pool_blocks is not None and block_bytes is not None:
            expected = pool_blocks * block_bytes
            if formula["kv_pool_bytes"] != expected:
                errors.append((
                    "S6", cid, f"kv_pool_bytes={formula['kv_pool_bytes']} != pool_blocks*block_bytes={expected}",
                ))

        pin_budgets = formula.get("pin_budgets")
        if pin_budgets is not None and not isinstance(pin_budgets, list):
            errors.append((
                "G4", cid, f"server.formula.pin_budgets is not a list (got {type(pin_budgets).__name__})",
            ))
            pin_budgets = []
        for pb in pin_budgets or []:
            if not isinstance(pb, dict):
                errors.append((
                    "G4", cid, f"server.formula.pin_budgets entry is not a mapping (got {type(pb).__name__})",
                ))
                continue
            pb_bytes, pb_must_cover = pb.get("bytes"), pb.get("must_cover_bytes")
            bad_type = False
            for label, v in (("bytes", pb_bytes), ("must_cover_bytes", pb_must_cover)):
                if v is not None and not _is_num(v):
                    errors.append((
                        "G4", cid, f"pin_budgets[{pb.get('name', '?')}].{label} is not numeric (got {v!r})",
                    ))
                    bad_type = True
            if not bad_type and pb_bytes is not None and pb_must_cover is not None and pb_bytes < pb_must_cover:
                errors.append((
                    "S7", cid,
                    f"pin_budgets[{pb.get('name', '?')}].bytes={pb_bytes} < must_cover_bytes={pb_must_cover}",
                ))

        if is_v2:
            missing = [k for k in ("page_size", "max_ctx", "pool_blocks") if k not in formula]
            if missing:
                errors.append(("S8", cid, f"server.formula missing required key(s): {missing}"))

    # --- R1/R2/R3/R4/R5: API ladder rules ------------------------------------
    for c in cases:
        cid = c.get("id", "")
        rung = c.get("rung")
        if rung is not None and (not _hashable(rung) or rung not in _RUNG_ENUM):
            errors.append(("R1", cid, f"rung {rung!r} is not one of {'|'.join(_RUNG_ORDER)}"))
        if strict and _is_gpu_e2e_case(c) and (rung is None or c.get("server") is None):
            errors.append(("R1", cid, "GPU-E2E-bucket case missing rung and/or server (strict)"))

    if strict:
        has_gpu_e2e = any(_is_gpu_e2e_case(c) for c in cases)
        has_canary = any(c.get("rung") == "canary" for c in cases)
        if has_gpu_e2e and not has_canary:
            errors.append(("R2", "", "testset has GPU E2E cases but no rung: canary case"))

    if is_v2:
        # R3's required rung is the next-LOWER rung actually PRESENT anywhere
        # in the testset, not the literal next rung in `_RUNG_ORDER` -- a
        # ladder that skips a rung entirely (e.g. no `cheap` case at all)
        # must not be forced to reference a rung that doesn't exist. If no
        # rung below is present anywhere, fall back to `canary` (the
        # legacy/literal-bottom requirement).
        present_rungs = {
            c2.get("rung") for c2 in cases
            if _hashable(c2.get("rung")) and c2.get("rung") in _RUNG_ENUM
        }
        for c in cases:
            rung = c.get("rung")
            if not _hashable(rung) or rung not in _RUNG_ENUM or rung == "canary":
                continue
            idx = _RUNG_ORDER.index(rung)
            lower = next(
                (r for r in reversed(_RUNG_ORDER[:idx]) if r in present_rungs),
                _RUNG_ORDER[0],
            )
            closure, _cycle = _after_closure(c.get("id", ""), by_id)
            if not any(by_id.get(ref, {}).get("rung") == lower for ref in closure):
                errors.append((
                    "R3", c.get("id", ""),
                    f"rung:{rung} case's `after` closure lacks a rung:{lower} case",
                ))

    for c in cases:
        if c.get("rung") == "full" and is_tier0(c):
            _emit(errors, warnings, strict, "R4", c.get("id", ""), "rung: full case has tier: tier0")

    if strict:
        for c in cases:
            if c.get("rung") != "full":
                continue
            cid = c.get("id", "")
            has_scaled = any(
                c2.get("rung") == "scaled" and c2.get("scale_of") == cid for c2 in cases
            )
            if not has_scaled:
                errors.append(("R5", cid, "rung: full case has no rung: scaled case naming it via scale_of"))

    # --- W2: server case should assert a formula-derived metric -------------
    if is_v2:
        for c in cases:
            if c.get("server") is not None:
                cid = c.get("id", "")
                evs = c.get("evidence_required")
                if evs is not None and not isinstance(evs, list):
                    errors.append((
                        "G4", cid, f"evidence_required is not a list (got {type(evs).__name__})",
                    ))
                    evs = []
                evs = evs or []
                if not any(isinstance(ev, dict) and "expect" in ev for ev in evs):
                    warnings.append(("W2", cid, RULES["W2"]))

    # --- R5a/R5b: gpu-bare-python, cargo-evidence-feature-gated --------------
    root = Path(crates_root or os.environ.get("LAIATH_LINT_CRATES_ROOT")
                or Path(__file__).resolve().parents[2] / "laiath" / "crates")
    for c in cases:
        for kp, pcmd in _case_cmds(c):
            if _pipe_without_pipefail(pcmd):
                errors.append(("pipe-no-pipefail", c.get("id", ""),
                               f"{kp} pipes without `set -o pipefail` first; prefix the cmd with `set -o pipefail; `"))
            if _host_helper_misplaced(pcmd):
                errors.append(("machine-facts", c.get("id", ""),
                               f"{kp} has `host-helper ` other than at the start (after optional `export ...; ` "
                               "statements): no exec path parses it there (exit 127)"))
    # C-CUT: findings of the design-time lints are errors for a task created after DESIGN_LINTS_SINCE, else warnings
    # (named design_sink: `sink` is rebound later in this function by the R22 phase sink)
    design_sink = errors if (task_dir is None or scope_validate.created_after_design_lints(task_dir)) else warnings
    if task_dir is not None and (Path(task_dir) / "wp").is_dir():
        wp_dir = Path(task_dir) / "wp"
        for c in cases:
            wp_val = c.get("wp")
            for w in (wp_val if isinstance(wp_val, list) else [wp_val]):
                if not isinstance(w, str) or not w.strip():
                    continue
                w = w.strip()
                try:
                    brief = (wp_dir / f"{w}.md").read_text(encoding="utf-8", errors="replace")
                except OSError:
                    design_sink.append(("wp-id-unknown", c.get("id", ""), f"`wp:` id {w}: no brief wp/{w}.md"))
                    continue
                if re.search(r"SPLIT\s*->", brief):
                    design_sink.append(("wp-id-unknown", c.get("id", ""), f"`wp:` id {w}: split parent; name its children"))
    if task_dir is not None:
        import task_types as _tt_sess
        _path_mode = _path_entries(task_dir) is not None
        _stage_perf = not _path_mode and _tt_sess.session_of(task_dir) == "perf"
        if _path_mode:
            import task_types as _tt_path
            _path_case_findings(cases, task_dir, errors)
        if _stage_perf or _path_mode:
            for c in cases:
                if not _stage_perf and not any(s[1] == "perf" for s in _tt_path.case_session(c)):
                    continue
                _pv = c.get("provenance")
                _why = ""
                if isinstance(_pv, dict) and _pv.get("pool") == "perf-sweep":
                    _why = "a `pool: perf-sweep` case"
                else:
                    for _p, _cmd in _case_cmds(c):
                        if isinstance(_cmd, str) and any(
                                PERF_RUNNER_TOKEN in t for t in _driver_texts(_cmd, Path(task_dir))):
                            _why = f"`{PERF_RUNNER_TOKEN}` in a case command or task-local driver"
                            break
                if _why:
                    errors.append((
                        "perf-session-base-runner", c.get("id", ""),
                        f"{_why} in an epic perf session (meta.session: perf): the perf-vs-base runner needs a base commit "
                        "(PERF_BASE_MISSING); a perf session runs no base-commit run, use a roofline case printing "
                        "`PERF_RATIO roofline.<id>`"))
    for c in cases:
        cid = c.get("id", "")
        run = c.get("run")
        cmd = run.get("cmd") if isinstance(run, dict) else None
        if not isinstance(cmd, str):
            continue
        if (c.get("machine") == "gpu" or _is_gpu_e2e_case(c)) and _bare_python_in_cmd(cmd):
            errors.append(("gpu-bare-python", cid,
                           "run.cmd uses bare `python` on a GPU case; the GPU box only has `python3`"))
        pv = c.get("provenance")
        if isinstance(pv, dict) and pv.get("pool") == "perf-sweep" and PERF_RUNNER_TOKEN not in cmd:
            design_sink.append((
                "perf-sweep-runner", cid,
                f"`pool: perf-sweep` case run.cmd does not run `{PERF_RUNNER_TOKEN}`; perf-sweep cases go through the "
                "shared perf-vs-base runner (base/head, offline build, server launch) instead of a task-written driver"))
        if c.get("new") is True and "cargo test" in cmd and isinstance(c.get("evidence_required"), list):
            pats = [ev.get("pattern") if isinstance(ev, dict) else ev for ev in c["evidence_required"]]
            per_test = [n for p in pats for n in evidence_test_names(p)]
            if per_test:
                (design_sink if cargo_split_prone(cmd) else warnings).append((
                    "cargo-evidence-per-test", cid,
                    f"evidence pattern(s) for `{', '.join(per_test)}` use the per-test `<name> \\.\\.\\. ok` form (libtest can "
                    "split that line); name the tests in the cmd (`-- <names> --exact`) and match ONE "
                    "`test result: ok\\. N passed; 0 failed` with N = the number of names"))
            exact = cargo_exact_names(cmd)
            counts = [int(m.group(1)) for p in pats if isinstance(p, str) for m in [_TEST_RESULT_N_RE.search(p)] if m]
            if exact and cmd.count("cargo test") == 1 and counts and (len(counts) > 1 or counts[0] != len(exact)):
                design_sink.append((
                    "cargo-evidence-per-test", cid,
                    f"`-- ... --exact` names {len(exact)} test(s) but `test result: ok\\. N passed` evidence gives "
                    f"{'+'.join(map(str, counts))}; use ONE pattern with N = {len(exact)}"))
        if root.is_dir():
            gated, missing = _cargo_evidence_findings(c, root)
            for msg in gated:
                errors.append(("cargo-evidence-feature-gated", cid, msg))
            for n in missing if c.get("new") is not True else []:
                warnings.append(("evidence-test-not-found", cid, f"evidence test `{n}` not found in crate sources"))

    kill_seen: set[Path] = set()
    timeout_seen: set[Path] = set()
    wp_created = _wp_created_paths(task_dir)
    for c in cases:
        cid = c.get("id", "")
        if c.get("probe") == "skip":
            reason = c.get("probe_reason")
            if not (isinstance(reason, str) and len(reason.strip()) >= 15):
                errors.append(("probe-skip-reason", cid, "`probe: skip` needs `probe_reason` of at least 15 chars"))
        run = c.get("run")
        cmd = run.get("cmd") if isinstance(run, dict) else None
        if c.get("new") is True and any(_whole_package(oc) for _k, oc in _case_cmds(c)):
            warnings.append(("regression-per-test", cid,
                             "cmd runs a whole package (cargo test / ctest / pytest without names) and checks only the exit code; "
                             "run it through `python -m per_test_run run --kind <cargo|pytest|ctest> -- <cmd>` (PYTHONPATH=.laiath/scripts) "
                             "so a regression is judged per test"))
        if task_dir is not None and c.get("new") is True and isinstance(cmd, str):
            _lint_driver_kill(cid, cmd, task_dir, warnings, kill_seen)
            _lint_driver_timeout_line(cid, cmd, task_dir, warnings, timeout_seen)
        if isinstance(cmd, str):
            _lint_expect_and_argv(c, cmd, task_dir, errors)
        if c.get("new") is True and c.get("machine") == "gpu" and isinstance(cmd, str):
            _lint_new_gpu_case(c, cmd, task_dir, errors, warnings)
        if c.get("machine") == "gpu" and isinstance(cmd, str) and root.is_dir():
            for msg in _bin_feature_findings(chr(10).join(_driver_texts(cmd, task_dir)), root):
                errors.append(("bin-feature-gate", cid, msg))
        _lint_driver_carry(c, cid, errors)
        if task_dir is not None and isinstance(cmd, str):
            _lint_driver_key(c, cid, task_dir, errors, warnings)
            for msg in _cmd_path_findings(cmd, task_dir, _task_repo(task_dir), wp_created):
                design_sink.append(("drivers-missing-file", cid, msg))
        scripts = re.findall(r"scenarios/([\w.\-]+\.(?:py|sh))\b", cmd) if isinstance(cmd, str) else []
        if c.get("new") is True and c.get("machine") != "local" and scripts:
            local_cmds = [oc for o in cases if o.get("machine") == "local" for _k, oc in _case_cmds(o)]
            if not any("replay" in oc and cid in oc for oc in local_cmds):
                if c.get("replay") == "skip":
                    if not _reason_ok(c.get("replay_reason")):
                        errors.append(("driver-without-replay-case", cid,
                                       "`replay: skip` needs a `replay_reason` of at least 15 chars (reason missing or too short)"))
                else:
                    errors.append(("driver-without-replay-case", cid,
                                   "cmd names a scenarios/ driver but no `machine: local` case cmd contains "
                                   f"`replay` and `{cid}`; add a replay case so the driver is checked against its recorded log, "
                                   "or set `replay: skip` with `replay_reason`"))
            for s in dict.fromkeys(scripts):
                s_re = re.compile(rf"(?<![\w.\-]){re.escape(s)}(?![\w.\-])")
                if any(s_re.search(oc) and "--selftest" in oc for oc in local_cmds):
                    texts = _driver_texts(f"scenarios/{s}", task_dir)[1:]
                    body = "\n".join(texts) if texts else None
                    if body is not None and _HTTP_CLIENT_RE.search(body) and not _STUB_RE.search(body):
                        errors.append(("driver-without-selftest", cid,
                                       f"{s}: the selftest must run the driver's request path against a local stub server (http.server)"))
                elif c.get("selftest") == "skip":
                    if not _reason_ok(c.get("selftest_reason")):
                        errors.append(("driver-without-selftest", cid,
                                       f"{s}: `selftest: skip` needs a `selftest_reason` of at least 15 chars (reason missing or too short)"))
                else:
                    errors.append(("driver-without-selftest", cid,
                                   f"cmd names scenarios/{s} but no `machine: local` case runs it with `--selftest`; "
                                   "add a selftest case or set `selftest: skip` with `selftest_reason`"))
        pid = (c.get("provenance") or {}).get("pid") if isinstance(c.get("provenance"), dict) else None
        if isinstance(pid, str):
            if perf_pid(pid) and is_tier0(c):
                warnings.append(("perf-in-smoke", cid, "suite/perf case is tier: tier0; perf sweeps belong in tier2"))
        if not _pid_slug_known(pid):
            known = ", ".join(sorted(_CLASSIFIED_PID_SLUGS) + ["bfcl/<category>"])
            errors.append(("pid-slug-unknown", cid,
                           f"provenance.pid '{pid}' classifies as unclassified (blocks gate_ready); known slugs: {known}"))
        for kp, qcmd in _case_cmds(c):
            for flag_text, eff in _pytest_driver_verbosity(qcmd):
                if eff < 1:
                    errors.append(("pytest-q-cancels-driver-v", cid,
                                   f"{kp}: pytest {flag_text} leaves verbosity {eff} after per_test_run adds -v only when none is present "
                                   "(per_test_run.py:122-123); no per-test line is parsed (total=0); drop -q"))

    # --- R9b: required_by / landing / text cap (FE/ME/BF/PO) ----------------
    if set(t for t in task_types if isinstance(t, str)) & {"FE", "ME", "BF", "PO"}:
        sink = errors if (task_dir is not None and any(task_dir.glob("testset-redteam*.md"))) else warnings
        nl_ids = [o.get("id") for o in cases if o.get("machine") != "local" and isinstance(o.get("id"), str)]
        nl_scripts = {s for o in cases if o.get("machine") != "local"
                      for _k, oc in _case_cmds(o)
                      for s in re.findall(r"scenarios/([\w.\-]+\.(?:py|sh))\b", oc)}
        prd_text = ""
        have_docs = False
        if task_dir is not None:
            for fn in ("prd.md", "plan.md") + (("path-prd.md",) if (task_dir / "path-handoff.json").is_file() else ()):
                f = task_dir / fn
                if f.is_file():
                    have_docs = True
                    prd_text += f.read_text(encoding="utf-8", errors="replace") + "\n"

        def _doc_ref_bad(ref: str, tdir: Path | None) -> str | None:
            path, sep, anchor = ref.partition("#")
            anchor = anchor.strip()
            if not sep or not anchor:
                return f"`doc:{ref}` has no `#<anchor>`"
            if (not path or path.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", path)
                    or ".." in re.split(r"[\/]", path) or not path.endswith(".md")):
                return f"`doc:{ref}` path must be relative, without `..`, and end in .md"
            repo = _task_repo(tdir)
            roots = ([tdir] if tdir is not None else []) + [repo]
            f = next((r / path for r in roots if (r / path).is_file()), None)
            if f is None:
                return f"`doc:{ref}`: file `{path}` does not exist"
            f = f.resolve()
            allowed = [(repo / "docs").resolve()] + ([tdir.resolve()] if tdir is not None else [])
            if not any(f == a or a in f.parents for a in allowed):
                return f"`doc:{ref}`: `{path}` is outside the task dir and docs/"
            pat = re.compile(rf"(?<![\w-]){re.escape(anchor)}(?![\w-])")
            for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
                if re.match(r"^#{1,6}\s", line) and pat.search(line):
                    return None
            return f"`doc:{ref}`: anchor `{anchor}` is not in a heading of `{path}`"

        def _item_bad(it: object) -> str | None:
            if not isinstance(it, str) or not it.strip():
                return f"{it!r} is not a non-empty string"
            it = it.strip()
            if it.startswith("doc:"):
                return _doc_ref_bad(it[4:], task_dir)
            if it.startswith("RT-"):
                return f"`{it}` is a red-team id, not an AC/spec reason"
            if re.match(r"^spec §\d+[a-z]?\b", it):
                return None
            if have_docs and not re.search(rf"(?<![\w-]){re.escape(it)}(?![\w-])", prd_text):
                return f"`{it}` is not named in prd.md/plan.md and is not `spec §n` or `doc:<path>#<anchor>`"
            return None

        def _x3(c: dict) -> bool:
            if c.get("machine") != "local":
                return False
            for _k, oc in _case_cmds(c):
                if "--selftest" in oc and any(
                        re.search(rf"(?<![\w.\-]){re.escape(s)}(?![\w.\-])", oc) for s in nl_scripts):
                    return True
                if "replay" in oc and any(re.search(rf"(?<!\w){re.escape(i)}(?!\w)", oc) for i in nl_ids):
                    return True
            return False

        def _perf_key(c: dict) -> str | None:
            pv = c.get("provenance")
            if not isinstance(pv, dict) or pv.get("pool") != "perf-sweep" or not isinstance(pv.get("pid"), str):
                return None
            pid = pv["pid"]
            i = pid.find("]")
            return pid[:i + 1] if i >= 0 else pid.split("@")[0]

        seen_keys: set[str] = set()
        for c in cases:
            cid = c.get("id", "")
            key = _perf_key(c)
            perf_repeat = key is not None and key in seen_keys
            if key is not None:
                seen_keys.add(key)
            canary = c.get("rung") == "canary"
            x3 = _x3(c)
            if canary is False and x3 is False and (c.get("new") is True or perf_repeat):
                rb = c.get("required_by")
                items = rb if isinstance(rb, list) else ([rb] if rb is not None else [])
                if not items:
                    sink.append(("case-without-required-by", cid, "missing `required_by:` (a PRD/plan R id, `spec §n`, or `doc:<path>#<anchor>`)"))
                else:
                    bad = next((m for m in map(_item_bad, items) if m), None)
                    if bad:
                        sink.append(("case-without-required-by", cid, f"invalid `required_by`: {bad}"))
            if c.get("new") is True and not canary and not x3:
                la, en = c.get("lands_at"), c.get("enroll")
                msg = None
                if la is None:
                    msg = "missing `lands_at:` (repo path under laiath/crates/<c>/tests|src or workloads/, or `none` + `landing_reason`)"
                elif la == "none":
                    if not _reason_ok(c.get("landing_reason")):
                        msg = "`lands_at: none` needs a `landing_reason` of at least 15 chars"
                    elif _CI_GAP_RE.search(c.get("landing_reason")):
                        msg = "`lands_at: none` reason describes a CI gap; land the file and use `enroll: todo-nightly` + `todo:`"
                elif (not isinstance(la, str) or la.startswith(("/", ".laiath/", ".claude/"))
                      or re.match(r"^[A-Za-z]:", la) or ".." in re.split(r"[\\/]", la)
                      or not (((la.startswith("laiath/crates/")) and ("/tests/" in la or "/src/" in la))
                              or la.startswith("workloads/"))):
                    msg = f"`lands_at: {la}` is not a tracked repo path under laiath/crates/<c>/tests|src or workloads/"
                elif en not in ("ci", "nightly", "todo-nightly"):
                    msg = f"`enroll` must be `ci`, `nightly` or `todo-nightly` when `lands_at` is a path (got {en!r})"
                elif en == "todo-nightly":
                    if not _reason_ok(c.get("todo")):
                        msg = "`enroll: todo-nightly` needs a `todo:` of at least 15 chars (which CI/nightly job must run it)"
                elif la.startswith("laiath/crates/"):
                    feat = re.compile(r"(?<!\S)(?:--features|--all-features|-F|--tests?|--bins?|--examples?)(?=[\s=]|$)")
                    if la.startswith("laiath/crates/laiath-kernels/tests/"):
                        pass
                    elif "/src/" in la and en == "ci" and not any(feat.search(oc) for _k, oc in _case_cmds(c)):
                        pass
                    else:
                        msg = (f"`lands_at: {la}` (enroll {en}): the CI quality-test suite does not run it (it runs `cargo test -p <c> --lib`, "
                               "featureless; only laiath-kernels integration tests run with sycl, kernel-ult). "
                               "Land it as a featureless lib test, a laiath-kernels integration test, a `workloads/` e2e test, "
                               "or keep the path with `enroll: todo-nightly` + `todo:` (listed in the PR-description nightly TODO, not a gate finding).")
                if msg:
                    sink.append(("new-case-without-landing", cid, msg))
            ev = c.get("evidence_required")
            if isinstance(ev, list) and (len(ev) > 16 or any(
                    isinstance(e, dict) and isinstance(e.get("why"), str) and re.search(r"RT-\d", e["why"]) for e in ev)):
                warnings.append(("case-text-verbose", cid,
                                 "more than 16 evidence_required items or a `why` naming an RT id; keep `why` to one clause"))

    # gate-record / skip-unobservable (C-OBS): every case `gate:` record against its run.cmd
    for c in cases:
        if "gate" in c:
            run = c.get("run")
            for rule, msg in gate_record_problems(c.get("gate"), run.get("cmd") if isinstance(run, dict) else None):
                errors.append((rule, str(c.get("id", "")), msg))

    # GGUF analysis: new tasks follow the pre-scope trigger (or ME / feature_gguf); older tasks ME / feature_gguf
    tgt = testset.get("target")
    if task_dir is not None:
        me_or_feature = "ME" in task_types or (isinstance(tgt, dict) and bool(tgt.get("feature_gguf")))
        post = scope_validate.created_after_gguf_stage(task_dir)
        staged = post and scope_validate.gguf_task(task_dir)
        if (staged or me_or_feature) if post else me_or_feature:
            for m in scope_validate.gguf_analysis_findings(task_dir):
                if not staged:
                    m += "; scope did not mark this task: GGUF-ANALYSIS spawn, then re-run scope"
                errors.append(("gguf-analysis", "", m))

    # scope.json fidelity (any task with scope/scope.json) + design-alignment invariant tags (FE/ME/BF/PO)
    errors.extend(_requires_findings(cases))
    if task_dir is not None:
        td = Path(task_dir)
        plan_f = td / "plan.md"
        plan_txt = plan_f.read_text(encoding="utf-8", errors="replace") if plan_f.is_file() else None
        errors.extend(_scope_json_findings(td, scope_validate.load_scope(td) if scope_validate.scope_path(td).is_file() else None,
                                           plan_txt, by_id, set(t for t in task_types if isinstance(t, str))))
        errors.extend(_machine_facts_findings(td, plan_txt, cases))
        errors.extend(_gate_fact_findings(td, cases))
        errors.extend(_ult_gate_findings(td))
        design_sink.extend(_ult_cmd_findings(td))
    if task_dir is not None and set(t for t in task_types if isinstance(t, str)) & {"FE", "ME", "BF", "PO"}:
        da_f = Path(task_dir) / "design-alignment.md"
        if da_f.is_file():
            rows = _da_rows(da_f.read_text(encoding="utf-8", errors="replace"))
            tagged = [(i, ln) for i, ln in rows if "[invariant]" in ln]
            if not tagged:
                warnings.append(("da-invariant-missing", "", "design-alignment.md has no row tagged `[invariant]`"))
            for i, ln in tagged:
                ok = False
                for cid, c in by_id.items():
                    if isinstance(cid, str) and re.search(r"(?<![\w-])" + re.escape(cid) + r"(?![\w-])", ln):
                        cmds = [cmd for _, cmd in _case_cmds(c)]
                        if any("scenarios/" in cmd for cmd in cmds):
                            continue
                        # A device-dependent repo test (`--features sycl`) must be `machine: gpu` (§2a D4), so a
                        # `machine: gpu` `cargo test` is a product test too; a gpu case without `cargo test` is not.
                        if c.get("machine") == "local" or (
                                c.get("machine") == "gpu" and any(re.search(r"\bcargo\s+test\b", cmd) for cmd in cmds)):
                            ok = True
                if not ok:
                    errors.append(("da-invariant-test", "", f"{i} is tagged `[invariant]` but cites no existing product-test case "
                                   "(`machine: local`, or `machine: gpu` running `cargo test`; not a `scenarios/` driver)"))

    _spec_and_env_findings(cases, task_dir, warnings)
    _acceptance_findings(testset, task_types, cases, by_id, task_dir, errors, warnings)
    _epic_findings(testset, cases, by_id, task_dir, errors, warnings)
    _mode_findings(cases, task_dir, errors, warnings)

    # deps-catch-all (R5): every case shares one directory glob (or the bare default) as its whole deps
    if len(cases) >= 2:
        keys = set()
        for c in cases:
            d = c.get("deps")
            if not d:
                keys.add(None)
            elif isinstance(d, list) and len(d) == 1 and isinstance(d[0], str) and re.fullmatch(r"[^*?\[]*/\*\*?", d[0].strip()):
                keys.add(d[0].strip())
            else:
                keys.add(object())
        if len(keys) == 1:
            k = next(iter(keys))
            if k is None or isinstance(k, str):
                shared = testset.get("deps")
                if k is None and isinstance(shared, list) and shared and all(isinstance(s, str) for s in shared):
                    k = ", ".join(shared)
                msg = (f"all {len(cases)} cases have deps `{k or 'default'}`: any edit under it stales every case"
                       " | exit: give each case its own deps: (the files its run reads)")
                # With 2+ GPU cases a catch-all re-runs the expensive cases on every edit: error, not warning.
                gpu_cases = sum(1 for c in cases if c.get("machine") == "gpu")
                (errors if gpu_cases >= 2 else warnings).append(("deps-catch-all", "", msg))

    return errors, warnings


# ---------------------------------------------------------------------------
# Testset-integrity guard: weakening_findings (contract C-INT, plan.md §2.3)
# ---------------------------------------------------------------------------
# Duplicate of validation_status.py `_ENV_SET_BY_TOOL` (:3165); keep in sync (no import: see module docstring).
_ENV_SET_BY_TOOL = {"LAIATH_TEST_GPU", "LAIATH_CASE_CMD", "LAIATH_TASK_DIR", "LAIATH_SYNC_COMMIT", "LAIATH_SYNC_TREE", "LAIATH_VALIDATION_BASE", "LAIATH_VALIDATION_ROLE"}
_COSMETIC_KEYS = {"title", "est_min", "prompt_source", "wp", "provenance.anchors"}
_HANDLED_KEYS = {"pass", "tier", "machine", "evidence_required", "passes", "passes_reason", "deterministic"}
_KNOB_RE = re.compile(r"LAIATH_[A-Z0-9_]+=|--[a-z][\w-]*")
_KNOB_SOURCES = ("run.cmd", "run.env", "server.argv", "server.env")
# Driver data-input flags (.claude/commands/laiath/references/validation-testset-c-execution-and-gate.md, "Integrity guard"): {repo-relative driver path: flags it reads as the
# path of a data FILE}. Such a flag is not a knob only where it is an argument of that driver (same `run.cmd` command
# segment, after the driver path token) and its value is a path listed in the case's `deps` (so an edit of the file
# re-keys the case). The same flag before the driver, on another command, or with a value outside `deps` stays a knob.
# Closed list: add a row only for a flag whose driver reads nothing but an input file from it (never a selection,
# skip, engine or threshold flag). Keep in sync with the doc table.
DRIVER_INPUT_FLAGS: dict[str, tuple[str, ...]] = {
    "workloads/modelenable/me_tierb.py": ("--expected-divergences",),
    "workloads/modelenable/me_2b.py": ("--bc-ids",),
    "tools/tok-conformance/compare.py": ("--expected-divergences",),
    ".laiath/tasks/12-25-muse-glimmer-b70-enable-s1-quality/scenarios/mg_replay.py": ("--replay", "--manifest"),
}
_CMD_SEG_RE = re.compile(r"\n|&&|\|\||[;|]")


def _flat(d: dict, prefix: str = "", depth: int = 0) -> dict:
    """Flatten nested dicts to dotted keys, at most two levels deep (e.g. `server.argv`)."""
    out: dict = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and depth < 1:
            out.update(_flat(v, key + ".", depth + 1))
        else:
            out[key] = v
    return out


def _knob_text(v: object) -> str:
    if isinstance(v, dict):
        return " ".join(f"{k}={x}" for k, x in v.items())
    if isinstance(v, (list, tuple)):
        return " ".join(str(x) for x in v)
    return "" if v is None else str(v)


def _driver_input_exempt(seg: str, m: re.Match, deps: set[str]) -> bool:
    """True when the `--flag` match `m` in command segment `seg` is a DRIVER_INPUT_FLAGS flag of a driver whose path
    token precedes it in `seg`, and its value is a path listed in `deps`."""
    tok = m.group(0)
    for drv, flags in DRIVER_INPUT_FLAGS.items():
        if tok not in flags:
            continue
        d = re.search(r"""(?<![^\s'"])(?:\./)?""" + re.escape(drv) + r"""(?![^\s'"])""", seg)
        if d is None or d.end() > m.start():
            continue
        v = re.match(r"""(?:=|[ \t]+)['"]?([^\s'"]+)""", seg[m.end():])
        if v is not None and v.group(1).removeprefix("./") in deps:
            return True
    return False


def _knobs(flat: dict) -> set[str]:
    toks: set[str] = set()
    deps = {str(d).removeprefix("./") for d in flat.get("deps") or [] if isinstance(d, str)}
    for src in _KNOB_SOURCES:
        text = _knob_text(flat.get(src))
        if src != "run.cmd":
            toks.update(_KNOB_RE.findall(text))
            continue
        for seg in _CMD_SEG_RE.split(text):
            toks.update(m.group(0) for m in _KNOB_RE.finditer(seg) if not _driver_input_exempt(seg, m, deps))
    return {t for t in toks if t.rstrip("=") not in _ENV_SET_BY_TOOL}


def _expect_loosened(b: object, a: object) -> bool:
    if not b:
        return False  # nothing was asserted before; adding one only tightens
    if not a:
        return True
    if not isinstance(b, dict) or not isinstance(a, dict):
        return a != b
    if a.get("value") != b.get("value"):
        return True
    try:
        return float(a.get("tol_pct") or 0) > float(b.get("tol_pct") or 0)
    except (TypeError, ValueError):
        return a.get("tol_pct") != b.get("tol_pct")


def _ev_by_pattern(case: dict) -> dict:
    return {e["pattern"]: e for e in reversed(case.get("evidence_required") or [])
            if isinstance(e, dict) and "pattern" in e}


def weakening_findings(before: dict, after: dict | None) -> list[tuple[str, str]]:
    """(class, detail) findings where `after` weakens or re-scopes `before`. Pure; `after=None` = case removed."""
    cid = str(before.get("id", ""))
    if after is None:
        return [("case-removed", cid)]
    out: list[tuple[str, str]] = []
    bf, af = _flat(before), _flat(after)

    bev, aev = _ev_by_pattern(before), _ev_by_pattern(after)
    for pat, be in bev.items():
        ae = aev.get(pat)
        if ae is None:
            out.append(("evidence-removed", pat))
            continue
        if _expect_loosened(be.get("expect"), ae.get("expect")):
            out.append(("expect-loosened", pat))
        for k in sorted((set(be) | set(ae)) - {"pattern", "why", "expect"}):
            if be.get(k) != ae.get(k):
                out.append((f"field-changed:evidence_required[].{k}", pat))

    if bf.get("pass") != af.get("pass"):
        out.append(("pass-changed", ""))
    if is_tier0(bf) and not is_tier0(af):
        out.append(("tier-demoted", f"{bf.get('tier')} -> {af.get('tier')}"))
    if bf.get("machine") != af.get("machine"):
        out.append(("machine-changed", f"{bf.get('machine')} -> {af.get('machine')}"))
    if declared_passes(after) < declared_passes(before):
        out.append(("passes-lowered", f"{declared_passes(before)} -> {declared_passes(after)}"))
    for tok in sorted(_knobs(af) - _knobs(bf)):
        out.append(("knob-added", tok))
    for k in sorted((set(bf) | set(af)) - _COSMETIC_KEYS - _HANDLED_KEYS):
        if bf.get(k) != af.get(k):
            out.append((f"field-changed:{k}", ""))
    return out
