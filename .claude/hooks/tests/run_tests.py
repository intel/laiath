#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Parallel + selective test runner for `.claude/hooks/tests/`.

Each test file is executed in its OWN subprocess, so files are schedulable
onto a thread pool without any shared-process-state risk. A file's `kind` in
MANIFEST picks the command: `unittest`/`script` files run as
`python3 <file>.py`, `pytest` files as `python3 -m pytest <file>` (needs
pytest importable, or a `.venv/`). Children get a scrubbed environment
(`LAIATH_HOOK_*` overrides dropped, no bytecode writes) and share one
hashed snapshot of `.claude/hooks/` (see `_hooksnapshot.py`). Stdlib only.

Quick commands
--------------
    python3 .claude/hooks/tests/run_tests.py # full run
    python3 .claude/hooks/tests/run_tests.py --hook protected-path-gate.py
    python3 .claude/hooks/tests/run_tests.py --since main
    python3 .claude/hooks/tests/run_tests.py --changed # unmapped .laiath/scripts files are listed; --strict-unmapped = full run
    python3 .claude/hooks/tests/run_tests.py --file core_gates/test_core_gates.py
    python3 .claude/hooks/tests/run_tests.py --file <file> --test <Class>::<test> # one test of one file (repeatable)
    python3 .claude/hooks/tests/run_tests.py --file <file> --k <expr> # one file, tests matching a -k expression
    python3 .claude/hooks/tests/run_tests.py --list # dry run
    python3 .claude/hooks/tests/run_tests.py --ignore plan_gates/test_x.py # drop one file (repeatable)
    python3 .claude/hooks/tests/run_tests.py --pytest # serial, needs pytest

`--test`/`--k` need exactly one `--file` and are refused with `--hook`/`--changed`/`--since`/`--pytest`. A node is
`<Class>::<test>` (a leading `<file>.py::` is accepted); the file still runs in its own subprocess with the usual
snapshot, TMPDIR and environment, and the subtests of a selected test run with it. A selection that matches no
test fails (exit 1). Not supported for `script`-kind files.

No external dependencies -- stdlib only. If the system `python3` has no
pytest, pytest-kind files and `--pytest` use the repo's `.venv/` interpreter.
"""

from __future__ import annotations

import argparse
import difflib
import glob
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
LIVE_HOOKS_DIR = os.path.join(REPO_ROOT, ".claude", "hooks")
DEFAULT_TIMEOUT = 300

# A hook-test snapshot taken mid-way through a multi-step edit
# can capture a half-finished state and report a fake failure, even though
# the SECOND (drift-check) snapshot was *also* taken before the edit
# finished -- so no drift is detected either. Before trusting a no-drift
# failure as genuine, wait for the source tree to go fully quiet for
# SETTLE_QUIET_S seconds (capped at SETTLE_MAX_WAIT_S total wait) and
# re-snapshot -- see `_settle_after_failure`. No env var: tests patch these
# module attributes directly.
SETTLE_QUIET_S = 30
SETTLE_MAX_WAIT_S = 120

if HERE not in sys.path:
    sys.path.insert(0, HERE)
import _hooksnapshot  # noqa: E402

_LIVE_SCRIPTS = os.path.join(REPO_ROOT, ".laiath", "scripts")
if _LIVE_SCRIPTS not in sys.path:
    sys.path.append(_LIVE_SCRIPTS)    # appended: no script there may shadow a module this runner imports
import laiath_tmp  # noqa: E402  (unified temp root `<checkout>/.laiath/tmp/run/`)

# =============================================================================
# MANIFEST -- single source of truth for discovery, selective-run mapping, the
# README timing table, and the meta/test_runner_manifest.py drift guard.
#
# Keys are paths relative to this file's directory (`.claude/hooks/tests/`).
# `covers`: repo-relative hook/script source paths this file exercises.
# `est_s`: measured standalone wall time (seconds), kept current by hand --
# the meta-test only checks the MANIFEST is complete/consistent, not that
# `est_s` is fresh; `run_tests.py` itself warns when a run drifts >1.5x past
# its `est_s`, which is the practical staleness signal. An `est_s` never exceeds
# the file's budget ceiling (`FILE_BUDGET_S`, or its `BUDGET_EXCEPTIONS` ceiling):
# a file measured above it in a loaded full run carries the ceiling.
# =============================================================================
# HOOK-CHANGE-TRIAGE 2026-12-09 manifest-rule-card-imports: covers of claim hook tests lacked _rule_card.py and _valid_pause.py that claim hooks import; failure was "covers of a claim hook test miss imported modules (48)"; verdict: TEST-WRONG; evidence: test_claim_b2_s4_s5_fixes.py test_r4_h_3; action: covers extended, no entry removed.
# HOOK-CHANGE-TRIAGE 2026-12-21 task-isolation WP1-WP8: every test covering a claim-*.py hook now also covers _task_pointer.py (claim-step-gate imports it); verdict: TEST-WRONG
MANIFEST = {
    "audit_loop/smoke_audit_loop_enforcer.py": {
        "kind": "script",
        "covers": (".claude/hooks/audit-loop-enforcer.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_entry_capture.py"), "est_s": 1},
    "audit_loop/smoke_stop_audit_enforcer.py": {
        "kind": "script",
        "covers": (".claude/hooks/stop-audit-enforcer.py",), "est_s": 1},
    "core_gates/test_task_pointer_isolation.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/session-start.py",
                   ".claude/hooks/_option_pipeline.py", ".claude/hooks/_claim_step.py"), "est_s": 3},
    "core_gates/test_claim_gate_session_bind.py": {
        "covers": (".claude/hooks/_claim_ledger.py", ".laiath/scripts/claim_funnel.py"), "est_s": 3},
    "core_gates/test_state_rekey.py": {
        "covers": (".claude/hooks/audit-loop-enforcer.py", ".claude/hooks/ralph-loop.py"),
        "est_s": 3},
    "core_gates/test_core_gates.py": {
        "covers": (".claude/hooks/test-suite-gate.py",
                   ".claude/hooks/inject-subagent-context.py",
                   ".claude/hooks/kernel-validation-gate.py", ".claude/hooks/_agent_types.py"),
        "est_s": 1},
    "core_gates/test_hook_stdin_utf8.py": {
        "covers": (".claude/hooks/audit-loop-enforcer.py", ".claude/hooks/bash-background-guard.py",
                   ".claude/hooks/check-doc-tier.py", ".claude/hooks/check-gate-enforcer.py",
                   ".claude/hooks/headless-goal-guard.py", ".claude/hooks/hook-compile-check.py",
                   ".claude/hooks/implement-dispatch-gate.py", ".claude/hooks/inject-guidelines-context.py",
                   ".claude/hooks/inject-subagent-context.py", ".claude/hooks/inject-subtasks-ledger.py",
                   ".claude/hooks/inject-validation-status.py", ".claude/hooks/inject-workflow-context.py",
                   ".claude/hooks/kernel-routing-gate.py", ".claude/hooks/kernel-validation-gate.py",
                   ".claude/hooks/phase-audit-enforcer.py", ".claude/hooks/post-code-review-reminder.py",
                   ".claude/hooks/post-merge-followup-check.py", ".claude/hooks/post-step-done-audit-reminder.py",
                   ".claude/hooks/post-submodule-sync.py", ".claude/hooks/post-task-done-audit-reminder.py",
                   ".claude/hooks/post-test-marker-reminder.py", ".claude/hooks/post-testset-lint.py",
                   ".claude/hooks/pre-push-harness-check.py", ".claude/hooks/ralph-loop.py",
                   ".claude/hooks/session-start.py", ".claude/hooks/stop-audit-enforcer.py",
                   ".claude/hooks/test-suite-gate.py"),
        "est_s": 3},
    "core_gates/test_gap_file_write_gate.py": {
        "covers": (".claude/hooks/gap-file-write-gate.py",), "est_s": 1},
    "core_gates/test_worktree_claudemd_excludes.py": {
        "covers": (".claude/settings.json",), "est_s": 1},
    "core_gates/test_permissions_allow_and_no_resume.py": {
        "covers": (".claude/settings.json",), "est_s": 1},
    "core_gates/test_rule_card.py": {
        "covers": (".claude/hooks/_rule_card.json", ".claude/hooks/_rule_card.py",
                   ".laiath/scripts/gen_claim_text.py", "AGENTS.md"), "est_s": 1},
    "core_gates/test_rule_card_hook.py": {
        "covers": (".claude/hooks/rule-card.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_rule_card.json",
                   ".claude/settings.json"), "est_s": 8},
    "core_gates/test_secret_literal_gate.py": {
        "covers": (".claude/hooks/secret-literal-gate.py",), "est_s": 1},
    "core_gates/test_subtask_ledger_doc.py": {
        "covers": (".claude/hooks/subtask-autoclose.py",), "est_s": 1},
    # HOOK-CHANGE-TRIAGE 2026-12-09 MANIFEST row added for test_blank_stdin_noop.py; failure was "none (new coverage)"; verdict: ADDED.
    "core_gates/test_blank_stdin_noop.py": {
        "covers": (".claude/settings.json", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_hook_errors.py"), "est_s": 40},
    # HOOK-CHANGE-TRIAGE 2026-12-22 MANIFEST row added for test_injected_text_lint.py; failure was "none (new coverage)"; verdict: ADDED.
    "core_gates/test_injected_text_lint.py": {
        "covers": (".claude/hooks/inject-subagent-context.py", ".claude/hooks/inject-workflow-context.py",
                   ".claude/hooks/audit-loop-enforcer.py", ".claude/hooks/post-task-done-audit-reminder.py",
                   ".claude/hooks/claim-seat-isolation.py", ".laiath/scripts/context_load.py",
                   # HOOK-CHANGE-TRIAGE 2026-12-24 covers lacked the modules claim-seat-isolation.py imports (test_claim_b2_s4_s5_fixes R4-H-3 checks it); verdict: TEST-WRONG (manifest incomplete); action: modules listed, no assertion changed.
                   ".claude/hooks/_claim_cite.py",
                   ".claude/hooks/_claim_fold.py",
                   ".claude/hooks/_claim_gate.py",
                   ".claude/hooks/_claim_ledger.py",
                   ".claude/hooks/_claim_pass_gate.py",
                   ".claude/hooks/_claim_record.py",
                   ".claude/hooks/_claim_register.py",
                   ".claude/hooks/_claim_render.py",
                   ".claude/hooks/_claim_schema.py",
                   ".claude/hooks/_claim_stdin.py",
                   ".claude/hooks/_claim_step.py",
                   ".claude/hooks/_handback.py",
                   ".claude/hooks/_hook_errors.py",
                   ".claude/hooks/_rule_card.py",
                   ".claude/hooks/_safe_io.py",
                   ".claude/hooks/_sidechain.py",
                   ".claude/hooks/_task_pointer.py"), "est_s": 3},
    "core_gates/test_silent_pass.py": {
        "covers": (".claude/hooks/post-test-marker-reminder.py",
                   ".claude/hooks/post-code-review-reminder.py",
                   ".claude/hooks/check-doc-tier.py",
                   ".claude/hooks/pre-push-harness-check.py",
                   ".claude/hooks/test-suite-gate.py"), "est_s": 6},
    "core_gates/test_message_audit.py": {
        "covers": (".claude/hooks/_hook_errors.py", ".claude/hooks/bash-background-guard.py",
                   ".claude/hooks/_valid_pause.py", ".claude/hooks/subagent-live-gate.py",
                   ".claude/hooks/_claim_author.py"), "est_s": 3},
    "core_gates/test_gate_text_copy_audit.py": {
        "covers": (".claude/hooks/_hook_errors.py", ".claude/hooks/_valid_pause.py",
                   ".claude/hooks/subagent-live-gate.py", ".claude/hooks/bash-background-guard.py",
                   ".claude/hooks/_claim_author.py"), "est_s": 6},
    "core_gates/test_rule_sentence_sync.py": {
        "covers": (".claude/hooks/_rule_card.json", ".claude/hooks/_option_pipeline_conduct.json"), "est_s": 3},
    "core_gates/test_hook_change_provenance.py": {
        "covers": (), "est_s": 3},
    # HOOK-CHANGE-TRIAGE 2026-12-28 new reach test needs a MANIFEST key; failure was "changed files not covered by any MANIFEST entry"; verdict: ADDED.
    "core_gates/test_failure_attribution_reach.py": {
        "covers": ("docs/harness/failure-attribution.md", ".claude/agents/debug.md", ".claude/agents/check.md",
                   ".claude/hooks/_option_pipeline.py", ".laiath/scripts/gap_record.py"), "est_s": 2},
    # HOOK-CHANGE-TRIAGE 2026-12-22 new total-budget test needs a MANIFEST key; failure was "changed files not covered by any MANIFEST entry"; verdict: ADDED.
    "core_gates/test_injection_budget.py": {
        "covers": (".claude/hooks/injection-budget.json", ".claude/settings.json",
                   ".claude/hooks/session-start.py", ".claude/hooks/inject-workflow-context.py",
                   ".claude/hooks/inject-workflow-digest.py", ".claude/hooks/option-pipeline-conduct.py",
                   ".claude/hooks/rule-card.py", "CLAUDE.md", "AGENTS.md"), "est_s": 30},
    "core_gates/test_session_start_size.py": {
        "covers": (".claude/hooks/session-start.py",
                   ".claude/hooks/inject-workflow-context.py",
                   ".claude/hooks/inject-workflow-digest.py",
                   ".claude/hooks/inject-guidelines-context.py",
                   ".claude/hooks/inject-subtasks-ledger.py",
                   ".claude/hooks/inject-subagent-context.py", ".claude/hooks/_agent_types.py"), "est_s": 15},
    # HOOK-CHANGE-TRIAGE 2026-12-22 new digest hook, hints and reachability tests need MANIFEST keys; failure was "changed files not covered by any MANIFEST entry"; verdict: ADDED.
    "core_gates/test_workflow_digest_hook.py": {
        "covers": (".claude/hooks/inject-workflow-digest.py", ".claude/hooks/_sidechain.py",
                   ".laiath/workflow-digest.md"), "est_s": 8},
    "core_gates/test_task_isolation_hints.py": {
        "covers": (".laiath/scripts/task_cmds.py", ".laiath/scripts/task.py"), "est_s": 15},
    "core_gates/test_workflow_reachability.py": {
        "covers": (".laiath/workflow-digest.md", ".laiath/workflow.md", ".laiath/context-types.json",
                   ".laiath/scripts/context_load.py", ".claude/hooks/inject-workflow-digest.py",
                   ".claude/hooks/inject-workflow-context.py", ".claude/hooks/session-start.py",
                   "CLAUDE.md", "AGENTS.md", ".claude/commands/laiath/rules-reminder.md"), "est_s": 25},
    "core_gates/test_inject_task_learnings.py": {
        "covers": (".claude/hooks/inject-task-learnings.py",
                   ".claude/hooks/session-start.py"), "est_s": 12},
    "core_gates/test_session_start_sidechain_compact.py": {
        "covers": (".claude/hooks/_sidechain.py",
                   ".claude/hooks/session-start.py",
                   ".claude/hooks/inject-workflow-context.py",
                   ".claude/hooks/inject-guidelines-context.py",
                   ".claude/hooks/inject-validation-status.py",
                   ".claude/hooks/inject-subtasks-ledger.py",
                   ".claude/hooks/option-pipeline-conduct.py"), "est_s": 5},
    "core_gates/test_context_injection_limits.py": {
        "covers": (".laiath/scripts/context_size_guard.py",
                   ".claude/hooks/check-doc-tier.py"), "est_s": 6},
    "core_gates/test_followup_tooling_hooks.py": {
        "covers": (".claude/hooks/plan-explore-budget.py",
                   ".claude/hooks/session-start.py", ".claude/hooks/_agent_types.py"), "est_s": 1},
    "plan_gates/test_plan_write_gate_scratch.py": {
        "covers": (".claude/hooks/plan-write-gate.py", ".claude/hooks/_agent_types.py"), "est_s": 2},
    "plan_gates/test_plan_write_gate_symlink.py": {
        "covers": (".claude/hooks/plan-write-gate.py", ".claude/hooks/_agent_types.py"), "est_s": 4},
    "plan_gates/test_plan_write_gate_pr_review.py": {
        "covers": (".claude/hooks/plan-write-gate.py", ".claude/hooks/_agent_types.py"), "est_s": 2},
    "plan_gates/test_plan_write_gate_feature_graph.py": {
        "covers": (".claude/hooks/plan-write-gate.py", ".claude/hooks/_agent_types.py"), "est_s": 2},
    "plan_gates/test_plan_brief_budget_step.py": {
        "covers": (".claude/hooks/plan-explore-budget.py", ".claude/agents/plan.md", ".claude/hooks/_agent_types.py"), "est_s": 1},
    "plan_gates/test_plan_explore_budget_gguf_and_exempt.py": {
        "covers": (".claude/hooks/plan-explore-budget.py", ".claude/agents/plan.md",
                   ".claude/agents/research.md", ".claude/hooks/_agent_types.py"), "est_s": 2},
    "option_pipeline/test_option_pipeline_lib.py": {
        "covers": (".claude/hooks/_option_pipeline.py",), "est_s": 1},
    "option_pipeline/test_decision_source.py": {
        "covers": (".claude/hooks/_option_pipeline.py",), "est_s": 1},
    "option_pipeline/test_option_pipeline_route_b.py": {
        "covers": (".laiath/scripts/option_pipeline_audit.py", ".claude/hooks/protected-path-gate.py"), "est_s": 1},
    "option_pipeline/test_n16_out_of_scope.py": {
        "covers": (".claude/hooks/_option_pipeline.py",), "est_s": 1},
    "option_pipeline/test_decide_cli.py": {
        "covers": (".laiath/scripts/decide.py",), "est_s": 1},
    "option_pipeline/test_option_pipeline_phase_f.py": {
        "covers": (".laiath/scripts/decide.py", ".laiath/scripts/option_pipeline_audit.py"), "est_s": 2},
    "option_pipeline/test_auq_no_mint.py": {
        "covers": (".claude/hooks/option-pipeline-auq.py",), "est_s": 1},
    "option_pipeline/test_option_pipeline_gate_k44.py": {
        "covers": (".claude/hooks/protected-path-gate.py",), "est_s": 1},
    "option_pipeline/test_option_pipeline_gate_bash_narrow.py": {
        "covers": (".claude/hooks/protected-path-gate.py",), "est_s": 60},
    "option_pipeline/test_option_pipeline_gate_oracle.py": {
        "covers": (".claude/hooks/protected-path-gate.py",), "est_s": 20},
    "option_pipeline/test_option_pipeline_scan_limits_and_texts.py": {
        "covers": (".claude/hooks/_option_pipeline.py",
                   ".claude/hooks/stop-gate.py",
                   ".claude/hooks/option-pipeline-auq.py",
                   ".claude/hooks/option-pipeline-conduct.py",
                   ".claude/hooks/protected-path-gate.py"), "est_s": 3},
    "option_pipeline/test_option_pipeline_stop_hook.py": {
        "covers": (".claude/hooks/stop-gate.py",
                   ".claude/hooks/_option_pipeline.py", ".claude/hooks/_valid_pause.py"), "est_s": 5},
    "option_pipeline/test_confirmation_wording_s5.py": {
        "covers": (".claude/hooks/stop-gate.py",
                   ".claude/hooks/_option_pipeline.py"), "est_s": 2},
    "option_pipeline/test_hook_detail_file.py": {
        "covers": (".claude/hooks/_option_pipeline.py",), "est_s": 2},
    "option_pipeline/test_hook_message_contract.py": {
        "covers": (".claude/hooks/_option_pipeline.py",), "est_s": 2},
    "option_pipeline/test_denied_ask_prose_s5.py": {
        "covers": (".claude/hooks/stop-gate.py",
                   ".claude/hooks/_option_pipeline.py"), "est_s": 2},
    "option_pipeline/test_midline_choice_s5.py": {
        "covers": (".claude/hooks/stop-gate.py", ".claude/hooks/_option_pipeline.py",
                   ".claude/hooks/_rule_card.json", "AGENTS.md"), "est_s": 3},
    "option_pipeline/test_s5_prose_false_positives.py": {
        "covers": (".claude/hooks/_option_pipeline.py",
                   ".claude/hooks/tests/option_pipeline/test_s5_prose_false_positives.py"), "est_s": 5},
    "option_pipeline/test_s8_status_and_readonly.py": {
        "covers": (".claude/hooks/_option_pipeline.py",
                   ".claude/hooks/tests/option_pipeline/test_s8_status_and_readonly.py"), "est_s": 5},
    "option_pipeline/test_pending_owner_decision_s5.py": {
        "covers": (".claude/hooks/stop-gate.py", ".claude/hooks/_option_pipeline.py",
                   ".claude/hooks/_rule_card.json", "AGENTS.md"), "est_s": 3},
    "option_pipeline/test_held_for_approval_s5.py": {
        "covers": (".claude/hooks/stop-gate.py", ".claude/hooks/_option_pipeline.py",
                   ".claude/hooks/_rule_card.json", "AGENTS.md"), "est_s": 3},
    # HOOK-CHANGE-TRIAGE 2026-12-09 s5-handover-i29: new row for the S5 hand-over phrase and deny head test; verdict: ADDED
    "option_pipeline/test_s5_handover.py": {
        "covers": (".claude/hooks/stop-gate.py", ".claude/hooks/_option_pipeline.py",
                   ".claude/hooks/tests/option_pipeline/test_s5_handover.py"), "est_s": 5},
    "option_pipeline/test_handover_closings.py": {
        "covers": (".claude/hooks/_option_pipeline.py",), "est_s": 3},
    "option_pipeline/test_stop_gate_policy.py": {
        "covers": (".claude/hooks/stop-gate.py", ".claude/hooks/_option_pipeline.py"), "est_s": 10},
    "option_pipeline/test_subagent_return_row.py": {
        "covers": (".claude/hooks/stop-gate.py",), "est_s": 5},
    "option_pipeline/test_b2_intake_and_budget_texts.py": {
        "covers": (".laiath/scripts/model_intake.py", ".claude/hooks/plan-explore-budget.py", ".claude/hooks/_agent_types.py"), "est_s": 3},
    "option_pipeline/test_b2_stop_and_rule_texts.py": {
        "covers": (".claude/hooks/stop-gate.py", ".claude/hooks/_option_pipeline.py",
                   ".claude/hooks/session-start.py", "CLAUDE.md"), "est_s": 6},
    "option_pipeline/test_b5_scan_denies_and_texts.py": {
        "covers": (".claude/hooks/stop-gate.py", ".claude/hooks/_option_pipeline_conduct.json",
                   ".laiath/scripts/gap_record.py"), "est_s": 8},
    "option_pipeline/test_cli_decision_v4.py": {
        "covers": (".claude/hooks/stop-gate.py",
                   ".claude/hooks/_option_pipeline.py",
                   ".laiath/scripts/decide.py"), "est_s": 3},
    "option_pipeline/test_claim_channel_s3b_counts.py": {
        "covers": (".claude/hooks/stop-gate.py",
                   ".claude/hooks/_option_pipeline.py",
                   ".claude/hooks/_claim_ledger.py"), "est_s": 4},
    "option_pipeline/test_author_cards_decision_recording.py": {
        "covers": (".claude/agents/plan.md", ".claude/agents/red-team.md", ".claude/agents/check.md",
                   ".claude/agents/debug.md", ".claude/agents/kernel-design-impl.md",
                   ".claude/agents/kernel-perf-optimization.md", ".claude/agents/profiling.md",
                   ".claude/agents/scope.md", ".claude/agents/research.md",
                   ".claude/hooks/claim_schema.json", ".claude/hooks/_option_pipeline.py"), "est_s": 1},
    "option_pipeline/test_decide_cli_hints.py": {
        "covers": (".laiath/scripts/decide.py", ".claude/hooks/_option_pipeline_conduct.json"), "est_s": 4},
    "option_pipeline/test_subagent_decision_hold.py": {
        "covers": (".claude/hooks/stop-gate.py",
                   ".claude/hooks/_option_pipeline.py",
                   ".claude/agents/plan.md", ".claude/agents/check.md", ".claude/agents/debug.md",
                   ".claude/agents/kernel-design-impl.md", ".claude/agents/red-team.md", ".claude/agents/research.md",
                   ".claude/agents/option-scout.md", ".claude/agents/option-reviewer.md",
                   ".claude/agents/kernel-implement.md"), "est_s": 3},
    "option_pipeline/test_c6_confirm_steps.py": {
        "covers": (".claude/hooks/_option_pipeline.py", ".laiath/scripts/stage_io.py"), "est_s": 2},
    "option_pipeline/test_c6_bypass_request.py": {
        "covers": (".claude/hooks/_option_pipeline.py", ".laiath/scripts/decide.py"), "est_s": 3},
    "option_pipeline/test_auq_scope_texts.py": {
        "covers": (".claude/hooks/option-pipeline-auq.py", ".claude/hooks/_option_pipeline.py"), "est_s": 2},
    "option_pipeline/test_stop_flush_and_auq_venv_index.py": {
        "covers": (".claude/hooks/stop-gate.py", ".claude/hooks/_option_pipeline.py",
                   ".claude/hooks/option-pipeline-auq.py", "CLAUDE.md"), "est_s": 2},
    "option_pipeline/test_record_provenance.py": {
        "covers": (".claude/hooks/stop-gate.py", ".claude/hooks/_option_pipeline.py",
                   ".laiath/scripts/decide.py"), "est_s": 3},
    "option_pipeline/test_stop_subagent_decisions.py": {
        "covers": (".claude/hooks/stop-gate.py", ".claude/hooks/_option_pipeline.py",
                   ".claude/hooks/option-pipeline-conduct.py", ".claude/hooks/_option_pipeline_conduct.json"), "est_s": 3},
    "option_pipeline/test_option_pipeline_prose_markers_and_counters.py": {
        "covers": (".claude/hooks/stop-gate.py",
                   ".claude/hooks/_option_pipeline.py",
                   ".claude/hooks/_claim_ledger.py"), "est_s": 5},
    "option_pipeline/test_option_pipeline_auq_hook.py": {
        "covers": (".claude/hooks/option-pipeline-auq.py",
                   ".claude/hooks/_option_pipeline.py"), "est_s": 60},
    "option_pipeline/test_option_pipeline_dispatch_hook.py": {
        "covers": (".claude/hooks/option-pipeline-dispatch.py",), "est_s": 5},
    "option_pipeline/test_option_pipeline_conduct_hook.py": {
        "covers": (".claude/hooks/option-pipeline-conduct.py",
                   ".claude/hooks/_option_pipeline_conduct.json"), "est_s": 5},
    "option_pipeline/test_option_pipeline_agents_commands.py": {
        "covers": (".claude/agents/option-scout.md",
                   ".claude/agents/option-reviewer.md",
                   ".claude/commands/laiath/option-pipeline.md",
                   ".claude/commands/laiath/auto-decide.md"), "est_s": 1},
    "option_pipeline/test_option_pipeline_tier_rubric_text.py": {
        "covers": ("docs/harness/option-pipeline-v2.md",
                   ".claude/commands/laiath/option-pipeline.md",
                   ".claude/commands/laiath/auto-decide.md",
                   ".claude/hooks/_option_pipeline_conduct.json"), "est_s": 1},
    "option_pipeline/test_option_pipeline_schemas.py": {
        "covers": (".laiath/schemas/option-pipeline/check_schemas.py",
                   "docs/harness/option-pipeline-v2.md"), "est_s": 1},
    "option_pipeline/test_claim_option_gap_signals_text.py": {
        "covers": ("docs/harness/claim-option-gap-signals.md", ".claude/hooks/tests/option_pipeline/test_claim_option_gap_signals_text.py"),
        "est_s": 1},
    "option_pipeline/test_option_pipeline_audit.py": {
        "covers": (".laiath/scripts/option_pipeline_audit.py",
                   ".claude/hooks/_option_pipeline.py"), "est_s": 1},
    "option_pipeline/test_option_pipeline_audit_flags.py": {
        "covers": (".laiath/scripts/option_pipeline_audit.py", ".laiath/scripts/decide.py"), "est_s": 3},
    "option_pipeline/test_option_pipeline_bash_writes.py": {
        "covers": (".claude/hooks/stop-gate.py",
                   ".claude/hooks/_option_pipeline.py",
                   ".laiath/scripts/option_pipeline_audit.py"), "est_s": 5},
    "option_pipeline/test_option_pipeline_fixtures.py": {
        "covers": (".claude/hooks/tests/option_pipeline/fixtures/check_fixtures.py",
                   ".claude/hooks/tests/option_pipeline/fixtures/reference_impl.py",
                   ".claude/hooks/tests/option_pipeline/fixtures/transcript_builder.py"), "est_s": 2},
    # Self-check suite (rule-model parity): executable model vs the real hooks, mutation survivors, rule index. The slow
    # modes are opt-in CLI runs (selfcheck/selfcheck_run.py run, selfcheck/selfcheck_mutate.py run); these are the quick gates.
    "option_pipeline/selfcheck/test_option_pipeline_selfcheck_killers.py": {
        "covers": (".claude/hooks/option-pipeline-auq.py",
                   ".claude/hooks/_option_pipeline.py"), "est_s": 2},
    "option_pipeline/selfcheck/test_option_pipeline_selfcheck_model.py": {
        "covers": (".claude/hooks/option-pipeline-auq.py",
                   ".claude/hooks/stop-gate.py",
                   ".claude/hooks/option-pipeline-conduct.py",
                   ".claude/hooks/_option_pipeline.py"), "est_s": 60},
    "option_pipeline/selfcheck/test_option_pipeline_selfcheck_rules.py": {
        "covers": (".claude/hooks/_option_pipeline.py",), "est_s": 1},
    "test_hook_message_shape_stop_and_push_gates.py": {
        "kind": "pytest",
        "covers": (".claude/hooks/kernel-validation-gate.py", ".claude/hooks/phase-audit-enforcer.py",
                   ".claude/hooks/plan-explore-budget.py", ".claude/hooks/post-merge-followup-check.py",
                   ".claude/hooks/pre-push-harness-check.py", ".claude/hooks/ralph-loop.py",
                   ".claude/hooks/secret-literal-gate.py", ".claude/hooks/stop-audit-enforcer.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_entry_capture.py", ".claude/hooks/_agent_types.py"), "est_s": 3},
    "test_hook_message_shape_claim_hooks.py": {
        "kind": "pytest",
        "covers": (".claude/hooks/_claim_author.py",
                   ".claude/hooks/_claim_cite.py",
                   ".claude/hooks/_claim_fold.py",
                   ".claude/hooks/_claim_gate.py",
                   ".claude/hooks/_claim_integrity.py",
                   ".claude/hooks/_claim_ladder.py",
                   ".claude/hooks/_claim_ledger.py",
                   ".claude/hooks/_claim_pass_gate.py",
                   ".claude/hooks/_claim_record.py",
                   ".claude/hooks/_claim_register.py",
                   ".claude/hooks/_claim_render.py",
                   ".claude/hooks/_claim_schema.py",
                   ".claude/hooks/_claim_stdin.py",
                   ".claude/hooks/_claim_step.py",
                   ".claude/hooks/_claim_stop.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_subagent_live.py",
                   ".claude/hooks/_handback.py",
                   ".claude/hooks/_hook_errors.py",
                   ".claude/hooks/_safe_io.py",
                   ".claude/hooks/claim-author-hold.py",
                   ".claude/hooks/claim-author-register-gate.py",
                   ".claude/hooks/claim-dispatch-gate.py",
                   ".claude/hooks/claim-integrity-guard.py",
                   ".claude/hooks/claim-main-stop.py",
                   ".claude/hooks/claim-pass-gate.py",
                   # HOOK-CHANGE-TRIAGE 2026-12-21 task-isolation WP1-WP8: claim-step-gate now imports _task_pointer; manifest covers must list it; verdict: TEST-WRONG
                   ".claude/hooks/claim-step-gate.py", ".claude/hooks/_sidechain.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_entry_capture.py", ".claude/hooks/_run_registry.py", ".claude/hooks/_task_pointer.py"), "est_s": 3},
    "test_hook_message_shape_option_pipeline.py": {
        "kind": "pytest",
        "covers": (".claude/hooks/option-pipeline-dispatch.py", ".claude/hooks/stop-gate.py",
                   ".claude/hooks/_option_pipeline.py"), "est_s": 2},
    "test_hook_message_shape_fail_closed.py": {
        "kind": "pytest",
        "covers": (".claude/hooks/_handback.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_option_pipeline.py",
                   ".claude/hooks/debug-capture-gate.py", ".claude/hooks/implement-tests-gate.py",
                   ".claude/hooks/option-pipeline-dispatch.py", ".claude/hooks/plan-write-gate.py",
                   ".claude/hooks/protected-path-gate.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_entry_capture.py", ".claude/hooks/_agent_types.py"), "est_s": 2},
    "test_hook_message_shape_repeat_denial.py": {
        "kind": "pytest",
        "covers": (".claude/hooks/_hook_errors.py",
                   ".claude/hooks/_option_pipeline.py",
                   ".claude/hooks/audit-recursion-guard.py",
                   ".claude/hooks/check-gate-enforcer.py",
                   ".claude/hooks/headless-goal-guard.py",
                   ".claude/hooks/headless-main-gate.py",
                   ".claude/hooks/implement-tests-gate.py",
                   ".claude/hooks/kernel-validation-gate.py",
                   ".claude/hooks/post-merge-followup-check.py",
                   ".claude/hooks/plan-write-gate.py",
                   ".claude/hooks/ralph-loop.py",
                   ".claude/hooks/pre-push-harness-check.py",
                   ".claude/hooks/kernel-routing-gate.py",
                   ".claude/hooks/plan-explore-budget.py",
                   ".claude/hooks/phase-audit-enforcer.py",
                   ".claude/hooks/stop-audit-enforcer.py",
                   ".claude/hooks/implement-dispatch-gate.py",
                   ".claude/hooks/secret-literal-gate.py",
                   ".claude/hooks/test-suite-gate.py",
                   ".claude/hooks/protected-path-gate.py",
                   ".claude/hooks/option-pipeline-dispatch.py",
                   ".claude/hooks/option-pipeline-auq.py",
                   ".claude/hooks/stop-gate.py",
                   ".claude/hooks/debug-capture-gate.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_entry_capture.py", ".claude/hooks/_agent_types.py"), "est_s": 4},
    "core_gates/test_plain_pytest_gate.py": {
        "covers": (".claude/hooks/plain-pytest-gate.py", ".claude/hooks/_hook_errors.py"), "est_s": 2},
    "core_gates/test_pitfalls_registry.py": {
        "covers": (".claude/hooks/_pitfalls.py", "docs/harness/pitfalls.yaml"), "est_s": 2},
    "core_gates/test_pitfall_advisor.py": {
        "covers": (".claude/hooks/pitfall-advisor.py", ".claude/hooks/_pitfalls.py", ".claude/hooks/_hook_errors.py",
                   ".claude/hooks/injection-budget.json", ".claude/settings.json", "docs/harness/pitfalls.yaml"), "est_s": 12},
    "core_gates/test_pitfall_replay.py": {
        "covers": (".claude/hooks/pitfall-advisor.py", ".claude/hooks/_pitfalls.py", "docs/harness/pitfalls.yaml",
                   ".claude/hooks/tests/core_gates/fixtures/pitfall_incidents.json"), "est_s": 8},
    "core_gates/test_bash_background_guard.py": {
        "covers": (".claude/hooks/bash-background-guard.py", ".claude/hooks/_hook_errors.py"), "est_s": 2},
    "core_gates/test_bg_idle_notice.py": {
        "covers": (".claude/hooks/bg-idle-notice.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_run_registry.py"), "est_s": 3},
    "post_merge/test_post_merge_followup_check.py": {
        "covers": (".claude/hooks/post-merge-followup-check.py",), "est_s": 1},
    "inject_suites/smoke_inject_debug_tree.py": {
        "kind": "script",
        "covers": (".claude/hooks/inject-subagent-context.py", ".claude/hooks/_agent_types.py"), "est_s": 1},
    "inject_suites/smoke_inject_live_capture.py": {
        "kind": "script",
        "covers": (".claude/hooks/inject-subagent-context.py", ".claude/hooks/_agent_types.py"), "est_s": 1},
    "inject_suites/smoke_inject_subtasks_ledger.py": {
        "kind": "script",
        "covers": (".claude/hooks/inject-subtasks-ledger.py",), "est_s": 1},
    "inject_suites/smoke_inject_validation_status.py": {
        "kind": "script",
        "covers": (".claude/hooks/inject-validation-status.py",), "est_s": 1},
    "laiath_scripts/test_plan_card_text.py": {
        "covers": (".claude/agents/plan.md",), "est_s": 1},
    "laiath_scripts/test_stage_io_task_hints.py": {
        "covers": (".laiath/scripts/stage_io.py", ".laiath/stage-io.json", ".laiath/scripts/task_types.py",
                   ".laiath/scripts/scope_validate.py", ".laiath/scripts/capability_probe.py",
                   ".laiath/scripts/tests/gguf_fixture.py"), "est_s": 6},
    "laiath_scripts/test_check_index_worktree_root.py": {
        "covers": (".harness/scripts/check_index.py",), "est_s": 1},
    "claim_audit/test_claim_amend_round.py": {
        "covers": (".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_record.py",
                   ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py",
                   ".claude/hooks/claim_schema.json"), "est_s": 2},
    "claim_audit/test_ledger_move.py": {
        "covers": (".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_fold.py",
                   ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py",
                   ".claude/hooks/claim_schema.json"), "est_s": 1},
    "claim_audit/test_claim_ledger_io.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_handback.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/claim-write-observer.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_sidechain.py"), "est_s": 1},
    "claim_audit/test_claim_phase_a_round_engine.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_render.py",
                   ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py",
                   ".claude/hooks/claim_schema.json", ".claude/agents/claim-reviewer.md"), "est_s": 1},
    "claim_audit/test_claim_idle_round_stop_loop.py": {
        "covers": (".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_step.py", ".laiath/scripts/claim_funnel.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_ledger.py",
                   ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py",
                   ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_stop.py"), "est_s": 1},
    "claim_audit/test_claim_p1_gate_semantics.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_record.py",
                   ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/claim_schema.json",
                   ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_ledger.py",
                   ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_stop.py", ".laiath/scripts/claim_funnel.py"), "est_s": 2},
    "claim_audit/test_claim_schema_texts.py": {
        "covers": (".claude/hooks/claim_schema.json", "AGENTS.md"), "est_s": 1},
    "claim_audit/test_claim_phase_b_texts.py": {
        "covers": (".claude/hooks/claim_schema.json",), "est_s": 1},
    "claim_audit/test_claim_phase_c_guards.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/claim-write-observer.py", ".claude/hooks/protected-path-gate.py",
                   ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_ledger.py",
                   ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_handback.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py",
                   ".claude/hooks/_claim_stdin.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_sidechain.py"), "est_s": 1},
    "claim_audit/test_claim_fold_differential.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json"), "est_s": 10},
    "claim_audit/test_claim_dossier_render.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_fold.py",
                   ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json"), "est_s": 1},
    "claim_audit/test_claim_s1_review_round2.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py", ".laiath/scripts/claim_funnel.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_handback.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_fold.py",
                   ".claude/hooks/_claim_gate.py", ".claude/hooks/_hook_errors.py",
                   ".claude/hooks/claim-dispatch-gate.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_sidechain.py"), "est_s": 3},
    "claim_audit/test_claim_s1_review_round3.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_handback.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_schema.py",
                   ".claude/hooks/_claim_gate.py", ".claude/hooks/_hook_errors.py",
                   ".claude/hooks/claim-write-observer.py", ".laiath/scripts/claim_funnel.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_sidechain.py"), "est_s": 8},
    "claim_audit/test_claim_write_observer.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_handback.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/claim-write-observer.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_sidechain.py"), "est_s": 2},
    "claim_audit/test_claim_bypass_approval.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/claim-bypass-approval.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_handback.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_sidechain.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_run_registry.py"), "est_s": 6},
    "claim_audit/test_claim_handback_gate_hook.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/claim-handback-gate.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_claim_step.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_handback.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_sidechain.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_run_registry.py"), "est_s": 12},
    "claim_audit/test_claim_parser_parity.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_step.py", ".claude/hooks/claim_schema.json",
                   ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_gate.py",
                   ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_record.py",
                   ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py"), "est_s": 2},
    "claim_audit/test_claim_bypass_sibling_order.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/claim-bypass-approval.py", ".claude/hooks/option-pipeline-auq.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/claim_schema.json", ".claude/settings.json", ".claude/hooks/_handback.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_sidechain.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_run_registry.py"), "est_s": 12},
    "claim_audit/test_claim_audit_mode.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/claim_schema.json", ".claude/hooks/tests/run_tests.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_safe_io.py", ".claude/hooks/kill-switch-notice.py", ".claude/hooks/claim-write-observer.py", ".claude/hooks/claim-dispatch-gate.py", ".claude/hooks/claim-step-gate.py", ".claude/hooks/claim-pass-gate.py", ".claude/hooks/claim-handback-gate.py", ".claude/hooks/claim-verdict-recorder.py", ".claude/hooks/claim-author-hold.py", ".claude/hooks/claim-author-register-gate.py", ".claude/hooks/claim-main-stop.py", ".claude/hooks/claim-handback-ledger.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/claim-integrity-guard.py", ".claude/hooks/audit-recursion-guard.py", ".laiath/scripts/claim_funnel.py", ".claude/hooks/session-start.py", ".claude/hooks/inject-subagent-context.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_entry_capture.py", ".claude/hooks/_handback.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_sidechain.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_run_registry.py"), "est_s": 14},
    "claim_audit/test_claim_funnel.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_integrity.py", ".laiath/scripts/claim_funnel.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_step.py", ".claude/hooks/claim_schema.json", ".claude/hooks/claim-handback-ledger.py",
                   # HOOK-CHANGE-TRIAGE 2026-11-29 handback-ledger-imports: covers lacked the modules claim-handback-ledger.py imports; failure was "covers of a claim hook test miss imported modules"; verdict: TEST-WRONG; evidence: test_claim_b2_s4_s5_fixes.py test_r4_h_3; action: covers extended, no entry removed.
                   ".claude/hooks/_entry_capture.py", ".claude/hooks/_handback.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_sidechain.py"), "est_s": 1},
    "claim_audit/test_claim_funnel_views.py": {
        "covers": (".claude/hooks/_claim_register.py", ".laiath/scripts/claim_funnel.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_render.py", ".claude/hooks/claim_schema.json"), "est_s": 1},
    "claim_audit/test_claim_state_table.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py", ".laiath/scripts/claim_funnel.py", ".claude/agents/claim-audit-dispatcher.md", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_render.py", ".claude/hooks/claim_schema.json"), "est_s": 1},
    "claim_audit/test_claim_atomic_text.py": {
        "covers": (".claude/agents/plan.md", ".claude/agents/claim-reviewer.md", ".claude/hooks/claim_schema.json"), "est_s": 1},
    "claim_audit/test_claim_late_quorum_order.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_render.py", ".claude/hooks/claim_schema.json"), "est_s": 1},
    "claim_audit/test_w7_b4_render_funnel.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py", ".laiath/scripts/claim_funnel.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py"), "est_s": 1},
    "claim_audit/test_w7_b3_observer_author.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/claim-write-observer.py", ".claude/hooks/claim-author-register-gate.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_handback.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_sidechain.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_run_registry.py"), "est_s": 3},
    "claim_audit/test_claim_step_foreign_task.py": {
        "covers": (".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_handback.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_register.py"), "est_s": 1},
    "claim_audit/test_w7_b2_step_gate.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_render.py", ".claude/hooks/claim_schema.json"), "est_s": 1},
    "claim_audit/test_w7_b1_stop.py": {
        "covers": (".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_step.py", ".laiath/scripts/claim_funnel.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_handback.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_record.py", ".claude/hooks/claim_schema.json"), "est_s": 1},
    "claim_audit/test_w7_b6_gate.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_render.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py", ".laiath/scripts/claim_funnel.py"), "est_s": 1},
    "claim_audit/test_w7_b7_funnel_launch.py": {
        "covers": (".claude/hooks/_claim_register.py", ".laiath/scripts/claim_funnel.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py"), "est_s": 1},
    "claim_audit/test_claim_entry_and_launch.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py", ".laiath/scripts/claim_funnel.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_render.py", ".claude/hooks/claim_schema.json"), "est_s": 1},
    "test_subagent_live_gate.py": {
        "covers": (".claude/hooks/subagent-live-gate.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_sidechain.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_handback.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_schema.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_rule_card.json", ".claude/settings.json"), "est_s": 8},
    "test_hook_rule_texts.py": {
        "covers": (".claude/hooks/bash-background-guard.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_option_pipeline_conduct.json"), "est_s": 3},
    "test_entries_instruction_text.py": {
        "covers": (".claude/hooks/_option_pipeline_conduct.json", ".claude/hooks/_valid_pause.py", ".claude/hooks/session-start.py", "CLAUDE.md", "AGENTS.md"), "est_s": 1},
    "test_stop_liveness.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/stop-audit-enforcer.py", ".claude/hooks/phase-audit-enforcer.py", ".claude/hooks/ralph-loop.py", ".claude/hooks/implement-tests-gate.py", ".claude/hooks/debug-capture-gate.py", ".claude/hooks/claim-author-register-gate.py", ".claude/hooks/check-gate-enforcer.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_sidechain.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_handback.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_entry_capture.py", ".claude/hooks/_run_registry.py"), "est_s": 8},
    "test_valid_pause_emitters_static.py": {
        "covers": (".claude/hooks/audit-loop-enforcer.py", ".claude/hooks/check-gate-enforcer.py", ".claude/hooks/claim-author-register-gate.py", ".claude/hooks/debug-capture-gate.py", ".claude/hooks/implement-tests-gate.py", ".claude/hooks/phase-audit-enforcer.py", ".claude/hooks/ralph-loop.py", ".claude/hooks/stop-audit-enforcer.py", ".claude/hooks/stop-gate.py", ".claude/hooks/tests/test_valid_pause_emitters_static.py"), "est_s": 1},
    "test_valid_pause_step3.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/ralph-loop.py", ".claude/hooks/implement-tests-gate.py", ".claude/hooks/debug-capture-gate.py", ".claude/hooks/audit-loop-enforcer.py", ".claude/hooks/claim-author-register-gate.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_entry_capture.py", ".claude/hooks/_hook_errors.py",
                   ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_handback.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_sidechain.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_run_registry.py"), "est_s": 3},
    "test_valid_pause_telemetry.py": {
        "covers": (".claude/hooks/stop-gate.py", ".claude/hooks/stop-audit-enforcer.py", ".claude/hooks/phase-audit-enforcer.py", ".claude/hooks/check-gate-enforcer.py", ".claude/hooks/audit-loop-enforcer.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_hook_errors.py"), "est_s": 3},
    "test_valid_pause_step4.py": {
        "covers": (".claude/hooks/stop-gate.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_option_pipeline.py"), "est_s": 3},
    "test_valid_pause_step5.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/claim-main-stop.py", ".claude/hooks/claim-author-hold.py", ".claude/hooks/claim-author-register-gate.py", ".claude/hooks/subagent-live-hold.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_hook_errors.py",
                   ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_handback.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_sidechain.py", ".claude/hooks/_run_registry.py"), "est_s": 3},
    "test_valid_pause_step6.py": {
        "covers": (".claude/hooks/headless-goal-guard.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_hook_errors.py"), "est_s": 5},
    "test_valid_pause.py": {
        "covers": (".claude/hooks/_valid_pause.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_handback.py", ".claude/hooks/headless-goal-guard.py", ".claude/hooks/claim_schema.json"), "est_s": 3},
    "test_subagent_live_hold.py": {
        "covers": (".claude/hooks/subagent-live-hold.py", ".claude/hooks/bash-background-guard.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_sidechain.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_schema.py", ".claude/settings.json", ".claude/hooks/_valid_pause.py"), "est_s": 8},
    "claim_audit/test_agent_message_topology.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/agent-message-topology-gate.py", ".claude/hooks/_sidechain.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_rule_card.json", ".claude/hooks/_hook_errors.py", ".claude/hooks/_claim_stdin.py", ".claude/settings.json", "AGENTS.md", "CLAUDE.md", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_step.py", ".claude/hooks/claim-seat-isolation.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_handback.py", ".claude/hooks/_safe_io.py"), "est_s": 8},
    "claim_audit/test_handback_gate_author_types.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/claim-handback-gate.py", ".claude/hooks/_claim_author.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_sidechain.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_handback.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_run_registry.py"), "est_s": 20},
    "claim_audit/test_claim_seat_isolation.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_rule_card.py", ".claude/hooks/audit-recursion-guard.py", ".claude/hooks/claim-seat-isolation.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_sidechain.py", ".claude/hooks/_claim_ledger.py", ".claude/settings.json", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_handback.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py"), "est_s": 5},
    "claim_audit/test_audit_recursion_guard.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/audit-recursion-guard.py", ".claude/hooks/_claim_stdin.py", ".claude/settings.json", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json",
                   ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_render.py"), "est_s": 1},
    # HOOK-CHANGE-TRIAGE 2026-11-29 concurrency-guard: MANIFEST row added for claim-concurrency-guard.py; failure was "none (new coverage)";
    # verdict: ADDED; evidence: docs/harness/claim-audit-hook-gate-mechanism.md:187; action: row added.
    "claim_audit/test_claim_concurrency_guard.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/claim-concurrency-guard.py", ".claude/settings.json", ".claude/hooks/_hook_errors.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_sidechain.py",
                   ".claude/hooks/_subagent_live.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_step.py",
                   ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json",
                   ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_pass_gate.py",
                   ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py",
                   # HOOK-CHANGE-TRIAGE 2026-11-29 concurrency-guard-imports: covers lacked the modules claim-concurrency-guard.py and claim-dispatch-gate.py import; failure was "covers of a claim hook test miss imported modules"; verdict: TEST-WRONG; evidence: test_claim_b2_s4_s5_fixes.py test_r4_h_3; action: covers extended, no entry removed.
                   ".claude/hooks/_handback.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_safe_io.py",
                   # HOOK-CHANGE-TRIAGE 2026-11-29 concurrency-guard-kill-switch: covers gain claim-dispatch-gate.py named by the kill-switch test; failure was "claim files a test reaches that its covers omit"; verdict: TEST-WRONG; evidence: .claude/hooks/tests/meta/test_runner_manifest.py:330-352; action: covers extended, no entry removed.
                   ".claude/hooks/claim-dispatch-gate.py", ".claude/hooks/_run_registry.py"), "est_s": 3},
    "claim_audit/test_claim_negative_audit.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py"), "est_s": 1},
    "claim_audit/test_claim_yaml_step.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py"), "est_s": 1},
    "claim_audit/test_claim_schema_and_text.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_handback.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/claim-write-observer.py", ".laiath/scripts/claim_funnel.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json",
                   ".laiath/scripts/gen_claim_text.py", ".claude/hooks/_sidechain.py"), "est_s": 1},
    "claim_audit/test_claim_schema_timeouts.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim-handback-gate.py", ".claude/hooks/claim-concurrency-guard.py", ".claude/hooks/_claim_author.py", ".claude/settings.json",
                   ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_ladder.py",
                   ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_register.py",
                   ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py",
                   ".claude/hooks/_handback.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_rule_card.py",
                   ".claude/hooks/_safe_io.py", ".claude/hooks/_sidechain.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_run_registry.py"), "est_s": 2},
    "claim_audit/test_claim_gate_decision.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_schema.py",
                   ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_render.py",
                   ".claude/hooks/_claim_stdin.py", ".claude/hooks/claim-dispatch-gate.py",
                   ".laiath/scripts/claim_funnel.py", ".claude/hooks/claim_schema.json",
                   # HOOK-CHANGE-TRIAGE 2026-11-29 dispatch-gate-imports: covers lacked the modules claim-dispatch-gate.py imports; failure was "covers of a claim hook test miss imported modules"; verdict: TEST-WRONG; evidence: test_claim_b2_s4_s5_fixes.py test_r4_h_3; action: covers extended, no entry removed.
                   ".claude/hooks/_handback.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_sidechain.py"), "est_s": 4},
    "claim_audit/test_record_deny_calls.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/claim-step-gate.py", ".claude/hooks/claim-pass-gate.py", ".claude/hooks/claim-integrity-guard.py",
                   ".claude/hooks/claim-dispatch-gate.py", ".claude/hooks/option-pipeline-auq.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_claim_ledger.py",
                   ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py",
                   ".claude/hooks/_claim_record.py", ".claude/hooks/_handback.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py",
                   ".claude/hooks/_claim_stdin.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_safe_io.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_sidechain.py"), "est_s": 2},
    "claim_audit/test_claim_dispatch_bind.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_rule_card.py", ".claude/hooks/claim-dispatch-gate.py", ".claude/hooks/claim-handback-ledger.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_schema.py",
                   ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_safe_io.py", ".laiath/scripts/claim_funnel.py",
                   ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_handback.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_sidechain.py", ".claude/hooks/_entry_capture.py", ".claude/hooks/plan-write-gate.py"), "est_s": 6},
    "claim_audit/test_claim_dispatch_gate_hook.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_handback.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/claim-dispatch-gate.py", ".claude/hooks/_claim_gate.py",
                   ".claude/settings.json", ".claude/hooks/claim_schema.json", ".claude/hooks/_sidechain.py"), "est_s": 8},
    "claim_audit/test_claim_gate_totality.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py", ".laiath/scripts/claim_funnel.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_handback.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/claim-dispatch-gate.py", ".claude/hooks/_claim_gate.py",
                   ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_ledger.py",
                   ".claude/hooks/_claim_fold.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_sidechain.py"), "est_s": 6},
    "claim_audit/test_claim_record_decision.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_record.py",
                   ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_fold.py",
                   ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json"), "est_s": 2},
    "claim_audit/test_verdict_recorder_lock_wait.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_rule_card.py", ".claude/hooks/claim-verdict-recorder.py", ".claude/hooks/_claim_ledger.py", ".claude/settings.json",
                   ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_register.py",
                   ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_stdin.py",
                   ".claude/hooks/_handback.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py",
                   ".claude/hooks/_sidechain.py", ".claude/hooks/claim_schema.json"), "est_s": 6},
    "claim_audit/test_claim_b1_s2_fixes.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/claim-verdict-recorder.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_render.py",
                   ".claude/hooks/_claim_ledger.py", ".claude/hooks/_handback.py", ".claude/hooks/_safe_io.py",
                   ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".laiath/scripts/claim_funnel.py", ".claude/hooks/_sidechain.py"), "est_s": 4},
    "claim_audit/test_claim_b1_s3_fixes.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_handback.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/claim-author-hold.py", ".claude/hooks/claim-author-register-gate.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py",
                   ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".laiath/scripts/claim_funnel.py",
                   ".claude/hooks/tests/fixtures/claim_audit/claim_reference_model.py", ".claude/hooks/tests/run_tests.py", ".claude/hooks/_sidechain.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_run_registry.py"), "est_s": 3},
    "claim_audit/test_claim_b2_s4_s5_fixes.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_fold.py",
                   ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".laiath/scripts/claim_funnel.py",
                   ".claude/hooks/tests/run_tests.py"), "est_s": 3},
    "claim_audit/test_claim_handback_ledger.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_rule_card.py", ".claude/hooks/claim-handback-ledger.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_fold.py",
                   ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_handback.py", ".claude/hooks/_claim_register.py",
                   ".claude/hooks/_claim_render.py", ".claude/hooks/_safe_io.py", ".claude/hooks/claim_schema.json",
                   ".claude/settings.json", ".claude/hooks/_hook_errors.py", ".claude/hooks/_sidechain.py", ".claude/hooks/_entry_capture.py"), "est_s": 2},
    "claim_audit/test_kill_switch_notice.py": {
        "covers": (".claude/hooks/kill-switch-notice.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_safe_io.py",
                   ".claude/hooks/claim_schema.json", ".claude/settings.json", ".claude/hooks/_hook_errors.py"), "est_s": 3},
    "claim_audit/test_claim_handback_gate.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_claim_author.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_fold.py",
                   ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_sidechain.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/claim-handback-gate.py", ".claude/hooks/_handback.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_run_registry.py"), "est_s": 2},
    "test_stop_handback_gate_order.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/agent-message-topology-gate.py", ".claude/hooks/subagent-live-gate.py", ".claude/hooks/subagent-live-hold.py", ".claude/hooks/claim-handback-gate.py",
                   ".claude/hooks/_claim_author.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_fold.py",
                   ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py",
                   ".claude/hooks/_handback.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_sidechain.py", ".claude/hooks/_hook_errors.py",
                   ".claude/hooks/_safe_io.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_option_pipeline.py",
                   ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_pass_gate.py",
                   ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py",
                   ".claude/settings.json", ".claude/hooks/_run_registry.py"), "est_s": 12},
    "claim_audit/test_author_stop_rule_table.py": {
        "covers": (".claude/hooks/_claim_author.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_fold.py",
                   ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py",
                   ".claude/hooks/_handback.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py"), "est_s": 2},
    "claim_audit/test_handback_denied_not_delivered.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_handback.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json",
                   ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/claim-author-hold.py",
                   ".claude/hooks/claim-verdict-recorder.py", ".claude/hooks/subagent-live-gate.py",
                   ".claude/hooks/_hook_errors.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_safe_io.py",
                   ".claude/hooks/_sidechain.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_run_registry.py"), "est_s": 2},
    "claim_audit/test_claim_followup_notices.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py",
                   ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ladder.py",
                   ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_record.py",
                   ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py",
                   ".claude/hooks/_claim_stdin.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py",
                   ".claude/hooks/_handback.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py",
                   ".claude/hooks/_sidechain.py", ".claude/hooks/claim_schema.json",
                   ".claude/hooks/claim-dispatch-gate.py", ".claude/hooks/claim-step-gate.py",
                   ".laiath/scripts/claim_funnel.py"), "est_s": 1},
    "claim_audit/test_claim_verdict_recorder_hook.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/claim-verdict-recorder.py", ".claude/hooks/_claim_record.py",
                   ".claude/hooks/_claim_ledger.py", ".claude/hooks/_handback.py", ".claude/hooks/_safe_io.py",
                   ".claude/hooks/_hook_errors.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_sidechain.py"), "est_s": 10},
    "claim_audit/test_claim_record_totality.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_record.py",
                   ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_safe_io.py",
                   ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json"), "est_s": 3},
    "claim_audit/test_claim_record_differential.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_ledger.py",
                   ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_render.py",
                   ".claude/hooks/tests/fixtures/claim_audit/claim_reference_model.py", ".claude/hooks/claim_schema.json"), "est_s": 60},
    "claim_audit/test_claim_record_differential_completion.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_ledger.py",
                   ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_render.py",
                   ".claude/hooks/tests/fixtures/claim_audit/claim_reference_model.py", ".claude/hooks/claim_schema.json"), "est_s": 22},
    "claim_audit/test_claim_record_mutants.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_render.py",
                   ".claude/hooks/_claim_fold.py", ".claude/hooks/claim_schema.json"), "est_s": 60},
    "claim_audit/test_claim_author_decision.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py", ".laiath/scripts/claim_funnel.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py",
                   ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_record.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_render.py"), "est_s": 5},
    "claim_audit/test_claim_author_totality.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py",
                   ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_render.py", ".claude/hooks/claim_schema.json"), "est_s": 5},
    "claim_audit/test_claim_author_differential.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py",
                   ".claude/hooks/tests/fixtures/claim_audit/claim_reference_model.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_record.py", ".claude/hooks/claim_schema.json"), "est_s": 45},
    "claim_audit/test_claim_author_differential_long.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py",
                   ".claude/hooks/tests/fixtures/claim_audit/claim_reference_model.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_record.py", ".claude/hooks/claim_schema.json"), "est_s": 41},
    "claim_audit/test_claim_author_differential_t4_wait.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py",
                   ".claude/hooks/tests/fixtures/claim_audit/claim_reference_model.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_record.py", ".claude/hooks/claim_schema.json"), "est_s": 60},
    "claim_audit/test_claim_author_differential_ext.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py",
                   ".claude/hooks/tests/fixtures/claim_audit/claim_reference_model.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_record.py", ".claude/hooks/claim_schema.json"), "est_s": 60},
    "claim_audit/test_claim_author_register_gate.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/claim-author-register-gate.py", ".claude/hooks/claim-dispatch-gate.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_claim_ledger.py",
                   ".claude/hooks/_safe_io.py", ".claude/hooks/_hook_errors.py", ".claude/settings.json",
                   ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_handback.py", ".claude/hooks/_claim_render.py",
                   ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_sidechain.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_run_registry.py"), "est_s": 3},
    "claim_audit/test_claim_integrity_recorded_denials.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py",
                   ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_record.py",
                   ".claude/hooks/_claim_render.py"), "est_s": 2},
    "claim_audit/test_claim_module_text_matches_rules.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_gate.py",
                   ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_render.py",
                   ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py", ".laiath/scripts/claim_funnel.py",
                   ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json"), "est_s": 2},
    "claim_audit/test_claim_main_reaudit.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_claim_ladder.py",
                   ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_render.py",
                   ".claude/hooks/_claim_record.py", ".claude/hooks/claim_schema.json", ".laiath/scripts/claim_funnel.py",
                   ".claude/hooks/tests/fixtures/claim_audit/claim_reference_model.py", ".claude/agents/claim-audit-dispatcher.md", "CLAUDE.md",
                   ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py",
                   ".claude/hooks/_claim_stdin.py", ".claude/hooks/_claim_step.py", ".claude/hooks/claim-author-hold.py",
                   ".claude/hooks/claim-author-register-gate.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py",
                   ".claude/hooks/_handback.py", ".claude/hooks/tests/run_tests.py", ".claude/hooks/_sidechain.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_run_registry.py"), "est_s": 1},
    "claim_audit/test_claim_author_card_text.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/agents/plan.md", ".claude/agents/claim-audit-dispatcher.md", ".claude/hooks/claim_schema.json",
                   ".claude/settings.json", ".laiath/scripts/gen_claim_text.py",
                   ".claude/hooks/claim-author-hold.py", ".claude/hooks/claim-author-register-gate.py", ".claude/hooks/claim-handback-ledger.py",
                   ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py",
                   ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py",
                   ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_handback.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_sidechain.py",
                   ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ladder.py",
                   ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py", ".laiath/scripts/claim_funnel.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_entry_capture.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_run_registry.py"), "est_s": 1},
    "claim_audit/test_claim_registration_replay.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/claim-author-register-gate.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_fold.py",
                   ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_record.py", ".claude/hooks/_handback.py",
                   ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_hook_errors.py",
                   ".claude/agents/plan.md", ".claude/agents/red-team.md", ".claude/agents/check.md", ".claude/agents/debug.md",
                   ".claude/agents/kernel-design-impl.md", ".claude/agents/kernel-perf-optimization.md", ".claude/agents/profiling.md",
                   ".claude/agents/scope.md", ".claude/agents/research.md", ".claude/hooks/_sidechain.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_run_registry.py"), "est_s": 6},
    "claim_audit/test_claim_author_register_from_yaml.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/claim-author-register-gate.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_ledger.py",
                   ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_handback.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_sidechain.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_run_registry.py"), "est_s": 6},
    "claim_audit/test_claim_register_per_stop.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/claim-author-register-gate.py", ".claude/hooks/claim-author-hold.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_ledger.py",
                   ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_handback.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/claim_schema.json",
                   ".claude/hooks/tests/claim_audit/test_claim_author_register_gate.py", ".claude/hooks/_sidechain.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_run_registry.py"), "est_s": 4},
    "claim_audit/test_claim_gate_yaml_path.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py", ".laiath/scripts/claim_funnel.py", ".claude/hooks/claim-dispatch-gate.py", ".claude/hooks/claim-integrity-guard.py", ".claude/hooks/audit-recursion-guard.py", ".claude/hooks/claim-step-gate.py", ".claude/hooks/claim-pass-gate.py",
                   ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_fold.py",
                   ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_handback.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_hook_errors.py",
                   ".claude/hooks/claim_schema.json", ".claude/hooks/_sidechain.py"), "est_s": 8},
    "claim_audit/test_claim_author_hold_bg.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py",
                   ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_register.py",
                   ".claude/hooks/_handback.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/claim-author-hold.py",
                   ".claude/hooks/_option_pipeline.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_subagent_live.py",
                   ".claude/hooks/_hook_errors.py", ".claude/hooks/_sidechain.py", ".claude/hooks/claim_schema.json",
                   ".claude/hooks/tests/fixtures/claim_audit/claim_reference_model.py", ".claude/hooks/tests/claim_audit/test_claim_author_decision.py",
                   ".claude/hooks/_claim_stop.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_run_registry.py"), "est_s": 3},
    "claim_audit/test_claim_author_hold_hook.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/claim-author-hold.py", ".claude/hooks/claim-author-register-gate.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_ledger.py",
                   ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_record.py",
                   ".claude/hooks/_claim_render.py", ".claude/hooks/claim_schema.json", ".claude/settings.json",
                   ".claude/hooks/_handback.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_sidechain.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_run_registry.py"), "est_s": 12},
    "claim_audit/test_claim_author_funnel.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_integrity.py", ".laiath/scripts/claim_funnel.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/claim_schema.json"), "est_s": 2},
    "claim_audit/test_claim_ladder.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/tests/fixtures/claim_audit/claim_reference_model.py",), "est_s": 2},
    "claim_audit/test_claim_main_stop_model.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/tests/fixtures/claim_audit/claim_reference_model.py",), "est_s": 2},
    "claim_audit/test_claim_main_stop.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_step.py", ".laiath/scripts/claim_funnel.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_render.py", ".claude/hooks/_handback.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_record.py", ".claude/hooks/claim-main-stop.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_sidechain.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_run_registry.py"), "est_s": 3},
    "claim_audit/test_claim_main_stop_hook.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/claim-main-stop.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/settings.json", ".claude/hooks/_handback.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_sidechain.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_run_registry.py"), "est_s": 12},
    "claim_audit/test_claim_stop_differential.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/tests/fixtures/claim_audit/claim_reference_model.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_record.py",), "est_s": 16},
    "claim_audit/test_claim_stop_differential_long.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/tests/fixtures/claim_audit/claim_reference_model.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_record.py",), "est_s": 60},
    "claim_audit/test_claim_needs_main_differential.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/tests/fixtures/claim_audit/claim_reference_model.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_handback.py", ".claude/hooks/_safe_io.py",), "est_s": 6},
    "claim_audit/test_claim_cite_differential.py": {
        "covers": (".claude/hooks/_claim_author.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/tests/fixtures/claim_audit/claim_reference_model.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_schema.py",), "est_s": 2},
    "claim_audit/test_claim_fix_successor_differential.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/tests/fixtures/claim_audit/claim_reference_model.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_record.py",), "est_s": 8},
    "claim_audit/test_claim_fold_hold_step.py": {
        "covers": (".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json"), "est_s": 1},
    "claim_audit/test_claim_pass_gate_boundaries.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_integrity.py", ".laiath/scripts/claim_funnel.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py"), "est_s": 3},
    "claim_audit/test_claim_pass_gate_decision.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_author.py"), "est_s": 5},
    "claim_audit/test_claim_integrity_boundaries.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py", ".laiath/scripts/claim_funnel.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_step.py"), "est_s": 2},
    "claim_audit/test_claim_integrity_bash_marker_narrow.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py", ".laiath/scripts/claim_funnel.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_step.py", ".claude/hooks/claim-bypass-approval.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_handback.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_sidechain.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_run_registry.py"), "est_s": 2},
    "claim_audit/test_claim_integrity_hg239.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py", ".laiath/scripts/claim_funnel.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_step.py", ".claude/hooks/claim-bypass-approval.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_handback.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_sidechain.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_run_registry.py"), "est_s": 2},
    "claim_audit/test_claim_integrity_settings_file_narrow.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_render.py"), "est_s": 2},
    "claim_audit/test_claim_integrity_decision.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py", ".laiath/scripts/claim_funnel.py"), "est_s": 3},
    "claim_audit/test_claim_integrity_round2.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/claim-integrity-guard.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py", ".laiath/scripts/claim_funnel.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_handback.py", ".claude/hooks/_sidechain.py"), "est_s": 3},
    "claim_audit/test_claim_integrity_round3.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/claim-integrity-guard.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py", ".laiath/scripts/claim_funnel.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_handback.py", ".claude/hooks/_sidechain.py"), "est_s": 10},
    "claim_audit/test_claim_integrity_seal.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py", ".laiath/scripts/claim_funnel.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_safe_io.py"), "est_s": 10},
    "claim_audit/test_claim_seal_key_markers.py": {
        "covers": (".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_safe_io.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py"), "est_s": 3},
    "claim_audit/test_claim_seal_provision.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_claim_register.py", ".claude/hooks/claim-seal-key-provision.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_handback.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py", ".laiath/scripts/claim_funnel.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_sidechain.py"), "est_s": 8},
    "claim_audit/test_claim_integrity_totality.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py",), "est_s": 2},
    # HOOK-CHANGE-TRIAGE 2026-11-29 guard-covers: run_tests.py covers gain claim-concurrency-guard.py; failure was "claim files a test reaches that its covers omit"; verdict: TEST-WRONG; evidence: .claude/hooks/tests/meta/test_runner_manifest.py:330-352; action: test edited.
    # HOOK-CHANGE-TRIAGE 2026-11-29 guard-import-covers: covers gain the modules claim-concurrency-guard.py imports; failure was test_r4_h_3 missing transitive covers; verdict: TEST-WRONG; evidence: .claude/hooks/tests/claim_audit/test_claim_b2_s4_s5_fixes.py:261-280; action: covers extended, no entry removed.
    "claim_audit/test_claim_integrity_hook.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py", ".laiath/scripts/claim_funnel.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/claim-integrity-guard.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_handback.py", ".claude/settings.json", ".claude/hooks/claim-write-observer.py", ".claude/hooks/_sidechain.py", ".claude/hooks/claim-concurrency-guard.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_run_registry.py"), "est_s": 25},
    "claim_audit/test_claim_integrity_funnel.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py", ".laiath/scripts/claim_funnel.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_step.py"), "est_s": 3},
    "claim_audit/test_claim_integrity_replay.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py", ".laiath/scripts/claim_funnel.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_step.py"), "est_s": 2},
    "claim_audit/test_replay_wp0_smoke.py": {
        "covers": (".claude/hooks/_claim_register.py", ".laiath/scripts/claim_funnel.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_render.py"), "est_s": 2},
    "claim_audit/test_ca2_step_gate.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_author.py"), "est_s": 3},
    "claim_audit/test_ca3_author_hold.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_record.py",
                   ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_render.py", ".claude/hooks/claim_schema.json",
                   ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ladder.py",
                   ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py",
                   ".claude/agents/claim-audit-dispatcher.md", ".laiath/scripts/claim_funnel.py",
                   ".claude/hooks/tests/fixtures/claim_audit/replay/hold-waiting-author-resumes.json"), "est_s": 3},
    "claim_audit/test_ca4_failopen_autodecide.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".laiath/scripts/claim_funnel.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_step.py",
                   ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_fold.py",
                   ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json",
                   ".claude/hooks/claim-author-hold.py", ".claude/hooks/claim-author-register-gate.py", ".claude/hooks/_claim_render.py",
                   ".claude/hooks/claim-dispatch-gate.py", ".claude/hooks/claim-integrity-guard.py",
                   ".claude/hooks/claim-main-stop.py", ".claude/hooks/claim-pass-gate.py", ".claude/hooks/claim-step-gate.py",
                   ".claude/hooks/claim-verdict-recorder.py", ".claude/hooks/claim-write-observer.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_render.py",
                   ".claude/hooks/_claim_stdin.py", ".claude/hooks/_handback.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_sidechain.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_run_registry.py"), "est_s": 3},
    "claim_audit/test_ca5_settings_seal.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/settings.json", ".claude/hooks/claim_schema.json", ".claude/hooks/claim_promotion.json", ".claude/hooks/claim-seal-key-provision.py", ".claude/hooks/_claim_schema.py", ".claude/agents/debug.md", ".claude/agents/check.md", ".laiath/scripts/claim_funnel.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/claim-author-hold.py", ".claude/hooks/claim-author-register-gate.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_handback.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/claim-handback-ledger.py", ".claude/hooks/_sidechain.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_rule_card.py", ".claude/hooks/claim-bypass-approval.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_entry_capture.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_run_registry.py"), "est_s": 1},
    "claim_audit/test_ca1_registration.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim-author-register-gate.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_handback.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", "CLAUDE.md", ".claude/hooks/_sidechain.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_run_registry.py"), "est_s": 3},
    "claim_audit/test_claim_route_b_offline.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/agents/kernel-design-impl.md", ".claude/settings.json", ".laiath/scripts/claim_funnel.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_handback.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/claim-pass-gate.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_sidechain.py"), "est_s": 3},
    # HOOK-CHANGE-TRIAGE 2026-11-29 guard-covers: run_tests.py covers gain claim-concurrency-guard.py; failure was "claim files a test reaches that its covers omit"; verdict: TEST-WRONG; evidence: .claude/hooks/tests/meta/test_runner_manifest.py:330-352; action: test edited.
    # HOOK-CHANGE-TRIAGE 2026-11-29 guard-import-covers: covers gain the modules claim-concurrency-guard.py imports; failure was test_r4_h_3 missing transitive covers; verdict: TEST-WRONG; evidence: .claude/hooks/tests/claim_audit/test_claim_b2_s4_s5_fixes.py:261-280; action: covers extended, no entry removed.
    "claim_audit/test_claim_pass_gate_hook.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_claim_register.py", ".claude/hooks/claim-pass-gate.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_handback.py", ".claude/settings.json", ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_claim_step.py", ".claude/hooks/claim-step-gate.py", ".claude/hooks/_sidechain.py", ".claude/hooks/claim-concurrency-guard.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_run_registry.py"), "est_s": 15},
    "claim_audit/test_claim_pass_gate_totality.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_author.py"), "est_s": 10},
    "claim_audit/test_claim_pass_gate_funnel.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_integrity.py", ".laiath/scripts/claim_funnel.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py"), "est_s": 6},
    "claim_audit/test_claim_pass_gate_differential.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_record.py", ".claude/hooks/tests/fixtures/claim_audit/claim_reference_model.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_claim_ladder.py"), "est_s": 16},
    "claim_audit/test_claim_pass_gate_differential_reconcile.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_record.py", ".claude/hooks/tests/fixtures/claim_audit/claim_reference_model.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_claim_ladder.py"), "est_s": 26},
    "claim_audit/test_claim_pass_gate_differential_several.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_record.py", ".claude/hooks/tests/fixtures/claim_audit/claim_reference_model.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_claim_ladder.py"), "est_s": 60},
    "claim_audit/test_claim_s5_fold.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_render.py",), "est_s": 1},
    "claim_audit/test_claim_stall_liveness.py": {
        "covers": (".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_author.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_handback.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_pass_gate.py", ".laiath/scripts/claim_funnel.py"), "est_s": 4},
    "claim_audit/test_claim_fold_model_parity.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/tests/fixtures/claim_audit/claim_reference_model.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_schema.py",), "est_s": 12},
    "claim_audit/test_claim_stop_totality.py": {
        "covers": (".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_step.py", ".laiath/scripts/claim_funnel.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_handback.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_render.py", ".claude/hooks/claim_schema.json",), "est_s": 3},
    "claim_audit/test_claim_stop_funnel.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_integrity.py", ".laiath/scripts/claim_funnel.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/claim_schema.json"), "est_s": 2},
    "claim_audit/test_claim_deny_text_contract.py": {
        "covers": (".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_render.py"), "est_s": 2},
    "claim_audit/test_claim_step_gate.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/claim-step-gate.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_handback.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/claim-author-register-gate.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_sidechain.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_run_registry.py"), "est_s": 6},
    # HOOK-CHANGE-TRIAGE 2026-11-29 guard-covers: run_tests.py covers gain claim-concurrency-guard.py; failure was "claim files a test reaches that its covers omit"; verdict: TEST-WRONG; evidence: .claude/hooks/tests/meta/test_runner_manifest.py:330-352; action: test edited.
    # HOOK-CHANGE-TRIAGE 2026-11-29 guard-import-covers: covers gain the modules claim-concurrency-guard.py imports; failure was test_r4_h_3 missing transitive covers; verdict: TEST-WRONG; evidence: .claude/hooks/tests/claim_audit/test_claim_b2_s4_s5_fixes.py:261-280; action: covers extended, no entry removed.
    "claim_audit/test_claim_step_gate_hook.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/claim-pass-gate.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/claim-step-gate.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_schema.py", ".claude/settings.json", ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_handback.py", ".claude/hooks/claim_schema.json", ".claude/hooks/claim-seal-key-provision.py", ".claude/hooks/_sidechain.py", ".claude/hooks/claim-concurrency-guard.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_run_registry.py"), "est_s": 10},
    "claim_audit/test_claim_step_differential.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/tests/fixtures/claim_audit/claim_reference_model.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py"), "est_s": 24},
    "claim_audit/test_claim_step_differential_long.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/tests/fixtures/claim_audit/claim_reference_model.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py"), "est_s": 60},
    "claim_audit/test_claim_step_funnel.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_integrity.py", ".laiath/scripts/claim_funnel.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/claim_schema.json"), "est_s": 5},
    "claim_audit/test_claim_step_mutants.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py"), "est_s": 10},
    "claim_audit/test_claim_stdin_cap.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_handback.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/claim-write-observer.py", ".claude/hooks/claim-step-gate.py", ".claude/hooks/claim-main-stop.py", ".claude/hooks/claim-dispatch-gate.py", ".claude/hooks/claim-author-hold.py", ".claude/hooks/claim-author-register-gate.py", ".claude/hooks/claim-verdict-recorder.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/claim-pass-gate.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_sidechain.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_run_registry.py"), "est_s": 5},
    "claim_audit/test_claim_b3_s6_s7_fixes.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py", ".laiath/scripts/claim_funnel.py", ".claude/hooks/claim_schema.json"), "est_s": 3},
    "claim_audit/test_claim_example_and_research_text.py": {
        "covers": (".claude/hooks/_claim_author.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_gate.py",
                   ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_pass_gate.py",
                   ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py",
                   ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py", ".laiath/scripts/claim_funnel.py",
                   ".claude/hooks/claim_schema.json", "CLAUDE.md", "docs/harness/claim-entry-example.md", ".claude/agents/research.md"),
        "est_s": 2},
    "claim_audit/test_handback_verdict_and_register_hold.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/agents/claim-audit-dispatcher.md", ".claude/agents/claim-reviewer.md",
                   ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_fold.py",
                   ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_record.py",
                   ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py",
                   ".claude/hooks/_claim_stdin.py",
                   ".claude/hooks/_handback.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py",
                   ".claude/hooks/claim-author-register-gate.py", ".claude/hooks/claim_schema.json",
                   "docs/harness/claim-entry-example.md", ".claude/hooks/_sidechain.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_run_registry.py"),
        "est_s": 2},
    "claim_audit/test_claim_sweeps.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py", ".laiath/scripts/claim_funnel.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/tests/claim_audit/_regex_sweep.py", ".claude/hooks/tests/claim_audit/_json_lint.py"),
        "est_s": 10},
    "laiath_scripts/test_stage_io_confirmation_hint.py": {
        "covers": (".laiath/scripts/stage_io.py", ".laiath/stage-io.json", ".claude/hooks/_valid_pause.py", ".claude/hooks/_entry_capture.py"), "est_s": 2},
    "laiath_scripts/smoke_design_scaffold_skip.py": {
        "kind": "script",
        "covers": (".laiath/scripts/task.py", ".laiath/scripts/task_store.py",
                   ".laiath/scripts/task_cmds.py", ".laiath/scripts/task_laiath.py"), "est_s": 1},
    "laiath_scripts/smoke_touched_files_filter.py": {
        "kind": "script",
        "covers": (".laiath/scripts/task.py", ".laiath/scripts/task_store.py",
                   ".laiath/scripts/task_cmds.py", ".laiath/scripts/task_laiath.py"), "est_s": 1},
    "meta/test_runner_manifest.py": {
        "covers": (".claude/hooks/tests/run_tests.py",), "est_s": 8},
    # HOOK-CHANGE-TRIAGE 2026-12-28 MANIFEST row added for test_pitfall_alignment.py; failure was "none (new coverage)"; verdict: ADDED.
    "meta/test_pitfall_alignment.py": {
        "covers": ("docs/harness/pitfall-reachability-audit.md", "docs/harness/pitfalls.yaml",
                   "docs/harness/runner-error-playbook.md", ".claude/commands/laiath/start-laiath-api.md",
                   ".claude/agents/debug.md", ".claude/agents/runner.md", ".claude/agents/executor.md",
                   ".claude/agents/plan.md", ".claude/agents/check.md"), "est_s": 2},
    # HOOK-CHANGE-TRIAGE 2026-12-22 MANIFEST row added for test_restrictive_wording_lint.py; failure was "none (new coverage)"; verdict: ADDED.
    "meta/test_restrictive_wording_lint.py": {
        "covers": (".claude/agents/claim-audit-dispatcher.md", ".claude/agents/kernel-implement.md", ".claude/agents/kernel-design-impl.md", ".claude/commands/laiath/rules-reminder.md", ".laiath/workflow.md", "CLAUDE.md", "AGENTS.md"), "est_s": 2},
    # HOOK-CHANGE-TRIAGE 2026-12-22 MANIFEST row added for test_inject_doc_resolve.py; failure was "none (new coverage)"; verdict: ADDED.
    # HOOK-CHANGE-TRIAGE 2026-12-22 step 3/5: covers gain the resolver check test, the reachability test and its baseline; failure was "changed files not covered by any MANIFEST entry (full run)"; verdict: TEST-WRONG.
    # HOOK-CHANGE-TRIAGE 2026-12-28 MANIFEST row added for test_pitfall_dispatch.py; failure was "none (new coverage)"; verdict: ADDED.
    "inject_suites/test_pitfall_dispatch.py": {
        "covers": (".claude/hooks/inject-subagent-context.py", ".claude/hooks/_pitfalls.py",
                   "docs/harness/pitfalls.yaml", "docs/harness/hook-injection-methodology.md"), "est_s": 8},
    "inject_suites/test_inject_doc_resolve.py": {
        "covers": (".claude/hooks/inject-subagent-context.py", ".laiath/scripts/doc_resolve.py",
                   ".laiath/scripts/tests/test_doc_resolve_check.py", ".laiath/scripts/tests/test_doc_reachability.py",
                   ".laiath/scripts/tests/doc-orphans-baseline.txt",
                   # HOOK-CHANGE-TRIAGE 2026-12-22 step 6: covers gain the task.py context-mode test; failure was "changed files not covered by any MANIFEST entry (full run)"; verdict: TEST-WRONG.
                   ".laiath/scripts/tests/test_task_context_mode.py",
                   # HOOK-CHANGE-TRIAGE 2026-12-22 step 7: covers gain the context_load resolver test and context-types.json; failure was "changed files not covered by any MANIFEST entry (full run)"; verdict: TEST-WRONG.
                   ".laiath/scripts/tests/test_context_load_resolver.py", ".laiath/scripts/context_load.py",
                   ".laiath/context-types.json"), "est_s": 8},
    # HOOK-CHANGE-TRIAGE 2026-12-22 step 7 MANIFEST row added for test_loaded_audit.py; failure was "none (new coverage)"; verdict: ADDED.
    "core_gates/test_loaded_audit.py": {
        "covers": (".claude/hooks/subagent-loaded-audit.py", ".claude/settings.json"), "est_s": 3},
    "meta/test_telemetry_isolation.py": {
        "covers": (".claude/hooks/tests/run_tests.py", ".claude/hooks/tests/conftest.py",
                   ".claude/hooks/_hook_errors.py"), "est_s": 1},
    "meta/test_runner_selectors.py": {
        "covers": (".claude/hooks/tests/run_tests.py", ".claude/hooks/tests/_source_order.py"), "est_s": 2},
    "meta/test_runner_one_test.py": {
        "covers": (".claude/hooks/tests/run_tests.py",), "est_s": 6},
    "meta/test_tmp_root.py": {
        "covers": (".claude/hooks/tests/run_tests.py",
                   ".claude/hooks/tests/_hooksnapshot.py", ".claude/hooks/tests/_tmpscope.py"), "est_s": 6},
    # HOOK-CHANGE-TRIAGE 2026-12-24 tmp-layout MANIFEST rows added for test_tmp_layout_drift.py and test_session_start_tmp_layout.py; failure was "none (new coverage)"; verdict: ADDED.
    "meta/test_tmp_layout_drift.py": {
        "covers": (".claude/hooks/_tmp_layout.py", ".laiath/scripts/laiath_tmp.py"), "est_s": 3},
    # HOOK-CHANGE-TRIAGE 2026-12-24 MANIFEST row added for test_post_step_done_audit_state.py; failure was "none (new coverage)"; verdict: ADDED.
    "test_post_step_done_audit_state.py": {
        "covers": (".claude/hooks/post-step-done-audit-reminder.py", ".claude/hooks/_tmp_layout.py"), "est_s": 3},
    "test_session_start_tmp_layout.py": {
        "covers": (".claude/hooks/session-start.py", ".claude/hooks/_tmp_layout.py", ".laiath/scripts/laiath_tmp.py"), "est_s": 4},
    "meta/test_snapshot_settle.py": {
        "covers": (".claude/hooks/tests/run_tests.py",
                   ".claude/hooks/tests/_hooksnapshot.py", ".claude/hooks/tests/_tmpscope.py"), "est_s": 9},
    # Flat (not yet area-grouped) tests. Most of these are not yet on the
    # `_hookharness` snapshot -- see `meta/test_runner_manifest.py`'s
    # `LEGACY_LIVE_TREE_TESTS`.
    "test_handback_delivery.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_handback.py", ".claude/hooks/subagent-live-gate.py",
                   ".claude/hooks/claim-author-hold.py", ".claude/hooks/stop-gate.py",
                   ".claude/hooks/_subagent_live.py",
                   ".claude/hooks/claim-author-register-gate.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_sidechain.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_entry_capture.py", ".claude/hooks/_run_registry.py"), "est_s": 3},
    "test_handback_hostile_records.py": {
        "covers": (".claude/hooks/_handback.py", ".claude/hooks/audit-loop-enforcer.py",
                   ".claude/hooks/subtask-autoclose.py", ".claude/hooks/_valid_pause.py"), "est_s": 5},
    "test_entry_capture.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_entry_capture.py", ".claude/hooks/claim-handback-ledger.py",
                   ".claude/hooks/tests/test_entry_capture.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_handback.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_sidechain.py"), "est_s": 3},
    "test_entries_cli.py": {
        "covers": (".laiath/scripts/entries.py", ".claude/hooks/tests/test_entries_cli.py"), "est_s": 6},
    "test_audit_loop_handback.py": {
        "kind": "pytest",
        "covers": (".claude/hooks/audit-loop-enforcer.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_entry_capture.py"), "est_s": 1},
    "test_hook_message_shape_core_gates.py": {
        # HOOK-CHANGE-TRIAGE 2026-12-22 task-isolation: check-gate-enforcer.py now imports _task_pointer inside main(); the snapshot lacked it, so main() hook_error-exited silently and 5 shape tests saw no block; verdict: TEST-WRONG (manifest covers); evidence: 5 errors 'NoneType' not subscriptable passing in checkout, failing in snapshot; action: covers extended.
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/audit-recursion-guard.py", ".claude/hooks/check-gate-enforcer.py",
                   ".claude/hooks/debug-capture-gate.py", ".claude/hooks/headless-main-gate.py",
                   ".claude/hooks/implement-dispatch-gate.py", ".claude/hooks/implement-tests-gate.py",
                   ".claude/hooks/audit-loop-enforcer.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_entry_capture.py"), "est_s": 20},
    "test_check_gate_enforcer.py": {
        # HOOK-CHANGE-TRIAGE 2026-12-22 task-isolation: check-gate-enforcer.py imports _task_pointer in main(); missing from the snapshot -> silent hook_error exit, 26 errors + 2 failures; verdict: TEST-WRONG (manifest covers); evidence: 66 tests OK run directly, FAIL via run_tests snapshot; action: covers extended.
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/check-gate-enforcer.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_entry_capture.py", ".claude/hooks/_hook_errors.py"), "est_s": 1},
    "test_debug_capture_gate.py": {
        "covers": (".claude/hooks/debug-capture-gate.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_entry_capture.py"), "est_s": 5},
    "test_debug_capture_gate_reg.py": {
        "covers": (".claude/hooks/debug-capture-gate.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_entry_capture.py"), "est_s": 5},
    "test_capture_first_signals.py": {
        "covers": (".claude/hooks/debug-capture-gate.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_entry_capture.py"), "est_s": 15},
    "test_headless_done_audit_off.py": {
        "covers": (".claude/hooks/post-task-done-audit-reminder.py",
                   ".claude/hooks/post-step-done-audit-reminder.py",
                   ".claude/hooks/stop-audit-enforcer.py"), "est_s": 1},
    "test_headless_goal_guard.py": {
        "covers": (".claude/hooks/headless-goal-guard.py",), "est_s": 1},
    "test_headless_main_gate.py": {
        "kind": "pytest",
        "covers": (".claude/hooks/headless-main-gate.py",), "est_s": 1},
    "test_hook_compile_check.py": {
        "kind": "pytest",
        "covers": (".claude/hooks/hook-compile-check.py",), "est_s": 1},
    "test_hook_errors.py": {
        "kind": "pytest",
        "covers": (".claude/hooks/_hook_errors.py",), "est_s": 4},
    "test_conftest_env_pins.py": {
        "covers": (".claude/hooks/tests/conftest.py",), "est_s": 2},
    "test_implement_dispatch_gate.py": {
        "covers": (".claude/hooks/implement-dispatch-gate.py", ".laiath/scripts/pr_impact.py",
                   ".laiath/scripts/pr_review.py", ".laiath/scripts/tests/_test_pr_impact.py"), "est_s": 60},
    "test_implement_dispatch_gate_replay.py": {
        "covers": (".claude/hooks/implement-dispatch-gate.py",), "est_s": 2},
    "test_implement_tests_gate.py": {
        "covers": (".claude/hooks/implement-tests-gate.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_entry_capture.py"), "est_s": 4},
    "test_inject_headless_cap.py": {
        "kind": "pytest",
        "covers": (".claude/hooks/inject-subagent-context.py", ".laiath/scripts/check_verdict.py", ".claude/hooks/_agent_types.py"), "est_s": 4},
    "test_inject_local_model_strip.py": {
        "kind": "pytest",
        "covers": (".claude/hooks/inject-subagent-context.py", ".claude/hooks/_agent_types.py"), "est_s": 4},
    "test_inject_write_path_advisory.py": {
        "kind": "pytest",
        "covers": (".claude/hooks/inject-subagent-context.py", ".claude/hooks/plan-write-gate.py", ".claude/hooks/_agent_types.py"), "est_s": 6},
    "test_kernel_routing_gate.py": {
        "covers": (".claude/hooks/kernel-routing-gate.py",), "est_s": 1},
    "test_stop_audit_enforcer.py": {
        "covers": (".claude/hooks/stop-audit-enforcer.py",), "est_s": 1},
    "test_no_prose_verdict.py": {
        "kind": "pytest",
        "covers": (".claude/hooks/_handback.py",
                   ".claude/hooks/ralph-loop.py",
                   ".claude/hooks/check-gate-enforcer.py",
                   ".claude/hooks/subtask-autoclose.py",
                   ".claude/hooks/implement-dispatch-gate.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_entry_capture.py"), "est_s": 1},
    "test_plan_explore_budget.py": {
        "kind": "pytest",
        "covers": (".claude/hooks/plan-explore-budget.py", ".claude/hooks/_agent_types.py"), "est_s": 28},
    "smoke_plan_write_gate.py": {
        "kind": "script",
        "covers": (".claude/hooks/plan-write-gate.py", ".claude/hooks/_agent_types.py"), "est_s": 4},
    "test_post_reminder_hooks.py": {
        "covers": (".claude/hooks/post-code-review-reminder.py",
                   ".claude/hooks/post-test-marker-reminder.py"), "est_s": 1},
    "test_p0_settings_and_guards.py": {
        "covers": (".claude/hooks/_claim_integrity.py", ".claude/hooks/protected-path-gate.py"), "est_s": 8},
    "test_post_testset_lint.py": {
        "covers": (".claude/hooks/post-testset-lint.py",), "est_s": 1},
    "test_pre_push_harness_check.py": {
        "covers": (".claude/hooks/pre-push-harness-check.py",), "est_s": 1},
    "test_protected_path_gate.py": {
        "kind": "pytest",
        "covers": (".claude/hooks/protected-path-gate.py",), "est_s": 120, "timeout_s": 600},
    "test_protected_path_home_state.py": {
        "kind": "pytest",
        "covers": (".claude/hooks/protected-path-gate.py",), "est_s": 8},
    "test_protected_path_scratch.py": {
        "kind": "pytest",
        "covers": (".claude/hooks/protected-path-gate.py",), "est_s": 10},
    "test_ralph_loop_gate_clear.py": {
        "covers": (".claude/hooks/ralph-loop.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_entry_capture.py"), "est_s": 1},
    "test_ralph_loop_dispatched_dir.py": {"covers": (".claude/hooks/ralph-loop.py",), "est_s": 3},
    "test_phase_audit_enforcer.py": {"covers": (".claude/hooks/phase-audit-enforcer.py",), "est_s": 5},
    "test_research_task_stop_hooks.py": {
        "covers": (".claude/hooks/stop-audit-enforcer.py",
                   ".claude/hooks/phase-audit-enforcer.py"), "est_s": 2},
    "test_session_start_current_task.py": {
        "covers": (".claude/hooks/session-start.py",
                   ".claude/hooks/inject-workflow-context.py"), "est_s": 2},
    "test_session_start_oss_parity.py": {
        "covers": (".claude/hooks/session-start.py",), "est_s": 8},
    "test_session_start_preflight.py": {
        "covers": (".claude/hooks/session-start.py",), "est_s": 2},
    "test_session_start_ref_repos.py": {
        "covers": (".claude/hooks/session-start.py",), "est_s": 1},
    "test_subtask_autoclose.py": {
        "covers": (".claude/hooks/subtask-autoclose.py", ".claude/hooks/_subagent_live.py"), "est_s": 3},
    "test_debug_graph_autoflip.py": {
        "covers": (".claude/hooks/debug-graph-autoflip.py", ".claude/hooks/_handback.py"), "est_s": 3},
    "test_verdict_corpus.py": {
        "kind": "pytest",
        # HOOK-CHANGE-TRIAGE 2026-12-22 task-isolation: the in-process check-gate-enforcer now imports _task_pointer in main(); missing from the snapshot -> hook_error exit, 4 corpus tests saw 'allow'; verdict: TEST-WRONG (manifest covers); action: covers extended.
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/ralph-loop.py",
                   ".claude/hooks/subtask-autoclose.py",
                   ".claude/hooks/check-gate-enforcer.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_entry_capture.py"), "est_s": 6},
    "core_gates/test_author_register_route.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/claim-author-register-gate.py", ".claude/hooks/_claim_register.py",
                   ".claude/hooks/_claim_author.py",
                   ".claude/hooks/_claim_fold.py",
                   ".claude/hooks/_claim_ledger.py",
                   ".claude/hooks/_claim_record.py", ".claude/hooks/_handback.py",
                   ".claude/hooks/_claim_render.py",
                   ".claude/hooks/_claim_schema.py",
                   ".claude/hooks/_claim_stdin.py",
                   ".claude/hooks/_hook_errors.py",
                   ".claude/hooks/_safe_io.py", ".claude/hooks/_sidechain.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_entry_capture.py", ".claude/hooks/_run_registry.py"), "est_s": 1},
    "option_pipeline/test_stop_cofire_and_background_wait.py": {
        "covers": (".claude/hooks/stop-gate.py",
                   ".claude/hooks/_option_pipeline.py",
                   ".claude/hooks/_claim_ledger.py"), "est_s": 5},
    # ---- Registered claim-audit and option-pipeline test files ---------------
    "claim_audit/test_claim_author_text.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py",
                   ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py",
                   ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_handback.py",
                   ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_sidechain.py",
                   ".claude/hooks/claim-author-hold.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_run_registry.py"), "est_s": 10},
    "claim_audit/test_claim_c2_round.py": {
        "covers": (".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_ledger.py",
                   ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py",
                   ".claude/hooks/_claim_schema.py", ".claude/hooks/_handback.py", ".claude/hooks/_hook_errors.py",
                   ".claude/hooks/_safe_io.py", ".claude/hooks/_sidechain.py", ".claude/hooks/claim_schema.json"), "est_s": 10},
    "claim_audit/test_claim_c4_debt.py": {
        "covers": (".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_schema.py",
                   ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_sidechain.py",
                   ".claude/hooks/claim_schema.json"), "est_s": 10},
    "claim_audit/test_claim_covers_gate.py": {
        "covers": (".claude/hooks/_claim_author.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py",
                   ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_pass_gate.py",
                   ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py",
                   ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_handback.py",
                   ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_sidechain.py",
                   ".claude/hooks/claim_schema.json", ".laiath/scripts/claim_files_migrate.py"), "est_s": 10},
    "claim_audit/test_claim_deny_actionable_hg129.py": {
        "covers": (".claude/hooks/_claim_author.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py",
                   ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_pass_gate.py",
                   ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py",
                   ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_step.py", ".claude/hooks/claim_schema.json"), "est_s": 10},
    "test_hg129_gate_texts.py": {
        "covers": (".claude/hooks/headless-main-gate.py", ".claude/hooks/implement-dispatch-gate.py",
                   ".claude/hooks/plan-write-gate.py", ".claude/hooks/subtask-autoclose.py", ".claude/hooks/_agent_types.py"), "est_s": 3},
    "claim_audit/test_claim_covers_schema.py": {
        "covers": (".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_schema.py",
                   ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_sidechain.py",
                   ".claude/hooks/claim_schema.json"), "est_s": 10},
    "claim_audit/test_claim_fold_lifecycle_parity.py": {
        "covers": (".claude/hooks/_claim_author.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_gate.py",
                   ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_record.py",
                   ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py",
                   ".claude/hooks/_claim_stop.py", ".claude/hooks/_handback.py", ".claude/hooks/_hook_errors.py",
                   ".claude/hooks/_safe_io.py", ".claude/hooks/_sidechain.py", ".claude/hooks/claim_schema.json",
                   ".claude/hooks/tests/fixtures/claim_audit/claim_reference_model.py"), "est_s": 60},
    "claim_audit/test_claim_fold_states.py": {
        "covers": (".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_schema.py",
                   ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_sidechain.py",
                   ".claude/hooks/claim_schema.json"), "est_s": 10},
    "claim_audit/test_claim_quorum_fallback.py": {
        "covers": (".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_schema.py",
                   ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_sidechain.py",
                   ".claude/hooks/claim_schema.json", ".claude/hooks/tests/claim_audit/test_claim_fold_states.py"), "est_s": 3},
    "claim_audit/test_claim_gate_c4_and_options.py": {
        "covers": (".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_ledger.py",
                   ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py",
                   ".claude/hooks/_claim_schema.py", ".claude/hooks/_handback.py", ".claude/hooks/_hook_errors.py",
                   ".claude/hooks/_safe_io.py", ".claude/hooks/_sidechain.py", ".claude/hooks/claim_schema.json"), "est_s": 10},
    "claim_audit/test_claim_handoff_notice.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py",
                   ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py",
                   ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_handback.py",
                   ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_sidechain.py",
                   ".claude/hooks/claim-author-hold.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_run_registry.py"), "est_s": 10},
    "claim_audit/test_claim_hold_types.py": {
        "covers": (".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_gate.py",
                   ".claude/hooks/_claim_ladder.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_pass_gate.py",
                   ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py",
                   ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_handback.py",
                   ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_sidechain.py",
                   ".claude/hooks/claim_schema.json"), "est_s": 10},
    "claim_audit/test_claim_inline_file_back.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_gate.py",
                   ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_register.py",
                   ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_stdin.py",
                   ".claude/hooks/_handback.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py",
                   ".claude/hooks/_sidechain.py", ".claude/hooks/claim-author-register-gate.py",
                   ".claude/hooks/claim-dispatch-gate.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_run_registry.py"), "est_s": 10},
    "claim_audit/test_claim_ladder_refute.py": {
        "covers": (".claude/hooks/_claim_author.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py",
                   ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ladder.py",
                   ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_record.py",
                   ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py",
                   ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_handback.py",
                   ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_sidechain.py",
                   ".claude/hooks/claim_schema.json", ".laiath/scripts/claim_funnel.py"), "est_s": 10},
    "claim_audit/test_claim_fold_adaptive_seat.py": {
        "covers": (".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py",
                   ".claude/hooks/_claim_schema.py", ".claude/hooks/claim_schema.json"), "est_s": 10},
    "claim_audit/test_claim_ledger_lock_telemetry.py": {
        "covers": (".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_record.py",
                   ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py",
                   ".claude/hooks/claim_schema.json"), "est_s": 10},
    "claim_audit/test_claim_step_task_resolution.py": {
        "covers": (".claude/hooks/_claim_author.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py",
                   ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_pass_gate.py",
                   ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py",
                   ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_step.py", ".claude/hooks/claim_schema.json"), "est_s": 5},
    "test_inject_gate_requirement.py": {
        "covers": (".claude/hooks/inject-subagent-context.py", ".laiath/scripts/claim_funnel.py"), "kind": "pytest", "est_s": 10},
    "claim_audit/test_claim_ledger_debt.py": {
        "covers": (".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_record.py",
                   ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py",
                   ".claude/hooks/_handback.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py",
                   ".claude/hooks/_sidechain.py", ".claude/hooks/claim_schema.json"), "est_s": 10},
    "claim_audit/test_claim_lifecycle_liveness.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py",
                   ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ladder.py",
                   ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_record.py",
                   ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py",
                   ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_handback.py",
                   ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_sidechain.py",
                   ".claude/hooks/claim-handback-ledger.py", ".claude/hooks/claim_schema.json",
                   ".claude/hooks/tests/fixtures/claim_audit/claim_reference_model.py",
                   ".laiath/scripts/claim_funnel.py", ".claude/hooks/_entry_capture.py"), "est_s": 60},
    "claim_audit/test_claim_materiality.py": {
        "covers": (".claude/hooks/_claim_author.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py",
                   ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ladder.py",
                   ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_record.py",
                   ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py",
                   ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_handback.py",
                   ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_sidechain.py",
                   ".claude/hooks/claim_schema.json", ".laiath/scripts/claim_funnel.py"), "est_s": 10},
    "claim_audit/test_claim_pass_gate_stale.py": {
        "covers": (".claude/hooks/_claim_author.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py",
                   ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_pass_gate.py",
                   ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py",
                   ".claude/hooks/_claim_schema.py", ".claude/hooks/_handback.py", ".claude/hooks/_hook_errors.py",
                   ".claude/hooks/_safe_io.py", ".claude/hooks/_sidechain.py", ".claude/hooks/claim_schema.json"), "est_s": 10},
    "claim_audit/test_claims_yaml_task_dir.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_ledger.py",
                   ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py",
                   ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_stdin.py", ".claude/hooks/_handback.py",
                   ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_sidechain.py",
                   ".claude/hooks/claim-dispatch-gate.py", ".claude/hooks/claim_schema.json"), "est_s": 5},
    "claim_audit/test_claim_persist_lock.py": {
        "covers": (".claude/hooks/_task_pointer.py", ".claude/hooks/_claim_author.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py",
                   ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ladder.py",
                   ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_record.py",
                   ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py",
                   ".claude/hooks/_claim_stdin.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py",
                   ".claude/hooks/_handback.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py",
                   ".claude/hooks/_sidechain.py", ".claude/hooks/claim-author-register-gate.py",
                   ".claude/hooks/claim-dispatch-gate.py", ".claude/hooks/claim_schema.json",
                   ".laiath/scripts/claim_funnel.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_run_registry.py"), "est_s": 10},
    "claim_audit/test_claim_reconcile_launch.py": {
        "covers": (".claude/hooks/_claim_author.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ladder.py",
                   ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_register.py",
                   ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_stop.py",
                   ".claude/hooks/_handback.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py",
                   ".claude/hooks/_sidechain.py", ".claude/hooks/claim_schema.json",
                   ".claude/hooks/tests/fixtures/claim_audit/claim_reference_model.py"), "est_s": 60},
    "claim_audit/test_claim_register_flow_mapping.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_hook_errors.py",
                   ".claude/hooks/_safe_io.py", ".claude/hooks/_sidechain.py", ".claude/hooks/claim_schema.json"), "est_s": 5},
    "claim_audit/test_claim_register_stamp_nested.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_hook_errors.py",
                   ".claude/hooks/_safe_io.py", ".claude/hooks/_sidechain.py", ".claude/hooks/claim_schema.json"), "est_s": 10},
    "claim_audit/test_claim_render_handback.py": {
        "covers": (".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py",
                   ".claude/hooks/_claim_schema.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py",
                   ".claude/hooks/_sidechain.py", ".claude/hooks/claim_schema.json"), "est_s": 10},
    "claim_audit/test_claim_round_open.py": {
        "covers": (".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_ledger.py",
                   ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py",
                   ".claude/hooks/_claim_schema.py", ".claude/hooks/_handback.py", ".claude/hooks/_hook_errors.py",
                   ".claude/hooks/_safe_io.py", ".claude/hooks/_sidechain.py", ".claude/hooks/claim_schema.json",
                   ".claude/hooks/tests/fixtures/claim_audit/claim_reference_model.py"), "est_s": 60},
    "claim_audit/test_claim_rule_reachability.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py",
                   ".claude/hooks/_claim_stdin.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py",
                   ".claude/hooks/_sidechain.py", ".claude/hooks/audit-recursion-guard.py",
                   ".claude/hooks/claim_schema.json", ".claude/hooks/inject-subagent-context.py",
                   ".laiath/scripts/gen_claim_text.py",
                   ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_record.py"), "est_s": 10},
    "claim_audit/test_claim_step_deny_text.py": {
        "covers": (".claude/hooks/_claim_author.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py",
                   ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ladder.py",
                   ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_record.py",
                   ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py",
                   ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_handback.py",
                   ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_sidechain.py",
                   ".claude/hooks/claim_schema.json", ".laiath/scripts/claim_funnel.py"), "est_s": 10},
    "claim_audit/test_claim_step_gate_fixes.py": {
        "covers": (".claude/hooks/_claim_author.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py",
                   ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_pass_gate.py",
                   ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py",
                   ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_step.py", ".claude/hooks/_handback.py",
                   ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_sidechain.py",
                   ".claude/hooks/claim_schema.json", ".laiath/scripts/claim_files_migrate.py"), "est_s": 10},
    "claim_audit/test_claim_main_stop_dispatcher.py": {
        "covers": (".claude/hooks/_claim_stop.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py",
                   ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_record.py", ".claude/hooks/_handback.py", ".claude/hooks/_option_pipeline.py",
                   ".claude/hooks/_claim_ladder.py", ".claude/hooks/claim_schema.json", ".claude/hooks/tests/claim_audit/test_claim_stop_refuted.py"), "est_s": 2},
    "claim_audit/test_claim_main_stop_decided_notice.py": {
        "covers": (".claude/hooks/_claim_author.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_gate.py",
                   ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_step.py",
                   ".laiath/scripts/claim_funnel.py",".claude/hooks/_subagent_live.py", ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_claim_fold.py", ".claude/hooks/_claim_ledger.py",
                   ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_record.py",
                   ".claude/hooks/_claim_ladder.py", ".claude/hooks/claim_schema.json", ".claude/hooks/tests/claim_audit/test_claim_stop_refuted.py"), "est_s": 2},
    "claim_audit/test_claim_stop_refuted.py": {
        "covers": (".claude/hooks/_claim_author.py", ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_fold.py",
                   ".claude/hooks/_claim_gate.py", ".claude/hooks/_claim_integrity.py", ".claude/hooks/_claim_ladder.py",
                   ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_pass_gate.py", ".claude/hooks/_claim_record.py",
                   ".claude/hooks/_claim_register.py", ".claude/hooks/_claim_render.py", ".claude/hooks/_claim_schema.py",
                   ".claude/hooks/_claim_step.py", ".claude/hooks/_claim_stop.py", ".claude/hooks/_handback.py",
                   ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_sidechain.py",
                   ".claude/hooks/claim_schema.json",
                   ".claude/hooks/tests/fixtures/claim_audit/claim_reference_model.py",
                   ".laiath/scripts/claim_funnel.py"), "est_s": 60},
    "core_gates/test_find_repo_root_worktree.py": {
        "covers": (".claude/hooks/audit-loop-enforcer.py", ".claude/hooks/kernel-routing-gate.py",
                   ".claude/hooks/post-merge-followup-check.py", ".claude/hooks/post-step-done-audit-reminder.py",
                   ".claude/hooks/post-task-done-audit-reminder.py", ".claude/hooks/pre-push-harness-check.py"),
        "est_s": 8},
    "core_gates/test_check_doc_tier.py": {
        "covers": (".claude/hooks/check-doc-tier.py",), "est_s": 10},
    "core_gates/test_tmp_location_lint.py": {
        "covers": (".claude/rules/environment-and-shell.md", ".laiath/scripts/laiath_tmp.py",
                   ".laiath/scripts/task_laiath.py", ".claude/hooks/plan-write-gate.py", ".claude/hooks/_agent_types.py"), "est_s": 8},
    "core_gates/test_playbook_rule_cites.py": {
        "covers": ("docs/playbooks/hook-script-playbook.md", "docs/standards/hook-script-programming-standard.md"), "est_s": 8},
    "core_gates/test_claim_canon_lint.py": {
        "covers": (".claude/hooks/_task_pointer.py", "docs/harness/claim-authoring-unified.md", ".claude/hooks/claim_schema.json",
                   "docs/harness/claim-audit-hook-gate-mechanism.md",
                   ".claude/hooks/inject-subagent-context.py", ".claude/hooks/plan-write-gate.py",
                   ".claude/hooks/claim-step-gate.py", ".claude/hooks/claim-pass-gate.py",
                   ".claude/hooks/README.md",
                   ".laiath/scripts/gen_claim_text.py", ".claude/settings.json",
                   "CLAUDE.md", "AGENTS.md", ".claude/agents/claim-audit-dispatcher.md",
                   ".claude/agents/red-team.md", ".claude/agents/check.md",
                   ".claude/agents/kernel-design-impl.md", ".claude/agents/plan.md",
                   ".claude/agents/debug.md", ".claude/agents/kernel-perf-optimization.md",
                   ".claude/agents/profiling.md", ".claude/agents/scope.md",
                   ".claude/agents/references/scope-pr-and-capabilities.md",
                   ".claude/agents/research.md",
                   ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_render.py",
                   ".claude/hooks/_claim_fold.py",
                   ".claude/hooks/_claim_cite.py", ".claude/hooks/_claim_gate.py",
                   ".claude/hooks/_claim_ledger.py", ".claude/hooks/_claim_pass_gate.py",
                   ".claude/hooks/_claim_record.py", ".claude/hooks/_claim_register.py",
                   ".claude/hooks/_claim_stdin.py", ".claude/hooks/_claim_step.py",
                   ".claude/hooks/_handback.py", ".claude/hooks/_hook_errors.py",
                   ".claude/hooks/_safe_io.py", ".claude/hooks/_sidechain.py",
                   ".claude/hooks/_option_pipeline_conduct.json",
                   ".claude/commands/laiath/references/validation-testset-a-gating-and-design.md",
                   "docs/harness/claim-entry-example.md",
                   ".claude/hooks/tests/claim_audit/test_claim_state_table.py",
                   ".claude/hooks/tests/claim_audit/test_ca2_step_gate.py",
                   ".claude/hooks/tests/fixtures/claim_audit/claim_reference_model.py",
                   "docs/harness/modules/option-pipeline-v2-state-and-decisions.md",
                   ".claude/hooks/tests/option_pipeline/test_author_cards_decision_recording.py",
                   ".claude/hooks/claim-author-register-gate.py",
                   ".claude/hooks/_claim_author.py",
                   ".claude/hooks/_claim_stop.py",
                   ".claude/hooks/_claim_ladder.py",
                   ".laiath/scripts/claim_funnel.py",
                   "skills/governance/telemetry-forensics/SKILL.md",
                   ".claude/commands/laiath/telemetry-audit.md",
                   ".claude/hooks/tests/claim_audit/test_claim_author_totality.py",
                   ".claude/hooks/tests/claim_audit/test_claim_author_hold_hook.py",
                   "docs/harness/scope-stage.md",
                   ".claude/hooks/tests/claim_audit/test_claim_p1_gate_semantics.py",
                   ".claude/hooks/tests/claim_audit/test_claim_route_b_offline.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_rule_card.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/_entry_capture.py", ".claude/hooks/_run_registry.py"), "est_s": 10},
    "core_gates/test_claim_role_totality.py": {
        "covers": (".claude/hooks/_claim_register.py", ".claude/hooks/_claim_schema.py", ".claude/hooks/_claim_stdin.py",
                   ".claude/hooks/_hook_errors.py", ".claude/hooks/_safe_io.py", ".claude/hooks/_sidechain.py",
                   ".claude/hooks/audit-recursion-guard.py", ".claude/hooks/claim_schema.json",
                   "docs/harness/claim-authoring-unified.md"), "est_s": 10},
    "core_gates/test_no_pause_rule_owner.py": {
        "covers": ("CLAUDE.md", ".claude/commands/laiath/rules-reminder.md",
                   "docs/harness/pause-rule-policy.md", ".laiath/workflow.md"), "est_s": 10},
    "option_pipeline/test_announce_live_work.py": {
        "covers": (".claude/hooks/stop-gate.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_valid_pause.py"), "est_s": 10},
    "option_pipeline/test_stop_release_paths.py": {
        "covers": (".claude/hooks/_option_pipeline.py", ".claude/hooks/stop-gate.py"), "est_s": 5},
    "option_pipeline/test_user_msg_binding.py": {
        "covers": (".claude/hooks/_option_pipeline.py", ".claude/hooks/_valid_pause.py", ".claude/hooks/stop-gate.py"), "est_s": 4},
    "option_pipeline/test_stop_audit_user_pause_caps.py": {
        "covers": (".claude/hooks/_option_pipeline.py", ".claude/hooks/stop-gate.py", ".claude/hooks/_valid_pause.py"), "est_s": 5},
    "option_pipeline/test_stop_ready_items_and_item_binding.py": {
        "covers": (".claude/hooks/_option_pipeline.py", ".claude/hooks/subtask-run-bind.py", ".claude/hooks/subtask-autoclose.py"), "est_s": 6},
    "option_pipeline/test_run_registry_read.py": {
        "covers": (".claude/hooks/_valid_pause.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_run_registry.py"), "est_s": 5},
    "option_pipeline/test_run_registry_s8.py": {
        "covers": (".claude/hooks/_valid_pause.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_run_registry.py"), "est_s": 3},
    "option_pipeline/test_run_registry_replay.py": {
        "covers": (".claude/hooks/_valid_pause.py", ".claude/hooks/_subagent_live.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_run_registry.py", ".claude/hooks/run-registry-record.py"), "est_s": 60},
    "option_pipeline/test_run_registry_rec.py": {
        "covers": (".claude/hooks/_run_registry.py", ".claude/hooks/run-registry-record.py"), "est_s": 5},
    "option_pipeline/test_run_registry_adopt.py": {
        "covers": (".claude/hooks/_run_registry.py", ".laiath/scripts/run_registry_shadow.py"), "est_s": 5},
    "option_pipeline/test_run_registry_split.py": {
        "covers": (".claude/hooks/_run_registry.py", ".laiath/scripts/run_registry_shadow.py"), "est_s": 5},
    "option_pipeline/test_run_registry_noout.py": {
        "covers": (".claude/hooks/_run_registry.py", ".laiath/scripts/run_registry_shadow.py"), "est_s": 5},
    "option_pipeline/test_run_registry_outpath.py": {
        "covers": (".claude/hooks/run-registry-record.py", ".claude/hooks/_subagent_live.py"), "est_s": 5},
    "option_pipeline/test_run_registry_subagents.py": {
        "covers": (".laiath/scripts/run_registry_shadow.py",), "est_s": 5},
    "option_pipeline/test_run_registry_shadow.py": {
        "covers": (".claude/hooks/_run_registry.py", ".claude/hooks/run-registry-record.py", ".laiath/scripts/run_registry_shadow.py"), "est_s": 5},
    "option_pipeline/test_register_retry_hold.py": {
        "covers": (".claude/hooks/_option_pipeline.py", ".claude/hooks/stop-gate.py"), "est_s": 1},
    "option_pipeline/test_announced_step_block.py": {
        "covers": (".claude/hooks/stop-gate.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/_valid_pause.py"), "est_s": 10},
    "option_pipeline/test_s8_announced_step_replay.py": {
        "covers": (".claude/hooks/stop-gate.py", ".claude/hooks/_option_pipeline.py"), "est_s": 10},
    "option_pipeline/test_gate_replay_script.py": {
        "covers": (".laiath/scripts/gate_replay.py", ".laiath/scripts/gate_replay_thresholds.json",
                   ".claude/hooks/_option_pipeline.py", ".claude/hooks/_valid_pause.py",
                   ".claude/hooks/phase-audit-enforcer.py"), "est_s": 10},
    # HOOK-CHANGE-TRIAGE 2026-12-09 MANIFEST row added for test_stop_gate_tag_lint.py; failure was "none (new coverage)"; verdict: ADDED.
    "option_pipeline/test_stop_gate_tag_lint.py": {
        "covers": ("AGENTS.md", ".claude/hooks/_rule_card.json", ".claude/hooks/_rule_card.py", ".laiath/scripts/gate_replay.py"), "est_s": 3},
    "option_pipeline/test_s8_pending_list.py": {
        "covers": (".claude/hooks/stop-gate.py", ".claude/hooks/_option_pipeline.py"), "est_s": 5},
    "option_pipeline/test_s8_missed_forms.py": {
        "covers": (".claude/hooks/stop-gate.py", ".claude/hooks/_option_pipeline.py", "AGENTS.md"), "est_s": 5},
    "option_pipeline/test_s8_open_work_list.py": {
        "covers": (".claude/hooks/stop-gate.py", ".claude/hooks/_option_pipeline.py"), "est_s": 5},
    "option_pipeline/test_s8_not_done_yet.py": {
        "covers": (".claude/hooks/stop-gate.py", ".claude/hooks/_option_pipeline.py"), "est_s": 5},
    # HOOK-CHANGE-TRIAGE 2026-12-09 MANIFEST row added for test_s8_open_state_refs.py; failure was "none (new coverage)"; verdict: ADDED.
    "option_pipeline/test_s8_open_state_refs.py": {
        "covers": (".claude/hooks/stop-gate.py", ".claude/hooks/_option_pipeline.py", ".laiath/scripts/entries.py", ".laiath/scripts/gap_record.py"), "est_s": 20},
    # HOOK-CHANGE-TRIAGE 2026-12-09 MANIFEST row added for test_s8_ledger_list_forms.py; failure was "none (new coverage)"; verdict: ADDED.
    "option_pipeline/test_s8_ledger_list_forms.py": {
        "covers": (".claude/hooks/stop-gate.py", ".claude/hooks/_option_pipeline.py", ".laiath/scripts/entries.py", ".laiath/scripts/gap_record.py"), "est_s": 20},
    "test_nopause_register_user_text.py": {
        "covers": (".claude/hooks/stop-gate.py", ".claude/hooks/_option_pipeline.py", ".laiath/scripts/entries.py"), "est_s": 10},
    "test_pause_verification_corpus.py": {
        "covers": (".claude/hooks/stop-gate.py", ".claude/hooks/_option_pipeline.py", ".claude/hooks/hook-compile-check.py"), "est_s": 20},
    "option_pipeline/test_nopause_open_state.py": {
        "covers": (".claude/hooks/stop-gate.py", ".claude/hooks/_option_pipeline.py"), "est_s": 10},
    "option_pipeline/test_unreported_subagent_result.py": {
        "covers": (".claude/hooks/stop-gate.py", ".claude/hooks/_option_pipeline.py"), "est_s": 10},
    "option_pipeline/test_s8_plumbing.py": {
        "covers": (".claude/hooks/_option_pipeline.py", ".laiath/schemas/option-pipeline/event.schema.json",
                   ".laiath/schemas/option-pipeline/check_schemas.py",
                   ".claude/hooks/tests/option_pipeline/selfcheck/selfcheck_model.py"), "est_s": 10},
    "plan_gates/test_claim_prefix_write.py": {
        "covers": (".claude/hooks/plan-write-gate.py", ".claude/hooks/_hook_errors.py",
                   ".claude/hooks/_sidechain.py", ".claude/hooks/claim_schema.json", ".claude/hooks/_agent_types.py"), "est_s": 10},
    "test_pgrep_loop_parity.py": {
        "covers": (".claude/hooks/bash-background-guard.py", ".claude/hooks/_hook_errors.py",
                   "skills/governance/telemetry-forensics/scripts/telemetry_forensics.py"), "est_s": 10},
    "test_safe_io_replace.py": {
        "covers": (".claude/hooks/_safe_io.py",), "est_s": 10},
    "test_sidechain_main_agent.py": {
        "covers": (".claude/hooks/_sidechain.py", ".claude/hooks/session-start.py",
                   ".claude/hooks/inject-workflow-context.py", ".claude/hooks/inject-guidelines-context.py",
                   ".claude/hooks/inject-validation-status.py", ".claude/hooks/inject-subtasks-ledger.py",
                   ".claude/hooks/option-pipeline-conduct.py"), "est_s": 10},
}

# `xfail` (optional, a non-empty reason string): the file is known to fail
# against the current hook sources (pre-dating this runner). It still runs; a
# failure is reported as XFAIL and does not fail the run, but a PASS is
# reported as XPASS and DOES fail the run so the stale marker gets removed.
# `meta/test_runner_manifest.py` requires a reason on every xfail entry.
#
# `kind` (default "unittest"): how `run_one` executes and judges a file.
# "unittest" -- `python3 <file>`; ok iff rc == 0 and unittest's summary says OK.
# "script" -- `python3 <file>`; ok iff rc == 0 (self-checking smoke script).
# "pytest" -- `python3 -m pytest <file>`; ok iff rc == 0 (file has no
# `unittest.main` entry point).
KINDS = ("unittest", "script", "pytest")

# =============================================================================
# Per-file runtime budget enforcement (T-only; no test-count condition --
# test count is unrelated to runtime). `FILE_BUDGET_S` is the hard cap files
# must stay under; `meta/test_runner_manifest.py` fails the build if any
# non-excepted file's `est_s` exceeds it. `BUDGET_EXCEPTIONS` maps a file that
# is allowed to exceed the cap to `(ceiling_s, reason)`; an entry's ceiling may
# only SHRINK in a future edit, never grow, and new tests belong in a new file
# rather than growing an excepted one (see WRITING_TESTS.md, "Runtime
# budgets"). The excepted files are exactly the keys below; measured runtime over a
# ceiling only warns (box load must not fail a run), the static `est_s` check fails the build.
# =============================================================================
FILE_BUDGET_S = 60

BUDGET_EXCEPTIONS: dict = {
    # 87-149 s measured (149 s in a 48-worker full run; one gate subprocess per case); a split of the file is a later change, the ceiling may only shrink.
    "test_protected_path_gate.py": (120, "87-149 s measured; the gate runs one subprocess per case"),
}

# Hooks with no dedicated test file today (meta-test allowlist).
UNTESTED_HOOKS = (
    ".claude/hooks/post-step-k-skill-reminder.py",
)

# Harness files: changing one of these re-runs every file.
_HARNESS_SCOPES = {
    ".claude/hooks/tests/_hookharness.py": None,  # scope = everything
    ".claude/hooks/tests/_hooksnapshot.py": None,  # scope = everything
    ".claude/hooks/tests/_tmpscope.py": None,  # scope = everything
}

_SUMMARY_RE = re.compile(
    r"Ran (\d+) tests? in [\d.]+s\s*\n+(OK|FAILED)(?:\s*\(([^)]*)\))?", re.M)
_PYTEST_RE = re.compile(r"(\d+) passed")


def discover():
    found = set()
    for pat in ("**/test_*.py", "**/smoke_*.py"):
        for p in glob.glob(os.path.join(HERE, pat), recursive=True):
            if "__pycache__" in p:
                continue
            rel = os.path.relpath(p, HERE).replace(os.sep, "/")
            found.add(rel)
    return found


def check_manifest_sync():
    found = discover()
    manifest_keys = set(MANIFEST)
    missing_from_manifest = found - manifest_keys
    missing_on_disk = manifest_keys - found
    if missing_from_manifest or missing_on_disk:
        lines = ["MANIFEST is out of sync with the files on disk:"]
        for f in sorted(missing_from_manifest):
            lines.append(f"  discovered but not in MANIFEST: {f}")
        for f in sorted(missing_on_disk):
            lines.append(f"  in MANIFEST but not on disk: {f}")
        raise SystemExit("\n".join(lines))


def file_kind(relpath):
    """`MANIFEST[relpath]["kind"]` (default "unittest"; see `KINDS`)."""
    meta = MANIFEST.get(relpath, {})
    if "kind" in meta:
        return meta["kind"]
    return "script" if os.path.basename(relpath).startswith("smoke_") \
        else "unittest"


def _pytest_python():
    """An interpreter that can import pytest: this one, else the repo's
 `.venv`, else None."""
    if importlib.util.find_spec("pytest") is not None:
        return sys.executable
    for rel in (("bin", "python"), ("Scripts", "python.exe")):
        cand = os.path.join(REPO_ROOT, ".venv", *rel)
        if os.path.isfile(cand):
            return cand
    return None


# Env var prefixes scrubbed from every child so a developer's ambient hook
# overrides (error-log paths, fault injection,...) can't change a result.
# The snapshot hand-off variables are re-added explicitly by the caller.
# CLAIM_GATE_* / CLAIM_ENFORCE_* are also scrubbed: a developer's shell (or a settings
# file's `env` block, which the claim hooks no longer read) may carry such a variable,
# and it would leak into the child and change claim-gate test results.
# GIT_* is scrubbed so ambient repo-redirect variables (`GIT_DIR`, `GIT_WORK_TREE`,
# `GIT_INDEX_FILE`,...) never redirect a child test's `git init`/`git config` into
# the live repository's `.git/config`.
# LAIATH_SUBTASKS_FILE is scrubbed by name (not by widening the prefix to `LAIATH_`): the repo's
# harness exports it on every Bash call, and it would redirect the subtask-ledger readers of
# child tests to the developer's live task ledger instead of the fixture they build.
# LAIATH_HEADLESS_GOAL and CLAUDE_PROJECT_DIR are scrubbed by name too: a headless launcher or the
# Claude Code session exports them, and they would switch headless branches on or point hook project roots at the live checkout in child tests.
_SCRUBBED_ENV_PREFIXES = ("LAIATH_HOOK_", "CLAIM_GATE_", "CLAIM_ENFORCE_", "GIT_")
# HOOK-CHANGE-TRIAGE 2026-12-21 run_tests.py: session-id env vars scrubbed so a child test's legacy `.current-task`
# fixture is read (a known session id reads only `.laiath/.sessions/<sid>.task`); verdict: ADDED
_SCRUBBED_ENV_NAMES = ("LAIATH_SUBTASKS_FILE", "LAIATH_HEADLESS_GOAL", "CLAUDE_PROJECT_DIR",
                       "CLAUDE_CODE_SESSION_ID", "CLAUDE_SESSION_ID", "LAIATH_SESSION_ID")
_KEPT_ENV = ("LAIATH_HOOK_SNAPSHOT_DIR", "LAIATH_HOOK_SNAPSHOT_OWNER_PID")


def child_env():
    env = {k: v for k, v in os.environ.items()
           if k in _KEPT_ENV
           or (not k.startswith(_SCRUBBED_ENV_PREFIXES) and k not in _SCRUBBED_ENV_NAMES)}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # `_hook_errors` writes no telemetry line (hook.error, hook.deny) into this checkout during a test run.
    env["LAIATH_HOOK_TEST_CHECKOUT"] = REPO_ROOT
    # Tests that deny repeatedly in one project directory pin the first-denial text; the repeat form (`_hook_errors.repeat_form`) is off for
    # them and `test_hook_message_shape_repeat_denial.py` switches it on in its own hook subprocesses.
    env["LAIATH_HOOK_REPEAT_OFF"] = "1"
    # The claim-audit mode defaults to `off` outside a headless run; the claim-hook tests exercise the `full` behaviour, so it is pinned here
    # (the prefix scrub does not remove `LAIATH_CLAIM_AUDIT`).
    env["LAIATH_CLAIM_AUDIT"] = "full"
    return env


def private_tmp_env():
    """`child_env()` plus a fresh private temp directory as TMPDIR/TEMP/TMP; returns `(env, dir)`.

    The directory is made by `laiath_tmp.mkdtemp`, so it sits under `<checkout>/.laiath/tmp/run/` and carries its own `.laiath/` and
    `.git/` sentinels (no two workers share one); `GIT_CEILING_DIRECTORIES` is set through `laiath_tmp.env`.
    The caller removes `dir` after the child exits. The snapshot directory kept by `child_env` is
    created by this runner process and stays outside `dir`.
    """
    d = laiath_tmp.mkdtemp("hooktest-run-")
    env = laiath_tmp.env(child_env())
    env["TMPDIR"] = env["TEMP"] = env["TMP"] = d
    return env, d


# Set by `_main` from `--test` / `--k`: {"nodes": [[part, ...], ...], "k": expr or None}; None = run whole files.
_TEST_SEL = None


def _node_parts(node):
    """`<file>.py::<Class>::<test>` or `<Class>::<test>` -> ["Class", "test"]."""
    parts = [p for p in node.split("::") if p]
    if parts and parts[0].endswith(".py"):
        parts = parts[1:]
    return parts


def build_command(relpath):
    """argv for running one test file, or None if it cannot run here."""
    path = os.path.join(HERE, relpath)
    sel = _TEST_SEL
    nodes = sel["nodes"] if sel else []
    k = sel["k"] if sel else None
    if file_kind(relpath) == "pytest":
        py = _pytest_python()
        if py is None:
            return None
        targets = [path + "::" + "::".join(n) for n in nodes] or [path]
        cmd = [py, "-m", "pytest", "-q", "-p", "no:cacheprovider",
               "-o", "tmp_path_retention_policy=failed", "-o", "tmp_path_retention_count=1"]
        if k:
            cmd += ["-k", k]
        return cmd + targets
    cmd = [sys.executable, path] + [".".join(n) for n in nodes]
    if k:
        cmd += ["-k", k]
    return cmd


def run_one(relpath, timeout):
    start = time.time()
    cmd = build_command(relpath)
    if cmd is None:
        return {
            "file": relpath, "ok": False, "passed": False, "xfail": False,
            "count": None, "dt": 0.0,
            "timed_out": False, "returncode": -2,
            "output": "pytest is not importable and no .venv/ interpreter "
                      "was found; cannot run this pytest-style file.",
        }
    env, tmp_dir = private_tmp_env()
    try:
        try:
            proc = subprocess.run(
                cmd, cwd=REPO_ROOT, env=env,
                capture_output=True, encoding="utf-8", errors="replace", timeout=timeout)
            timed_out = False
        except subprocess.TimeoutExpired as e:
            class _P:
                pass
            proc = _P()
            proc.returncode = -1
            proc.stdout = (e.stdout or b"").decode("utf-8", "replace") \
                if isinstance(e.stdout, bytes) else (e.stdout or "")
            proc.stderr = (e.stderr or b"").decode("utf-8", "replace") \
                if isinstance(e.stderr, bytes) else (e.stderr or "")
            timed_out = True
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    dt = time.time() - start

    combined = proc.stdout + "\n" + proc.stderr
    kind = file_kind(relpath)
    count = None
    if kind == "unittest":
        m = _SUMMARY_RE.search(combined)
        if m:
            count = int(m.group(1))
            ok = (not timed_out) and m.group(2) == "OK" and proc.returncode == 0
        else:
            ok = False
    else:
        if kind == "pytest":
            m = _PYTEST_RE.search(combined)
            count = int(m.group(1)) if m else None
        ok = (not timed_out) and proc.returncode == 0
    if _TEST_SEL and ok and not count:
        ok = False      # a selection that ran no test is a failure, never a pass
        combined += "\nSELECTION-EMPTY: --test/--k selected no test\n"
    xfail = bool(MANIFEST.get(relpath, {}).get("xfail"))
    return {
        # "ok" is the run-level verdict: an expected failure is fine, an
        # unexpected pass of an xfail file is not. "passed" is the raw result.
        "file": relpath, "ok": (not ok) if xfail else ok, "passed": ok,
        "xfail": xfail, "count": count, "dt": dt,
        "timed_out": timed_out, "returncode": proc.returncode,
        "output": combined,
    }


def select_by_hook(hook_names):
    selected = set()
    repo_relative = set()
    for h in hook_names:
        matched_any = False
        for f, meta in MANIFEST.items():
            if any(os.path.basename(c) == h or c == h for c in meta["covers"]):
                selected.add(f)
                matched_any = True
        if not matched_any:
            print(f"NO-HOOK-MAPPING: no MANIFEST entry covers hook {h!r}, so nothing was run; "
                  f"select tests with --file <folder> (a folder name under tests/, for example --file claim_audit).")
            sys.exit(2)
    return selected


def resolve_file_arg(value):
    """The MANIFEST keys a `--file` value names: a full key, a path starting `.claude/hooks/tests/`, a unique bare
    file name, or a folder name (every key under it). An unknown value exits non-zero naming the nearest key."""
    key = _ignore_key(value)
    if key in MANIFEST:
        return {key}
    by_name = [k for k in MANIFEST if os.path.basename(k) == key]
    if len(by_name) == 1:
        return set(by_name)
    folder = key.rstrip("/")
    in_folder = {k for k in MANIFEST if k.startswith(folder + "/")}
    if folder and in_folder:
        return in_folder
    if len(by_name) > 1:
        raise SystemExit(f"--file {value!r} names more than one file: {sorted(by_name)}; pass the full manifest key.")
    near = difflib.get_close_matches(key, sorted(MANIFEST), n=1, cutoff=0.0)
    raise SystemExit(f"Unknown --file value {value!r} (not a MANIFEST key, a unique file name or a folder)"
                     + (f"; nearest manifest key: {near[0]}" if near else ""))


DEFAULT_UNMAPPED_SET = ("meta/test_runner_manifest.py",)


def select_by_source_paths(paths, strict=False):
    """paths: repo-relative changed file paths. -> set of test files, or None
 meaning 'run everything' (fail-safe: an unmapped hook change, or any unmapped
 change when `strict`). Unmapped `.laiath/scripts/` files alone are listed and
 the mapped tests plus DEFAULT_UNMAPPED_SET run."""
    selected = set()
    unmapped = []
    for p in paths:
        p = p.replace(os.sep, "/")
        # A changed test/smoke file itself: run it directly.
        if p.startswith(".claude/hooks/tests/"):
            rel = p[len(".claude/hooks/tests/"):]
            if rel in MANIFEST:
                selected.add(rel)
                continue
            if rel in _HARNESS_SCOPES:
                scope = _HARNESS_SCOPES[rel]
                if scope is None:
                    return None  # whole-suite scope
                for f in MANIFEST:
                    if f.startswith(scope + "/"):
                        selected.add(f)
                continue
            # some other tests/ file (meta/, README,...) -- no test re-run.
            continue
        if not (p.startswith(".claude/hooks/") or p.startswith(".laiath/scripts/")):
            # A non-code file (CLAUDE.md, settings.json, a.md card or doc) that a MANIFEST entry names in `covers`
            # selects that entry (its text pins); an uncovered one is not a hook/script change and is skipped.
            for f, meta in MANIFEST.items():
                if p in meta["covers"]:
                    selected.add(f)
            continue
        matched = False
        for f, meta in MANIFEST.items():
            if p in meta["covers"]:
                selected.add(f)
                matched = True
        if not matched:
            unmapped.append(p)
    if unmapped:
        hook_unmapped = [p for p in unmapped if p.startswith(".claude/hooks/")]
        if strict or hook_unmapped:
            print("WARNING: these changed files are not covered by any MANIFEST "
                  "entry -- falling back to a FULL run (fail-safe default):")
            for p in unmapped:
                print(f"  {p}")
            return None
        print("UNMAPPED (not run by this selector):")
        for p in unmapped:
            print(f"  {p}")
            name = os.path.basename(p)
            if p.startswith(".laiath/scripts/tests/test_") and name.endswith(".py"):
                print(f"    by name: .venv/bin/python -m pytest {p} -q")
            elif p.startswith(".laiath/scripts/") and p.count("/") == 2 and name.endswith(".py"):
                t = f".laiath/scripts/tests/test_{name}"
                if os.path.exists(os.path.join(REPO_ROOT, t)):
                    print(f"    by name: .venv/bin/python -m pytest {t} -q")
        selected |= {k for k in DEFAULT_UNMAPPED_SET if k in MANIFEST}
    return selected


def git_changed_paths(since=None):
    args = ["git", "diff", "--name-only"]
    if since:
        args.append(since)
    out = subprocess.run(args, cwd=REPO_ROOT, capture_output=True, text=True)
    paths = set(l.strip() for l in out.stdout.splitlines() if l.strip())
    # Always also include working-tree changes (staged + unstaged + untracked)
    # on top of a `--since` diff, matching the plan's "plus working-tree
    # changes" wording.
    wt = subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT,
                        capture_output=True, text=True)
    for line in wt.stdout.splitlines():
        if len(line) > 3:
            paths.add(line[3:].strip())
    return paths


def _interpreter_banner():
    """Which interpreter runs the test files, and whether PyYAML imports under it (three hooks and several tests need it; without PyYAML some tests skip or fail)."""
    try:
        import yaml
        status = "PyYAML %s" % getattr(yaml, "__version__", "?")
    except ImportError:
        status = "PyYAML MISSING (implement-dispatch-gate, implement-tests-gate and post-testset-lint fail open; some tests skip or fail without PyYAML; use .venv/bin/python)"
    print(f"Interpreter: {sys.executable} ({sys.version.split()[0]}); {status}")


def _snapshot_banner(root, manifest):
    print(f"Hook snapshot: {root} sha={manifest['sha'][:12]} "
          f"({len(manifest['files'])} files)")


# Snapshot roots taken by this process that have NOT yet had their fate
# (kept for reproduction / removed on success) decided by the normal control
# flow below. `main` wraps its body in a try/except that removes whatever
# is still in this list on any uncontrolled exit (an unrecognized --file
# argument, Ctrl-C, an unexpected exception) -- see `_disown_snapshot`. A deliberately-kept-or-removed snapshot is always
# disowned right before the sys.exit/return that decided its fate, so this
# list is empty by the time any CONTROLLED exit path runs.
_LIVE_SNAPSHOTS: list[str] = []


def _take_snapshot():
    """Snapshot the live hooks tree (bounded-retrying once on an `unstable`
 read, then failing closed -- see `make_snapshot_checked`, whose
 `RuntimeError` on persistent instability is caught by `main` and
 mapped to exit 3), export it to child processes via
 `LAIATH_HOOK_SNAPSHOT_DIR` plus `LAIATH_HOOK_SNAPSHOT_OWNER_PID` (this
 process's own pid, so a child that inherits the dir can tell its owning
 parent is still alive and skip `snapshot_is_fresh`'s age-staleness bound),
 print the banner, and track it for uncontrolled-exit
 cleanup."""
    root, manifest = _hooksnapshot.make_snapshot_checked(LIVE_HOOKS_DIR, REPO_ROOT)
    os.environ["LAIATH_HOOK_SNAPSHOT_DIR"] = root
    os.environ["LAIATH_HOOK_SNAPSHOT_OWNER_PID"] = str(os.getpid())
    _interpreter_banner()
    _snapshot_banner(root, manifest)
    _LIVE_SNAPSHOTS.append(root)
    return root, manifest


def _disown_snapshot(root):
    """Declare `root`'s fate as already decided by the normal control flow
 (kept for reproduction, or removed because the run passed) -- removes it
 from `_LIVE_SNAPSHOTS` so the uncontrolled-exit handler in `main`
 leaves it alone."""
    if root in _LIVE_SNAPSHOTS:
        _LIVE_SNAPSHOTS.remove(root)


def _settle_after_failure(snap_root, snap_manifest, snap_root2, snap_manifest2):
    """A failure with no detected drift yet might just mean `snap_root2`
 was ALSO taken mid-edit (a multi-step change whose edits span longer
 than the gap between the two snapshots), reproducing the same fake
 failure rather than ruling it out. `snap_root2` told us nothing useful,
 so discard it, then block (via `wait_quiet`) until the live source has
 gone fully quiet for `SETTLE_QUIET_S` seconds, up to `SETTLE_MAX_WAIT_S`
 total.

 If it never goes quiet: the verdict is withheld (exit 3), with
 `snap_root` (the original failing snapshot) kept for reproduction.

 If it does go quiet: take a fresh snapshot and return it for the caller
 to diff against `snap_manifest` -- a real edit during the original run
 now shows up as drift and is handled by the normal re-run path; if it
 doesn't, the failure is genuine."""
    _disown_snapshot(snap_root2)
    _hooksnapshot.remove_snapshot(snap_root2)
    if not _hooksnapshot.wait_quiet(LIVE_HOOKS_DIR, REPO_ROOT,
                                     SETTLE_QUIET_S, SETTLE_MAX_WAIT_S):
        print(f"\nERROR: source never went quiet for {SETTLE_QUIET_S}s "
              f"within {SETTLE_MAX_WAIT_S}s after a failure with no "
              f"detected drift -- verdict withheld.")
        print(f"Snapshot kept at: {snap_root} "
              f"(sha={snap_manifest['sha'][:12]}) for reproduction.")
        _disown_snapshot(snap_root)
        sys.exit(3)
    print("\nSource went quiet; re-checking for drift after the settle "
          "wait...")
    return _take_snapshot()


def telemetry_events_path():
    """The real checkout's telemetry file: `LAIATH_HOOK_TEST_TELEMETRY` (a test of this guard) else
    `<repo>/.laiath/telemetry/events.ndjson`."""
    return os.environ.get("LAIATH_HOOK_TEST_TELEMETRY") or os.path.join(
        REPO_ROOT, ".laiath", "telemetry", "events.ndjson")


def telemetry_size(path=None):
    """Byte size of the telemetry file (0 when it does not exist)."""
    try:
        return os.path.getsize(path or telemetry_events_path())
    except OSError:
        return 0


def telemetry_growth(offset, path=None):
    """The complete lines appended to the telemetry file after byte `offset` (empty list: it did not grow)."""
    try:
        with open(path or telemetry_events_path(), "rb") as f:
            f.seek(offset)
            data = f.read()
    except OSError:
        return []
    return [ln.decode("utf-8", "replace") for ln in data.splitlines() if ln.strip()]


_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


def telemetry_live_sessions(offset, path=None):
    """UUID-form session ids already present in the telemetry file before byte `offset`: a live Claude session
    that was writing before the run began. Its own rows during the run (claim.child_launched on an Agent call)
    are not a test leak; a test session id (`u2`, `s1`) is never UUID-form and never excused."""
    try:
        with open(path or telemetry_events_path(), "rb") as f:
            data = f.read(offset)
    except OSError:
        return set()
    ids = set()
    for m in re.finditer(rb'"session_id": ?"([0-9a-f-]{36})"', data):
        sid = m.group(1).decode()
        if _UUID_RE.match(sid):
            ids.add(sid)
    return ids


def telemetry_leaks(offset, path=None):
    """`telemetry_growth` minus rows of a live session that wrote before the run began."""
    live = telemetry_live_sessions(offset, path)
    out = []
    for ln in telemetry_growth(offset, path):
        try:
            sid = json.loads(ln).get("session_id")
        except Exception:
            sid = None
        if sid not in live:
            out.append(ln)
    return out


def _telemetry_rows_text(lines, limit=10):
    out = []
    for ln in lines[:limit]:
        try:
            d = json.loads(ln)
            out.append("  %s session=%r hook=%s rule=%s" % (
                d.get("event_name"), d.get("session_id"), d.get("hook"), d.get("rule")))
        except Exception:
            out.append("  (unparseable) " + ln[:120])
    if len(lines) > limit:
        out.append("  ... %d more" % (len(lines) - limit))
    return "\n".join(out)


# Lines a test run appended to the real telemetry file (a hook test must not write there). `_finish` fails the run on any.
_TELEMETRY_LEAKS = []

# `.laiath` directories a test run newly created in the directory the run started from (a test that resolves a
# project dir from its cwd leaks one there). `_finish` fails the run on any.
_LAIATH_DIR_LEAKS = []

# Set by `_main` from `--show-findings`; `_finish` then prints the FINDING lines of passing files too.
_SHOW_FINDINGS = False


def laiath_dir_state(cwd=None):
    """(cwd, whether `<cwd>/.laiath` exists) at this moment."""
    cwd = cwd or os.getcwd()
    return cwd, os.path.isdir(os.path.join(cwd, ".laiath"))


def laiath_dir_leak(before):
    """The path of a `.laiath` directory created since `before` (a `laiath_dir_state` value), else None."""
    cwd, existed = before
    path = os.path.join(cwd, ".laiath")
    return path if (not existed and os.path.isdir(path)) else None


def _execute(ordered, jobs, timeout):
    print(f"Running {len(ordered)} file(s) on {jobs} worker(s) "
          f"(est. serial {sum(MANIFEST[f]['est_s'] for f in ordered)}s)...")
    start = time.time()
    results = []
    tel_offset = telemetry_size()
    laiath_before = laiath_dir_state()
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        futs = {
            pool.submit(
                run_one, f,
                max(timeout, MANIFEST[f].get("timeout_s", 0))
            ): f for f in ordered
        }
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            if r["xfail"]:
                status = "XPASS" if r["passed"] else "XFAIL"
            else:
                status = "ok" if r["ok"] else (
                    "TIMEOUT" if r["timed_out"] else "FAIL")
            est = MANIFEST[r["file"]]["est_s"]
            warn = ""
            if est > 0 and r["dt"] > est * 1.5:
                warn = f"  (>1.5x its {est}s estimate)"
            print(f"  [{status:>7}] {r['file']:55s} {r['dt']:6.1f}s{warn}")
    wall = time.time() - start
    _TELEMETRY_LEAKS.extend(telemetry_leaks(tel_offset))
    created = laiath_dir_leak(laiath_before)
    if created:
        _LAIATH_DIR_LEAKS.append(created)
    print()
    # `max(..., 1e-9)`: an empty re-run selection can finish within one
    # clock tick (~15ms on Windows), which would otherwise divide by zero.
    print(f"Wall time: {wall:.1f}s   Summed serial time: "
          f"{sum(r['dt'] for r in results):.1f}s   "
          f"Speedup: {sum(r['dt'] for r in results) / max(wall, 1e-9):.2f}x")
    return results


def result_line(results, failed=False):
    """The verdict line `_finish` prints last, so a stage that pipes the run or appends its own
    `echo EXIT=$?` still sees the runner's verdict on the final line."""
    bad = len([r for r in results if not r["ok"]])
    if failed or bad:
        return "RUN-TESTS RESULT: FAIL %d of %d files failed (exit 1)" % (bad, len(results))
    return "RUN-TESTS RESULT: PASS %d/%d files" % (len(results), len(results))


def _finish(results, snap_root, snap_manifest):
    """Print the final tally + any over-budget warnings, then either exit 1
 (failures -- snapshot kept for reproduction) or remove the snapshot and
 return cleanly."""
    failures = [r for r in results if not r["ok"]]
    print(f"{len(results) - len(failures)}/{len(results)} files passed")
    expected = [r["file"] for r in results if r.get("xfail") and r["ok"]]
    if expected:
        print(f"{len(expected)} of those are expected failures (xfail in "
              f"MANIFEST; see its reason): {', '.join(sorted(expected))}")

    if _SHOW_FINDINGS:
        for r in sorted(results, key=lambda x: x["file"]):
            if r["ok"]:
                for ln in r["output"].splitlines():
                    if ln.startswith("FINDING"):
                        print(f"{r['file']}: {ln}")

    over_budget = []
    for r in results:
        ceiling, _ = BUDGET_EXCEPTIONS.get(r["file"], (FILE_BUDGET_S, None))
        if r["dt"] > ceiling:
            over_budget.append((r["file"], r["dt"], ceiling))
    if over_budget:
        print("\nWARNING: file(s) exceeded their runtime budget "
              f"(ceiling if excepted, else {FILE_BUDGET_S}s; warning only, "
              "not a failure):")
        for f, dt, ceiling in over_budget:
            print(f"  {f}  {dt:.1f}s > {ceiling}s")

    leaks = list(_TELEMETRY_LEAKS)
    if leaks:
        print("\nTELEMETRY-LEAK: this run appended %d line(s) to %s (a hook test must write to a temp "
              "project, never the checkout under test; a live session's own deny during the run also "
              "lands here, in which case re-run):\n%s" % (
                  len(leaks), telemetry_events_path(), _telemetry_rows_text(leaks)))

    laiath_leaks = list(_LAIATH_DIR_LEAKS)
    for path in laiath_leaks:
        print("\nLAIATH-DIR-LEAK: this run created %s in the directory it started from (a test must "
              "write to a temp project, never the working directory; remove it and find the test that made it)." % path)

    if failures or leaks or laiath_leaks:
        print("\n=== FAILURES ===")
        for r in failures:
            print(f"\n--- {r['file']} "
                  f"({'XPASS -- remove its xfail marker' if r.get('xfail') else 'TIMEOUT' if r['timed_out'] else 'FAILED'}, "
                  f"rc={r['returncode']}) ---")
            print(r["output"])
        print(f"\nSnapshot kept at: {snap_root} "
              f"(sha={snap_manifest['sha'][:12]}) for reproduction.")
        _disown_snapshot(snap_root)  # kept on purpose -- not an abort
        print(result_line(results, failed=True))
        sys.exit(1)

    _disown_snapshot(snap_root)  # removed on purpose -- not an abort
    _hooksnapshot.remove_snapshot(snap_root)
    print(result_line(results))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hook", action="append", default=[],
                    help="run only files covering this hook/script basename "
                         "(repeatable)")
    ap.add_argument("--file", action="append", default=[],
                    help="run only this file (repeatable): a manifest key, a unique bare file name, a path "
                         "starting .claude/hooks/tests/, or a folder name (every manifest key under it)")
    ap.add_argument("--test", action="append", default=[], metavar="NODE",
                    help="with exactly one --file: run only this test, <Class>::<test> (repeatable; the file "
                         "still runs in its own subprocess)")
    ap.add_argument("--k", default=None, metavar="EXPR",
                    help="with exactly one --file: run only tests matching this -k expression")
    ap.add_argument("--show-findings", action="store_true",
                    help="after the run, also print the FINDING lines of passing files")
    ap.add_argument("--since", metavar="REF",
                    help="run files covering sources changed since REF, plus "
                         "working-tree changes")
    ap.add_argument("--changed", action="store_true",
                    help="run files covering working-tree-changed sources")
    ap.add_argument("--strict-unmapped", action="store_true",
                    help="with --changed/--since, fall back to the full run on any unmapped changed file (old behaviour)")
    ap.add_argument("--ignore", action="append", default=[], metavar="PATH",
                    help="drop this test file from the selection (repeatable); "
                         "PATH is repo-relative (.claude/hooks/tests/<area>/"
                         "<file>.py) or relative to tests/")
    ap.add_argument("--list", action="store_true",
                    help="print the selected files + estimated time, don't run")
    ap.add_argument("--pytest", action="store_true",
                    help="serial fallback via `python -m pytest` (needs a "
                         "venv with pytest on PATH)")
    ap.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    args = ap.parse_args()
    if args.file and args.hook:
        ap.error("--file and --hook are mutually exclusive")
    if args.test or args.k:
        if len(args.file) != 1:
            ap.error("--test/--k need exactly one --file")
        if args.hook or args.changed or args.since or args.pytest:
            ap.error("--test/--k cannot be combined with --hook, --changed, --since or --pytest")
        if args.test and args.k:
            ap.error("--test and --k are mutually exclusive")
        if any(not _node_parts(n) for n in args.test):
            ap.error("--test needs <Class>::<test>")

    # A SIGTERM/SIGHUP would end the process without unwinding; turn it into SystemExit so the
    # `except BaseException` cleanup below removes this run's snapshots. Older leftovers (SIGKILL) are swept.
    import signal
    for _sig in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, _sig):
            signal.signal(getattr(signal, _sig), lambda n, f: sys.exit(128 + n))
    legacy_tmp = tempfile.gettempdir()    # the system temp dir, read before this process moves its own TMPDIR
    laiath_tmp.use_for_process()
    if not laiath_tmp._inside(tempfile.gettempdir(), str(laiath_tmp.run_root())):
        print(f"TMP-ROOT-VIOLATION: {os.path.realpath(tempfile.gettempdir())}")
        sys.exit(2)
    _hooksnapshot.sweep_stale(legacy_tmp)     # leftovers of runs made before the unified run root
    laiath_tmp.sweep()
    laiath_tmp.sweep_scratch("plan-explore")  # 7-day prune of the production plan-explore counters

    try:
        _main(args)
    except RuntimeError as e:
        # `_take_snapshot`/`make_snapshot_checked` raise
        # `RuntimeError` when the source never settles across its bounded
        # retry (a concurrent edit appears to be in progress) -- this is the
        # SAME "source unstable, verdict withheld" situation as the drift-
        # during-rerun case below, which exits 3, not a genuine test
        # failure. Without this handler it fell through to the generic
        # `except BaseException: raise` below and exited 1 with a raw
        # traceback, contradicting the documented exit-code contract
        # (`WRITING_TESTS.md`: 1 = genuine failure, 3 = source
        # unstable). No snapshot was leaked by the raise itself --
        # `make_snapshot_checked` already removes each failed attempt's temp
        # dir before raising -- but clean up any OTHER still-live snapshot
        # from earlier in this run (e.g. the first snapshot, if the SECOND
        # `_take_snapshot` call is what raised).
        for root in list(_LIVE_SNAPSHOTS):
            _hooksnapshot.remove_snapshot(root)
        del _LIVE_SNAPSHOTS[:]
        print(f"\nERROR: {e}")
        sys.exit(3)
    except BaseException:
        # Uncontrolled exit (unrecognized --file, Ctrl-C, an unhandled
        # exception,...) -- anything that reaches here without first
        # disowning its snapshot(s) via `_disown_snapshot` wasn't a
        # deliberate "keep this for reproduction"/"remove, run passed"
        # decision, so clean it up rather than leaking a temp dir. A
        # CONTROLLED exit (sys.exit(1) on failures, sys.exit(3) on
        # persistent drift, a clean return) always disowns its snapshot(s)
        # first, so this loop is a no-op for those paths.
        for root in list(_LIVE_SNAPSHOTS):
            _hooksnapshot.remove_snapshot(root)
        del _LIVE_SNAPSHOTS[:]
        raise


def _ignore_key(value):
    """MANIFEST key for an `--ignore` value: `\\` -> `/`, a leading `./` and
 the repo-relative `.claude/hooks/tests/` prefix stripped."""
    key = value.replace("\\", "/")
    while key.startswith("./"):
        key = key[2:]
    prefix = os.path.relpath(HERE, REPO_ROOT).replace(os.sep, "/") + "/"
    if key.startswith(prefix):
        key = key[len(prefix):]
    return key


def _main(args):
    global _SHOW_FINDINGS
    _SHOW_FINDINGS = bool(getattr(args, "show_findings", False))
    check_manifest_sync()

    # A caller that builds its own Namespace (meta/test_snapshot_settle.py)
    # predates --ignore: treat a missing attribute as no --ignore.
    ignore_values = getattr(args, "ignore", None) or []

    if args.pytest and ignore_values:
        raise SystemExit("--ignore does not apply to --pytest")

    if args.pytest:
        snap_root, snap_manifest = _take_snapshot()
        py = _pytest_python()
        if py is None:
            raise SystemExit("--pytest needs pytest importable or a .venv/")
        cmd = [py, "-m", "pytest", os.path.relpath(HERE, REPO_ROOT)]
        print("+ " + " ".join(cmd))
        pytest_env, pytest_tmp = private_tmp_env()
        try:
            rc = subprocess.run(cmd, cwd=REPO_ROOT, env=pytest_env).returncode
        finally:
            shutil.rmtree(pytest_tmp, ignore_errors=True)

        # Diff two already-taken snapshots (no live re-read,
        # same TOCTOU-safe approach as the main flow) rather than re-running
        # anything serially (that would cost the whole suite's summed serial time) --
        # on drift, fail closed instead of trusting a result that may have
        # been computed against a moving source tree.
        snap_root2, snap_manifest2 = _take_snapshot()
        drift = _hooksnapshot.manifest_drift(snap_manifest, snap_manifest2)
        if not drift and rc != 0:
            snap_root2, snap_manifest2 = _settle_after_failure(
                snap_root, snap_manifest, snap_root2, snap_manifest2)
            drift = _hooksnapshot.manifest_drift(snap_manifest, snap_manifest2)
        _disown_snapshot(snap_root)
        _hooksnapshot.remove_snapshot(snap_root)

        if drift:
            print(f"\nWARNING: .claude/hooks/ (or the tracked settings/"
                  f"scripts files) changed on disk during this run -- "
                  f"drifted path(s): {drift}")
            print(f"Source unstable; verdict withheld (no serial re-run "
                  f"attempted under --pytest). Snapshot kept at: "
                  f"{snap_root2} (sha={snap_manifest2['sha'][:12]}).")
            _disown_snapshot(snap_root2)
            sys.exit(3)

        if rc == 0:
            _disown_snapshot(snap_root2)
            _hooksnapshot.remove_snapshot(snap_root2)
        else:
            print(f"Snapshot kept at: {snap_root2} "
                  f"(sha={snap_manifest2['sha'][:12]}) for reproduction.")
            _disown_snapshot(snap_root2)
        sys.exit(rc)

    global _TEST_SEL
    selected = None
    if args.file:
        selected = set()
        for v in args.file:
            selected |= resolve_file_arg(v)
    if getattr(args, "test", None) or getattr(args, "k", None):
        if len(selected) != 1 or file_kind(next(iter(selected))) == "script":
            raise SystemExit("--test/--k need one test file that is not script-kind")
        _TEST_SEL = {"nodes": [_node_parts(n) for n in args.test], "k": args.k}
    elif args.hook:
        selected = select_by_hook(args.hook)
    elif args.since:
        selected = select_by_source_paths(git_changed_paths(args.since), strict=args.strict_unmapped)
    elif args.changed:
        selected = select_by_source_paths(git_changed_paths(), strict=args.strict_unmapped)

    if selected is None:
        selected = set(MANIFEST)

    ignored = {_ignore_key(v) for v in ignore_values}
    bad_ignore = ignored - set(MANIFEST)
    if bad_ignore:
        raise SystemExit(
            f"Unknown --ignore file(s) not in MANIFEST: {sorted(bad_ignore)}")

    unknown = selected - set(MANIFEST)
    if unknown:
        raise SystemExit(f"Unknown file(s) not in MANIFEST: {sorted(unknown)}")

    if ignored:
        selected = selected - ignored
        for key in sorted(ignored):
            print(f"IGNORED (--ignore): {key}")
        if not selected:
            raise SystemExit("--ignore left no file selected")

    ordered = sorted(selected, key=lambda f: -MANIFEST[f]["est_s"])
    est_total_serial = sum(MANIFEST[f]["est_s"] for f in ordered)

    if args.list:
        print(f"{len(ordered)} file(s) selected, est. serial time "
              f"{est_total_serial}s:")
        for f in ordered:
            print(f"  {f}  (~{MANIFEST[f]['est_s']}s)")
        return

    # Taken only once we know we will actually run tests, so `--list` and
    # the selection-error exits above never leak a temp snapshot dir.
    snap_root, snap_manifest = _take_snapshot()
    results = _execute(ordered, args.jobs, args.timeout)
    failures = [r for r in results if not r["ok"]]

    # Take the SECOND snapshot unconditionally and diff the two already-
    # taken manifests in memory, rather than first reading live source
    # directly (`live_drift`) and only THEN taking a second snapshot moments
    # later -- that ordering has a TOCTOU window where an edit landing
    # between the live read and the second `make_snapshot` call is silently
    # missed (it lands in snap2 but was never compared against anything).
    # Comparing two already-on-disk snapshots has no such window.
    snap_root2, snap_manifest2 = _take_snapshot()
    drift = _hooksnapshot.manifest_drift(snap_manifest, snap_manifest2)
    settled = False
    if not drift and failures:
        snap_root2, snap_manifest2 = _settle_after_failure(
            snap_root, snap_manifest, snap_root2, snap_manifest2)
        drift = _hooksnapshot.manifest_drift(snap_manifest, snap_manifest2)
        settled = True
    if not drift:
        _disown_snapshot(snap_root2)
        _hooksnapshot.remove_snapshot(snap_root2)
        _finish(results, snap_root, snap_manifest)
        return

    print(f"\nWARNING: .claude/hooks/ (or the tracked settings/scripts "
          f"files) changed on disk during this run -- drifted path(s): "
          f"{drift}" + (" (found after a settle wait following a failure)"
                        if settled else ""))
    _disown_snapshot(snap_root)
    _hooksnapshot.remove_snapshot(snap_root)

    # Re-run the FULL current-run selection on any detected drift, not
    # just `select_by_source_paths(drift)`'s covers-based subset -- the
    # hand-maintained `MANIFEST["covers"]` lists are confirmed incomplete
    # (a test that loads a helper module transitively may not list it as
    # covered), so a covers-based subset can silently under-select. `ordered` is already
    # exactly "this run's selection" (the full MANIFEST on a default run, or
    # a `--hook`/`--file`/`--since`/`--changed`-narrowed subset).
    rerun = ordered

    print(f"\nRe-running {len(rerun)} file(s) against the fixed snapshot "
          f"(first sha={snap_manifest['sha'][:12]}, "
          f"retry sha={snap_manifest2['sha'][:12]})...")
    rerun_results = _execute(rerun, args.jobs, args.timeout)
    rerun_map = {r["file"]: r for r in rerun_results}
    merged = [rerun_map.get(r["file"], r) for r in results]

    # Did source change AGAIN during the re-run? Same TOCTOU-safe
    # manifest-to-manifest diff as above (snap2 vs a fresh probe snapshot),
    # never a live re-read. Since `rerun` is already this run's FULL
    # selection (not a covers-subset -- see above), there's no reliable,
    # covers-list-independent way to say a second drift "doesn't matter" to
    # it; fail closed on ANY detected drift2 rather than trust the same
    # incomplete covers mapping to wave it through.
    snap_root3, snap_manifest3 = _take_snapshot()
    drift2 = _hooksnapshot.manifest_drift(snap_manifest2, snap_manifest3)
    _disown_snapshot(snap_root3)
    _hooksnapshot.remove_snapshot(snap_root3)

    if drift2:
        print(f"\nERROR: .claude/hooks/ (or the tracked settings/scripts "
              f"files) changed AGAIN during the re-run -- drifted path(s): "
              f"{drift2}")
        print(f"Source unstable; verdict withheld. Snapshot kept at: "
              f"{snap_root2} (sha={snap_manifest2['sha'][:12]}).")
        _disown_snapshot(snap_root2)
        sys.exit(3)

    print(f"\nFirst snapshot sha={snap_manifest['sha'][:12]}, "
          f"retry snapshot sha={snap_manifest2['sha'][:12]}, "
          f"changed file(s) during initial run: {drift}")
    _finish(merged, snap_root2, snap_manifest2)


if __name__ == "__main__":
    main()
