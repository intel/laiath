# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shape test of the hook message contract (docs/standards/hook-script-programming-standard.md section 8, SID-009) for the stop and push gates:
kernel-validation-gate, phase-audit-enforcer, plan-explore-budget, post-merge-followup-check, pre-push-harness-check,
ralph-loop, secret-literal-gate, stop-audit-enforcer. Every message-producing path is checked: line 1 pattern,
`NEXT:` on line 2, first message at most 1300 bytes, no line over 400 bytes."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from types import SimpleNamespace

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", ".laiath", "scripts"))

from _hookharness import HOOKS_DIR, load_hook  # noqa: E402

LIMIT = 1300


def check_shape(hook: str, text: str, loopable: bool = False) -> None:
    lines = text.split("\n")
    # HOOK-CHANGE-TRIAGE hook-message-contract: kernel-validation-gate.py, pre-push-harness-check.py and ralph-loop.py dropped their user-facing systemMessage or stderr text in this range;
    # failure was "no test asserted line 1 '<hook>: denied|blocked (' and NEXT on line 2 for these gates"; verdict: TEST-WRONG;
    # evidence: SID-009 M1 (verdict line, NEXT line, STOP on loopable) and M2 (1300 B first text, 400 B per line) in hook-script-programming-standard.md section 8 are enforced here; action: test added.
    assert re.match(rf"^{re.escape(hook)}: (denied|blocked)( again)? \(", lines[0]), lines[0]
    assert lines[1].startswith("NEXT: "), lines[:2]
    assert len(text.encode("utf-8")) <= LIMIT, len(text.encode("utf-8"))
    assert all(len(ln.encode("utf-8")) <= 400 for ln in lines), [len(ln) for ln in lines]
    if loopable:
        assert any(ln.startswith("STOP: ") for ln in lines)


def test_kernel_validation_gate():
    m = load_hook("kernel-validation-gate.py")
    check_shape("kernel-validation-gate", m.build_deny_text(["a_kernel"]), True)
    big = m.build_deny_text([f"kernel_number_{i}_with_a_long_name" for i in range(200)])
    check_shape("kernel-validation-gate", big, True)
    assert "more kernels not listed" in big
    assert "PENDING_PYTORCH_VALIDATION" in big and m.PYTORCH_TEST in big


def test_phase_audit_enforcer():
    m = load_hook("phase-audit-enforcer.py")
    t = m.build_unavailable_reason(["phase 1 complete", "x", "y"])
    check_shape("phase-audit-enforcer", t, True)
    # HOOK-CHANGE-TRIAGE hook-message-contract: phase-audit-enforcer.py replaced (phase-audit-missing) with two codes (redesign);
    # failure was "assert '(phase-audit-missing)' in t"; verdict: TEST-WRONG;
    # evidence: the audit is computed from the transcript, a block fires only as (phase-audit-unavailable) or (phase-audit-contradicts); SID-009 shape kept; action: test edited.
    assert "(phase-audit-unavailable)" in t and "SKIP_" not in t
    assert t.split("\n")[1].startswith("NEXT: print `## Phase")
    audit = {"skills": ["a"], "skill_reads": [], "knowledge": ["docs/x.md"]}
    t2 = m.build_contradiction_reason(["ghost-skill"], audit)
    check_shape("phase-audit-enforcer", t2, True)
    assert "(phase-audit-contradicts)" in t2 and "ghost-skill" in t2


def test_stop_audit_enforcer():
    m = load_hook("stop-audit-enforcer.py")
    t = m.build_block_reason(["done", "shipped"])
    check_shape("stop-audit-enforcer", t, True)
    # HOOK-CHANGE-TRIAGE hook-message-contract: stop-audit-enforcer.py removed the SKIP_DONE_AUDIT bypass name from the block text;
    # failure was "assert 'task-done-audit' in t and 'SKIP_DONE_AUDIT' in t"; verdict: TEST-WRONG;
    # evidence: the block text names no bypass (no bypass teaching), SID-009 M1-M6 shape kept (check_shape above: violation line 1, NEXT line 2, <= 1300 bytes); action: test edited.
    assert "(done-audit-missing)" in t and "SKIP_" not in t
    assert t.split("\n")[1].startswith('NEXT: run Agent(subagent_type="task-done-audit"')


def test_plan_explore_budget_texts():
    m = load_hook("plan-explore-budget.py")
    for t in (m.DENY, m.ANALYSIS_DENY, m.PRIOR_ART):
        check_shape("plan-explore-budget", t, True)
    # HOOK-CHANGE-TRIAGE hook-message-contract: plan-explore-budget.py is unchanged in this range, its three deny texts were only unpinned;
    # failure was "no assertion that the budget, analysis and prior-art denies are three distinct texts"; verdict: TEST-WRONG;
    # evidence: SID-009 M1 asks for text naming the detected value per reason id, so one shared string would fail it (plan-explore-budget.py DENY, ANALYSIS_DENY, PRIOR_ART); action: test added.
    assert len({m.DENY, m.ANALYSIS_DENY, m.PRIOR_ART}) == 3


def test_plan_explore_budget_prior_art_path():
    p = {"tool_name": "Bash", "tool_input": {"command": "gh pr list"}, "agent_type": "plan", "agent_id": "x"}
    r = subprocess.run([sys.executable, os.path.join(HOOKS_DIR, "plan-explore-budget.py")], input=json.dumps(p).encode(),
                       capture_output=True, timeout=30)
    reason = json.loads(r.stdout)["hookSpecificOutput"]["permissionDecisionReason"]
    check_shape("plan-explore-budget", reason, True)


def test_post_merge_followup_check():
    m = load_hook("post-merge-followup-check.py")
    marker = m.scan_for_deferred_markers("Deviation: skipped the validator")
    # HOOK-CHANGE-TRIAGE hook-message-contract: post-merge-followup-check.py is unchanged in this range, its block text was only unpinned;
    # failure was "no assertion that 60 repeated markers still fit the 1300 B first-text cap and name the no-tracker-check escape"; verdict: TEST-WRONG;
    # evidence: SID-009 M2 caps the first text per reason id at 1300 B, which check_shape enforces on the many-marker case below; action: test added.
    assert marker
    check_shape("post-merge-followup-check", m._build_block_reason(marker), True)
    many = marker * 60
    t = m._build_block_reason(many)
    check_shape("post-merge-followup-check", t, True)
    assert "no-tracker-check" in t and "#80" in t


def test_pre_push_harness_check():
    m = load_hook("pre-push-harness-check.py")
    t = m.build_timeout_reason(RuntimeError("git status timed out"))
    check_shape("pre-push-harness-check", t, True)
    t = m.build_unindexed_reason([("a/skill.md", "skill")])
    check_shape("pre-push-harness-check", t, True)
    # HOOK-CHANGE-TRIAGE hook-message-contract: pre-push-harness-check.py removed the systemMessage companion so the correction lives only in reason;
    # failure was "the unindexed-skill correction was not asserted once the user sentence was gone"; verdict: TEST-WRONG;
    # evidence: SID-009 M6b (the correction goes in reason, not systemMessage); the RUN line asserted here is the reason-side correction; action: test added.
    assert "RUN: /laiath:add-skill-or-knowledge skill a/skill.md" in t and "retry the push" in t
    big = m.build_unindexed_reason([(f".harness/skills/definitions/very/long/path/skill-{i}.md", "skill") for i in range(100)])
    check_shape("pre-push-harness-check", big, True)


def test_ralph_loop():
    m = load_hook("ralph-loop.py")
    cv = SimpleNamespace(RECORD_HINT="Record the verdict.\n" + "x" * 2000)
    t = m.record_block_reason(cv, ".laiath/tasks/t1", "CHECK-MODE: review abcdef1", 1)
    check_shape("ralph-loop", t, True)
    # HOOK-CHANGE-TRIAGE hook-message-contract: ralph-loop.py record_block_reason gained a capped argument that drops the escalate verdict past the headless cap;
    # failure was "no assertion of the verdict list with escalate (uncapped) versus without it (capped)"; verdict: TEST-WRONG;
    # evidence: ralph-loop.py record_block_reason builds the verdict list from capped, and these two assertions pin both forms; action: test added.
    assert "--mode review --sha abcdef1" in t
    assert "--verdict clear|not_clear|escalate " in t
    t = m.record_block_reason(cv, ".laiath/tasks/t1", "CHECK-MODE: review abcdef1", 1, capped=True)
    check_shape("ralph-loop", t, True)
    assert "--verdict clear|not_clear --reason" in t
    t = m.verify_failed_reason(2, "FAILED test_x\n" * 500)
    check_shape("ralph-loop", t, True)


def test_secret_literal_gate_never_echoes_secret():
    secret = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4"
    p = {"tool_name": "Write", "tool_input": {"file_path": "docs/x.md", "content": f"token = {secret}\n"}}
    env = {**os.environ, "CLAUDE_PROJECT_DIR": os.getcwd()}
    r = subprocess.run([sys.executable, os.path.join(HOOKS_DIR, "secret-literal-gate.py")], input=json.dumps(p).encode(),
                       capture_output=True, timeout=30, env=env)
    out = r.stdout.decode()
    # HOOK-CHANGE-TRIAGE hook-message-contract: secret-literal-gate.py is unchanged in this range, its no-echo property was only unpinned;
    # failure was "no assertion that the matched literal never reaches stdout, systemMessage included"; verdict: TEST-WRONG;
    # evidence: SID-009 M1 names the offending value by location, and the secret-literal-gate.py deny text carries file, line and kind only; action: test added.
    assert secret not in out
    reason = json.loads(out)["hookSpecificOutput"]["permissionDecisionReason"]
    check_shape("secret-literal-gate", reason, True)
    m = load_hook("secret-literal-gate.py")
    check_shape("secret-literal-gate", m.DENY_TEXT.format(path="p", line=1, kind="GitHub token"), True)
