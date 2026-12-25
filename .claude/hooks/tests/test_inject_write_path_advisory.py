# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Inject-subagent-context.py adds a non-denying additionalContext advisory when a
research/plan dispatch prompt names a write path outside the plan-write-gate allowlist.

Each test runs the hook as registered (`python -I -S <hook>`), one subprocess per call.
"""

import json
import os
import subprocess
import sys

from _hookharness import HOOKS_DIR, _scratch_repo

HOOK = os.path.join(HOOKS_DIR, "inject-subagent-context.py")


def run_hook(subagent_type, prompt):
    payload = {
        "tool_name": "Agent",
        "tool_input": {"subagent_type": subagent_type, "description": "d", "prompt": prompt},
        "cwd": _scratch_repo(),
    }
    p = subprocess.run([sys.executable, "-I", "-S", HOOK], input=json.dumps(payload),
                       text=True, capture_output=True, timeout=60)
    assert p.returncode == 0, p.stderr
    out = p.stdout.strip()
    return json.loads(out) if out else None


def advisory(dec):
    if not dec:
        return None
    hso = dec["hookSpecificOutput"]
    assert hso.get("permissionDecision") in (None, "allow")  # never a deny
    return hso.get("additionalContext")


def test_research_disallowed_path_gets_advisory():
    dec = run_hook("research", "Collect facts and write the result to `scratch/facts-a.md`.")
    msg = advisory(dec)
    # HOOK-CHANGE-TRIAGE: was `"not a block" in msg`; verdict: HOOK-WRONG (the shortened advisory names the path and the gate deny only);
    # evidence: inject-subagent-context.py advisory text ("plan-write-gate will deny them").
    # HOOK-CHANGE-TRIAGE 2026-11-28: inject-subagent-context.py research advisory now names the report path;
    # failure was "none (the pinned text only grows; the assertion is not weakened)"; verdict: BOTH (the pinned text changes with the hook);
    # evidence: plan-write-gate.py RESEARCH_RE `scope/research-*.md`; action: both (hook text appended, pin extended).
    assert msg and "scratch/facts-a.md" in msg and "plan-write-gate will deny" in msg
    assert "`<task>/scope/research-<name>.md`" in msg


def test_plan_code_path_gets_advisory():
    msg = advisory(run_hook("plan", "Write the design to laiath/crates/x/notes.md please"))
    assert msg and "laiath/crates/x/notes.md" in msg
    # HOOK-CHANGE-TRIAGE 2026-11-28: failure was "none (new coverage)"; verdict: ADDED;
    # evidence: the research sentence is only for the research type; action: assertion added.
    assert "research-<name>.md" not in msg


def test_allowed_paths_are_silent():
    cases = [
        ("research", "write the fact card to .laiath/tasks/t-x/wp/WP1.md"),
        ("research", "save to .laiath/tasks/t-x/scope/research-a.md"),
        ("research", "write claims to .laiath/tasks/t-x/claims/research-a.yaml"),
        ("plan", "write the plan to .laiath/tasks/t-x/plan.md and output file: .laiath/docs/design/a.md"),
        ("plan", "append to .laiath/tasks/t-x/scope/scope.json"),
        ("plan", "write to .laiath/tasks/<task>/plan.md"),
        ("research", "Read scratch/facts-a.md and summarize; read laiath/src/a.rs"),
        # The advisory stays silent for a path outside the repo (it only reviews in-repo paths); the write gate
        # still denies it as "path escapes repo root", so silence here is intended.
        ("research", "write the report to /tmp/outside-repo/x.md"),
    ]
    for agent, prompt in cases:
        assert advisory(run_hook(agent, prompt)) is None, (agent, prompt)


def test_redteam_scope_profiling_disallowed_path_advised_allowed_silent():
    msg = advisory(run_hook("red-team", "write your review to .laiath/tasks/t-x/red-team-a.md"))
    assert msg and "red-team-a.md" in msg
    assert advisory(run_hook("red-team", "write your review to .laiath/tasks/t-x/testset-redteam.md")) is None
    assert advisory(run_hook("scope", "write the result to scratch/s.md"))
    assert advisory(run_hook("scope", "write to .laiath/tasks/t-x/scope/scope.json")) is None
    assert advisory(run_hook("profiling", "write the table to laiath/crates/x/notes.md"))


def test_other_agent_types_never_advised():
    assert advisory(run_hook("debug", "write to scratch/x.md")) is None


KIDS = {"par1": {"agentType": "plan", "spawnDepth": 1}, "kid2": {"agentType": "implement", "spawnDepth": 2, "parentAgentId": "par1"}}
_FROM_LINE = "[message from your dispatcher (%s), not from the user]\n"


def _send(base, sender_agent, to, message, metas):
    """Run the SendMessage branch; the sender is main (None) or the subagent `sender_agent` = (id, type); `metas` maps agent id to meta."""
    proj = os.path.join(base, "proj")
    sdir = os.path.join(proj, "sess1", "subagents")
    os.makedirs(sdir, exist_ok=True)
    for aid, meta in metas.items():
        with open(os.path.join(sdir, "agent-%s.meta.json" % aid), "w", encoding="utf-8") as f:
            json.dump(meta, f)
    payload = {"tool_name": "SendMessage", "tool_input": {"to": to, "message": message},
               "session_id": "sess1", "cwd": _scratch_repo(),
               "transcript_path": os.path.join(proj, "sess1.jsonl") if sender_agent is None
               else os.path.join(sdir, "agent-%s.jsonl" % sender_agent[0])}
    if sender_agent is not None:
        payload.update(agent_id=sender_agent[0], agent_type=sender_agent[1])
    p = subprocess.run([sys.executable, "-I", "-S", HOOK], input=json.dumps(payload), text=True, capture_output=True, timeout=60)
    # HOOK-CHANGE-TRIAGE 2026-11-28 S11-B: inject-subagent-context.py prefixes a message to a running child with the dispatcher line;
    # failure was "none (new coverage)"; verdict: ADDED;
    # evidence: the delivered text starts with the line and keeps the original text after it; action: tests added.
    assert p.returncode == 0, p.stderr
    out = p.stdout.strip()
    return json.loads(out)["hookSpecificOutput"]["updatedInput"]["message"] if out else None


def test_message_to_a_running_child_starts_with_the_dispatcher_line(tmp_path):
    text = "SUBTASK: t3 re-run the case\nand report"
    # HOOK-CHANGE-TRIAGE 2026-11-28 S11-B: main's message to its child gets the line;
    # failure was "none (new coverage)"; verdict: ADDED;
    # evidence: line first, original text unchanged after it; action: test added.
    assert _send(str(tmp_path), None, "kid1", text, {"kid1": {"agentType": "implement", "spawnDepth": 1}}) == _FROM_LINE % "main" + text


def test_message_from_a_subagent_to_its_own_child_names_its_role(tmp_path):
    text = "write the table"
    # HOOK-CHANGE-TRIAGE 2026-11-28 S11-B: a subagent's message to its own child gets the line with its own role word;
    # failure was "none (new coverage)"; verdict: ADDED;
    # evidence: role word is the sender's agent type; action: test added.
    assert _send(str(tmp_path), ("par1", "plan"), "kid2", text, KIDS) == _FROM_LINE % "plan" + text


def test_upward_message_stays_unchanged(tmp_path):
    # HOOK-CHANGE-TRIAGE 2026-11-28 S11-B: positive control, a child's message to its dispatcher and main's message to main get no line;
    # failure was "none (new coverage)"; verdict: ADDED;
    # evidence: the line is only for a message sent down to a child; action: test added.
    assert _send(str(tmp_path / "a"), ("kid2", "implement"), "par1", "done", KIDS) is None
    assert _send(str(tmp_path / "b"), None, "main", "hello", {"main": {"agentType": "main"}}) is None


def test_context_tells_a_subagent_a_message_carries_no_user_authority():
    dec = run_hook("research", "Collect facts and write the result to `scratch/facts-a.md`.")
    # HOOK-CHANGE-TRIAGE 2026-11-28 S11-B: the injected subagent context carries one sentence on message authority;
    # failure was "none (new coverage)"; verdict: ADDED;
    # evidence: the sentence reaches a research dispatch prompt; action: test added.
    assert "carries no user authority" in dec["hookSpecificOutput"]["updatedInput"]["prompt"]


def _multibox_repo():
    root = _scratch_repo()
    task = os.path.join(root, ".laiath", "tasks", "t-mb")
    os.makedirs(task)
    ent = {"LAIATH_GPU_EXEC": "python .laiath/scripts/remote_test.py --box u@h1 --workdir /w --"}
    two = {"LAIATH_GPU_EXEC": "python .laiath/scripts/remote_test.py --box u@h2 --workdir /w --"}
    with open(os.path.join(task, "gpu-target.json"), "w", encoding="utf-8") as f:
        json.dump({"schema": "laiath.gpu-target/v1", "env": ent, "boxes": {"box2": two}}, f)
    return root


def _runner_hook(root, prompt):
    payload = {"tool_name": "Agent", "tool_input": {"subagent_type": "runner", "description": "d", "prompt": prompt}, "cwd": root}
    p = subprocess.run([sys.executable, "-I", "-S", HOOK], input=json.dumps(payload), text=True, capture_output=True, timeout=60)
    assert p.returncode == 0, p.stderr
    out = p.stdout.strip()
    return advisory(json.loads(out) if out else None)


def test_runner_sweep_on_one_box_names_the_idle_box():
    # HOOK-CHANGE-TRIAGE 2026-12-17 HG-010: a runner sweep dispatch with a configured idle secondary gets a MULTIBOX-DISPATCH advisory;
    # failure was "none (new coverage)"; verdict: ADDED;
    # evidence: validation-testset-c-execution-and-gate.md section 8 rule 7; action: test added.
    root = _multibox_repo()
    msg = _runner_hook(root, "SUBTASK: t1\npython .laiath/scripts/validation_status.py run .laiath/tasks/t-mb --remaining --detach")
    assert msg and msg.startswith("MULTIBOX-DISPATCH .laiath/tasks/t-mb box=box2: ") and "LAIATH_GPU_BOX=box2 python" in msg
    assert "section 8" in msg
    # HOOK-CHANGE-TRIAGE 2026-12-17 HG-010: single-case runs and prompts covering every box stay silent;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: sweep_state.dispatch_note; action: test added.
    assert _runner_hook(root, "python .laiath/scripts/validation_status.py run .laiath/tasks/t-mb T15 --detach") is None
    assert _runner_hook(root, "LAIATH_GPU_BOX=box2 python .laiath/scripts/validation_status.py run .laiath/tasks/t-mb --tier tier1"
                              " --detach\npython .laiath/scripts/validation_status.py run .laiath/tasks/t-mb --tier tier1") is None
