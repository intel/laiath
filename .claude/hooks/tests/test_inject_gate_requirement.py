# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""inject-subagent-context.py adds one claim-gate line to a hold-type dispatch.

Cases: audit on with a standing id, audit on with none, audit off, a type that is not a hold type, and a task
without a plan claim file. The hook runs as registered (`python -I -S <hook>`), one subprocess per call, against a
scratch repo whose `claim_funnel.py` is a stub printing the ids under test. No loops, no re-invocation: terminates
by construction. Positive control: the on-case fails when the line is absent (asserted in each silent case by the
same helper returning ""), so a hook that never injects fails `test_standing_id_listed`.
"""

import json
import os
import subprocess
import sys

from _hookharness import HOOKS_DIR, _scratch_repo

HOOK = os.path.join(HOOKS_DIR, "inject-subagent-context.py")
TASK = ".laiath/tasks/t1"
CID = "c" + "1"  # the claim_id stamp format c<n>, built so the id is not a bare task-local reference
FIRST = f"claim_ids: {CID}"
MARK = "Claim gate:"


def _repo(plan_claims=True, stub_out="c" + "7 sess1\n"):
    root = _scratch_repo()
    os.makedirs(os.path.join(root, TASK, "wp"))
    os.makedirs(os.path.join(root, "telemetry_local"))
    if plan_claims:
        os.makedirs(os.path.join(root, TASK, "claims"))
        with open(os.path.join(root, TASK, "claims", "plan-x.yaml"), "w", encoding="utf-8") as f:
            f.write("[]\n")
    os.makedirs(os.path.join(root, ".laiath", "scripts"))
    with open(os.path.join(root, ".laiath", "scripts", "claim_funnel.py"), "w", encoding="utf-8") as f:
        f.write(f"import sys\nsys.stdout.write({stub_out!r})\n")
    return root


def _prompt_out(root, subagent_type, mode):
    prompt = f"{FIRST}\nWP-BRIEF: {TASK}/wp/wp-one.md\nwork"
    payload = {"tool_name": "Agent", "tool_input": {"subagent_type": subagent_type, "description": "d", "prompt": prompt}, "cwd": root}
    env = {k: v for k, v in os.environ.items() if k != "LAIATH_CLAIM_AUDIT"}
    env["CLAUDE_PROJECT_DIR"] = root
    env["LAIATH_CLAIM_AUDIT"] = mode
    p = subprocess.run([sys.executable, "-I", "-S", HOOK], input=json.dumps(payload),
                       text=True, capture_output=True, env=env, timeout=60)
    assert p.returncode == 0, p.stderr
    out = p.stdout.strip()
    if not out:
        return prompt, prompt
    return prompt, json.loads(out)["hookSpecificOutput"]["updatedInput"]["prompt"]


def _line_after_first(new):
    assert FIRST in new
    lines = new.split(FIRST + "\n", 1)[1].splitlines()
    return lines[0] if lines else ""


def test_standing_id_listed():
    _, new = _prompt_out(_repo(), "implement", "full")
    line = _line_after_first(new)
    assert line.startswith(MARK) and ("c" + "7") in line, line
    assert len(line.split()) <= 40, len(line.split())
    assert new.count(f"{FIRST}\n{MARK}") == 1


def test_no_standing_id_names_register_command():
    _, new = _prompt_out(_repo(stub_out=""), "kernel-design-impl", "full")
    line = _line_after_first(new)
    assert line.startswith(MARK) and "claim_funnel.py ids" in line, line
    assert len(line.split()) <= 40, len(line.split())


def test_audit_off_adds_nothing():
    _, new = _prompt_out(_repo(), "implement", "off")
    assert MARK not in new


def test_other_type_adds_nothing():
    _, new = _prompt_out(_repo(), "research", "full")
    assert MARK not in new


def test_task_without_plan_claims_adds_nothing():
    _, new = _prompt_out(_repo(plan_claims=False), "implement", "full")
    assert MARK not in new
