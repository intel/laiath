# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""K14 home state: the repo-anchored protected-path gate keeps the per-user `~/.laiath` directory writable.

P3 renames the project state dir `.laiath/` -> `.laiath/`. A user-level `~/.laiath` (engine caches such as `kv_cache`)
must stay outside the gate: matching is anchored at the project root and never uses a bare `laiath` token (that would
match the engine tree `laiath/`). The denied controls make the test non-vacuous: if the gate were switched off or the
allowed commands were matched by a loose token, the denied half fails. P3 rewrites the `.laiath` literals below to
`.laiath` together with the gate, so the same assertions hold on both sides of the cutover.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HOOK = str(Path(__file__).resolve().parent.parent / "protected-path-gate.py")
ROOT = "/work/laiath"


def _decision(cmd, agent="implement", headless=False):
    p = {"tool_name": "Bash", "tool_input": {"command": cmd}}
    if agent:
        p["agent_type"] = agent
    env = dict(os.environ, CLAUDE_PROJECT_DIR=ROOT)
    env.pop("LAIATH_HEADLESS_GOAL", None)
    if headless:
        env["LAIATH_HEADLESS_GOAL"] = "1"
    r = subprocess.run([sys.executable, HOOK], input=json.dumps(p).encode(), env=env,
                       capture_output=True, timeout=9)
    assert r.returncode == 0, r.stderr
    out = r.stdout.decode().strip()
    o = json.loads(out).get("hookSpecificOutput", {}) if out else {}
    return o.get("permissionDecision", "allow")


# Payload text only: these strings are fed to the hook as JSON and never executed.
HOME_STATE_ALLOWED = [
    "rm -rf ~/.laiath/kv_cache",
    "rm -rf $HOME/.laiath/kv_cache",
    "rm -rf ~/.laiath",
    "mkdir -p ~/.laiath/kv_cache && touch ~/.laiath/kv_cache/x",
    "rm -rf laiath/target",                      # the engine tree is not state either
    "cd laiath && rm -rf target",
]

# Hook-owned project state: a removal of the project state dir, or of the option-pipeline dir under it, is denied.
PROJECT_STATE_DENIED = [
    "rm -rf .laiath",
    "rm -rf .laiath/.option-pipeline",
]


@pytest.mark.parametrize("headless", [False, True])
@pytest.mark.parametrize("agent", ["implement", None])
@pytest.mark.parametrize("cmd", HOME_STATE_ALLOWED)
def test_home_state_and_engine_tree_stay_writable(cmd, agent, headless):
    assert _decision(cmd, agent, headless) == "allow", cmd


@pytest.mark.parametrize("agent", ["implement", None])
@pytest.mark.parametrize("cmd", PROJECT_STATE_DENIED)
def test_project_state_removal_is_denied(cmd, agent):
    # positive control: the gate is live, so the allow results above are not a disabled gate
    assert _decision(cmd, agent) == "deny", cmd


def test_gate_is_not_matched_by_a_bare_engine_token():
    # a token-only match on `laiath` would deny a command that merely names the engine tree
    assert _decision("ls laiath/crates && cat laiath/Cargo.toml") == "allow"
