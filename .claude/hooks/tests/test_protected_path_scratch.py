# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Scratch location: the protected-path gate denies a Bash write under /tmp, /var/tmp or /dev/shm, a `mktemp` that
uses the default temp location, and a `TMPDIR=` outside `.laiath/tmp` (rule `scratch_location`), for every agent type.

The rule is `.claude/rules/environment-and-shell.md` "Temp & scratch (canonical rule)". Before this rule only a repo-code lint
and a runner check enforced it, so a claim-reviewer seat ran `S=$(mktemp -d /tmp/mut.XXXXXX)` with no denial.

Payload text only: the strings are fed to the hook as JSON and never executed. The fixture below is the captured command.
The mutation test removes the one call that judges the rule and shows the captured fixture is then allowed, so the
denied half cannot pass on a disabled check.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HOOK = str(Path(__file__).resolve().parent.parent / "protected-path-gate.py")
ROOT = "/work/laiath"
NEXT = "NEXT: use d=$(mkdir -p .laiath/tmp && mktemp -d -p .laiath/tmp) or python3 .laiath/scripts/laiath_tmp.py"

# Captured from a reported case: a claim-reviewer seat made its mutation scratch copy this way.
CAPTURED = ("S=$(mktemp -d /tmp/mut.XXXXXX)", "claim-reviewer")


def _env(tmp_path, project=ROOT, **extra):
    env = dict(os.environ, CLAUDE_PROJECT_DIR=project, LAIATH_GATE_DENY_LOG=str(tmp_path / "denies.jsonl"))
    for k in ("LAIATH_HEADLESS_GOAL", "TMPDIR"):
        env.pop(k, None)
    env.update(extra)
    return env


def _run(tmp_path, cmd, agent="claim-reviewer", hook=HOOK, project=ROOT, **extra):
    p = {"tool_name": "Bash", "tool_input": {"command": cmd}}
    if agent:
        p["agent_type"] = agent
    r = subprocess.run([sys.executable, "-I", "-S", hook], input=json.dumps(p).encode(),
                       env=_env(tmp_path, project, **extra), capture_output=True, timeout=9)
    # HOOK-CHANGE-TRIAGE 2026-11-29 scratch-location: new check, new coverage; verdict: ADDED; evidence: the hook exits 0 for every payload (a deny is JSON on stdout); action: helper assertion.
    assert r.returncode == 0, r.stderr
    out = r.stdout.decode().strip()
    return json.loads(out).get("hookSpecificOutput", {}) if out else {}


def _denied(o):
    return o.get("permissionDecision") == "deny"


DENIED = [
    "mktemp",
    "mktemp -d",
    "mktemp -d -p /tmp",
    "mktemp -d --tmpdir=/var/tmp",
    "mktemp /dev/shm/x.XXXX",
    "echo x > /tmp/a",
    "echo x | tee /tmp/a",
    "cp a /tmp/b",
    "mv a /var/tmp/b",
    "mkdir -p /tmp/w",
    "touch /tmp/x",
    "TMPDIR=/tmp python3 x.py",
    "export TMPDIR=/var/tmp",
    "sed -i s/a/b/ /tmp/f",
    "dd if=a of=/dev/shm/x",
    "cd /tmp && touch x",
    # Copy, move, install and mkdir into the root: a copy, move or install into the scratch root itself writes there
    "cp -r laiath /tmp/",
    "cp a b /tmp",
    "cp -t /tmp a",
    "cp --target-directory=/tmp a",
    "mv a /tmp/",
    "install -t /tmp a",
    "rsync -a src/ /dev/shm/",
    # Option destinations: literal destination options of common agent commands
    "git clone --depth 1 https://example.com/y.git /tmp/y",
    "git init /tmp/repo",
    "git -C /tmp clone https://example.com/y.git z",
    "git -C /tmp init",
    "curl -o /tmp/x https://example.com/u",
    "curl --output /tmp/x https://example.com/u",
    "curl -o/tmp/x https://example.com/u",
    "curl --output=/tmp/x https://example.com/u",
    "curl -sSLo /tmp/x https://example.com/u",
    "wget -O /tmp/x https://example.com/u",
    "wget --output-document=/tmp/x https://example.com/u",
    "wget -P /tmp https://example.com/u",
    "wget --directory-prefix=/tmp/d https://example.com/u",
    "tar -xzf a.tgz -C /tmp/x",
    "tar xzf a.tgz -C /tmp/x",
    "tar -xzf a.tgz --directory=/tmp/x",
    "tar -xzf a.tgz -C/tmp/x",
    "cargo build --target-dir /tmp/t",
    "cargo test --target-dir=/tmp/t",
    "CARGO_TARGET_DIR=/tmp/t cargo build",
    "env CARGO_TARGET_DIR=/tmp/t cargo build",
    "pytest --basetemp=/tmp/x",
    "pytest --basetemp /tmp/x",
    ".venv/bin/python -m pytest --basetemp=/tmp/x",
    # a wrapper still runs the creating command
    "command mktemp -d",
    "sudo mktemp -d",
    "nice mktemp -d",
]

ALLOWED = [
    "cat /tmp/x",                                               # a read
    "ls /tmp",
    "cp /tmp/x docs/x",                                         # a copy out of /tmp is a read
    'echo "see /tmp/x"',                                        # text that names it
    "grep -n mktemp docs/a.md",
    "git commit -m 'mktemp -d /tmp/x'",                          # a quoted message
    "d=$(mkdir -p .laiath/tmp && mktemp -d -p .laiath/tmp)",     # the sanctioned form
    "mktemp -d -p .laiath/tmp/run",
    "TMPDIR=.laiath/tmp mktemp -d",
    "mkdir -p $HOME/.cache/laiath-setup",                        # the bootstrap exception
    "python3 .laiath/scripts/laiath_tmp.py",
    "ssh host 'mktemp -d /tmp/x'",                               # a remote-box command
    "mktemp -u",                                                 # a dry run creates nothing
    "cat > .laiath/tmp/x <<'EOT'\n/tmp/x\nEOT",                  # /tmp only inside a heredoc body
    "echo x > docs/a.md",
    # HOOK-CHANGE-TRIAGE 2026-11-29 scratch-location: the earlier DENIED row `rm -rf /tmp/w` moved here; failure was "rm of a /tmp path denied while the rule orders removing what was created"; verdict: HOOK-WRONG; evidence: .claude/rules/environment-and-shell.md Temp & scratch ("Remove what you create"), recorded decision that the gate does not judge rm; action: gate no longer judges rm, row moved.
    "rm -rf /tmp/w",
    "rm /tmp/x",
    "rm -f .laiath/tmp/x /tmp/y",
    "rmdir /tmp/w",
    # Lookups: lookups of mktemp create nothing
    "command -v mktemp",
    "command -V mktemp",
    "if command -v mktemp >/dev/null 2>&1; then echo y; fi",
    "mktemp --help",
    "mktemp --version",
    # Copy, move, install and mkdir into the root: a single-operand ln, a copy out of the root and a mkdir of the root itself write nothing new there
    "ln -s /tmp",
    "mkdir /tmp",
    # Option destinations: reads and in-project destinations stay allowed
    "git -C /tmp log",
    "git clone /tmp/src docs/x",
    "git clone --depth 1 /tmp/src",
    "git init",
    "curl -s https://example.com/u > .laiath/tmp/x",
    "curl -s https://example.com/u -o .laiath/tmp/x",
    'curl -H "X: /tmp/a" https://example.com/u -o /dev/null',
    "wget -qO- https://example.com/u",
    "wget -O .laiath/tmp/x https://example.com/u",
    "tar -tf /tmp/a.tgz",
    "tar -xzf /tmp/a.tgz -C .laiath/tmp/x",
    "tar -C /tmp -czf out.tgz foo",
    "CARGO_TARGET_DIR=.laiath/tmp/t cargo build",
    ".venv/bin/python -m pytest --basetemp=.laiath/tmp/x",
    # accepted limits (recorded decision to accept them): a variable-held path, $TMPDIR, an interpreter body
    "d=/tmp; touch $d/x",
    "echo x > $TMPDIR/x",
    "python3 -c \"open('/tmp/x','w')\"",
]


# HOOK-CHANGE-TRIAGE 2026-11-29 scratch-location: protected-path-gate.py gained the scratch-location deny; this is its new coverage; verdict: ADDED;
# evidence: the captured claim-reviewer command below was allowed before the check and is denied with the NEXT text after it; action: new test file.
def test_captured_claim_reviewer_mktemp_is_denied_with_next_text(tmp_path):
    cmd, agent = CAPTURED
    o = _run(tmp_path, cmd, agent)
    assert _denied(o), o
    reason = o["permissionDecisionReason"]
    assert "scratch_location" in reason and NEXT in reason, reason


# HOOK-CHANGE-TRIAGE 2026-11-29 scratch-location: new check, new coverage; verdict: ADDED; evidence: each command writes or creates under a scratch root or the default temp location; action: new parametrized test.
@pytest.mark.parametrize("agent", ["claim-reviewer", "debug", "implement", None])
@pytest.mark.parametrize("cmd", DENIED)
def test_scratch_writes_are_denied_for_every_agent(tmp_path, cmd, agent):
    o = _run(tmp_path, cmd, agent)
    assert _denied(o) and "scratch_location" in o["permissionDecisionReason"], (cmd, agent, o)


# HOOK-CHANGE-TRIAGE 2026-11-29 scratch-location: new check, new coverage; verdict: ADDED; evidence: reads, quoted text, the sanctioned form and the documented exceptions stay allowed (zero false positives); action: new parametrized test.
@pytest.mark.parametrize("agent", ["claim-reviewer", None])
@pytest.mark.parametrize("cmd", ALLOWED)
def test_reads_text_and_sanctioned_forms_are_allowed(tmp_path, cmd, agent):
    assert not _denied(_run(tmp_path, cmd, agent)), cmd


# HOOK-CHANGE-TRIAGE 2026-11-29 scratch-location: new check, new coverage; verdict: ADDED; evidence: a hook environment whose TMPDIR is under .laiath/tmp makes a bare mktemp land there; action: new test.
def test_bare_mktemp_is_allowed_when_the_default_location_is_laiath_tmp(tmp_path):
    assert not _denied(_run(tmp_path, "mktemp -d", TMPDIR=ROOT + "/.laiath/tmp/run"))
    assert _denied(_run(tmp_path, "mktemp -d", TMPDIR=ROOT + "/elsewhere"))


def _model_enable_project(tmp_path, task_type):
    (tmp_path / ".laiath").mkdir(exist_ok=True)
    (tmp_path / ".laiath" / ".current-task").write_text(".laiath/tasks/t1\n", encoding="utf-8")
    (tmp_path / ".laiath" / "tasks" / "t1").mkdir(parents=True, exist_ok=True)
    (tmp_path / ".laiath" / "tasks" / "t1" / "task.json").write_text(json.dumps({"meta": {"task_type": task_type}}), encoding="utf-8")
    return str(tmp_path)


# HOOK-CHANGE-TRIAGE 2026-11-29 scratch-location: new check, new coverage; verdict: ADDED; evidence: plan-write-gate.py SCRATCH_ROOTS documents /tmp scratch for plan and scope on a model-enable task only; action: new test.
@pytest.mark.parametrize("agent,task_type,denied", [
    ("plan", "model-enable", False),
    ("scope", "model-enable", False),
    ("plan", "feature-enable", True),
    ("debug", "model-enable", True),
])
def test_model_enable_plan_and_scope_scratch_exception(tmp_path, agent, task_type, denied):
    project = _model_enable_project(tmp_path, task_type)
    assert _denied(_run(tmp_path, "mkdir -p /tmp/gguf-analysis", agent, project=project)) is denied


# HOOK-CHANGE-TRIAGE 2026-11-29 scratch-location: new check, new coverage; verdict: ADDED; evidence: the check is the only reason the captured command is denied; action: mutation test.
def test_removing_the_check_lets_the_captured_command_through(tmp_path):
    """Mutation: the copy of the hook with the scratch judge call removed allows the captured command, so the denied tests
    above fail when the check is removed (the live hook denies the same command)."""
    src = Path(HOOK).read_text(encoding="utf-8")
    call = 'why = None if _scratch_exempt(payload) else _tmp_bash_violation(cmd, payload.get("cwd"))'
    assert src.count(call) == 1, "the judge call moved: update this mutation"
    mut = tmp_path / "mut"
    mut.mkdir()
    for f in Path(HOOK).parent.glob("_*.py"):
        (mut / f.name).write_text(f.read_text(encoding="utf-8"), encoding="utf-8")
    (mut / "protected-path-gate.py").write_text(src.replace(call, "why = None"), encoding="utf-8")
    # HOOK-CHANGE-TRIAGE 2026-11-29 scratch-location: new check, new coverage; verdict: ADDED; evidence: mutated copy allows the captured command, live hook denies it; action: mutation assertions.
    cmd, agent = CAPTURED
    assert not _denied(_run(tmp_path, cmd, agent, hook=str(mut / "protected-path-gate.py")))
    assert _denied(_run(tmp_path, cmd, agent))


def _mutant_hook(tmp_path, old, new):
    """A copy of the gate (with its sibling helpers) whose source has `old` replaced by `new`; `old` must occur exactly once."""
    src = Path(HOOK).read_text(encoding="utf-8")
    assert src.count(old) == 1, "the mutated line moved: update this mutation: " + old
    mut = tmp_path / "mut-fix3"
    mut.mkdir(exist_ok=True)
    for f in Path(HOOK).parent.glob("_*.py"):
        (mut / f.name).write_text(f.read_text(encoding="utf-8"), encoding="utf-8")
    (mut / "protected-path-gate.py").write_text(src.replace(old, new), encoding="utf-8")
    return str(mut / "protected-path-gate.py")


# (the code line, its mutation, a command whose verdict the line decides, the live verdict: True = denied)
SCRATCH_MUTATIONS = [
    ("base = bool(tdirs) or len(ops) > 1 or vname == \"install\"", "base = False", "cp -r laiath /tmp/", True),
    ("base = bool(tdirs) or len(ops) > 1 or vname == \"install\"", "base = False", "install -t /tmp a", True),
    ("    if vname in WRITE_ALL:\n        targets = ops", "    if vname in WRITE_ALL or vname in REMOVERS:\n        targets = ops", "rm -rf /tmp/w", False),
    ("    if _command_query(pre):\n        return None\n", "", "command -v mktemp", False),
    ("        if a in (\"--help\", \"--version\"):", "        if False:", "mktemp --help", False),
    ("        if a in (\"--help\", \"--version\"):", "        if False:", "mktemp --version", False),
    ("    if vname == \"git\":\n        return _git_dests(args)", "    if False:\n        return []", "git clone --depth 1 https://example.com/y.git /tmp/y", True),
    ("    if vname == \"curl\":", "    if False:", "curl -o /tmp/x https://example.com/u", True),
    ("    if vname == \"wget\":", "    if False:", "wget -O /tmp/x https://example.com/u", True),
    ("    if vname == \"tar\" and _tar_extracts(args):", "    if False:", "tar -xzf a.tgz -C /tmp/x", True),
    ("    if vname == \"cargo\":", "    if False:", "cargo build --target-dir /tmp/t", True),
    ("or _target_assign(pre, cwd)", "", "CARGO_TARGET_DIR=/tmp/t cargo build", True),
    ("    if vname in (\"pytest\", \"py.test\")", "    if False and vname in (\"pytest\", \"py.test\")", "pytest --basetemp=/tmp/x", True),
]


# HOOK-CHANGE-TRIAGE 2026-11-29 scratch-location: mutation battery; verdict: ADDED; evidence: each mutated copy flips the verdict of the command the removed line decides, the live hook keeps it; action: one parametrized test per fixed line.
@pytest.mark.parametrize("old,new,cmd,live_denied", SCRATCH_MUTATIONS)
def test_each_fix3_line_decides_its_command(tmp_path, old, new, cmd, live_denied):
    mut = _mutant_hook(tmp_path, old, new)
    assert _denied(_run(tmp_path, cmd, "debug")) is live_denied, ("live", cmd)
    assert _denied(_run(tmp_path, cmd, "debug", hook=mut)) is (not live_denied), ("mutant", cmd)
