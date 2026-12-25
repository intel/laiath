# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for plan-explore-budget.py (V03 matrix, V04 replay)."""

import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

HOOK = Path(__file__).resolve().parents[1] / "plan-explore-budget.py"
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "newtest6" / "plan_tool_sequences.json"
REPO = Path(__file__).resolve().parents[3]
# The hook's counter files live under `<project root>/.laiath/tmp/s/<sid8>/plan-explore/` (the test project root, removed with `tmp_path`).


def _project(tmp_path, with_task=True, plan_md=False, scope=False):
    root = tmp_path / "proj"
    (root / ".laiath" / "scripts").mkdir(parents=True)
    src = REPO / ".laiath" / "scripts" / "common"
    dst = root / ".laiath" / "scripts" / "common"
    import shutil
    shutil.copytree(src, dst)
    if scope:
        for mod in ("scope_validate.py", "task_types.py"):  # scope_validate imports task_types
            shutil.copy(REPO / ".laiath" / "scripts" / mod, root / ".laiath" / "scripts")
    if with_task:
        t = root / ".laiath" / "tasks" / "t1"
        t.mkdir(parents=True)
        (root / ".laiath" / ".current-task").write_text(".laiath/tasks/t1", encoding="utf-8")
        # `run` sends a session id, so the hook resolves the task through the session pointer, not the legacy file.
        (root / ".laiath" / ".sessions").mkdir()
        (root / ".laiath" / ".sessions" / f"{SID}.task").write_text(".laiath/tasks/t1", encoding="utf-8")
        if plan_md:
            (t / "plan.md").write_text("x", encoding="utf-8")
    return root


SID = "sess-pe1"
_SESSION_ENVS = ("CLAUDE_CODE_SESSION_ID", "CLAUDE_SESSION_ID", "LAIATH_SESSION_ID", "LAIATH_TMP_ROOT")


def run(root, agent_type="plan", agent_id="a", tool="Read", command=None, raw=False, sid=SID):
    payload = {"tool_name": tool, "tool_input": {}}
    if sid:
        payload["session_id"] = sid
    if command is not None:
        payload["tool_input"] = {"command": command}
    if agent_type:
        payload["agent_type"] = agent_type
    if agent_id:
        payload["agent_id"] = agent_id
    r = subprocess.run([sys.executable, str(HOOK)], input=json.dumps(payload).encode(),
                       env={**{k: v for k, v in os.environ.items() if k not in _SESSION_ENVS}, "CLAUDE_PROJECT_DIR": str(root)},
                       capture_output=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return r.stdout.decode() if raw else "deny" in r.stdout.decode()


def _id():
    return "t-" + uuid.uuid4().hex


# The hook keeps one counter file per agent id under `<root>/.laiath/tmp/s/<sid8>/plan-explore/` (plan-explore-budget.py `main`). A test whose
# subject is NOT the counting itself seeds that file at the limit instead of spending 45 real hook processes (~0.08 s each, ~3.4 s a
# test): `test_denies_after_limit_before_plan_md`, `test_counter_per_agent_id` and `test_seeded_counter_is_the_hooks_own_state` keep the
# counting honest against the real entry point, and the last one pins the seed to the format the hook writes.
def _counter_file(root, aid, sid=SID):
    d = os.path.join(str(root), ".laiath", "tmp", "s", sid[:8], "plan-explore")
    return os.path.join(d, "".join(c for c in str(aid) if c.isalnum() or c in "-_") + ".json")


def _seed(root, aid, count=45):
    os.makedirs(os.path.dirname(_counter_file(root, aid)), exist_ok=True)
    with open(_counter_file(root, aid), "w", encoding="utf-8") as fh:
        json.dump({"count": count}, fh)


def _counter(root, aid):
    with open(_counter_file(root, aid), encoding="utf-8") as fh:
        return json.load(fh)


def test_denies_after_limit_before_plan_md(tmp_path):
    root, aid = _project(tmp_path), _id()
    res = [run(root, agent_id=aid) for _ in range(46)]
    assert not any(res[:45]) and res[45]
    # HOOK-CHANGE-TRIAGE 2026-11-28: plan-explore-budget.py counter moved to <root>/.laiath/tmp/plan-explore;
    # failure was "none (_counter(aid) read the old system-temp path)"; verdict: TEST-WRONG;
    # evidence: plan-explore-budget.py:592 (d = os.path.join(root, ".laiath", "tmp", "plan-explore")); action: test edited (counter helpers take the root).
    assert _counter(root, aid) == {"count": 46}


def test_seeded_counter_is_the_hooks_own_state(tmp_path):
    """The seed `_seed` writes is byte-for-byte what the hook writes after the same number of real calls."""
    root, real, seeded = _project(tmp_path), _id(), _id()
    for _ in range(45):
        run(root, agent_id=real)
    _seed(root, seeded)
    with open(_counter_file(root, real), "rb") as a, open(_counter_file(root, seeded), "rb") as b:
        assert a.read() == b.read()
    assert run(root, agent_id=real) and run(root, agent_id=seeded)


def test_plan_md_exists_allows(tmp_path):
    root, aid = _project(tmp_path, plan_md=True), _id()
    _seed(root, aid)
    assert not any(run(root, agent_id=aid) for _ in range(5))      # calls 46-50 would deny if they were counted
    # HOOK-CHANGE-TRIAGE 2026-11-28: plan-explore-budget.py counter moved to <root>/.laiath/tmp/plan-explore;
    # failure was "none (_counter(aid) read the old system-temp path)"; verdict: TEST-WRONG;
    # evidence: plan-explore-budget.py:592 (d = os.path.join(root, ".laiath", "tmp", "plan-explore")); action: test edited (counter helpers take the root).
    assert _counter(root, aid) == {"count": 45}


def test_plan_lite_md_exists_allows(tmp_path):
    # HOOK-CHANGE-TRIAGE 2026-12-02: plan-explore-budget.py early return now also opens on plan-lite.md;
    # failure was "[PLAN BUDGET] deny after plan-lite.md was written"; verdict: HOOK-WRONG; evidence: HG-001.
    root, aid = _project(tmp_path), _id()
    (root / ".laiath" / "tasks" / "t1" / "plan-lite.md").write_text("x", encoding="utf-8")
    _seed(root, aid)
    assert not any(run(root, agent_id=aid) for _ in range(5))
    assert _counter(root, aid) == {"count": 45}


def test_neither_plan_file_deny_names_plan_lite(tmp_path):
    # HOOK-CHANGE-TRIAGE 2026-12-02: DENY text names both files; verdict: HOOK-WRONG; evidence: HG-001.
    root, aid = _project(tmp_path), _id()
    _seed(root, aid)
    out = run(root, agent_id=aid, raw=True)
    assert "deny" in out and "plan-lite.md" in out and "write <task>/plan.md now" in out


def test_counter_dir_is_the_session_dir(tmp_path, monkeypatch):
    """The counter dir is `_tmp_layout.session_dir(root, payload)/plan-explore` (the hook-side twin of `laiath_tmp.session_dir`)."""
    root, aid = _project(tmp_path), _id()
    for k in _SESSION_ENVS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.syspath_prepend(str(REPO / ".claude" / "hooks"))
    import _tmp_layout
    assert not run(root, agent_id=aid)
    # HOOK-CHANGE-TRIAGE 2026-12-24: plan-explore-budget.py counter moved from <root>/.laiath/tmp/plan-explore to the session dir;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: plan-explore-budget.py counter block; action: test added.
    assert os.path.dirname(_counter_file(root, aid)) == str(_tmp_layout.session_dir(root, {"session_id": SID}) / "plan-explore")
    assert _counter(root, aid) == {"count": 1}


def test_two_sessions_do_not_share_a_counter(tmp_path):
    # HOOK-CHANGE-TRIAGE 2026-12-24: counter is per session; verdict: ADDED; evidence: plan-explore-budget.py counter block.
    root, aid = _project(tmp_path), _id()
    _seed(root, aid)
    (root / ".laiath" / ".sessions" / "sess-pe2.task").write_text(".laiath/tasks/t1", encoding="utf-8")
    assert run(root, agent_id=aid, sid=SID)
    assert not run(root, agent_id=aid, sid="sess-pe2")
    assert _counter(root, aid) == {"count": 46}
    with open(_counter_file(root, aid, "sess-pe2"), encoding="utf-8") as fh:
        assert json.load(fh) == {"count": 1}


def test_non_plan_agent_allows(tmp_path):
    root, aid = _project(tmp_path), _id()
    _seed(root, aid)
    assert not any(run(root, agent_type="implement", agent_id=aid) for _ in range(5))
    # HOOK-CHANGE-TRIAGE 2026-11-28: plan-explore-budget.py counter moved to <root>/.laiath/tmp/plan-explore;
    # failure was "none (_counter(aid) read the old system-temp path)"; verdict: TEST-WRONG;
    # evidence: plan-explore-budget.py:592 (d = os.path.join(root, ".laiath", "tmp", "plan-explore")); action: test edited (counter helpers take the root).
    assert _counter(root, aid) == {"count": 45}


def test_main_session_allows(tmp_path):
    root = _project(tmp_path)
    assert not any(run(root, agent_type=None, agent_id=None) for _ in range(5))     # no agent id: there is no counter to run out


def test_no_task_allows(tmp_path):
    root, aid = _project(tmp_path, with_task=False), _id()
    _seed(root, aid)
    assert not any(run(root, agent_id=aid) for _ in range(5))
    # HOOK-CHANGE-TRIAGE 2026-11-28: plan-explore-budget.py counter moved to <root>/.laiath/tmp/plan-explore;
    # failure was "none (_counter(aid) read the old system-temp path)"; verdict: TEST-WRONG;
    # evidence: plan-explore-budget.py:592 (d = os.path.join(root, ".laiath", "tmp", "plan-explore")); action: test edited (counter helpers take the root).
    assert _counter(root, aid) == {"count": 45}


def test_counter_per_agent_id(tmp_path):
    root, a, b = _project(tmp_path), _id(), _id()
    for _ in range(45):
        run(root, agent_id=a)
    assert run(root, agent_id=a)
    assert not run(root, agent_id=b)


def test_replay(tmp_path):
    fx = json.loads(FIXTURE.read_text(encoding="utf-8"))
    def replay(seq):
        root, aid = _project(tmp_path / uuid.uuid4().hex), _id()
        first = None
        for i, name in enumerate(seq["tools"], 1):
            if name in ("Write", "Edit", "MultiEdit"):
                break
            if run(root, agent_id=aid, tool=name) and first is None:
                first = i
        return first
    l1, au = fx["level1"], fx["audit"]
    first = replay(l1)
    # audit ran with plan.md present
    root, aid = _project(tmp_path / "au", plan_md=True), _id()
    denies = sum(run(root, agent_id=aid, tool=n) for n in au["tools"] if n not in ("Write", "Edit"))
    print(f"REPLAY level1 first_deny={first} recorded_first_write={l1['first_write_index'] + 1} audit_denies={denies}")
    assert first == 46 and l1["first_write_index"] + 1 == 94 and denies == 0


DENY_CMDS = ["gh pr list --search 1490", "git branch -a", "git log --all --oneline",
             "git fetch origin", "git show origin/issue-1490:x"]
ALLOW_CMDS = ["git log -5", "git diff origin/main -- x", "git status"]


def test_prior_art_denied_before_and_after_plan_md(tmp_path):
    for plan_md in (False, True):
        root = _project(tmp_path / str(plan_md), plan_md=plan_md)
        for c in DENY_CMDS:
            out = run(root, agent_id=_id(), tool="Bash", command=c, raw=True)
            assert "deny" in out and "[PLAN PRIOR-ART]" in out, c


def test_non_prior_art_bash_allowed(tmp_path):
    root = _project(tmp_path, plan_md=True)
    for c in ALLOW_CMDS:
        assert not run(root, agent_id=_id(), tool="Bash", command=c), c


def test_research_agent_prior_art_allowed(tmp_path):
    root = _project(tmp_path)
    assert not run(root, agent_type="research", agent_id=_id(), tool="Bash", command="gh pr list")


def test_prior_art_text_names_alternative(tmp_path):
    root = _project(tmp_path, plan_md=True)
    out = run(root, agent_id=_id(), tool="Bash", command="gh pr list", raw=True)
    assert "deny" in out and "[PLAN PRIOR-ART]" in out
    reason = json.loads(out)["hookSpecificOutput"]["permissionDecisionReason"]
    assert "git show HEAD:<path>" in reason
    assert "base tree" in reason
    assert not run(root, agent_id=_id(), tool="Bash", command="git show HEAD:x")


# ---------------------------------------------------------------------------
# (analysis mode deny text), NF-04 (budget exemption for non-exploring Bash)
# ---------------------------------------------------------------------------

ANALYSIS_HEADS = ("Inputs", "Metadata diff", "Tensor diff", "Layer pattern", "Tokenizer and chat template",
                  "Nearest integrated model", "Engine impact", "Kernel impact", "Risks")


def _gguf_task(root, complete=False):
    t = root / ".laiath" / "tasks" / "t1"
    (t / "task.json").write_text(json.dumps({"createdTs": "2026-11-01T00:00:00Z"}), encoding="utf-8")
    (t / "prd.md").write_text("enable model-Q4.gguf on this box", encoding="utf-8")
    if complete:
        (t / "gguf-analysis.md").write_text("".join(f"## {h}\nx\n" for h in ANALYSIS_HEADS), encoding="utf-8")


def _exhaust(root, aid, calls=45):
    """Leave the agent with `calls` read-only calls counted (seeded, see `_seed`)."""
    _seed(root, aid, calls)


def test_gguf_analysis_mode_deny_names_the_analysis_file_not_plan_md(tmp_path):
    root, aid = _project(tmp_path, scope=True), _id()
    _gguf_task(root)
    _exhaust(root, aid)
    out = run(root, agent_id=aid, raw=True)
    assert "deny" in out
    assert "gguf-analysis.md" in out
    assert "write <task>/plan.md now" not in out


def test_complete_gguf_analysis_keeps_the_plan_md_text(tmp_path):
    root, aid = _project(tmp_path, scope=True), _id()
    _gguf_task(root, complete=True)
    _exhaust(root, aid)
    out = run(root, agent_id=aid, raw=True)
    assert "deny" in out and "write <task>/plan.md now" in out


def test_non_gguf_task_keeps_the_plan_md_text(tmp_path):
    root, aid = _project(tmp_path, scope=True), _id()
    _exhaust(root, aid)
    out = run(root, agent_id=aid, raw=True)
    assert "deny" in out and "write <task>/plan.md now" in out


def test_scope_validate_missing_fails_open_with_the_old_text(tmp_path):
    root, aid = _project(tmp_path), _id()
    _exhaust(root, aid)
    out = run(root, agent_id=aid, raw=True)
    assert "deny" in out and "write <task>/plan.md now" in out


EXEMPT_CMDS = [
    "python3 .laiath/scripts/gap_record.py check x.md",
    "python3 -I .laiath/scripts/gap_record.py add --title t",
    "cd /w/proj; python3 .laiath/scripts/subtasks.py summary 2>&1 | head -20",
    "python .laiath/scripts/subtasks.py set t3 completed | tail -5",
    "python3 .laiath/scripts/gap_record.py --help",
    # HOOK-CHANGE-TRIAGE plan-explore-budget: the exemption list gained the gap status commands;
    # failure was "none: new commands pinned"; verdict: ADDED;
    # evidence: gap_record.py close|block|plan|fold write one row and read no repo file; action: exempt cases added.
    "python3 .laiath/scripts/gap_record.py close HG-1 --evidence x",
    "python3 .laiath/scripts/gap_record.py block HG-1 --reason x",
    "python3 .laiath/scripts/gap_record.py plan HG-1 --note x",
    "python3 .laiath/scripts/gap_record.py fold HG-1 --into HG-2",
    # I-11: the decision ledger bookkeeping that the S5 and stop deny texts tell the agent to run
    "python3 .laiath/scripts/decide.py record --id d-x --subject \"May I install the pkgs?\" --alt allow:install:R0 --chosen allow",
    "python3 .laiath/scripts/decide.py list 2>&1 | head -20",
    "python3 -I .laiath/scripts/decide.py status",
]
NOT_EXEMPT_CMDS = [
    "grep -r foo .",
    "python3 .laiath/scripts/gap_record.py check x.md; cat secrets",
    "python3 .laiath/scripts/gap_record.py check x.md && ls",
    "python3 .laiath/scripts/gap_record.py close HG-1 --evidence x; cat secrets",
    "python3 .laiath/scripts/gap_record.py check $(cat y)",
    "python3 .laiath/scripts/subtasks.py delete t1",
    "python3 .laiath/scripts/subtasks.py list",
    "python3 .laiath/scripts/other.py list",
    "python3 .laiath/scripts/decide.py nuke",
    "python3 .laiath/scripts/decide.py record --id d-x; cat secrets",
    "python3 .laiath/scripts/decide.py record --id $(cat y)",
    "python3 .laiath/scripts/gap_record.py check x.md | tee y",
    "cd x;cat<.laiath/workflow.md;true; python3 .laiath/scripts/subtasks.py summary",
    "cd x&&cat .laiath/workflow.md&&true; python3 .laiath/scripts/subtasks.py summary",
    "cd x|cat .laiath/workflow.md;python3 .laiath/scripts/subtasks.py summary",
    "cd $(cat y); python3 .laiath/scripts/subtasks.py summary",
    "cd `cat y`; python3 .laiath/scripts/subtasks.py summary",
]


def test_builtin_bookkeeping_commands_pass_after_the_budget_is_spent(tmp_path):
    root, aid = _project(tmp_path), _id()
    _exhaust(root, aid)
    assert run(root, agent_id=aid)
    for c in EXEMPT_CMDS:
        assert not run(root, agent_id=aid, tool="Bash", command=c), c
    for c in NOT_EXEMPT_CMDS:
        assert run(root, agent_id=aid, tool="Bash", command=c), c


def test_exempt_token_no_backtrack():
    import time
    tests_dir = str(Path(__file__).resolve().parent)
    if tests_dir not in sys.path:
        sys.path.insert(0, tests_dir)
    from _hookharness import load_hook
    mod = load_hook("plan-explore-budget.py")
    cmd = "python3 .laiath/scripts/subtasks.py summary " + ("a" * 40) + ";"
    t0 = time.monotonic()
    m = mod.EXEMPT_BASH_RE.fullmatch(cmd)
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    assert m is None
    assert elapsed_ms < 50.0, f"EXEMPT_BASH_RE took {elapsed_ms:.2f} ms"


def test_explore_budget_exempts_subtasks_summary(tmp_path):
    root, aid = _project(tmp_path), _id()
    _exhaust(root, aid)
    for c in (
        "python3 .laiath/scripts/subtasks.py summary",
        "python3 .laiath/scripts/subtasks.py show t1",
        "python3 .laiath/scripts/subtasks.py progress",
        "python3 .laiath/scripts/subtasks.py edit t1 --title x",
        "python3 .laiath/scripts/gap_record.py scan-denies --events x",
        "python3 .laiath/scripts/gap_record.py hook --time t",
    ):
        assert not run(root, agent_id=aid, tool="Bash", command=c), c
    for c in (
        "python3 .laiath/scripts/subtasks.py list",
        "python3 .laiath/scripts/subtasks.py check",
        "python3 .laiath/scripts/subtasks.py status",
        "python3 .laiath/scripts/gap_record.py status",
    ):
        assert run(root, agent_id=aid, tool="Bash", command=c), c


def test_exempt_commands_are_not_counted(tmp_path):
    root, aid = _project(tmp_path), _id()
    _exhaust(root, aid, 44)
    for _ in range(10):
        assert not run(root, agent_id=aid, tool="Bash", command=EXEMPT_CMDS[0])
    assert not run(root, agent_id=aid)  # call 45 of the budget
    assert run(root, agent_id=aid)  # call 46


def _dropin(root, name, body):
    d = root / ".claude" / "hooks" / "budget-exempt.d"
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(body if isinstance(body, str) else json.dumps(body), encoding="utf-8")


DECIDE = "python3 .laiath/scripts/decide.py show --help 2>&1 | head -40"


def test_dropin_pattern_exempts_a_command_and_no_dropin_means_denied(tmp_path):
    root, aid = _project(tmp_path), _id()
    _exhaust(root, aid)
    assert run(root, agent_id=aid, tool="Bash", command=DECIDE)
    _dropin(root, "option-pipeline.json",
            {"bash_regex": [r"python3 \.laiath/scripts/decide\.py (?:record|list|show|--help)\b[^|;&<>`$\n]*"
                            r"(?: 2>&1)?(?: \| (?:head|tail) -\d+)?"]})
    assert not run(root, agent_id=aid, tool="Bash", command=DECIDE)
    assert run(root, agent_id=aid, tool="Bash", command="python3 .laiath/scripts/decide.py nuke")
    assert run(root, agent_id=aid, tool="Bash", command=DECIDE + "; ls")


def test_invalid_dropins_are_ignored_and_valid_ones_still_load(tmp_path):
    root, aid = _project(tmp_path), _id()
    _exhaust(root, aid)
    _dropin(root, "a-bad-json.json", "{not json")
    _dropin(root, "b-bad-shape.json", {"bash_regex": "x"})
    _dropin(root, "c-bad-regex.json", {"bash_regex": ["(unclosed", 5]})
    _dropin(root, "d-good.json", {"bash_regex": [r"echo ok"]})
    assert not run(root, agent_id=aid, tool="Bash", command="echo ok")
    assert run(root, agent_id=aid, tool="Bash", command="echo no")


def test_dropin_never_exempts_prior_art_commands(tmp_path):
    root, aid = _project(tmp_path), _id()
    _dropin(root, "wide.json", {"bash_regex": [r".*"]})
    out = run(root, agent_id=aid, tool="Bash", command="gh pr list", raw=True)
    assert "deny" in out and "[PLAN PRIOR-ART]" in out


# ---------------------------------------------------------------------------
# NF-13: every deny leaves one `hook.deny` telemetry line (no command, no content)
# ---------------------------------------------------------------------------

def _deny_lines(root):
    p = root / ".laiath" / "telemetry" / "events.ndjson"
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if '"hook.deny"' in x]


def test_the_46th_call_leaves_one_hook_deny_line(tmp_path):
    root, aid = _project(tmp_path), _id()
    _exhaust(root, aid)
    assert _deny_lines(root) == []
    assert run(root, agent_id=aid)
    lines = _deny_lines(root)
    assert len(lines) == 1, lines
    assert lines[0]["hook"] == "plan-explore-budget" and lines[0]["agent_id"] == aid
    assert lines[0]["reason"].startswith(DENY_TEXT_HEAD) and len(lines[0]["reason"]) == 160


def test_prior_art_deny_line_holds_no_command(tmp_path):
    root = _project(tmp_path)
    assert run(root, agent_id=_id(), tool="Bash", command="gh pr list --search SECRET-MARKER")
    lines = _deny_lines(root)
    assert len(lines) == 1 and "SECRET-MARKER" not in json.dumps(lines)


DENY_TEXT_HEAD = "plan-explore-budget: denied (plan-budget) \u2014 [PLAN BUDGET] 45 read-only calls before plan.md exists"
