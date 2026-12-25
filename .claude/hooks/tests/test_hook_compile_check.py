# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V18: hook-compile-check PostToolUse hook (plan 2.6 Compile check)."""
import json
import os
import subprocess
import sys
from pathlib import Path

HOOKS = Path(__file__).resolve().parents[1]
REPO = HOOKS.parents[1]
HOOK = HOOKS / "hook-compile-check.py"
PAYLOAD = {"hook_event_name": "PostToolUse", "tool_name": "Bash", "agent_type": "implement",
           "tool_input": {"command": "ls"}}


def _proj(tmp_path, files, settings=None):
    h = tmp_path / ".claude" / "hooks"
    h.mkdir(parents=True)
    (h / "_hook_errors.py").write_text("X = 1\n", encoding="utf-8")
    for n, src in files.items():
        (h / n).write_text(src, encoding="utf-8")
    if settings is None:
        settings = {"hooks": {"PreToolUse": [{"matcher": "Bash", "hooks": [
            {"type": "command", "command": f'python "${{CLAUDE_PROJECT_DIR}}/.claude/hooks/{n}"'}
            for n in files]}]}}
        settings = json.dumps(settings)
    (tmp_path / ".claude" / "settings.json").write_text(settings, encoding="utf-8")


def _reg_text(h):
    """Command plus args of one registration, so exec-form entries are found too."""
    return " ".join([h.get("command", "")] + [str(a) for a in h.get("args", [])])


def _run(root, stdin, log):
    env = os.environ.copy()
    env.pop("PYTEST_CURRENT_TEST", None)
    env["CLAUDE_PROJECT_DIR"] = str(root)
    env["LAIATH_HOOK_ERROR_LOG"] = str(log)
    return subprocess.run([sys.executable, str(HOOK)], input=stdin, text=True, capture_output=True,
                          env=env, cwd=str(root))


def _recs(log):
    if not log.exists():
        return []
    return [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines() if x.strip()]


BROKEN = "def f(:\n    pass\n"


def test_compile_check_records_broken_hook(tmp_path):
    _proj(tmp_path, {"a.py": BROKEN, "b.py": "Y = 2\n"})
    log = tmp_path / "log.jsonl"
    r = _run(tmp_path, json.dumps(PAYLOAD), log)
    assert r.returncode == 0
    out = json.loads(r.stdout)
    # HOOK-CHANGE-TRIAGE hook-message-contract: hook-compile-check.py drops the user-only
    # systemMessage and prints one M1 line plus NEXT in additionalContext; failure was "HOOK-ERROR a SyntaxError
    # in systemMessage"; verdict: TEST-WRONG (pinned the removed systemMessage and the old HOOK-ERROR wording);
    # evidence: SID-009 M1, M3; action: test edited (same facts asserted on the agent channel).
    assert "systemMessage" not in out
    assert out["hookSpecificOutput"]["hookEventName"] == "PostToolUse"
    ctx = out["hookSpecificOutput"]["additionalContext"]
    assert ctx.startswith("hook-compile-check: failed (compile) - ")
    assert "a.py:1" in ctx and "NEXT: fix the syntax error" in ctx and "py_compile" in ctx
    assert "b.py" not in ctx
    recs = _recs(log)
    assert len(recs) == 1 and recs[0]["key"] == "hook:a:compile" and recs[0]["payload"] == PAYLOAD
    _run(tmp_path, json.dumps(PAYLOAD), log)
    assert len(_recs(log)) == 2


def test_args_registration_finds_hook(tmp_path):
    # exec form: the hook path is only in args, never in command
    settings = json.dumps({"hooks": {"PreToolUse": [{"matcher": "Bash", "hooks": [
        {"type": "command", "command": "python",
         "args": ["-I", "-S", "${CLAUDE_PROJECT_DIR}/.claude/hooks/a.py"]}]}]}})
    _proj(tmp_path, {"a.py": BROKEN}, settings=settings)
    log = tmp_path / "log.jsonl"
    r = _run(tmp_path, json.dumps(PAYLOAD), log)
    assert r.returncode == 0
    out = json.loads(r.stdout)
    # HOOK-CHANGE-TRIAGE hook-message-contract: hook-compile-check.py message is M1 shape in
    # additionalContext only; failure was "HOOK-ERROR a SyntaxError in systemMessage"; verdict: TEST-WRONG (pinned
    # the removed systemMessage); evidence: SID-009 M3; action: test edited (registration finding is the record key).
    assert "failed (compile) - " in out["hookSpecificOutput"]["additionalContext"]
    assert [x["key"] for x in _recs(log)] == ["hook:a:compile"]


def test_compile_check_clean_is_silent(tmp_path):
    _proj(tmp_path, {"a.py": "X = 1\n"})
    log = tmp_path / "log.jsonl"
    r = _run(tmp_path, json.dumps(PAYLOAD), log)
    assert r.returncode == 0 and r.stdout == "" and not log.exists()


def test_compile_check_bad_stdin_still_sweeps(tmp_path):
    _proj(tmp_path, {"a.py": BROKEN})
    log = tmp_path / "log.jsonl"
    r = _run(tmp_path, "not json", log)
    assert r.returncode == 0
    recs = _recs(log)
    assert len(recs) == 1 and recs[0]["payload"] is None


def test_compile_check_settings_broken_is_recorded(tmp_path):
    _proj(tmp_path, {}, settings="{not json")
    log = tmp_path / "log.jsonl"
    r = _run(tmp_path, json.dumps(PAYLOAD), log)
    assert r.returncode == 0
    assert [x["key"] for x in _recs(log)] == ["hook:settings:compile"]


def test_compile_check_real_repo_clean(tmp_path):
    log = tmp_path / "log.jsonl"
    r = _run(REPO, json.dumps(PAYLOAD), log)
    assert r.returncode == 0 and r.stdout == "" and not log.exists()
    s = json.loads((REPO / ".claude" / "settings.json").read_text(encoding="utf-8"))
    found = [sec for sec in s["hooks"]["PostToolUse"]
             if any("hook-compile-check.py" in _reg_text(h) for h in sec["hooks"])]
    assert found
    m = found[0]["matcher"]
    for t in ("Write", "Edit", "Bash", "Task", "Agent"):
        assert t in m.split("|")
    src = HOOK.read_text(encoding="utf-8")
    assert '"deny"' not in src and '"block"' not in src


def test_compile_check_merge_state_hint(tmp_path):
    _proj(tmp_path, {"a.py": BROKEN})
    git_dir = tmp_path / ".git"
    git_dir.mkdir()
    (git_dir / "MERGE_HEAD").write_text("deadbeef\n", encoding="utf-8")
    log = tmp_path / "log.jsonl"
    r = _run(tmp_path, json.dumps(PAYLOAD), log)
    assert r.returncode == 0
    out = json.loads(r.stdout)
    ctx = out["hookSpecificOutput"]["additionalContext"]
    # HOOK-CHANGE-TRIAGE hook-message-contract: hook-compile-check.py dropped the merge-state
    # fix hint (M2 budget: violation + one NEXT); failure was "abort the merge or resolve the conflict markers";
    # verdict: TEST-WRONG (the generic NEXT "fix the syntax error" covers conflict markers, which are syntax
    # errors, and the misleading "one Write of the whole file" is still absent); evidence: SID-009 M1/M2,
    # hook-compile-check.py main(); action: test edited (kept the not-misleading assertion).
    assert "NEXT: fix the syntax error" in ctx and "a.py:1" in ctx
    assert "one Write of the whole file" not in ctx
    assert "systemMessage" not in out
