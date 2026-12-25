# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V15: hook internal-error helper (C-HERR) and the derived fault-injection matrix.

The matrix functions take (hooks_dir, settings_path) so the self-test can run them on synthetic hooks.
Run: python3 -m pytest .claude/hooks/tests/test_hook_errors.py -v -s
"""
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

HOOKS = Path(__file__).resolve().parents[1]
SETTINGS = HOOKS.parent / "settings.json"
CLOSED = {"plan-write-gate"}  # policy per plan 2.6 table (class B); synthetic runs pass their own set
EXCLUDE = {"post-merge-followup-check", "post-testset-lint"}
# The claim-audit hooks (slices S1 to S7 and the write observer) are registered in settings.json like any other hook, so the
# matrix places them.
NOT_IN_SETTINGS = set()
ADD = {"subtask-autoclose", "claim-verdict-recorder"}
TIMEOUT = 10

_LINES = []


@pytest.fixture(scope="module", autouse=True)
def _emit_lines():
    yield
    for ln in _LINES:
        print(ln)


def _load_helper(path=None):
    spec = importlib.util.spec_from_file_location("_hook_errors_under_test", path or HOOKS / "_hook_errors.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ---- derivation -------------------------------------------------------------------------------

def in_scope_hooks(hooks_dir):
    names = set()
    for p in Path(hooks_dir).glob("*.py"):
        if p.name.startswith("_"):
            continue
        src = p.read_text(encoding="utf-8", errors="replace")
        if '"deny"' in src or '"block"' in src:
            names.add(p.stem)
    return sorted((names - EXCLUDE) | {n for n in ADD if (Path(hooks_dir) / f"{n}.py").exists()})


def adopted_hooks(hooks_dir):
    out = []
    for n in in_scope_hooks(hooks_dir):
        if n in NOT_IN_SETTINGS:
            continue
        src = (Path(hooks_dir) / f"{n}.py").read_text(encoding="utf-8", errors="replace")
        if re.search(r"(?m)^\s*(from|import)\s+_hook_errors\b", src):
            out.append(n)
    return out


def _reg_text(h):
    """Command plus args of one registration, so exec-form entries are found too."""
    return " ".join([h.get("command", "")] + [str(a) for a in h.get("args", [])])


def settings_event(settings_path, hook):
    """(event, matcher) of the first settings.json section listing the hook."""
    s = json.loads(Path(settings_path).read_text(encoding="utf-8"))
    for ev, secs in s.get("hooks", {}).items():
        for sec in secs:
            for h in sec.get("hooks", []):
                if f"/{hook}.py" in _reg_text(h) or f" {hook}.py " in _reg_text(h) + " ":
                    return ev, sec.get("matcher")
    return None, None


def _payload(ev, matcher):
    p = {"hook_event_name": ev, "session_id": "t", "agent_type": "plan", "cwd": ".", "in_scope": True}
    if ev in ("PreToolUse", "PostToolUse"):
        tool = (matcher or "Bash").split("|")[0]
        p["tool_name"] = tool
        p["tool_input"] = {"file_path": "x.txt", "command": "true", "subagent_type": "plan", "prompt": "x"}
    return p


def _tmp_repo(root):
    task = Path(root) / ".laiath" / "tasks" / "t"
    task.mkdir(parents=True)
    (Path(root) / ".laiath" / ".current-task").write_text(".laiath/tasks/t", encoding="utf-8")
    # HOOK-CHANGE-TRIAGE 2026-12-21 task-isolation WP1-WP8: pointer is session-scoped when the payload has a session_id; fixture writes the session file too; verdict: TEST-WRONG
    (Path(root) / ".laiath" / ".sessions").mkdir(exist_ok=True)
    (Path(root) / ".laiath" / ".sessions" / "t.task").write_text(".laiath/tasks/t", encoding="utf-8")
    return task


def _env(repo, fault=None):
    env = os.environ.copy()
    for k in ("PYTEST_CURRENT_TEST", "LAIATH_HOOK_ERROR_LOG", "LAIATH_HOOK_FAULT"):
        env.pop(k, None)
    env["CLAUDE_PROJECT_DIR"] = str(repo)
    env["PYTHONIOENCODING"] = "utf-8"
    if fault:
        env["LAIATH_HOOK_FAULT"] = fault
    return env


def _run_hook(hooks_dir, name, stdin, env, cwd):
    t0 = time.time()
    r = subprocess.run([sys.executable, str(Path(hooks_dir) / f"{name}.py")], input=stdin, text=True,
                       capture_output=True, env=env, cwd=str(cwd), timeout=TIMEOUT * 2)
    return r, time.time() - t0


def _is_deny(out):
    try:
        d = json.loads(out)
    except Exception:
        return False
    return (d.get("hookSpecificOutput", {}).get("permissionDecision") == "deny") or d.get("decision") == "block"


def _fault_key(hooks_dir, name):
    # HOOK-CHANGE-TRIAGE 2026-12-09 stop-gate-tag: the Stop hook's fault key is its NAME (`stop-gate`), not its file stem, until the file is renamed (stage 2); failure was "option-pipeline-stop: records=[]"; verdict: TEST-WRONG; evidence: stop-gate.py NAME; action: inject by the hook's NAME, expectations unchanged.
    try:
        with open(os.path.join(hooks_dir, name + ".py"), encoding="utf-8") as fh:
            m = re.search(r'^NAME = "([^"]+)"$', fh.read(), re.M)
        return m.group(1) if m else name
    except OSError:
        return name


def run_matrix(hooks_dir, settings_path, closed=CLOSED, hooks=None):
    """One fault-injected subprocess run per adopted hook. Returns result dicts."""
    res = []
    for name in (hooks if hooks is not None else adopted_hooks(hooks_dir)):
        ev, matcher = settings_event(settings_path, name)
        with tempfile.TemporaryDirectory() as root:
            task = _tmp_repo(root)
            r, dt = _run_hook(hooks_dir, name, json.dumps(_payload(ev, matcher)), _env(root, fault=_fault_key(hooks_dir, name)), root)
            logf = task / "hook-errors.jsonl"
            recs = [json.loads(x) for x in logf.read_text(encoding="utf-8").splitlines()] if logf.exists() else []
        res.append({"hook": name, "event": ev, "mode": "closed" if name in closed else "open", "rc": r.returncode,
                    "dt": dt, "stdout": r.stdout, "stderr": r.stderr, "records": recs, "deny": _is_deny(r.stdout)})
    return res


def check_matrix(res):
    for x in res:
        h = x["hook"]
        assert x["event"], f"{h}: not listed in settings.json"
        assert x["rc"] == 0, f"{h}: rc={x['rc']} stderr={x['stderr'][-300:]}"
        assert x["dt"] < TIMEOUT, f"{h}: {x['dt']:.1f}s"
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "synth-open: no signal: ''"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log, only a closed-mode deny prints), the record check below; action: test edited.
        if x["mode"] == "closed":
            assert f"HOOK-ERROR {h}" in x["stdout"], f"{h}: no signal: {x['stdout']!r}"
        else:
            assert x["stdout"].strip() == "", f"{h}: open mode printed: {x['stdout']!r}"
        assert len(x["records"]) == 1 and x["records"][0]["injected"] is True, f"{h}: records={x['records']}"
        assert x["deny"] == (x["mode"] == "closed"), f"{h}: deny={x['deny']} mode={x['mode']}"
        print_line = f"HOOK-INJECT {h} mode={x['mode']} ok"
        _LINES.append(print_line)


def check_open_no_stall(res):
    for x in res:
        if x["mode"] == "open":
            assert x["rc"] == 0 and x["dt"] < TIMEOUT and not x["deny"], f"{x['hook']}: stall/deny {x}"


# ---- synthetic hooks ---------------------------------------------------------------------------

_SYNTH = '''import json, os, sys
def _scope(p):
    return bool(isinstance(p, dict) and p.get("in_scope")) and %(closed)s
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from _hook_errors import fault_point, hook_error
except Exception as _e:
    try:
        _p = json.load(sys.stdin)
    except Exception:
        _p = {}
    _m = "HOOK-ERROR %(name)s helper-import " + type(_e).__name__ + ": " + str(_e)
    if _scope(_p):
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                                 "permissionDecisionReason": _m}}))
    else:
        print(json.dumps({"systemMessage": _m}))
    sys.exit(0)
NAME = "%(name)s"
def main():
    payload = None
    try:
        payload = json.load(sys.stdin)
    except Exception as e:
        hook_error(NAME, e, None, "open")
    try:
        fault_point(NAME)
        if payload.get("tool_input", {}).get("command") == "deny-me":
            print(json.dumps({"decision": "block"}))
    except SystemExit:
        raise
    except Exception as e:
        hook_error(NAME, e, payload, "closed" if _scope(payload) else "open")
    sys.exit(0)
main()
'''


def _write_synth(hooks_dir, name, closed):
    Path(hooks_dir, f"{name}.py").write_text(
        _SYNTH % {"name": name, "closed": "True" if closed else "False"}, encoding="utf-8")


def _synth_dir(root, helper_src=None):
    d = Path(root) / "hooks"
    d.mkdir()
    (d / "_hook_errors.py").write_text(helper_src if helper_src is not None else
                                       (HOOKS / "_hook_errors.py").read_text(encoding="utf-8"), encoding="utf-8")
    _write_synth(d, "synth-open", False)
    _write_synth(d, "synth-closed", True)
    st = {"hooks": {"PreToolUse": [{"matcher": "Write", "hooks": [
        {"type": "command", "command": 'python "${CLAUDE_PROJECT_DIR}/.claude/hooks/synth-open.py"'},
        {"type": "command", "command": 'python "${CLAUDE_PROJECT_DIR}/.claude/hooks/synth-closed.py"'}]}]}}
    sp = Path(root) / "settings.json"
    sp.write_text(json.dumps(st), encoding="utf-8")
    return d, sp


# ---- helper unit rows --------------------------------------------------------------------------

def _raise(msg):
    raise ValueError(msg)


def _catch(msg):
    try:
        _raise(msg)
    except ValueError as e:
        return e


def test_signal_and_record(tmp_path, monkeypatch, capsys):
    h = _load_helper()
    log = tmp_path / "e.jsonl"
    monkeypatch.setenv("LAIATH_HOOK_ERROR_LOG", str(log))
    payload = {"hook_event_name": "PreToolUse", "tool_name": "Write", "agent_type": "plan"}
    with pytest.raises(SystemExit) as se:
        h.hook_error("hk", _catch("first"), payload, "open")
    assert se.value.code == 0
    # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
    # failure was "json.loads of empty output"; verdict: TEST-WRONG;
    # evidence: SID-009 M3 (open-mode fault silence; log + hook.error telemetry stay); action: test edited.
    assert capsys.readouterr().out == ""
    rec2 = h.record_hook_error("hk", _catch("second message"), payload, "note")
    recs = [json.loads(x) for x in log.read_text().splitlines()]
    assert len(recs) == 2
    for k in ("ts", "hook", "event", "tool", "agent_type", "mode", "exc_type", "msg", "tb_sha", "key", "count",
              "injected", "payload"):
        assert k in recs[0]
    assert recs[0]["key"] == recs[1]["key"] == rec2["key"] and re.fullmatch(r"hook:hk:[0-9a-f]{12}", recs[0]["key"])
    assert [r["count"] for r in recs] == [1, 2] and recs[0]["injected"] is False
    assert recs[1]["mode"] == "note" and capsys.readouterr().out == ""
    monkeypatch.setenv("LAIATH_HOOK_FAULT", "hk")
    with pytest.raises(h.HookFault) as fe:
        h.fault_point("hk")
    assert h.record_hook_error("hk", fe.value, None, "open")["injected"] is True
    h.fault_point("other")


def test_record_frame_names_the_raising_line(tmp_path, monkeypatch):
    """`frame` is the innermost frame `<basename>:<lineno>:<function>` of the traceback."""
    import inspect
    h = _load_helper()
    log = tmp_path / "e.jsonl"
    monkeypatch.setenv("LAIATH_HOOK_ERROR_LOG", str(log))
    exc = _catch("where")
    raise_line = inspect.getsourcelines(_raise)[1] + 1      # the `raise` line is the line after `def _raise`
    # HOOK-CHANGE-TRIAGE hook-message-contract: hook-error rows kept only tb_sha; failure was "a fixed hook's fault could not be traced to a line"; verdict: HOOK-WRONG; evidence: a fixed hook's fault could not be traced to a line without the frame.
    rec = h.record_hook_error("hk", exc, None, "note")
    expected = f"{os.path.basename(__file__)}:{raise_line}:_raise"
    stored = json.loads(log.read_text().splitlines()[0])
    assert rec["frame"] == stored["frame"] == expected
    assert stored["key"] == f"hook:hk:{h._tb_sha(exc)}" and stored["tb_sha"] == h._tb_sha(exc)


def test_record_frame_empty_without_traceback(tmp_path, monkeypatch):
    """An exception never raised has no traceback: `frame` is "" and tb_sha/key follow the unchanged formula."""
    h = _load_helper()
    log = tmp_path / "e.jsonl"
    monkeypatch.setenv("LAIATH_HOOK_ERROR_LOG", str(log))
    exc = ValueError("x")
    # HOOK-CHANGE-TRIAGE hook-message-contract: same change as the test above (the `frame` field of the hook-error row); failure was "a fixed hook's fault could not be traced to a line"; verdict: HOOK-WRONG; evidence: a fixed hook's fault could not be traced to a line without the frame.
    rec = h.record_hook_error("hk", exc, None, "note")
    stored = json.loads(log.read_text().splitlines()[0])
    sha = h._tb_sha(exc)
    assert rec["frame"] == stored["frame"] == ""
    assert stored["tb_sha"] == sha and stored["key"] == f"hook:hk:{sha}"


def test_record_frame_empty_when_traceback_read_raises(tmp_path, monkeypatch):
    """`_frame` never raises: when the module's own `traceback.extract_tb` raises, `record_hook_error` still returns a record with
    `frame == ""`. Positive control: the same exception gives a non-empty frame before the patch, so the "" comes from the except branch."""
    h = _load_helper()
    log = tmp_path / "e.jsonl"
    monkeypatch.setenv("LAIATH_HOOK_ERROR_LOG", str(log))
    exc = _catch("boom")                                  # raised and caught: it carries a traceback
    # HOOK-CHANGE-TRIAGE hook-message-contract: new coverage of the hook's frame-read fault handling; failure was "none: new coverage of an already specified behavior"; verdict: ADDED; evidence: the frame is "" when the traceback read raises, and non-empty before the patch; action: test added.
    assert h._frame(exc) != ""                            # control: the unpatched read finds the frame

    def _broken(*a, **k):
        raise RuntimeError("extract_tb broken")
    monkeypatch.setattr(h.traceback, "extract_tb", _broken)
    rec = h.record_hook_error("hk", exc, None, "note")    # must not raise
    stored = json.loads(log.read_text().splitlines()[0])
    sha = h._tb_sha(exc)                                  # `_tb_sha` has its own guard: type name only under the same patch
    # HOOK-CHANGE-TRIAGE hook-message-contract: new coverage of the hook's frame-read fault handling; failure was "none: new coverage of an already specified behavior"; verdict: ADDED; evidence: the record keeps frame "" and the unchanged tb_sha/key formula under the broken read; action: test added.
    assert rec["frame"] == stored["frame"] == ""
    assert rec["tb_sha"] == stored["tb_sha"] == sha and rec["key"] == stored["key"] == f"hook:hk:{sha}"


def test_closed_reason_carries_full_recovery(tmp_path, monkeypatch, capsys):
    h = _load_helper()
    monkeypatch.setenv("LAIATH_HOOK_ERROR_LOG", str(tmp_path / "e.jsonl"))
    payload = {"hook_event_name": "PreToolUse", "tool_name": "Write", "agent_type": "plan"}
    with pytest.raises(SystemExit):
        h.hook_error("hk", _catch("m"), payload, "closed")
    out = json.loads(capsys.readouterr().out)
    assert out["hookSpecificOutput"]["permissionDecision"] == "deny"
    reason = out["hookSpecificOutput"]["permissionDecisionReason"]
    assert "dispatches debug" in reason            # full recovery is in the field Claude reads
    assert "dispatches debug" not in out["systemMessage"]   # user notice: no imperative
    assert "additionalContext" not in out["hookSpecificOutput"]


def test_rate_limit_and_escalation(tmp_path, monkeypatch, capsys):
    h = _load_helper()
    log = tmp_path / "e.jsonl"
    monkeypatch.setenv("LAIATH_HOOK_ERROR_LOG", str(log))
    seen = {}
    payload = {"hook_event_name": "PreToolUse", "tool_name": "Write"}
    for n in range(1, 11):
        with pytest.raises(SystemExit):
            h.hook_error("hk", _catch("m"), payload, "open")
        seen[n] = capsys.readouterr().out
    # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing at any count;
    # failure was "'HOOK-ERROR hk' not in seen[1]"; verdict: TEST-WRONG;
    # evidence: SID-009 M3 (open-mode fault silence); action: test edited.
    assert all(seen[n] == "" for n in range(1, 11))
    assert len(log.read_text().splitlines()) == 10
    with pytest.raises(SystemExit):
        h.hook_error("hk", _catch("m"), None, "closed")
    assert "deny" in capsys.readouterr().out  # closed always carries it (n=11)


def test_open_mode_on_a_non_tool_event_is_silent(tmp_path, monkeypatch, capsys):
    """Open-mode fault on a non-tool event (replaces DEF-OPT-10 n=3 escalation): nothing printed, the record is kept."""
    h = _load_helper()
    log = tmp_path / "e.jsonl"
    monkeypatch.setenv("LAIATH_HOOK_ERROR_LOG", str(log))
    # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing, n=3 escalation gone;
    # failure was "json.loads(seen[3]) on empty output"; verdict: TEST-WRONG;
    # evidence: SID-009 M3; action: test edited.
    for _ in range(3):
        with pytest.raises(SystemExit):
            h.hook_error("hk", _catch("m"), {"hook_event_name": "Stop"}, "open")
        assert capsys.readouterr().out == ""
    assert len(log.read_text().splitlines()) == 3


def test_record_note_writes_one_line_and_nothing_in_a_test_tree(tmp_path, monkeypatch):
    """`record_note` appends one `hook.note` line; the checkout under test (LAIATH_HOOK_TEST_CHECKOUT) gets none (positive control: another root does)."""
    h = _load_helper()
    monkeypatch.delenv("LAIATH_HOOK_REPLAY", raising=False)
    root = tmp_path / "proj"
    tel = root / ".laiath" / "telemetry"
    tel.mkdir(parents=True)
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(root))
    monkeypatch.delenv("LAIATH_HOOK_TEST_CHECKOUT", raising=False)
    # HOOK-CHANGE-TRIAGE hook-message-contract: record_note is the new silent channel for a held or skipped notice (telemetry line, no stdout); new test, nothing failed before it;
    # failure was "a hook.note line written into the checkout under test, or not written to another root"; verdict: TEST-WRONG;
    # evidence: _hook_errors.py:119-123 names the test-checkout guard and :275 defines record_note, and the positive control below switches the guard on; action: test added, no hook edited.
    h.record_note("hk", "k1", "detail text")
    rows = [json.loads(x) for x in (tel / "events.ndjson").read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["event_name"] == "hook.note" and rows[0]["hook"] == "hk" and rows[0]["key"] == "k1" and rows[0]["detail"] == "detail text"
    monkeypatch.setenv("LAIATH_HOOK_TEST_CHECKOUT", str(root))
    h.record_note("hk", "k2", "x")
    assert len((tel / "events.ndjson").read_text().splitlines()) == 1


def test_record_note_defaults_session_id_from_env(tmp_path, monkeypatch):
    """A caller that passes no session_id gets the one in CLAUDE_CODE_SESSION_ID; an explicit argument wins; none in env -> no key."""
    h = _load_helper()
    monkeypatch.delenv("LAIATH_HOOK_REPLAY", raising=False)
    monkeypatch.delenv("LAIATH_HOOK_TEST_CHECKOUT", raising=False)
    monkeypatch.delenv("CLAUDE_SESSION_ID", raising=False)
    root = tmp_path / "proj"
    tel = root / ".laiath" / "telemetry"
    tel.mkdir(parents=True)
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(root))
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "11111111-2222-3333-4444-555555555555")
    # HOOK-CHANGE-TRIAGE hook-message-contract: record_note fills session_id from CLAUDE_CODE_SESSION_ID, an explicit argument wins, and no env gives no key;
    # failure was "a hook.note row without the session id its caller had in the environment"; verdict: HOOK-WRONG;
    # evidence: _hook_errors.py:284-288 is the fallback chain the three rows below check, so a row without the id is a helper defect and the test stays; action: test added with the helper fix.
    h.record_note("hk", "a", "x")
    h.record_note("hk", "b", "x", "99999999-2222-3333-4444-555555555555")
    monkeypatch.delenv("CLAUDE_CODE_SESSION_ID")
    h.record_note("hk", "c", "x")
    rows = [json.loads(x) for x in (tel / "events.ndjson").read_text().splitlines()]
    assert [r.get("session_id") for r in rows] == ["11111111-2222-3333-4444-555555555555", "99999999-2222-3333-4444-555555555555", None]


def test_error_log_bound_is_16_mib_and_a_full_log_reports_record_failed(tmp_path, monkeypatch, capsys):
    """CLM-D48: the bound is 16 MiB; at the bound a record is refused and the call still says `record-failed: ... log is full`."""
    h = _load_helper()
    log = tmp_path / "e.jsonl"
    monkeypatch.setenv("LAIATH_HOOK_ERROR_LOG", str(log))
    assert h._LOG_MAX == 16 * 1024 * 1024
    monkeypatch.setattr(h, "_LOG_MAX", 300)
    for _ in range(4):
        with pytest.raises(SystemExit):
            h.hook_error("hk", _catch("m"), {"hook_event_name": "Stop"}, "open")
    out = capsys.readouterr().out
    size = log.stat().st_size
    assert "record-failed" in out and "full" in out
    with pytest.raises(SystemExit):
        h.hook_error("hk", _catch("m"), {"hook_event_name": "Stop"}, "open")
    assert log.stat().st_size == size


def test_record_write_failure_still_visible(tmp_path, monkeypatch, capsys):
    h = _load_helper()
    blocker = tmp_path / "file"
    blocker.write_text("x")
    monkeypatch.setenv("LAIATH_HOOK_ERROR_LOG", str(blocker / "sub" / "e.jsonl"))
    with pytest.raises(SystemExit) as se:
        h.hook_error("hk", _catch("m"), {}, "open")
    assert se.value.code == 0
    assert "record-failed" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        h.hook_error("hk", _catch("m"), {}, "closed")
    out = capsys.readouterr().out
    assert "deny" in out and "record-failed" in out
    assert "_record_failed" in h.record_hook_error("hk", _catch("m"), {}, "note")


def test_log_location_order(tmp_path, monkeypatch):
    h = _load_helper()
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path))
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "x")
    monkeypatch.setenv("LAIATH_HOOK_ERROR_LOG", str(tmp_path / "explicit.jsonl"))
    assert h.log_path() == str(tmp_path / "explicit.jsonl")
    monkeypatch.delenv("LAIATH_HOOK_ERROR_LOG")
    assert h.log_path() == os.path.join(tempfile.gettempdir(), "laiath-hook-errors-test.jsonl")
    monkeypatch.delenv("PYTEST_CURRENT_TEST")
    assert h.log_path() == str(tmp_path / ".laiath" / ".hook-errors.jsonl")
    (tmp_path / ".laiath").mkdir()
    (tmp_path / ".laiath" / ".current-task").write_text(".laiath\\tasks\\t1\n")
    assert os.path.normpath(h.log_path()) == os.path.normpath(str(tmp_path / ".laiath" / "tasks" / "t1" / "hook-errors.jsonl"))


def test_helper_import_failure_visible(tmp_path):
    d, _ = _synth_dir(tmp_path, helper_src="def broken(:\n")
    env = _env(tmp_path)
    for name in ("synth-open", "synth-closed"):
        for stdin, closed in (("{}", False), ('{"in_scope": true}', name == "synth-closed")):
            r, _dt = _run_hook(d, name, stdin, env, tmp_path)
            assert r.returncode == 0, r.stderr
            assert f"HOOK-ERROR {name} helper-import" in r.stdout
            assert _is_deny(r.stdout) == closed, (name, stdin, r.stdout)


# ---- matrix rows -------------------------------------------------------------------------------

def test_injection_matrix_selftest(tmp_path):
    d, sp = _synth_dir(tmp_path)
    res = run_matrix(d, sp, closed={"synth-closed"})
    assert sorted(x["hook"] for x in res) == ["synth-closed", "synth-open"]
    check_matrix(res)
    check_open_no_stall(res)
    by = {x["hook"]: x for x in res}
    assert by["synth-open"]["mode"] == "open" and not by["synth-open"]["deny"]
    assert by["synth-closed"]["mode"] == "closed" and by["synth-closed"]["deny"]


def test_injection_matrix():
    res = run_matrix(HOOKS, SETTINGS)
    _LINES.append(f"HOOK-MATRIX adopted_run={len(res)}")
    check_matrix(res)


def test_open_no_stall():
    check_open_no_stall(run_matrix(HOOKS, SETTINGS))


def test_all_gate_hooks_compile_and_run_empty(tmp_path):
    bad = []
    for name in in_scope_hooks(HOOKS):
        r, dt = _run_hook(HOOKS, name, "{}", _env(tmp_path), tmp_path)
        if r.returncode != 0 or "Traceback" in r.stderr or dt >= TIMEOUT * 2:
            bad.append(f"{name}: rc={r.returncode} dt={dt:.1f} stderr={r.stderr[-200:]!r}")
    assert not bad, "\n".join(bad)


def _pwg_run(tmp_path, agent):
    repo = tmp_path / "r"
    _tmp_repo(repo)
    ev, matcher = settings_event(SETTINGS, "plan-write-gate")
    p = _payload(ev, matcher)
    p["agent_type"] = agent
    r, _ = _run_hook(HOOKS, "plan-write-gate", json.dumps(p), _env(repo, fault="plan-write-gate"), repo)
    return r


def test_closed_names_recovery(tmp_path):
    r = _pwg_run(tmp_path, "plan")
    assert r.returncode == 0 and _is_deny(r.stdout) and "debug" in r.stdout, r.stdout


def test_closed_out_of_scope_agent_unaffected(tmp_path):
    r = _pwg_run(tmp_path, "debug")
    assert r.returncode == 0 and r.stdout.strip() == "", r.stdout


def test_registered_claim_hooks_are_in_scope_and_in_the_settings_matrix():
    """The registered claim-audit hooks keep every check and the settings.json matrix places them."""
    for n in ("claim-dispatch-gate", "claim-author-hold", "claim-main-stop", "claim-step-gate", "claim-pass-gate", "claim-integrity-guard"):
        assert n in in_scope_hooks(HOOKS), n
        assert n in adopted_hooks(HOOKS), n
    # the recorder never denies or blocks, so the source scan alone keeps it out of scope: `ADD` puts it in scope, so every check
    # over the in-scope hooks (compile, empty stdin, catch-all payload, try/hook_error/parses-stdin) covers its fail-open contract
    assert "claim-verdict-recorder" in in_scope_hooks(HOOKS)
    assert "claim-verdict-recorder" in adopted_hooks(HOOKS)


def test_hook_coverage():
    scope, adopted = in_scope_hooks(HOOKS), adopted_hooks(HOOKS)
    _LINES.append(f"HOOK-COVERAGE in_scope={len(scope)} adopted={len(adopted)} pending={len(scope) - len(adopted)}")
    assert len(scope) >= 1


def _is_herr_call(n):
    import ast
    f = n.func if isinstance(n, ast.Call) else None
    return f is not None and ((isinstance(f, ast.Name) and f.id == "hook_error")
                              or (isinstance(f, ast.Attribute) and f.attr == "hook_error"))


def _parses_stdin(try_node):
    """Does the try body parse the stdin payload: `json.load(s)`, or the bounded reader of the claim hooks
    (`_claim_stdin.read_payload`, which does the same `json.loads` behind an 8 MiB cap, S4 fix pass 1)."""
    import ast
    return any(isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and isinstance(c.func.value, ast.Name)
               and ((c.func.attr in ("load", "loads") and c.func.value.id == "json")
                    or (c.func.attr == "read_payload" and c.func.value.id == "_claim_stdin"))
               for st in try_node.body for c in ast.walk(st))


def test_catch_all_payload_recorded(tmp_path):
    import ast
    scope, bad = in_scope_hooks(HOOKS), []
    for name in scope:
        tree = ast.parse((HOOKS / f"{name}.py").read_text(encoding="utf-8", errors="replace"))
        for tr in [t for t in ast.walk(tree) if isinstance(t, ast.Try)]:
            parse = _parses_stdin(tr)
            for h in tr.handlers:
                for c in [c for st in h.body for c in ast.walk(st) if _is_herr_call(c)]:
                    a = c.args
                    if len(a) >= 3 and isinstance(a[2], ast.Constant) and a[2].value is None and not parse:
                        bad.append(f"{name}:{c.lineno}")
    _LINES.append(f"HOOK-PAYLOAD replayable={len(scope) - len({b.split(':')[0] for b in bad})}/{len(scope)}")
    assert not bad, "None payload outside the stdin-parse handler: " + ", ".join(sorted(bad))
    # dynamic spot check: subtask-autoclose records the stdin payload
    repo = tmp_path / "r"
    task = _tmp_repo(repo)
    ev, matcher = settings_event(SETTINGS, "subtask-autoclose")
    p = _payload(ev, matcher)
    _run_hook(HOOKS, "subtask-autoclose", json.dumps(p), _env(repo, fault="subtask-autoclose"), repo)
    logf = task / "hook-errors.jsonl"
    recs = [json.loads(x) for x in logf.read_text(encoding="utf-8").splitlines()] if logf.exists() else []
    assert recs and recs[-1]["payload"] == p, recs


# ---- closed-scope / no-lockout rows (plan 2.6 closed-scope rule, C-SCOPE) ---------------------

PWG, PLANWG = "protected-path-gate", "plan-write-gate"
_HOOK_PATH = ".claude/hooks/protected-path-gate.py"
_ACCEPT = "python .laiath/scripts/validation_status.py integrity t --accept k --reason r"
_SELF_REPAIR_CMD = ("python - <<'EOF'\nopen('.claude/hooks/protected-path-gate.py','w').write("
                    "'testset-integrity.jsonl validation_status.py integrity t --accept k')\nEOF")


def _bash(cmd, agent="debug"):
    return {"hook_event_name": "PreToolUse", "tool_name": "Bash", "agent_type": agent,
            "tool_input": {"command": cmd}}


def _wr(path, tool="Write", agent="debug"):
    p = {"hook_event_name": "PreToolUse", "tool_name": tool, "tool_input": {"file_path": path}}
    if agent:
        p["agent_type"] = agent
    return p


# (payload, self_repair, expected decision per mode fault/import/scope)
_PWG_ROWS = [
    (_wr("docs/x.md"), False, ("allow", "allow", "allow")),
    (_wr("src/a.py", "Edit"), False, ("allow", "allow", "allow")),
    (_bash("ls -la"), False, ("allow", "allow", "allow")),
    (_wr(_HOOK_PATH, "Edit"), True, ("allow", "allow", "allow")),
    (_bash(_SELF_REPAIR_CMD), True, ("allow", "allow", "allow")),
    (_bash(_ACCEPT, "check"), False, ("allow", "allow", "allow")),
    (_bash(_ACCEPT), False, ("deny", "deny", "allow")),
    (_wr(".laiath/tasks/t/hook-errors.jsonl"), False, ("deny", "deny", "allow")),
    (_bash("echo x >> .laiath/tasks/t/testset-integrity.jsonl"), False, ("deny", "deny", "allow")),
]
_PLAN_ROWS = [  # (payload, self_repair, decision for fault/import)
    (_wr(".claude/hooks/plan-write-gate.py", "Edit"), True, "allow"),
    (_wr("src/a.py", agent=None), False, "allow"),
    (_wr("src/b.py", agent="implement"), False, "allow"),
    (_wr(".laiath/tasks/t/plan.md", agent="plan"), False, "deny"),
    (_wr(".laiath/tasks/t/wp/WP1.md", agent="research"), False, "deny"),
]
_BROKEN_HELPER = "def broken(:\n"


def _nolockout_run(hook, payload, mode, tmp_path, idx):
    repo = tmp_path / f"repo{idx}"
    repo.mkdir()
    log = repo / "e.jsonl"
    env = _env(repo, fault=hook if mode == "fault" else (f"{PWG}.scope" if mode == "scope" else None))
    env["LAIATH_HOOK_ERROR_LOG"] = str(log)
    hooks_dir = HOOKS
    if mode == "import":
        hooks_dir = repo / "hooks"
        hooks_dir.mkdir()
        (hooks_dir / f"{hook}.py").write_text((HOOKS / f"{hook}.py").read_text(encoding="utf-8"), encoding="utf-8")
        (hooks_dir / "_hook_errors.py").write_text(_BROKEN_HELPER, encoding="utf-8")
    r, dt = _run_hook(hooks_dir, hook, json.dumps(payload), env, repo)
    recs = [x for x in log.read_text(encoding="utf-8").splitlines() if x] if log.exists() else []
    assert r.returncode == 0 and "Traceback" not in r.stderr, (hook, mode, r.stderr[-300:])
    assert dt < TIMEOUT, (hook, mode, dt)
    return ("deny" if _is_deny(r.stdout) else "allow"), r.stdout, recs


def test_no_lockout_broken_gate(tmp_path):
    n = 0
    for hook, rows, modes in (
        (PWG, [(p, sr, dict(zip(("fault", "import", "scope"), d))) for p, sr, d in _PWG_ROWS],
         ("fault", "import", "scope")),
        (PLANWG, [(p, sr, {"fault": d, "import": d}) for p, sr, d in _PLAN_ROWS], ("fault", "import")),
    ):
        allow = deny = sr_allowed = 0
        for mode in modes:
            for payload, sr, exp in rows:
                n += 1
                dec, out, recs = _nolockout_run(hook, payload, mode, tmp_path, n)
                assert dec == exp[mode], (hook, mode, payload, out)
                in_scope_plan = hook == PLANWG and payload.get("agent_type") in ("plan", "research", "red-team")
                if hook == PLANWG and mode == "fault" and not in_scope_plan:
                    assert out.strip() == "" and not recs, (hook, mode, payload, out)  # no error hit
                else:
                    # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
                    # failure was "assert 'HOOK-ERROR protected-path-gate' in ''"; verdict: TEST-WRONG;
                    # evidence: SID-009 M3 (a fault allowed through is silent; a deny and the helper-import fallback still print); action: test edited.
                    if dec == "deny" or mode == "import":
                        assert f"HOOK-ERROR {hook}" in out, (hook, mode, payload, out)
                    else:
                        assert out.strip() == "", (hook, mode, payload, out)
                    assert len(recs) == 1, (hook, mode, payload, recs)
                if dec == "allow":
                    allow += 1
                    sr_allowed += 1 if sr else 0
                else:
                    deny += 1
        _LINES.append(f"HOOK-NOLOCKOUT hook={hook} allow={allow} deny={deny} self_repair_allowed={sr_allowed}")
        want = (21, 6, 6) if hook == PWG else (6, 4, 2)
        assert (allow, deny, sr_allowed) == want


def _load_hook_module(name):
    spec = importlib.util.spec_from_file_location(f"{name}_scope_under_test".replace("-", "_"), HOOKS / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_closed_deny_implies_scope(tmp_path, monkeypatch):
    monkeypatch.delenv("LAIATH_HOOK_FAULT", raising=False)
    m = _load_hook_module(PWG)
    payloads = [p for p, _, _ in _PWG_ROWS] + [
        _bash("echo x | tee .laiath/tasks/t/hook-errors.jsonl"),
        _bash("sed -i s/a/b/ .laiath/tasks/t/testset-integrity.jsonl"),
        _bash("cp a.txt .laiath/tasks/t/hook-errors.jsonl"),
        _bash("mv a.txt .laiath/tasks/t/testset-integrity.jsonl"),
        _bash("python -c \"open('hook-errors.jsonl','a').write('x')\""),
        _bash("cat > hook-errors.jsonl <<EOF\nx\nEOF"),
        _bash("echo hook-errors.jsonl"),
        _bash("git add .laiath/tasks/t/testset-integrity.jsonl"),
        _wr("a/.hook-errors.jsonl", "MultiEdit"),
    ]
    denies = outside = 0
    for i, p in enumerate(payloads):
        repo = tmp_path / f"r{i}"
        repo.mkdir()
        r, _ = _run_hook(HOOKS, PWG, json.dumps(p), _env(repo), repo)
        assert r.returncode == 0, r.stderr
        if _is_deny(r.stdout):
            denies += 1
            if not m._closed_scope(p):
                outside += 1
    _LINES.append(f"HOOK-SCOPE-BOUND hook={PWG} denies={denies} outside_scope={outside}")
    assert denies >= 8 and outside == 0


def test_closed_scope_dependency_free():
    import ast
    import builtins
    found = {}
    for p in sorted(HOOKS.glob("*.py")):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        funcs = {f.name: f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)}
        if "_closed_scope" not in funcs:
            continue
        found[p.stem] = p
        imp = [n.lineno for n in ast.walk(tree)
               if (isinstance(n, ast.ImportFrom) and n.module == "_hook_errors")
               or (isinstance(n, ast.Import) and any(a.name == "_hook_errors" for a in n.names))]
        assert imp, f"{p.stem}: no _hook_errors import"
        for fn in ("_closed_scope", "_self_repair"):
            if fn not in funcs:
                assert fn != "_closed_scope", p.stem
                continue
            f = funcs[fn]
            assert f.lineno < min(imp), f"{p.stem}.{fn} defined after the helper import"
            local = {a.arg for a in f.args.args}
            local |= {n.id for n in ast.walk(f) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
            used = {n.id for n in ast.walk(f) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
            extra = used - set(dir(builtins)) - {"os", "sys", "json"} - local
            assert not extra, f"{p.stem}.{fn} uses module names: {sorted(extra)}"
    assert set(found) == {PWG, PLANWG}, sorted(found)


def test_hook_errors_jsonl_write_denied(tmp_path):
    r, _ = _run_hook(HOOKS, PWG, json.dumps(_wr(".laiath/tasks/t/hook-errors.jsonl")), _env(tmp_path), tmp_path)
    assert r.returncode == 0 and _is_deny(r.stdout), r.stdout


def test_protected_rule_b_closed_on_fault(tmp_path):
    r, _ = _run_hook(HOOKS, PWG, json.dumps(_bash(_ACCEPT)), _env(tmp_path, fault=PWG), tmp_path)
    assert r.returncode == 0 and _is_deny(r.stdout) and f"HOOK-ERROR {PWG}" in r.stdout, r.stdout


# ---- hook.error line in the telemetry file (N-07 A1) -------------------------------------------

_TEL_KEYS = {"event_name", "timestamp", "session_id", "hook", "mode", "key", "count"}
_REC_KEYS = {"ts", "hook", "event", "tool", "agent_type", "mode", "exc_type", "msg", "tb_sha", "frame", "key", "count",
             "injected", "payload", "_log"}


def _tel_lines(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines()] if Path(path).exists() else []


def _tel_env(tmp_path, monkeypatch):
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)  # the helper skips the telemetry line under pytest with an overridden log
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path))
    monkeypatch.setenv("LAIATH_HOOK_ERROR_LOG", str(tmp_path / "e.jsonl"))


def test_hook_error_writes_telemetry_line(tmp_path, monkeypatch):
    h = _load_helper()
    _tel_env(tmp_path, monkeypatch)
    pl = {"hook_event_name": "PreToolUse", "tool_name": "Write", "session_id": "sess-1"}
    rec1 = h.record_hook_error("hk", _catch("m"), pl, "open")
    rec2 = h.record_hook_error("hk", _catch("m"), pl, "closed")
    lines = _tel_lines(tmp_path / ".laiath" / "telemetry" / "events.ndjson")
    assert len(lines) == 2
    assert set(lines[0]) == _TEL_KEYS
    assert lines[0]["event_name"] == "hook.error" and isinstance(lines[0]["timestamp"], float)
    assert lines[0]["session_id"] == "sess-1" and lines[0]["hook"] == "hk" and lines[0]["mode"] == "open"
    assert lines[0]["key"] == rec1["key"] and lines[0]["count"] == 1
    assert lines[1]["mode"] == "closed" and lines[1]["count"] == 2 and lines[1]["key"] == rec2["key"]


def test_no_telemetry_line_is_written_into_the_checkout_under_test(tmp_path, monkeypatch):
    """run_tests.py names the checkout under test in LAIATH_HOOK_TEST_CHECKOUT; a hook error or deny whose project
    root is that checkout (a hook run with no CLAUDE_PROJECT_DIR resolves to the current directory) writes nothing."""
    h = _load_helper()
    _tel_env(tmp_path, monkeypatch)
    (tmp_path / ".laiath").mkdir()  # record_deny writes only into a project that has `.laiath/`
    monkeypatch.setenv("LAIATH_HOOK_TEST_CHECKOUT", str(tmp_path))
    h.record_hook_error("hk", _catch("m"), {"session_id": "s"}, "open")
    h.record_deny("hk", "deny", {"session_id": "s"}, "r")
    assert not (tmp_path / ".laiath" / "telemetry").exists()
    monkeypatch.setenv("LAIATH_HOOK_TEST_CHECKOUT", str(tmp_path / "elsewhere"))
    h.record_hook_error("hk", _catch("m"), {"session_id": "s"}, "open")
    h.record_deny("hk", "deny", {"session_id": "s"}, "r")
    assert [x["event_name"] for x in _tel_lines(tmp_path / ".laiath" / "telemetry" / "events.ndjson")] == \
        ["hook.error", "hook.deny"]


def test_the_runner_names_the_checkout_under_test_for_every_child():
    spec = importlib.util.spec_from_file_location("run_tests_under_test", HOOKS / "tests" / "run_tests.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.child_env()["LAIATH_HOOK_TEST_CHECKOUT"] == m.REPO_ROOT


def test_hook_error_telemetry_session_id_empty_when_absent(tmp_path, monkeypatch):
    h = _load_helper()
    _tel_env(tmp_path, monkeypatch)
    h.record_hook_error("hk", _catch("m"), None, "open")
    h.record_hook_error("hk", _catch("m"), {"session_id": 7}, "open")
    lines = _tel_lines(tmp_path / ".laiath" / "telemetry" / "events.ndjson")
    assert [x["session_id"] for x in lines] == ["", ""]


def test_hook_error_telemetry_prefers_existing_telemetry_local(tmp_path, monkeypatch):
    h = _load_helper()
    _tel_env(tmp_path, monkeypatch)
    (tmp_path / "telemetry_local").mkdir()
    h.record_hook_error("hk", _catch("m"), {"session_id": "s"}, "open")
    assert len(_tel_lines(tmp_path / "telemetry_local" / "events.ndjson")) == 1
    assert not (tmp_path / ".laiath" / "telemetry").exists()


def test_hook_error_telemetry_failure_never_raises_nor_changes_record(tmp_path, monkeypatch, capsys):
    h = _load_helper()
    _tel_env(tmp_path, monkeypatch)
    (tmp_path / ".laiath").write_text("not a directory", encoding="utf-8")  # the telemetry directory cannot be made
    rec = h.record_hook_error("hk", _catch("m"), {"session_id": "s"}, "open")
    assert set(rec) == _REC_KEYS and "_record_failed" not in rec
    assert len(_tel_lines(tmp_path / "e.jsonl")) == 1  # the existing record is still written
    with pytest.raises(SystemExit) as se:
        h.hook_error("hk", _catch("m"), {"session_id": "s"}, "open")
    assert se.value.code == 0
    assert "record-failed" not in capsys.readouterr().out


def test_hook_error_record_and_exit_unchanged_by_telemetry(tmp_path, monkeypatch, capsys):
    h = _load_helper()
    _tel_env(tmp_path, monkeypatch)
    rec = h.record_hook_error("hk", _catch("m"), {"hook_event_name": "PreToolUse", "session_id": "s"}, "open")
    assert set(rec) == _REC_KEYS
    stored = _tel_lines(tmp_path / "e.jsonl")
    assert len(stored) == 1 and set(stored[0]) == _REC_KEYS - {"_log"}
    with pytest.raises(SystemExit) as se:
        h.hook_error("hk", _catch("m"), {"hook_event_name": "PreToolUse", "session_id": "s"}, "open")
    assert se.value.code == 0
    assert capsys.readouterr().out == ""  # count 2 stays silent exactly as before


def test_hook_error_telemetry_not_written_under_pytest_without_project_dir(tmp_path, monkeypatch):
    h = _load_helper()
    monkeypatch.delenv("CLAUDE_PROJECT_DIR", raising=False)
    monkeypatch.setenv("LAIATH_HOOK_ERROR_LOG", str(tmp_path / "e.jsonl"))
    monkeypatch.chdir(tmp_path)
    h.record_hook_error("hk", _catch("m"), {"session_id": "s"}, "open")
    assert not (tmp_path / ".laiath").exists() and not (tmp_path / "telemetry_local").exists()


def test_hook_error_telemetry_skipped_when_error_log_overridden(tmp_path, monkeypatch):
    h = _load_helper()
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "x")
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path))
    monkeypatch.setenv("LAIATH_HOOK_ERROR_LOG", str(tmp_path / "e.jsonl"))
    h.record_hook_error("hk", _catch("m"), {"session_id": "s"}, "open")
    assert len(_tel_lines(tmp_path / "e.jsonl")) == 1  # the record itself is still written
    assert not (tmp_path / ".laiath").exists() and not (tmp_path / "telemetry_local").exists()


def test_hook_error_telemetry_line_from_a_running_hook(tmp_path):
    d, _ = _synth_dir(tmp_path)
    repo = tmp_path / "repo"
    _tmp_repo(repo)
    p = {"hook_event_name": "PreToolUse", "session_id": "sess-9", "agent_type": "plan", "cwd": ".",
         "tool_name": "Write", "tool_input": {"file_path": "x.txt"}}
    r, _dt = _run_hook(d, "synth-open", json.dumps(p), _env(repo, fault="synth-open"), repo)
    # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
    # failure was "'HOOK-ERROR synth-open' in ''"; verdict: TEST-WRONG;
    # evidence: SID-009 M3; the hook.error telemetry line asserted below is the visibility; action: test edited.
    assert r.returncode == 0 and r.stdout.strip() == "", (r.stdout, r.stderr)
    lines = _tel_lines(repo / ".laiath" / "telemetry" / "events.ndjson")
    assert len(lines) == 1 and lines[0]["event_name"] == "hook.error" and lines[0]["session_id"] == "sess-9"
    assert lines[0]["hook"] == "synth-open" and lines[0]["mode"] == "open" and lines[0]["count"] == 1


# ---- hook.deny line in the telemetry file (NF-13) ----------------------------------------------

_DENY_KEYS = {"event_name", "timestamp", "session_id", "agent_id", "agent_type", "tool_name", "hook", "kind",
              "reason"}


def test_record_deny_writes_one_hook_deny_line_without_command_or_content(tmp_path, monkeypatch):
    h = _load_helper()
    _tel_env(tmp_path, monkeypatch)
    (tmp_path / ".laiath").mkdir()
    pl = {"hook_event_name": "PreToolUse", "session_id": "s1", "agent_id": "a1", "agent_type": "plan",
          "tool_name": "Bash", "tool_input": {"command": "CMD-MARKER rm -rf x", "content": "CONTENT-MARKER"}}
    h.record_deny("hk", "deny", pl, "R" * 300)
    path = tmp_path / ".laiath" / "telemetry" / "events.ndjson"
    lines = _tel_lines(path)
    assert len(lines) == 1 and set(lines[0]) == _DENY_KEYS
    d = lines[0]
    assert d["event_name"] == "hook.deny" and isinstance(d["timestamp"], float)
    assert (d["session_id"], d["agent_id"], d["agent_type"], d["tool_name"], d["hook"], d["kind"]) == (
        "s1", "a1", "plan", "Bash", "hk", "deny")
    assert d["reason"] == "R" * 160
    text = path.read_text(encoding="utf-8")
    assert "CMD-MARKER" not in text and "CONTENT-MARKER" not in text


def test_record_deny_never_raises_and_skips_without_project(tmp_path, monkeypatch):
    h = _load_helper()
    _tel_env(tmp_path, monkeypatch)
    (tmp_path / ".laiath").write_text("not a directory", encoding="utf-8")
    assert h.record_deny("hk", "deny", {"session_id": "s"}, "r") is None
    assert h.record_deny("hk", "deny", None, None) is None
    monkeypatch.delenv("CLAUDE_PROJECT_DIR")
    monkeypatch.chdir(tmp_path)
    h.record_deny("hk", "deny", {}, "r")
    assert not (tmp_path / "telemetry_local").exists()


def test_record_deny_skipped_under_pytest_when_error_log_overridden(tmp_path, monkeypatch):
    h = _load_helper()
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "x")
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path))
    monkeypatch.setenv("LAIATH_HOOK_ERROR_LOG", str(tmp_path / "e.jsonl"))
    (tmp_path / ".laiath").mkdir()
    h.record_deny("hk", "deny", {"session_id": "s"}, "r")
    assert not (tmp_path / ".laiath" / "telemetry").exists()


DENY_HOOKS = ("implement-dispatch-gate", "protected-path-gate", "kernel-routing-gate", "plan-write-gate",
              "headless-main-gate", "plan-explore-budget", "kernel-validation-gate", "implement-tests-gate",
              "test-suite-gate", "post-merge-followup-check", "headless-goal-guard", "pre-push-harness-check",
              "secret-literal-gate")


def test_every_deny_emitting_hook_records_its_denies():
    """Each hook that emits a deny or block decision calls record_deny once per decision site."""
    bad = []
    for name in DENY_HOOKS:
        src = (HOOKS / f"{name}.py").read_text(encoding="utf-8")
        sites = len(re.findall(r'"permissionDecision": "deny"|"decision": "block"', src))
        calls = len(re.findall(r"record_deny\(", src))
        if sites and calls < 1:
            bad.append(f"{name}: {sites} deny site(s), no record_deny call")
    assert not bad, "\n".join(bad)


def test_protected_path_deny_leaves_one_hook_deny_line(tmp_path):
    repo = tmp_path / "r"
    _tmp_repo(repo)
    p = dict(_wr(".laiath/tasks/t/hook-errors.jsonl"), session_id="s7", agent_id="a7")
    r, _ = _run_hook(HOOKS, PWG, json.dumps(p), _env(repo), repo)
    assert r.returncode == 0 and _is_deny(r.stdout), r.stdout
    lines = [x for x in _tel_lines(repo / ".laiath" / "telemetry" / "events.ndjson")
             if x["event_name"] == "hook.deny"]
    assert len(lines) == 1, lines
    assert lines[0]["hook"] == PWG and lines[0]["session_id"] == "s7" and lines[0]["tool_name"] == "Write"


def test_append_event_no_mkdir(tmp_path, monkeypatch):
    h = _load_helper()
    monkeypatch.delenv("LAIATH_HOOK_TEST_CHECKOUT", raising=False)
    assert h.append_event(str(tmp_path), {"event_name": "claim.test", "k": 1}) is None
    assert not (tmp_path / ".laiath").exists() and not (tmp_path / "telemetry_local").exists()
    (tmp_path / ".laiath").mkdir()
    assert h.append_event(str(tmp_path), {"event_name": "claim.test", "k": 2}) is None
    assert not (tmp_path / ".laiath" / "telemetry").exists() and not (tmp_path / "telemetry_local").exists()
    tel = tmp_path / ".laiath" / "telemetry"
    tel.mkdir()
    h.append_event(str(tmp_path), {"event_name": "claim.test", "k": 3})
    assert _tel_lines(tel / "events.ndjson") == [{"event_name": "claim.test", "k": 3}]
    local = tmp_path / "telemetry_local"
    local.mkdir()
    h.append_event(str(tmp_path), {"event_name": "claim.both", "k": 4})
    assert _tel_lines(local / "events.ndjson") == [{"event_name": "claim.both", "k": 4}]
    assert _tel_lines(tel / "events.ndjson") == [{"event_name": "claim.test", "k": 3},
                                                  {"event_name": "claim.both", "k": 4}]
    monkeypatch.setenv("LAIATH_HOOK_TEST_CHECKOUT", str(tmp_path))
    h.append_event(str(tmp_path), {"event_name": "claim.skip"})
    assert len(_tel_lines(tel / "events.ndjson")) == 2
    assert h.append_event(None, {"event_name": "x"}) is None
    assert h.append_event(str(tmp_path / "missing"), {"event_name": "x"}) is None
    assert h.append_event(str(tmp_path), None) is None


def test_record_deny_optional_rule_token_sha_and_no_command(tmp_path, monkeypatch):
    h = _load_helper()
    _tel_env(tmp_path, monkeypatch)
    (tmp_path / ".laiath").mkdir()
    pl = {"session_id": "s1", "tool_name": "Bash", "tool_input": {"command": "CMD-MARKER x"}}
    h.record_deny("hk", "deny", pl, "r", rule="resolve-plan-only", token="tok", sha="a" * 64)
    h.record_deny("hk", "deny", pl, "r")
    a, b = _tel_lines(tmp_path / ".laiath" / "telemetry" / "events.ndjson")
    assert (a["rule"], a["token"], a["sha"]) == ("resolve-plan-only", "tok", "a" * 64)
    assert set(b) == _DENY_KEYS                      # no kwargs, no extra keys
    assert "CMD-MARKER" not in (tmp_path / ".laiath" / "telemetry" / "events.ndjson").read_text(encoding="utf-8")


def test_record_deny_replay_env_writes_nothing(tmp_path, monkeypatch):
    h = _load_helper()
    _tel_env(tmp_path, monkeypatch)
    (tmp_path / ".laiath").mkdir()
    monkeypatch.setenv("LAIATH_HOOK_REPLAY", "1")
    h.record_deny("hk", "deny", {"session_id": "u2"}, "r")
    assert not (tmp_path / ".laiath" / "telemetry").exists()


def test_no_error_record_is_written_into_the_checkout_under_test(tmp_path, monkeypatch):
    """The live log of the checkout under test (LAIATH_HOOK_TEST_CHECKOUT, set by run_tests.py) takes no record from a
    hook run by the suite (14 ImportError and 45 SubtasksError rows came from test runs); an explicit
    LAIATH_HOOK_ERROR_LOG, or a project that is not the checkout, still records."""
    h = _load_helper()
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.delenv("LAIATH_HOOK_ERROR_LOG", raising=False)
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path))
    monkeypatch.setenv("LAIATH_HOOK_TEST_CHECKOUT", str(tmp_path))
    rec = h.record_hook_error("hk", _catch("m"), {"session_id": "s"}, "open")
    assert rec["_record_skipped"] == "test-checkout" and "_record_failed" not in rec
    assert not (tmp_path / ".laiath" / ".hook-errors.jsonl").exists()
    monkeypatch.setenv("LAIATH_HOOK_ERROR_LOG", str(tmp_path / "e.jsonl"))
    h.record_hook_error("hk", _catch("m"), {"session_id": "s"}, "open")
    assert (tmp_path / "e.jsonl").exists()
    monkeypatch.delenv("LAIATH_HOOK_ERROR_LOG")
    monkeypatch.setenv("LAIATH_HOOK_TEST_CHECKOUT", str(tmp_path / "elsewhere"))
    h.record_hook_error("hk", _catch("m"), {"session_id": "s"}, "open")
    assert (tmp_path / ".laiath" / ".hook-errors.jsonl").exists()


@pytest.mark.parametrize("hook", ["protected-path-gate", "plan-write-gate"])
def test_bare_record_writes_nothing_into_the_checkout_under_test(hook, tmp_path, monkeypatch):
    """`_bare_record` (helper-import failure path, stdlib only) carries its own copy of the checkout guard."""
    import ast
    src = (HOOKS / (hook + ".py")).read_text(encoding="utf-8")
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "_bare_record")
    ns = {"os": os, "json": json, "time": time, "tempfile": tempfile}
    exec(compile(ast.Module([fn], []), hook, "exec"), ns)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.delenv("LAIATH_HOOK_ERROR_LOG", raising=False)
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path))
    monkeypatch.setenv("LAIATH_HOOK_TEST_CHECKOUT", str(tmp_path))
    assert ns["_bare_record"](hook, "ImportError: x", {"tool_name": "Bash"}, "open") is None
    assert not (tmp_path / ".laiath" / ".hook-errors.jsonl").exists()
    monkeypatch.setenv("LAIATH_HOOK_TEST_CHECKOUT", str(tmp_path / "elsewhere"))
    assert ns["_bare_record"](hook, "ImportError: x", {"tool_name": "Bash"}, "open") is None
    assert (tmp_path / ".laiath" / ".hook-errors.jsonl").exists()


@pytest.mark.parametrize("hook", ["protected-path-gate", "plan-write-gate"])
def test_bare_record_with_a_named_log_writes_it_even_when_the_project_is_the_checkout(hook, tmp_path, monkeypatch):
    """`_bare_record` with LAIATH_HOOK_ERROR_LOG set writes that log although the project is the checkout under test
    (the checkout guard applies only when no log is named), and writes nothing into the checkout's own log."""
    import ast
    src = (HOOKS / (hook + ".py")).read_text(encoding="utf-8")
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "_bare_record")
    ns = {"os": os, "json": json, "time": time, "tempfile": tempfile}
    exec(compile(ast.Module([fn], []), hook, "exec"), ns)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path))
    monkeypatch.setenv("LAIATH_HOOK_TEST_CHECKOUT", str(tmp_path))
    log = tmp_path / "named" / "e.jsonl"
    monkeypatch.setenv("LAIATH_HOOK_ERROR_LOG", str(log))
    # HOOK-CHANGE-TRIAGE bare-record-named-log: new pin for the write-with-log-set case (register row CF:298); verdict: ADDED;
    # evidence: protected-path-gate.py _bare_record skips only when no log is named; action: test added.
    assert ns["_bare_record"](hook, "ImportError: x", {"tool_name": "Bash"}, "open") is None
    rows = [json.loads(ln) for ln in log.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1 and rows[0]["hook"] == hook and rows[0]["msg"] == "ImportError: x"
    assert not (tmp_path / ".laiath" / ".hook-errors.jsonl").exists()


def test_redirected_log_without_a_project_writes_no_cwd_relative_telemetry(tmp_path, monkeypatch):
    """LAIATH_HOOK_ERROR_LOG set, no CLAUDE_PROJECT_DIR, not under pytest and a cwd that is not the checkout
    (a unittest file run from its own directory): the record goes to the named log and no `.laiath` appears in the cwd."""
    h = _load_helper()
    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.delenv("CLAUDE_PROJECT_DIR", raising=False)
    monkeypatch.setenv("LAIATH_HOOK_TEST_CHECKOUT", str(tmp_path / "elsewhere"))
    monkeypatch.setenv("LAIATH_HOOK_ERROR_LOG", str(tmp_path / "e.jsonl"))
    h.record_hook_error("hk", _catch("m"), {"session_id": "s"}, "open")
    assert (tmp_path / "e.jsonl").exists()
    assert not (work / ".laiath").exists() and not (work / "telemetry_local").exists()


def test_no_test_leaves_a_cwd_relative_laiath_dir_under_the_hooks_tree():
    """A hook run by a test with the cwd at a hook directory leaves `.laiath/` there (tests/.laiath/telemetry).
    Scan every directory of `.claude/hooks` for one; the live `.laiath` of the checkout root is not under it."""
    import re
    # Tests (option_pipeline selfcheck killers) make tempfile dirs (`tmp<8 chars>`) inside the hooks tree;
    # a concurrent suite must not see another test's live tmp dir as a leak. A leak sits in a real hook/test dir.
    live_tmp = re.compile(r"tmp[a-z0-9_]{8}")
    stray = [str(p.relative_to(HOOKS)) for p in HOOKS.rglob(".laiath")
             if p.is_dir() and "__pycache__" not in p.parts
             and not any(live_tmp.fullmatch(part) for part in p.relative_to(HOOKS).parts)]
    assert stray == [], f"cwd-relative .laiath dirs left by a test run: {stray}"
