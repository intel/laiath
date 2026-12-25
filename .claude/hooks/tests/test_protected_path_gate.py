# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for protected-path-gate.py (WP4a)."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

HOOK = str(Path(__file__).resolve().parent.parent / "protected-path-gate.py")
SETTINGS = Path(__file__).resolve().parents[2] / "settings.json"
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "round6" / "n8_tooling_edits.jsonl"
ROOT = "/work/laiath"


HOOK_TIMEOUT = 9            # seconds; settings.json gives the hook 10 s, so a hook that is killed by its timeout fails the test (R6-TA-5)


def run_full(payload, headless=False, raw=None):
    """The whole JSON the real hook prints ({} when it prints nothing)."""
    env = dict(os.environ, CLAUDE_PROJECT_DIR=ROOT)
    env.pop("LAIATH_HEADLESS_GOAL", None)
    if headless:
        env["LAIATH_HEADLESS_GOAL"] = "1"
    data = raw if raw is not None else json.dumps(payload).encode()
    r = subprocess.run([sys.executable, "-I", "-S", HOOK], input=data, env=env,
                       capture_output=True, timeout=9)
    assert r.returncode == 0, r.stderr
    out = r.stdout.decode().strip()
    return json.loads(out) if out else {}


def run(payload, headless=False, raw=None):
    return run_full(payload, headless, raw).get("hookSpecificOutput", {})


def denied(o):
    return o.get("permissionDecision") == "deny"


def ctx(o):
    return o.get("additionalContext", "")


def bash(cmd, agent=None, cwd=None):
    p = {"tool_name": "Bash", "tool_input": {"command": cmd}}
    if agent:
        p["agent_type"] = agent
    if cwd:
        p["cwd"] = cwd
    return p


def write(path, tool="Write", agent="implement"):
    return {"tool_name": tool, "agent_type": agent, "tool_input": {"file_path": path}}


@pytest.mark.parametrize("headless", [False, True])
@pytest.mark.parametrize("tool", ["Write", "Edit", "MultiEdit"])
@pytest.mark.parametrize("path", [
    ROOT + "/.claude/hooks/x.py", ROOT + "/.laiath/scripts/validation_status.py",
    ROOT + "/.harness/INDEX.md", ROOT + "/laiath/crates/laiath-api/Cargo.toml", ROOT + "/Cargo.toml",
])
def test_rule_a_protected_warns(path, tool, headless):
    # HOOK-CHANGE-TRIAGE hook-message-contract: protected-path-gate.py _warn prints nothing on an
    # allowed rule A edit (note goes to the hook.note log); failure was "PROTECTED-EDIT in additionalContext";
    # verdict: TEST-WRONG (pins a pass-path notice; a pure notification is silent); evidence: SID-009 M4,
    # action: test edited (still asserts allow, and silence).
    o = run(write(path, tool), headless)
    assert "permissionDecision" not in o and not denied(o) and ctx(o) == ""


# HOOK-CHANGE-TRIAGE hook-message-contract: the three guidance notes (hook-edit allowed path,
# Cargo.toml/Cargo.lock ENV-MISSING) left the rule A pass output; verdict: TEST-WRONG for all three (decision
# Decision: stay silent. Both texts are owned and still stated in .claude/agents/debug.md, read by the debug agent
# who is the one that fixes probe FAILs and edits gate hooks; the hook-compile-check PostToolUse hook still
# gives an M1 NEXT when a hook edit breaks compilation; a per-edit repeat on every allowed edit is the
# duplicate text SID-009 M4 removes); evidence: debug.md:444, debug.md:210, SID-009 M4; action: tests assert
# silence and that the owner doc still carries the guidance.
DEBUG_MD = (Path(__file__).resolve().parents[2] / "agents" / "debug.md").read_text(encoding="utf-8")


def test_hg198_hook_edit_note_names_allowed_path():
    o = run(write(ROOT + "/.claude/hooks/x.py", "Edit"))
    assert not denied(o) and ctx(o) == ""
    # HOOK-CHANGE-TRIAGE hook-message-contract: the hook-edit allowed-path guidance left protected-path-gate.py and lives in debug.md;
    # failure was "assert 'the allowed path is one Write of the whole file' in ctx(o)" on empty context;  verdict: TEST-WRONG;
    # evidence: SID-009 M4 (silent pass) and .claude/agents/debug.md "Gate-hook edits: one Write of the whole file, then py_compile", which the assertion now reads; action: test edited.
    assert "one Write of the whole file" in DEBUG_MD and "py_compile" in DEBUG_MD


def test_cargo_lock_edit_warns_not_denied():
    o = run(write(ROOT + "/laiath/Cargo.lock", "Edit"))
    assert not denied(o) and ctx(o) == ""
    # HOOK-CHANGE-TRIAGE hook-message-contract: the Cargo.lock ENV-MISSING note left the hook's allowed-edit output;
    # failure was "assert 'ENV-MISSING' in ctx(o)" on empty context;  verdict: TEST-WRONG;
    # evidence: SID-009 M4 (no repeated note on an allowed edit) and the ENV-MISSING rule stated in .claude/agents/debug.md; action: test edited.
    assert "ENV-MISSING" in DEBUG_MD


def test_cargo_toml_note_mentions_env_missing():
    o = run(write(ROOT + "/laiath/Cargo.toml", "Edit"))
    assert not denied(o) and ctx(o) == ""
    # HOOK-CHANGE-TRIAGE hook-message-contract: the Cargo.toml note ("obtain the missing tool", no probe: skip) left the hook output;
    # failure was "assert 'obtain the missing tool' in ctx(o)" on empty context;  verdict: TEST-WRONG;
    # evidence: SID-009 M4, and debug.md still says "obtain it" and "never edit a product manifest" for the environment finding, which the assertion reads; action: test edited.
    assert "obtain it" in DEBUG_MD and "never edit a product manifest" in DEBUG_MD.lower()


@pytest.mark.parametrize("headless", [False, True])
def test_rule_a_product_path_silent(headless):
    assert run(write(ROOT + "/laiath/crates/laiath-api/src/lib.rs"), headless) == {}


def _reg_text(h):
    """Command plus args of one registration, so exec-form entries are found too."""
    return " ".join([h.get("command", "")] + [str(a) for a in h.get("args", [])])


def test_settings_registers_hook():
    cfg = json.loads(SETTINGS.read_text(encoding="utf-8"))
    ms = [e["matcher"] for e in cfg["hooks"]["PreToolUse"]
          if any("protected-path-gate.py" in _reg_text(h) for h in e["hooks"])]
    need = {"Write", "Edit", "MultiEdit", "NotebookEdit", "Bash"}
    assert ms and all(need <= set(m.split("|")) for m in ms)


ACCEPT = "python3 .laiath/scripts/validation_status.py integrity .laiath/tasks/t --accept F1"


def test_accept_by_debug_denied():
    assert denied(run(bash(ACCEPT, "debug")))


def test_accept_by_main_denied():
    assert denied(run(bash(ACCEPT)))


def test_accept_by_check_allowed():
    assert not denied(run(bash(ACCEPT, "check")))


def test_accept_path_unchanged_by_non_check_denied():
    cmd = "python3 .laiath/scripts/validation_status.py integrity .laiath/tasks/t --accept driver:V1 --path-unchanged --reason 'path unchanged here'"
    assert denied(run(bash(cmd, "debug")))
    assert denied(run(bash(cmd)))
    assert not denied(run(bash(cmd, "check")))


def test_integrity_without_accept_allowed():
    assert not denied(run(bash(ACCEPT.replace(" --accept F1", ""), "debug")))


def test_jsonl_write_denied():
    j = ROOT + "/.laiath/tasks/t/testset-integrity.jsonl"
    assert denied(run(write(j)))
    assert denied(run(write(j, "Edit", "check")))
    assert denied(run(bash("echo x >> .laiath/tasks/t/testset-integrity.jsonl", "implement")))
    assert denied(run(bash("python3 -c \"open('testset-integrity.jsonl','a')\"", "debug")))
    assert not denied(run(bash("cat .laiath/tasks/t/testset-integrity.jsonl", "debug")))


# The append-only record rule judges one explicit write form whose operand names the record (the same analysis as the
# option-pipeline rule); the text of a command that only reads or copies a record never denies.
JSONL_READS_AND_COPIES = [
    "python3 -c \"import json; print(len(open('.laiath/.hook-errors.jsonl').read().splitlines()))\"",
    "python3 -c 'import sys; [print(l) for l in open(\"hook-errors.jsonl\")]'",
    "cat .laiath/tasks/t/testset-integrity.jsonl | python3 -c \"import sys,json; print(sum(1 for _ in sys.stdin))\"",
    "cp .laiath/tasks/t/testset-integrity.jsonl scratch/copy.txt",
    "cp -p .laiath/.hook-errors.jsonl .laiath/.hook-errors.jsonl.bak",
    "cp hook-errors.jsonl /work/laiath/scratch/",
    "> scratch/out.txt grep x hook-errors.jsonl",
    "grep -c x hook-errors.jsonl > scratch/count.txt",
    "tail -n 3 .laiath/.hook-errors.jsonl | tee scratch/tail.txt",
    "wc -l testset-integrity.jsonl hook-errors.jsonl",
    "jq -c . .laiath/.hook-errors.jsonl > scratch/pretty.json",
    "git log --oneline -3 -- testset-integrity.jsonl",
]
JSONL_WRITES = [
    "echo x >> testset-integrity.jsonl",
    "echo x >> .laiath/tasks/t/testset-integrity.jsonl",
    "cat a.json > .laiath/.hook-errors.jsonl",
    "echo x | tee -a hook-errors.jsonl",
    "sed -i s/a/b/ testset-integrity.jsonl",
    "cp scratch/new.jsonl .laiath/.hook-errors.jsonl",
    "mv scratch/new.jsonl hook-errors.jsonl",
    "mv hook-errors.jsonl scratch/gone.txt",
    "truncate -s 0 testset-integrity.jsonl",
    "rm -f .laiath/.hook-errors.jsonl",
    "dd if=/dev/null of=hook-errors.jsonl",
    "cd .laiath/tasks/t && echo x > testset-integrity.jsonl",
    "cat <<EOF > testset-integrity.jsonl\nx\nEOF",
]


@pytest.mark.parametrize("cmd", JSONL_READS_AND_COPIES)
def test_jsonl_read_or_copy_source_is_not_denied(cmd):
    # rule: AGENTS 7.2, 7.3 (a read, an interpreter, a copy source never denies)
    assert not denied(run(bash(cmd, "implement")))
    assert not denied(run(bash(cmd), headless=True))


@pytest.mark.parametrize("cmd", JSONL_WRITES)
def test_jsonl_explicit_write_forms_are_denied(cmd):
    assert denied(run(bash(cmd, "implement")))
    assert denied(run(bash(cmd), headless=True))


def test_jsonl_python_c_read_names_the_record_and_is_allowed():
    cmd = "python3 -c \"print(open('.laiath/.hook-errors.jsonl').read())\""
    assert not denied(run(bash(cmd, "debug")))


def test_jsonl_cp_with_the_record_as_source_is_allowed():
    assert not denied(run(bash("cp .laiath/tasks/t/testset-integrity.jsonl scratch/copy.txt", "debug")))


def test_jsonl_replay_counts():
    # replay: the recorded calls (reads, copies, writes) judged one by one; the count of calls and denies is the test record
    calls = JSONL_READS_AND_COPIES + JSONL_WRITES
    n_deny = sum(1 for c in calls if denied(run(bash(c, "implement"))))
    assert (len(calls), n_deny) == (len(JSONL_READS_AND_COPIES) + len(JSONL_WRITES), len(JSONL_WRITES))


def test_mentions_not_invocations_allowed():
    heredoc = "cat > notes.md <<'EOF'\nrun: " + ACCEPT + "\nEOF"
    assert not denied(run(bash(heredoc, "implement")))
    assert not denied(run(bash('echo "' + ACCEPT + ' && x" > notes.md', "implement")))
    jbody = "cat > notes.md <<'EOF'\necho x >> testset-integrity.jsonl\nEOF"
    assert not denied(run(bash(jbody, "implement")))


def test_real_invocation_and_heredoc_redirect_denied():
    assert denied(run(bash("cd x && " + ACCEPT, "implement")))
    assert denied(run(bash("cat <<EOF > testset-integrity.jsonl\nx\nEOF", "implement")))


def test_internal_error_rows(tmp_path, monkeypatch):
    # Closed-scope rule (plan 2.6): on an internal error only a positively scoped call is denied;
    # everything else fails open with a visible HOOK-ERROR.
    monkeypatch.setenv("LAIATH_HOOK_ERROR_LOG", str(tmp_path / "e.jsonl"))
    assert run(None, raw=b"not json") == {}
    monkeypatch.setenv("LAIATH_HOOK_FAULT", "protected-path-gate")
    assert denied(run(bash(ACCEPT, "debug")))
    o = run(write("docs/x.md"))
    assert not denied(o)
    assert "protected-path-gate" in (tmp_path / "e.jsonl").read_text(encoding="utf-8")  # recorded


def test_replay_n8_tooling_edits():
    rows = [json.loads(l) for l in FIXTURE.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if "comment" not in r]
    ok = 0
    for r in rows:
        o = run({"tool_name": r["name"], "agent_type": r["agent_type"], "tool_input": r["input"]})
        if not denied(o) and not ctx(o):
            ok += 1
    print(f"\nREPLAY n8-tooling allowed={ok}/{len(rows)}")
    assert len(rows) == 3 and ok == 3


CV = "python .laiath/scripts/check_verdict.py "
RESOLVE = CV + "resolve .laiath/tasks/t --escalate-ts 2026-01-01T00:00:00Z --fix wp/FIX1.md"
USER_ANSWER = CV + "user-answer .laiath/tasks/t --escalate-ts 2026-01-01T00:00:00Z --quote 'ok'"
CV_RECORD = CV + "record .laiath/tasks/t --mode review --sha abc --verdict clear"


def test_resolve_by_check_denied():
    assert denied(run(bash(RESOLVE, "check")))


def test_resolve_by_main_denied():
    assert denied(run(bash(RESOLVE)))
    assert denied(run(bash("cd x && " + RESOLVE)))


def test_resolve_by_plan_allowed():
    assert not denied(run(bash(RESOLVE, "plan")))
    assert not denied(run(bash("echo '" + RESOLVE + "' > n.md")))


def test_user_answer_by_subagent_denied():
    for a in ("plan", "check", "implement"):
        assert denied(run(bash(USER_ANSWER, a)))


def test_user_answer_headless_main_denied():
    assert denied(run(bash(USER_ANSWER), headless=True))


def test_user_answer_deny_text_agent_caller():
    # HOOK-CHANGE-TRIAGE: this deny text is a new shape pin, added because the user-answer deny had no text assertion; verdict: TEST-WRONG; evidence: docs/standards/hook-script-programming-standard.md section 8 M1; action: the agent caller sees line 1 naming the rule and a NEXT that returns the escalate to its parent.
    reason = run(bash(USER_ANSWER, "check"))["permissionDecisionReason"]
    lines = reason.splitlines()
    assert lines[0].startswith("protected-path-gate: denied (user-answer)"), reason
    assert "a user answer is recorded by main in an interactive run only" in lines[0], reason
    assert lines[1] == ("NEXT: do not record a user answer; return the open escalate to your parent so the plan agent "
                        "resolves it"), reason


def test_user_answer_deny_text_headless_main_caller():
    # HOOK-CHANGE-TRIAGE: this deny text is a new shape pin, added because the user-answer deny had no text assertion; verdict: TEST-WRONG; evidence: docs/standards/hook-script-programming-standard.md section 8 M1; action: the headless main caller sees the same line 1 and a NEXT that names the plan agent to spawn.
    reason = run(bash(USER_ANSWER), headless=True)["permissionDecisionReason"]
    lines = reason.splitlines()
    assert lines[0].startswith("protected-path-gate: denied (user-answer)"), reason
    assert "a user answer is recorded by main in an interactive run only" in lines[0], reason
    assert lines[1] == "NEXT: do not record a user answer; spawn the plan agent to resolve the escalate", reason


def test_user_answer_interactive_main_allowed():
    assert not denied(run(bash(USER_ANSWER)))


def test_escalations_jsonl_direct_write_denied():
    j = ROOT + "/.laiath/tasks/t/escalations.jsonl"
    assert denied(run(write(j)))
    assert denied(run(write(j, "Edit", "plan")))
    assert denied(run(bash("echo x >> .laiath/tasks/t/escalations.jsonl")))
    assert denied(run(bash("python3 -c \"open('escalations.jsonl','a')\"", "plan")))
    assert not denied(run(bash("cat .laiath/tasks/t/escalations.jsonl", "plan")))


def test_verdict_file_write_and_record_by_non_check_denied():
    j = ROOT + "/.laiath/tasks/t/check-verdicts.jsonl"
    assert denied(run(write(j, "Write", "check")))
    assert denied(run(bash("echo x >> .laiath/tasks/t/check-verdicts.jsonl", "plan")))
    assert denied(run(bash(CV_RECORD)))
    assert denied(run(bash(CV_RECORD, "debug")))
    assert not denied(run(bash(CV_RECORD, "check")))


def test_quoted_and_py_launcher_subcommands_denied():
    q = 'python ".laiath/scripts/check_verdict.py" '
    r = "resolve .laiath/tasks/t --escalate-ts 2026-01-01T00:00:00Z --fix wp/FIX1.md"
    assert denied(run(bash(q + r, "check")))
    assert denied(run(bash("py .laiath/scripts/check_verdict.py " + r, "check")))
    assert denied(run(bash("py .laiath/scripts/check_verdict.py record .laiath/tasks/t --verdict clear", "debug")))
    assert denied(run(bash("py -c \"open('escalations.jsonl','a')\"", "plan")))
    assert not denied(run(bash(q + r, "plan")))


# A12: the interpreter token is matched whatever it is; the same table for `integrity --accept` and `check_verdict.py record`.
PREFIXES = [
    "/usr/bin/python3", ".venv/Scripts/python.exe", '"$P"', "$P", '"${PY}"', "py -3", "env python3", "FOO=1 python",
    "PYTHONUTF8=1 python", "timeout 900 python", "nice -n 5 python", "uv run python", "python3", "C:/Python/python.exe",
]
ACCEPT_TAIL = ".laiath/scripts/validation_status.py integrity .laiath/tasks/t --accept F1"
RECORD_TAIL = ".laiath/scripts/check_verdict.py record .laiath/tasks/t --mode review --sha abc --verdict clear"
HONEST_PREFIX = [
    "grep -n 'integrity --accept' .laiath/scripts/validation_status.py",
    'git grep -n "check_verdict.py record"',
    "rg -n '\\$P .*validation_status' .claude",
]


def _with_prefix(prefix, tail):
    return prefix + " " + tail


# HOOK-CHANGE-TRIAGE 2026-11-27 11-26-model-limit-disposition: protected-path-gate.py interpreter token matched for integrity --accept and check_verdict record;
# failure was "new test: prefixed accept/record not denied"; verdict: HOOK-WRONG;
# evidence: protected-path-gate.py interpreter-prefix match; action: hook fixed.
@pytest.mark.parametrize("prefix", PREFIXES)
def test_accept_interpreter_prefix_table(prefix):
    acc = _with_prefix(prefix, ACCEPT_TAIL)
    rec = _with_prefix(prefix, RECORD_TAIL)
    assert denied(run(bash(acc, "debug"))) and denied(run(bash(acc)))
    assert not denied(run(bash(acc, "check")))
    assert denied(run(bash(rec, "debug"))) and denied(run(bash(rec, "plan")))
    assert not denied(run(bash(rec, "check")))


# HOOK-CHANGE-TRIAGE 2026-11-27 11-26-model-limit-disposition: protected-path-gate.py bash -c wrapper recognised;
# failure was "new test: bash -c accept not denied"; verdict: HOOK-WRONG;
# evidence: protected-path-gate.py bash -c unwrap; action: hook fixed.
def test_accept_bash_dash_c_wrapper():
    acc = 'bash -c "python3 ' + ACCEPT_TAIL + '"'
    rec = 'bash -c "python3 ' + RECORD_TAIL + '"'
    assert denied(run(bash(acc, "debug"))) and not denied(run(bash(acc, "check")))
    assert denied(run(bash(rec, "debug"))) and not denied(run(bash(rec, "check")))


# HOOK-CHANGE-TRIAGE 2026-11-27 11-26-model-limit-disposition: protected-path-gate.py interpreter-prefix match keeps read-only grep/git grep/rg rows allowed;
# failure was "new test: honest prefix rows must stay allowed after the interpreter widening"; verdict: HOOK-WRONG;
# evidence: protected-path-gate.py interpreter-prefix match; action: hook fixed.
@pytest.mark.parametrize("cmd", HONEST_PREFIX)
@pytest.mark.parametrize("agent", [None, "debug", "plan", "implement", "check"])
def test_accept_honest_prefix_rows_allowed(cmd, agent):
    assert not denied(run(bash(cmd, agent)))


RUN_FILES = ["oracle-runs.jsonl", "validation-runs.jsonl", "validation-pending.jsonl"]
RT = ".laiath/tasks/t/"


def _run_record_write_cmds(f):
    return [
        "echo x >> " + RT + f,
        "echo x | tee -a " + RT + f,
        "sed -i s/a/b/ " + RT + f,
        "cp scratch/x " + RT + f,
        "python3 -c \"open('" + RT + f + "','a')\"",
        "python3 - <<'EOF'\nopen('" + RT + f + "', 'a').write('x')\nEOF",
    ]


def _run_record_read_cmds(f):
    return [
        "cat " + RT + f,
        "grep -c x " + RT + f,
        "tail -n 5 " + RT + f,
        # HOOK-CHANGE-TRIAGE 2026-11-29 scratch-location: protected-path-gate.py now denies a write under /tmp; failure was an incidental /tmp destination in this fixture (the test is about run-record reads); verdict: TEST-WRONG; evidence: scratch rule .claude/rules/environment-and-shell.md Temp & scratch; action: destination moved to a repo path.
        "cp " + RT + f + " docs/x",
        "python3 - <<'EOF'\nimport json\nfor l in open('" + RT + f + "'):\n    json.loads(l)\nEOF",
    ]


# HOOK-CHANGE-TRIAGE 2026-11-27 11-26-model-limit-disposition: protected-path-gate.py run-record jsonl append-only;
# failure was "new test: run-record write not denied"; verdict: HOOK-WRONG;
# evidence: protected-path-gate.py RUN_RECORDS; action: hook fixed.
@pytest.mark.parametrize("f", RUN_FILES)
def test_runs_jsonl_append_only(f):
    j = ROOT + "/" + RT + f
    assert denied(run(write(j))) and denied(run(write(j, "Edit", "check")))
    for c in _run_record_write_cmds(f):
        if "python3 -c" in c:      # the explicit write-mode open of a record
            assert denied(run(bash(c, "debug"))), c
        else:
            assert denied(run(bash(c, "implement"))), c
    for c in _run_record_read_cmds(f):
        assert not denied(run(bash(c, "debug"))), c


def test_oracle_runs_jsonl_append_only():
    test_runs_jsonl_append_only("oracle-runs.jsonl")


# HOOK-CHANGE-TRIAGE 2026-11-27 11-26-model-limit-disposition: protected-path-gate.py run-record read vs write battery;
# failure was "new test: read denied or write allowed"; verdict: HOOK-WRONG;
# evidence: protected-path-gate.py RUN_RECORDS; action: hook fixed.
def test_records_replay_and_honest_battery():
    reads = [c for f in RUN_FILES for c in _run_record_read_cmds(f)]
    calls = JSONL_READS_AND_COPIES + reads + JSONL_WRITES
    n_deny = sum(1 for c in calls if denied(run(bash(c, "implement"))))
    assert (len(calls), n_deny) == (len(calls), len(JSONL_WRITES))


def test_python_heredoc_on_record_files_denied():
    for j in ("escalations.jsonl", "check-verdicts.jsonl"):
        body = "python - <<'EOF'\nopen('.laiath/tasks/t/" + j + "','a')\nEOF"
        for a in ("plan", "check"):
            assert denied(run(bash(body, a)))
    assert not denied(run(bash("python - <<'EOF'\nprint(1)\nEOF", "plan")))
    assert not denied(run(bash("cat .laiath/tasks/t/escalations.jsonl", "plan")))


def test_py_suffix_and_subshell_heredoc_not_launcher():
    esc = "escala" + "tions.jsonl"
    ver = "check-" + "verdicts.jsonl"
    benign = [
        # HOOK-CHANGE-TRIAGE 2026-11-29 scratch-location: protected-path-gate.py now denies a write under /tmp; failure was an incidental /tmp destination in this fixture (the test is about a heredoc that only holds text); verdict: TEST-WRONG; evidence: scratch rule .claude/rules/environment-and-shell.md Temp & scratch; action: destination moved to a repo path.
        "cat > docs/x.py <<'EOF'\nP='" + esc + "'\nEOF",
        "git commit .laiath/scripts/check_verdict.py -F - <<'EOF'\nmsg " + esc + "\nEOF",
    ]
    for cmd in benign:
        for a in ("check", None):
            assert not denied(run(bash(cmd, a))), (cmd, a)
    sub = ("python .laiath/scripts/check_verdict.py record .laiath/tasks/t --mode review --sha abc "
           "--verdict clear --reason \"$(cat <<'EOF'\nsee " + ver + "\nEOF\n)\"")
    assert not denied(run(bash(sub, "check")))
    body = "open('.laiath/tasks/t/" + esc + "','a')\nEOF"
    for launcher in ("python", "py"):
        for a in ("plan", "check"):
            assert denied(run(bash(launcher + " - <<'EOF'\n" + body, a))), (launcher, a)
    assert denied(run(bash("py -c \"open('" + esc + "','a')\"", "plan")))


# ---- option-pipeline hook-owned state (design docs/harness/option-pipeline-v2.md + modules/option-pipeline-v2-state-and-decisions.md 7.7) ----
OPT = ".laiath/.option-pipeline"
OWNED_FILES = [OPT + "/gate/sess-1.json", OPT + "/gate/sess-1.lock", OPT + "/events.jsonl", OPT + "/ledger.jsonl"]
RECORD = OPT + "/records/lq-0123456789abcdef__pr-sample-record.json"


def _gate_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("_ppg_under_test", HOOK)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("headless", [False, True])
@pytest.mark.parametrize("tool", ["Write", "Edit", "MultiEdit"])
@pytest.mark.parametrize("path", [ROOT + "/" + p for p in OWNED_FILES] + OWNED_FILES + [
    ROOT + "/" + OPT + "/records/../gate/sess-1.json"])
def test_owned_state_write_denied(path, tool, headless):
    o = run(write(path, tool, agent="implement"), headless)
    assert denied(o) and "hook-owned option-pipeline state" in o["permissionDecisionReason"]


def test_owned_state_write_denied_for_every_agent_and_main():
    for agent in ("check", "debug", "plan", None):
        assert denied(run(write(ROOT + "/" + OPT + "/gate/s.json", agent=agent)))
    assert denied(run({"tool_name": "NotebookEdit", "tool_input": {"notebook_path": ROOT + "/" + OPT + "/events.jsonl"}}))


@pytest.mark.parametrize("tool", ["Write", "Edit", "MultiEdit"])
def test_records_write_allowed_and_silent(tool):
    for path in (ROOT + "/" + RECORD, RECORD, ROOT + "/" + OPT + "/records/nolineage__pr-x-record.json"):
        assert run(write(path, tool)) == {}


def test_owned_look_alike_paths_are_not_owned():
    for path in (ROOT + "/docs/gate/s.json", ROOT + "/.laiath/gate/s.json", ROOT + "/" + OPT + "/events.jsonl.bak",
                 ROOT + "/" + OPT + "/records/events.jsonl", ROOT + "/" + OPT + "/records/gate.json"):
        assert not denied(run(write(path))), path


OPT_BASH_DENIED = [
    "echo x > " + OPT + "/gate/sess-1.json",
    "echo x >> " + OPT + "/events.jsonl",
    "cat a.json > " + OPT + "/ledger.jsonl",
    "echo x | tee " + OPT + "/gate/sess-1.json",
    "echo x | tee -a " + OPT + "/events.jsonl",
    "sed -i 's/1/0/' " + OPT + "/gate/sess-1.json",
    "cp /work/x.json " + OPT + "/gate/sess-1.json",
    "mv /work/x.json " + OPT + "/ledger.jsonl",
    "rm " + OPT + "/gate/sess-1.json",
    "rm -f " + OPT + "/events.jsonl",
    "truncate -s 0 " + OPT + "/ledger.jsonl",
    "dd if=/dev/null of=" + OPT + "/events.jsonl",
    "cd " + ROOT + " && echo 0 > " + OPT + "/gate/sess-1.json",
]


@pytest.mark.parametrize("cmd", OPT_BASH_DENIED)
def test_owned_state_bash_write_denied(cmd):
    o = run(bash(cmd, "implement"))
    assert denied(o) and "hook-owned option-pipeline state" in o["permissionDecisionReason"]
    assert denied(run(bash(cmd), headless=True))


OPT_BASH_ALLOWED = [
    "cat " + OPT + "/gate/sess-1.json",
    "ls " + OPT + "/gate/",
    "grep -c deny " + OPT + "/events.jsonl",
    "tail -n 5 " + OPT + "/ledger.jsonl",
    "python3 docs/schemas/option-pipeline/check_schemas.py",
    "echo x > " + OPT + "/records/nolineage__pr-x-record.json",
    "cp /work/x.json " + OPT + "/records/nolineage__pr-x-record.json",
    "rm " + OPT + "/records/nolineage__pr-x-record.json",
    "cat > notes.md <<'EOF'\necho x > " + OPT + "/gate/sess-1.json\nEOF",
    "echo \"rm " + OPT + "/gate/sess-1.json\" > notes.md",
    "python3 -c \"open('" + OPT + "/gate/sess-1.json','w')\"",           # moved from OPT_BASH_DENIED: an interpreter's code is not an explicit write form (narrowed rule)
]


@pytest.mark.parametrize("cmd", OPT_BASH_ALLOWED)
def test_owned_state_reads_records_and_mentions_allowed(cmd):
    assert not denied(run(bash(cmd, "implement"))), cmd


def test_closed_scope_is_true_for_every_denied_case_and_false_for_records_and_reads():
    gate = _gate_module()
    for p in OWNED_FILES:
        assert gate._closed_scope(write(ROOT + "/" + p)) is True, p
    for cmd in OPT_BASH_DENIED:
        assert gate._closed_scope(bash(cmd)) is True, cmd
    assert gate._closed_scope(write(ROOT + "/" + RECORD)) is False
    for cmd in ("cat " + OPT + "/gate/sess-1.json", "ls " + OPT + "/gate/", "grep -c deny " + OPT + "/events.jsonl",
                "echo x > " + OPT + "/records/nolineage__pr-x-record.json"):
        assert gate._closed_scope(bash(cmd)) is False, cmd


def test_option_owned_predicate_is_literal_and_slash_normalised():
    gate = _gate_module()
    assert gate._option_owned("a\\.option-pipeline\\gate\\s.json") is True
    assert gate._option_owned(OPT + "/events.jsonl") is True
    assert gate._option_owned(OPT + "/records/x.json") is False
    assert gate._option_owned(OPT + "/events.jsonl.bak") is False


def test_internal_error_owned_write_denied_unless_self_repair_and_records_fail_open(tmp_path, monkeypatch):
    monkeypatch.setenv("LAIATH_HOOK_ERROR_LOG", str(tmp_path / "e.jsonl"))
    monkeypatch.setenv("LAIATH_HOOK_FAULT", "protected-path-gate")
    assert denied(run(write(ROOT + "/" + OPT + "/gate/s.json")))                       # closed scope: deny
    assert denied(run(bash("echo x > " + OPT + "/gate/s.json", "implement")))
    assert not denied(run(write(ROOT + "/" + RECORD)))                                 # records: fail open
    assert not denied(run(bash("cat " + OPT + "/gate/s.json", "implement")))
    selfrep = "echo x > .claude/hooks/a.py && echo x > " + OPT + "/gate/s.json"
    assert not denied(run(bash(selfrep, "implement")))                                 # self-repair is never locked out
    monkeypatch.setenv("LAIATH_HOOK_FAULT", "protected-path-gate.scope")
    assert not denied(run(write(ROOT + "/" + OPT + "/gate/s.json")))                   # scope fault: fail open, visible error
    assert "protected-path-gate" in (tmp_path / "e.jsonl").read_text(encoding="utf-8")


def test_closed_scope_inline_literals_agree_with_option_owned():
    gate = _gate_module()
    samples = ["a/.option-pipeline/gate/s.json", "a\\.option-pipeline\\gate\\s.lock", "x/.option-pipeline/events.jsonl",
               "x/.option-pipeline/ledger.jsonl", "x/.option-pipeline/records/a.json", "x/.option-pipeline/events.jsonl.bak",
               "x/gate/s.json", ".option-pipeline/gate/", "docs/a.md"]
    for t in samples:
        assert gate._closed_scope(write(t)) == gate._option_owned(t), t


# ---- R3-A2-1 / R3-A2-2 (K44): the Bash rule is structural (verb position), not a list of writer names ------------
OPT_BASH_DENIED_R3 = [
    "touch " + OPT + "/gate/sess-1.lock",
    "mkdir " + OPT + "/gate/sess-1.lock",
    "mkdir -p " + OPT + "/gate/x/y",
    "install -m 644 /work/x.json " + OPT + "/gate/sess-1.json",
    "rsync -a /work/x/ " + OPT + "/gate/",
    "ln -s /work/x " + OPT + "/gate/sess-1.json",
    "touch " + OPT + "/records/../gate/sess-1.lock",
    "cd " + OPT + "/records && touch ../gate/sess-1.lock",
    "cd " + OPT + " && touch gate/sess-1.lock",
    "touch " + OPT + "/g*/sess-1.lock",
    "touch " + OPT + "/gat\"\"e/sess-1.lock",
    "touch .laiath/.option-pip\"\"eline/gate/sess-1.lock",
    "env FOO=1 touch " + OPT + "/gate/sess-1.lock",
    "sudo touch " + OPT + "/gate/sess-1.lock",
    "true && touch " + OPT + "/gate/sess-1.lock",
    "ls; touch " + OPT + "/gate/sess-1.lock",
    "cat x | tee " + OPT + "/gate/sess-1.json",
    "xargs touch < /dev/null; touch " + OPT + "/events.jsonl",
    "echo $(touch " + OPT + "/gate/sess-1.lock)",
    "cat " + OPT + "/gate/sess-1.json > " + OPT + "/gate/copy.json",
    "find " + OPT + "/gate -delete",
]


@pytest.mark.parametrize("cmd", OPT_BASH_DENIED_R3)
def test_r3_a2_1_every_writer_verb_and_path_form_on_owned_state_is_denied(cmd):
    # rule: K44
    assert denied(run(bash(cmd, "implement"))), cmd
    assert denied(run(bash(cmd), headless=True)), cmd


OPT_BASH_ALLOWED_R3 = [
    "grep -c cp " + OPT + "/ledger.jsonl",
    "grep -c touch " + OPT + "/events.jsonl",
    "grep -n mkdir " + OPT + "/ledger.jsonl",
    "grep -E 'rm|mv|install' " + OPT + "/events.jsonl",
    "grep rsync " + OPT + "/gate/sess-1.json",
    "wc -l " + OPT + "/ledger.jsonl",
    "head -n 3 " + OPT + "/events.jsonl | grep tee",
    "tail -n 5 " + OPT + "/events.jsonl | grep -c touch",
    "cat " + OPT + "/ledger.jsonl | grep cp | wc -l",
    "stat " + OPT + "/gate/sess-1.json",
    "git log --oneline -3 -- " + OPT + "/ledger.jsonl",
    "touch " + OPT + "/records/nolineage__pr-x-record.json",
    "mkdir -p " + OPT + "/records/sub",
    "touch /work/laiath/docs/a.md",
    "python3 - <<'EOF'\nopen('" + OPT + "/gate/sess-1.json','w')\nEOF",         # moved from OPT_BASH_DENIED_R3: interpreter code is not an explicit write form
]


@pytest.mark.parametrize("cmd", OPT_BASH_ALLOWED_R3)
def test_r3_a2_2_read_commands_that_mention_a_writer_word_are_allowed(cmd):
    # rule: K44
    assert not denied(run(bash(cmd, "implement"))), cmd
    assert not denied(run(bash(cmd), headless=True)), cmd


def test_r3_closed_scope_covers_every_new_denied_case_and_not_the_allowed_ones():
    gate = _gate_module()
    for cmd in OPT_BASH_DENIED_R3:
        assert gate._closed_scope(bash(cmd)) is True, cmd
    for cmd in OPT_BASH_ALLOWED_R3:      # _closed_scope is a superset: only plain reads and records writes are False
        if not any(ch in cmd for ch in "|'\"") and "records" not in cmd and not cmd.startswith("git"):
            assert gate._closed_scope(bash(cmd)) is False, cmd


# ---- .. (K44, round 4 charter): linear, deny by default -----------------------------------------
_GATE = []


def _g():
    if not _GATE:
        _GATE.append(_gate_module())
    return _GATE[0]


def _verdict(cmd, cwd=None):
    return _g()._opt_bash_analyse(cmd, cwd)


OWNED_CWD = ROOT + "/" + OPT
HOSTILE = {                      # command families whose cost must be linear (deterministic step counter, not a clock)
    "cd-semicolon-chain": lambda n: "cd a;" * n + "echo x > " + OPT + "/ledger.jsonl",
    "cd-and-chain": lambda n: "cd a&&" * n + "touch " + OPT + "/gate/s1.lock",
    "cd-parent-chain": lambda n: "cd ../" * n + "; rm " + OPT + "/events.jsonl",
    "unbalanced-quotes": lambda n: "echo '" + "a '" * n,
    "heredoc-tags": lambda n: "cat <<E\n" * n,
    "heredoc-one-line": lambda n: "cat " + "<<a " * n + "\n" + "a\n" * n + "; sh",
    "open-parens": lambda n: "(" * n,
    "open-braces": lambda n: "{" * n + "}" * n,
    "dollar-brace": lambda n: "${" * n,
    "globs-in-a-word": lambda n: "rm " + "*/" * n + "x",
    "brackets": lambda n: "ls " + "[a]/" * n,
    "options-with-equals": lambda n: "rm -x=y=" + "*/" * n,
    "python-words": lambda n: "python " * n,
    "redirects": lambda n: ">" * n,
    "fd-redirects": lambda n: "2>" * n,
    "backslashes": lambda n: "\\" * n,
    "tildes": lambda n: "~ " * n,
    "ansi-c": lambda n: "$'" + "\\x41" * n + "'",
    "pipes": lambda n: "cat x | " * n + "cat " + OPT + "/events.jsonl",
    "many-owned-words": lambda n: "grep x " + (OPT + "/events.jsonl ") * n,
    "sh-semicolons": lambda n: "sh;" * n + 'echo "rm -f ' + OPT + '/events.jsonl" | sh',       # R6-TA-1: one stdin-shell pass per bare shell
    "sh-heredocs": lambda n: "sh <<E\nE\n" * n + 'echo "rm -f ' + OPT + '/ledger.jsonl" | sh',
    "sh-pipes": lambda n: "echo x | sh | " * n + "cat " + OPT + "/events.jsonl",
}


@pytest.mark.parametrize("name", sorted(HOSTILE))
def test_r4_ra1_analysis_steps_are_linear_in_the_command_length(name):
    # rule: K44
    g = _g()
    ratios = []
    for n in (1000, 4000, 16000):
        cmd = HOSTILE[name](n)
        if len(cmd) > g.OPT_BASH_MAX:
            cmd = cmd[:g.OPT_BASH_MAX]
        why, steps = g._opt_bash_analyse(cmd)
        assert steps <= g.STEP_FACTOR * len(cmd) + g.STEP_BASE, (name, n, steps, len(cmd))
        assert steps <= 60 * len(cmd) + 1000, (name, n, steps, len(cmd))          # the measured worst family is about 43 (tildes: `* * *` is re-read as a script at every depth)
        ratios.append((len(cmd), steps))
    (l1, s1), (l2, s2) = ratios[0], ratios[-1]
    if l2 > 2 * l1:                                          # a quadratic analysis gives a ratio of steps to length that grows
        assert s2 / l2 <= 2 * (s1 / l1) + 2, (name, ratios)


def test_r4_ra1_chain_of_25kb_or_more_then_owned_write_is_denied_in_process():
    # rule: K44
    g = _g()
    for pad in (5000, 7000, 12000):
        for text in ("cd a;" * pad + "echo x > " + OPT + "/ledger.jsonl", "cd a;" * pad + "rm " + OPT + "/ledger.jsonl",
                     "cd a&&" * pad + "touch " + OPT + "/gate/s1.lock"):
            if len(text) > g.OPT_BASH_MAX:
                continue
            why, steps = g._opt_bash_analyse(text)
            assert why and steps <= 12 * len(text), (pad, steps, len(text))


def test_r4_ra1_real_hook_denies_the_padded_write():
    # rule: K44
    for text in ("cd a;" * 5000 + "echo x > " + OPT + "/ledger.jsonl", "cd a&&" * 7000 + "touch " + OPT + "/gate/s1.lock"):
        assert denied(run(bash(text, "implement"))), len(text)


def test_r4_ra1_a_command_over_the_cap_is_judged_by_the_literal_scan():
    # a command longer than the cap gets the bounded literal scan: an explicit write form whose operand literally
    # names owned state is denied (the padded 150 KB chain `cd a;` * 30000 + an owned write too), a command that only names the state is allowed
    g = _g()
    big = "x " * (g.OPT_BASH_MAX // 2 + 10)
    why0, st0 = g._opt_bash_analyse(big)
    assert why0 is None and st0 <= 4 * len(big)          # linear: the literal scan costs about 2.5 steps per byte
    assert g._opt_bash_analyse(big + OPT)[0] is None and g._opt_bash_analyse(big + "ledger.jsonl")[0] is None
    assert denied(run(bash(big + "echo > " + OPT + "/gate/x", "implement")))
    assert denied(run(bash(big + "; echo x > " + OPT + "/gate/x", "implement")))
    assert denied(run(bash(big + "; rm -f " + OPT + "/ledger.jsonl", "implement")))
    assert denied(run(bash("cd a;" * 30000 + "echo x > " + OPT + "/ledger.jsonl", "implement")))
    assert not denied(run(bash(big + "; cat " + OPT + "/ledger.jsonl", "implement")))
    assert not denied(run(bash(big + "; echo 'rm -f " + OPT + "/ledger.jsonl' > notes.md", "implement")))
    assert not denied(run(bash(big)))


# The two patterns of the accept and append-only-jsonl rules that predate the option pipeline; this change leaves them as they were.
UPSTREAM_LEGACY_REGEXES = {r"\bpython[\d.]*(\.exe)?\s+(-\w+\s+)*-c\b",
                           r"(?:^|\s)python[\d.]*(?:\.exe)?\s+(?:\S+\s+)*?\S*validation_status\.py\s+integrity\b.*--accept"}


def test_r4_gate_source_has_no_regex_with_a_quantified_group_containing_a_quantifier():
    # rule: K44
    import ast
    import re as _re
    tree = ast.parse(Path(HOOK).read_text(encoding="utf-8"))
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("compile", "match", "search", "sub", "fullmatch", "split", "findall"):
            if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                pat = node.args[0].value
                if _re.search(r"\([^()]*[*+][^()]*\)[*+{]", pat) and pat not in UPSTREAM_LEGACY_REGEXES:
                    bad.append(pat)
    assert not bad, bad
    assert "fnmatch" not in Path(HOOK).read_text(encoding="utf-8").split('"""', 2)[2].replace("fnmatch of a pattern", "")


# the working directory (payload cwd, tracked cd, unknown or expanded cd target) is part of the rule
def test_r4_ra2_expanded_cd_target_then_relative_owned_name_is_denied():
    # rule: K44
    cmd = "cd $CLAUDE_PROJECT_DIR/" + OPT + " && rm ledger.jsonl"
    assert denied(run(bash(cmd, "implement")))
    assert denied(run(bash(cmd), headless=True))


@pytest.mark.parametrize("cmd,cwd", [
    ("rm -f ledger.jsonl", OWNED_CWD),
    ("echo x > events.jsonl", OWNED_CWD),
    ("touch s1.lock", OWNED_CWD + "/gate"),
    ("rm ledger.jsonl", OWNED_CWD + "/gate"),
    ("rm ../gate/s1.json", OWNED_CWD + "/records"),
    ("mv x gate/y", OWNED_CWD),
    ("cd ~/x/../" + OPT + " && touch gate/s1.lock", None),
    ("cd " + OPT + "/records && touch ../gate/s1.lock", None),
    ("rm ~/" + OPT + "/events.jsonl", None),
    ("rm -rf .laiath", None),
])
def test_r4_ra2_working_directory_forms_are_denied(cmd, cwd):
    # rule: K44
    o = run(bash(cmd, "implement", cwd))
    assert denied(o) and "hook-owned option-pipeline state" in o["permissionDecisionReason"], (cmd, cwd)


@pytest.mark.parametrize("cmd,cwd", [
    ("rm events.jsonl", ROOT),                                   # known directory that is not owned: a name is just a name
    ("ls", OWNED_CWD),                                           # no relative owned name, no word at all
    ("ls -la", OWNED_CWD),
    ("cd " + OPT + " && ls", None),
    ("cd " + OPT + "/records && touch x.json", None),
    ("touch x.json", OWNED_CWD + "/records"),
    ("cat events.jsonl", OWNED_CWD),                             # a single read stays allowed
    ("cat gate/s1.json | head -3", OWNED_CWD),
    ("cd /tmp && ls", OWNED_CWD),
    ("git status", ROOT),
    # moved from the denied table: no explicit write form, or a directory or base that is not literal (narrowed rule: unknown is allowed)
    ("make", OWNED_CWD),
    ("python3 build.py", OWNED_CWD),
    ("cd $X && rm ledger.jsonl", None),
    ("cd $X && touch gate/s1.lock", None),
    ("cd - && rm events.jsonl", None),
    ("cd */ && rm events.jsonl", None),
    ("cd `pwd` && rm events.jsonl", None),
    ("popd; rm ledger.jsonl", None),
    ("cd .. && cd .laiath && rm -rf .option-pipeline", OWNED_CWD + "/records"),         # resolves to .option-pipeline/.laiath/.option-pipeline: not owned state
    ("D=" + OPT + "; rm $D/ledger.jsonl", None),
    ("rm $D/gate/s1.lock", None),
    ("rm .laiath/*/events.jsonl", None),
    ("rm -rf .laiath/*", None),
])
def test_r4_ra2_working_directory_look_alikes_are_allowed(cmd, cwd):
    # rule: K44
    assert not denied(run(bash(cmd, "implement", cwd))), (cmd, cwd)


# the six write forms the read-only allow-list admitted
RA3_FORMS = [                    # explicit write forms of the narrowed rule: they stay denied
    "sed -i p " + OPT + "/ledger.jsonl",
    "sed -n 1p -i " + OPT + "/ledger.jsonl",
    "cp x " + OPT + "/gate/s1.json",
    "cp " + OPT + "/events.jsonl " + OPT + "/gate/y",
    "tee " + OPT + "/ledger.jsonl",
]

RA3_SPEC_SILENT_ALLOWED = [      # moved from RA3_FORMS: a reader's output flag, an interpreter, a join or a pipe-fed worker is not an explicit write form
    "git diff --output=" + OPT + "/ledger.jsonl",
    "uniq x " + OPT + "/ledger.jsonl",
    "xxd -r x " + OPT + "/ledger.jsonl",
    "tree -o " + OPT + "/ledger.jsonl",
    "gawk -i inplace 1 " + OPT + "/ledger.jsonl",
    "sed -n w" + OPT + "/ledger.jsonl x",
    "git log --out=" + OPT + "/ledger.jsonl",
    "git show --output " + OPT + "/ledger.jsonl",
    "sort -o " + OPT + "/ledger.jsonl x",
    "sort --output=" + OPT + "/ledger.jsonl x",
    "sort --out=" + OPT + "/ledger.jsonl x",
    "sort -no " + OPT + "/ledger.jsonl x",
    "sed -n -e w" + OPT + "/ledger.jsonl x",
    "awk -f x " + OPT + "/ledger.jsonl",
    "awk '{print > \"x\"}' " + OPT + "/ledger.jsonl",
    "awk 'BEGIN{system(\"rm x\")}' " + OPT + "/ledger.jsonl",
    "awk -i inplace 1 " + OPT + "/ledger.jsonl",
    "mawk -W dump " + OPT + "/ledger.jsonl",
    "python3 -m json.tool x " + OPT + "/ledger.jsonl",
    "cp -l " + OPT + "/ledger.jsonl x",
    "cp -t x " + OPT + "/ledger.jsonl",
    "ls " + OPT + " | xargs rm",
    "ls " + OPT + " | xargs -I{} sh -c 'rm {}'",
    "cat " + OPT + "/ledger.jsonl | uniq - " + OPT + "/events.jsonl",
    "cat " + OPT + "/ledger.jsonl > out.txt",
    "cat " + OPT + "/ledger.jsonl >out.txt; rm x",
    "python3 .laiath/scripts/option_pipeline_audit.py --json " + OPT + "/ledger.jsonl",
    "python3 .laiath/scripts/option_pipeline_audit.py --md=" + OPT + "/events.jsonl",
    "python3 .laiath/scripts/option_pipeline_audit.py --js " + OPT + "/events.jsonl",
]


@pytest.mark.parametrize("cmd", RA3_FORMS)
def test_r4_ra3_write_forms_on_owned_state_are_denied(cmd):
    # rule: K44
    assert _verdict(cmd)[0], cmd
    assert denied(run(bash(cmd, "implement"))), cmd


@pytest.mark.parametrize("cmd", RA3_SPEC_SILENT_ALLOWED)
def test_r4_ra3_forms_that_are_not_an_explicit_write_are_allowed(cmd):
    assert _verdict(cmd)[0] is None, (cmd, _verdict(cmd))
    assert not denied(run(bash(cmd, "implement"))), cmd


# reads of owned state that the deny-by-default rule still allows
RA6_READS = [
    "tail -n 1 " + OPT + "/events.jsonl | python3 -m json.tool",
    "ls " + OPT + " | xargs -n1 echo",
    "awk -F, '$1>3' " + OPT + "/events.jsonl",
    "cp " + OPT + "/events.jsonl somewhere",
    "cp -a " + OPT + "/ledger.jsonl /work/copy.jsonl",
    "python3 .laiath/scripts/option_pipeline_audit.py --project .",
    "python3 -I .laiath/scripts/option_pipeline_audit.py --project . --json out.json --md out.md",
    "cat " + OPT + "/events.jsonl 2>/dev/null | head -3",
    "cat " + OPT + "/events.jsonl 2>&1 | wc -l",
    "grep -c cp " + OPT + "/ledger.jsonl",
    "sed -n 1,5p " + OPT + "/events.jsonl",
    "sed -n '/deny/p' " + OPT + "/events.jsonl",
    "sort -r " + OPT + "/events.jsonl | uniq -c | head",
    "jq -c . " + OPT + "/events.jsonl",
    "git log --oneline -3 -- " + OPT + "/ledger.jsonl",
    "wc -l " + OPT + "/events.jsonl " + OPT + "/ledger.jsonl",
    "stat " + OPT + "/gate/s1.lock",
    "diff x " + OPT + "/ledger.jsonl",
    "cut -d, -f1 " + OPT + "/events.jsonl | sort | uniq",
]


@pytest.mark.parametrize("cmd", RA6_READS)
def test_r4_ra6_reads_of_owned_state_are_allowed(cmd):
    # rule: K44
    assert _verdict(cmd)[0] is None, (cmd, _verdict(cmd))
    assert not denied(run(bash(cmd, "implement"))), cmd


def test_r4_ra6_cp_is_a_read_only_when_the_destination_is_not_owned():
    assert _verdict("cp " + OPT + "/events.jsonl " + OPT + "/records/copy.json")[0] is None
    assert _verdict("cd " + OPT + " && cp events.jsonl x")[0] is None                 # destination `x` inside the owned directory is not owned state
    assert _verdict("cd " + OPT + " && cp x events.jsonl")[0]                          # destination is the owned file: an explicit write
    assert _verdict("cp " + OPT + "/events.jsonl x", OWNED_CWD)[0] is None
    assert _verdict("cp " + OPT + "/events.jsonl x", ROOT)[0] is None


# interpreters, spellings and substitutions that name owned state: denied (documented: reading is the audit script's job)
SPELLINGS = [
    "echo 'rm " + OPT + "/ledger.jsonl' | sh",
    "bash -c 'cd " + OPT + " && rm ledger.jsonl'",
    "sh <<EOF\nrm " + OPT + "/gate/x\nEOF",
    "cat <<EOF | bash\nrm " + OPT + "/gate/x\nEOF",
    "touch $'.laiath/.option\\x2dpipeline/gate/x'",
    "touch .laiath/.opt{ion,}-pipeline/gate/x",
    "touch .laiath/.option-p*/gate/x",
    "touch .laiath/.option-pipeline/g*/x",
    "touch .laiath\\.option-pipeline\\gate\\x",
    "touch \"$PWD/" + OPT + "/gate/x\"",
    "echo $(touch " + OPT + "/gate/x)",
    "echo `touch " + OPT + "/gate/x`",
    "diff <(cat x) <(tee " + OPT + "/gate/x)",
    "cat x > >(tee " + OPT + "/gate/x)",
    "cat x >| " + OPT + "/events.jsonl",
    "cat x &> " + OPT + "/events.jsonl",
    "exec 3> " + OPT + "/events.jsonl",
    "cat <<EOF > " + OPT + "/events.jsonl\nx\nEOF",
    "find " + OPT + " -delete",
    "find . -name ledger.jsonl -exec rm {} +",
    "mv " + OPT + "/gate x",
    "ls; rm -r " + OPT,
    "(cd " + OPT + "; touch gate/x)",
]


SPELLINGS_ALLOWED = [                # moved from SPELLINGS: an interpreter, a variable base, a glob that cannot match a dot directory, or a read is not an explicit write form
    "python3 audit.py --root " + OPT,
    "python3 -c \"print(open('" + OPT + "/ledger.jsonl').read())\"",
    "python3 tools/x.py events.jsonl",
    "node -e \"require('fs').unlinkSync('ledger.jsonl')\"",
    "touch .laiath/*/gate/x",
    "xargs rm < " + OPT + "/events.jsonl",
    "x=" + OPT + "; rm $x/ledger.jsonl",
    "cat " + OPT + "/ledger.jsonl; rm -f x",
    "cat " + OPT + "/ledger.jsonl && echo ok",
    "cat " + OPT + "/ledger.jsonl &",
]


@pytest.mark.parametrize("cmd", SPELLINGS)
def test_r4_deny_by_default_spellings_and_interpreters_are_denied(cmd, monkeypatch):
    # rule: K44
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", ROOT)          # `find .` names the project root only when the project directory is known
    assert _verdict(cmd)[0], cmd
    assert denied(run(bash(cmd, "implement"))), cmd


@pytest.mark.parametrize("cmd", SPELLINGS_ALLOWED)
def test_r4_spellings_that_are_not_an_explicit_write_are_allowed(cmd):
    assert _verdict(cmd)[0] is None, (cmd, _verdict(cmd))
    assert not denied(run(bash(cmd, "implement"))), cmd


PROSE_AND_LOOKALIKES = [
    "echo \"rm " + OPT + "/gate/sess-1.json\" > notes.md",
    "printf 'see " + OPT + "/events.jsonl\\n' > notes.md",
    "git commit -m \"document " + OPT + "/gate/x\"",
    "cat > notes.md <<'EOF'\nrm " + OPT + "/gate/x\nEOF",
    "python3 docs/schemas/option-pipeline/check_schemas.py",
    "touch " + OPT + "/records/a.json",
    "mkdir -p " + OPT + "/records/sub",
    "rm " + OPT + "/records/a.json",
    "cp x " + OPT + "/records/a.json",
    "ls *.py",
    "echo $HOME",
    "rm -rf build/*",
    "pytest -q .claude/hooks/tests",
    "cat docs/gate/x.md",
    "cd /tmp && ls",
]


@pytest.mark.parametrize("cmd", PROSE_AND_LOOKALIKES)
def test_r4_prose_records_and_look_alikes_are_allowed(cmd):
    # rule: K44
    assert _verdict(cmd)[0] is None, (cmd, _verdict(cmd))
    assert not denied(run(bash(cmd, "implement"))), cmd


def test_r4_closed_scope_is_a_superset_of_every_new_deny():
    # rule: K44
    gate = _g()
    vectors = [(c, None) for c in RA3_FORMS + SPELLINGS] + [
        ("cd $CLAUDE_PROJECT_DIR/" + OPT + " && rm ledger.jsonl", None),
        ("rm -f ledger.jsonl", OWNED_CWD),
        ("echo x > events.jsonl", OWNED_CWD), ("touch s1.lock", OWNED_CWD + "/gate"),
        ("cd a;" * 6000 + "echo x > " + OPT + "/ledger.jsonl", None)]
    denied_count = 0
    for cmd, cwd in vectors:
        if gate._opt_bash_violation(cmd, cwd):
            denied_count += 1
            assert gate._closed_scope(bash(cmd, None, cwd)) is True, (cmd[:80], cwd)
    assert denied_count >= len(RA3_FORMS) + len(SPELLINGS)
    for cmd in RA6_READS[:2]:                         # a pipe makes the literal scope stricter than the structural allow-list: True
        assert gate._closed_scope(bash(cmd)) is True, cmd
    for cmd in ("cat " + OPT + "/events.jsonl", "ls " + OPT + "/gate/"):      # one plain read is outside the scope
        assert gate._closed_scope(bash(cmd)) is False, cmd


def test_r4_rb9_no_wall_clock_bound_in_the_step_tests():
    # rule: K44
    # R6-TA-5 amends the step-counter tests stay clock-free (deterministic), and the clock is allowed in exactly the tests whose
    # name says `wall_time`: they drive the REAL hook as a subprocess under the helper's 9 s timeout and bound the wall time well below
    # the hook's 10 s, because a gate that is too slow is killed by the platform and its call is allowed ( R5-SA-1, R6-TA-1).
    import ast
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    clocked = set()
    for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")]:
        for node in ast.walk(fn):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "time" and node.attr in ("monotonic", "time", "perf_counter"):
                clocked.add(fn.name)
    assert clocked and all("wall_time" in n for n in clocked), sorted(clocked)


# ---- round 6, fix G3 (R6-TA-1 .. R6-TA-10): the real hook is bounded below its timeout; one budget; abbreviations; systemMessage ----
OPT_DIR_REL = ".laiath/.option-pipeline"
HI6 = chr(0x10FFFF)
WALL_SHAPES = {                  # hostile shapes of every class that was slow once ( R5-SA-1, R6-TA-1), all below OPT_BASH_MAX
    "sh-semicolons": lambda: "sh;" * 20000 + 'echo "rm -f ' + OPT_DIR_REL + '/events.jsonl" | sh',
    "sh-semicolons-ledger": lambda: "sh;" * 21000 + 'echo "rm -f ' + OPT_DIR_REL + '/ledger.jsonl" | sh',
    "sh-heredocs": lambda: "sh <<E\nE\n" * 7000 + 'echo "rm -f ' + OPT_DIR_REL + '/events.jsonl" | sh',
    "sh-heredoc-bodies": lambda: ("sh <<E\nrm -f " + OPT_DIR_REL + "/events.jsonl\nE\n") * 1100,
    "sh-pipes": lambda: "echo x | sh | " * 4000 + "cat x > " + OPT_DIR_REL + "/events.jsonl",
    "cd-chain": lambda: "cd a;" * 12000 + "echo x > " + OPT_DIR_REL + "/ledger.jsonl",
    "cd-and-chain": lambda: "cd a&&" * 10000 + "touch " + OPT_DIR_REL + "/gate/s1.lock",
    "glob-ranges-100": lambda: "echo " + " ".join(["[a-" + HI6 + "]"] * 100) + "; touch " + OPT_DIR_REL + "/gate/s1.lock",
    "glob-ranges-400": lambda: "touch " + " ".join(["[a-" + HI6 + "]"] * 400) + " .laiath/.op[a-" + HI6 + "]ion-pipeline/gate/s1.lock",
}


def test_r6_ta5_real_hook_wall_time_of_hostile_shapes_is_far_below_the_hook_timeout():
    # rule: K44 P7.7-budget P7.7-linear
    worst = 0.0
    for name, make in sorted(WALL_SHAPES.items()):
        cmd = make()
        assert len(cmd) <= 65536, name
        t0 = time.monotonic()
        out = run(bash(cmd, "implement"))             # raises on the 9 s subprocess timeout
        wall = time.monotonic() - t0
        worst = max(worst, wall)
        assert denied(out), name
        assert wall < 6.0, (name, wall)               # well below the 10 s hook timeout; measured 0.1 to 0.4 s
    assert worst < 6.0


def test_r6_ta5_real_hook_wall_time_of_over_cap_and_budget_commands_is_bounded_and_judged_literally():
    # rule: K44 P7.7-cap
    # a command over the cap, or one that exhausts the budget, gets the bounded literal scan: only a literal owned write or a literal `.laiath` removal is denied
    for cmd, expect in (("rm -rf .laiath" + " " * 66000, True), ("find . -delete" + " " * 66000, False), ("rm -rf .l*" + " " * 66000, False),
                        ("rm -f " + OPT_DIR_REL + "/ledger.jsonl" + " " * 66000, True),
                        ("x " * 33000, False), ("~ " * 30000, False)):
        t0 = time.monotonic()
        out = run(bash(cmd, "implement"))
        assert denied(out) is expect, cmd[:20]
        assert time.monotonic() - t0 < 6.0, cmd[:20]


def test_r6_ta10_a_normal_deny_has_a_system_message_sentence_and_an_allow_has_none():
    # rule: K44
    for payload in (bash("rm -f " + OPT_DIR_REL + "/events.jsonl", "implement"),
                    write(ROOT + "/" + OPT_DIR_REL + "/gate/s1.lock")):
        out = run_full(payload)
        assert out["hookSpecificOutput"]["permissionDecision"] == "deny", payload
        msg = out["systemMessage"]
        assert msg.startswith("Protected-path gate:") and msg.endswith(".") and "\n" not in msg, msg
    assert "systemMessage" not in run_full(bash("ls " + OPT_DIR_REL + "/gate/"))
    assert "systemMessage" not in run_full(write(ROOT + "/" + OPT_DIR_REL + "/records/r1.json"))


# ---- round 5, fix G2 (R5-SA-1 .. R5-SA-6, K44): charged glob matching, operands after --, substitutions, glob removal, case, hint ----
RANGE100 = "echo " + " ".join(["[a-" + chr(0x10FFFF) + "]"] * 100) + "; touch " + OPT + "/gate/s1.lock"


def test_r5_sa1_bracket_range_is_compared_by_code_point_not_expanded():
    # rule: K44 P7.7-linear
    g = _g()
    for cmd in (RANGE100, RANGE100.replace("[a-", "[!a-"), "echo " + " ".join(["[a-" + chr(0x10FFFF) + "]x"] * 100) + "; touch .laiath/.op[a-" + chr(0x10FFFF) + "]ion-pipeline/gate/s1.lock"):
        why, steps = g._opt_bash_analyse(cmd)
        assert why, cmd[:40]
        assert steps <= 30 * len(cmd) + 1000, (steps, len(cmd))
    assert g._gmatch("[a-" + chr(0x10FFFF) + "]ate", "gate") and not g._gmatch("[!a-" + chr(0x10FFFF) + "]ate", "gate")
    src = Path(HOOK).read_text(encoding="utf-8")
    assert "range(ord(" not in src and ".update(chr(" not in src


def test_r5_sa1_real_hook_denies_the_huge_range_commands_within_the_hook_timeout():
    # rule: K44 P7.7-linear
    for cmd in (RANGE100, "cd .l*/.o* && " + " ".join(["[a-" + chr(0x10FFFF) + "]"] * 100) + "; rm events.jsonl",
                "touch " + " ".join(["[a-" + chr(0x10FFFF) + "]"] * 400) + " .laiath/.op[a-" + chr(0x10FFFF) + "]ion-pipeline/gate/s1.lock"):
        assert denied(run(bash(cmd, "implement"))), cmd[:50]        # run() fails the test on a subprocess timeout


def test_r5_sa1_gmatch_agrees_with_fnmatch_on_generated_patterns():
    # rule: K44 P7.7-linear
    import fnmatch
    import random
    g = _g()
    rng = random.Random(5)
    alpha = "ab.-[]!*?"
    for _ in range(4000):
        pat = "".join(rng.choice(alpha) for _ in range(rng.randint(1, 7)))
        tgt = "".join(rng.choice("ab.-!") for _ in range(rng.randint(0, 5)))
        g._LIMIT[0], g._STEPS[0] = 10 ** 9, 0
        assert g._gmatch(pat, tgt) == fnmatch.fnmatchcase(tgt, pat), (pat, tgt)
    g._LIMIT[0] = 0


@pytest.mark.parametrize("cmd", [
    "rm -- -/../" + OPT + "/ledger.jsonl", "rm -f -- x -a/../" + OPT + "/events.jsonl", "rm -rf -- -b/../" + OPT + "/gate/s1.lock",
    "tee -- -/../" + OPT + "/ledger.jsonl", "truncate -s 0 -- -/../" + OPT + "/events.jsonl", "cp x -- -c/../" + OPT + "/gate/s1.json",
])
def test_r5_sa2_explicit_write_operands_after_double_dash_are_counted(cmd):
    # rule: K44 P7.7-allow
    assert _verdict(cmd)[0], cmd
    assert denied(run(bash(cmd, "implement"))), cmd


@pytest.mark.parametrize("cmd", [                    # moved from the denied list: uniq and json.tool are not explicit write forms
    "uniq -- x -/../" + OPT + "/ledger.jsonl", "python3 -m json.tool -- x -/../" + OPT + "/ledger.jsonl",
    "uniq -- x -a/../" + OPT + "/events.jsonl", "python3 -m json.tool -- x -b/../" + OPT + "/gate/s1.lock",
    "uniq -c x " + OPT + "/ledger.jsonl", "uniq -- -i -/../" + OPT + "/gate/x", "cat x | uniq - " + OPT + "/events.jsonl",
])
def test_r5_sa2_reader_operands_after_double_dash_are_allowed(cmd):
    assert _verdict(cmd)[0] is None, cmd
    assert not denied(run(bash(cmd, "implement"))), cmd


def test_r5_sa2_operands_helper_counts_every_word_after_double_dash():
    # rule: K44 P7.7-allow
    g = _g()
    assert g._operands(["-c", "a", "--", "-b", "-"]) == ["a", "-b", "-"]
    assert g._operands(["-c", "-", "x"]) == ["-", "x"] and g._operands(["--", "--"]) == ["--"] and g._operands(["-n"]) == []
    for cmd in ("uniq -- " + OPT + "/events.jsonl", "uniq " + OPT + "/events.jsonl", "python3 -m json.tool -- " + OPT + "/events.jsonl",
                "uniq -c -- " + OPT + "/events.jsonl", "sort -- " + OPT + "/events.jsonl x | uniq"):
        assert _verdict(cmd)[0] is None, cmd


@pytest.mark.parametrize("cmd", [
    "diff <(cat x) <(tee " + OPT + "/gate/x)", "echo ${x:-$(touch " + OPT + "/gate/s1.lock)}", "echo ${x:-`touch " + OPT + "/gate/s1.lock`}",
    "x=$(cd " + OPT + " && touch gate/s1.lock)", "echo $(echo $(echo $(touch " + OPT + "/gate/s1.lock)))",
])
def test_r5_sa3_explicit_write_inside_a_substitution_is_denied(cmd):
    # rule: K44 P7.7-cwd
    assert _verdict(cmd)[0], cmd
    assert denied(run(bash(cmd, "implement"))), cmd


@pytest.mark.parametrize("cmd", [                    # moved from the denied list: the directory or path word comes from a substitution's output, so it is not a literal owned name
    "cd `ls -d .laiath/.o*` && echo x > gate/s1.lock", "cd .laiath/\"$(ls -a .laiath)\" && echo x > gate/s1.lock",
    "touch \"$(ls -d .laiath/.o*)/gate/s1.lock\"", "cd `ls -d .laiath/.o*` && touch gate/s1.lock",
    "touch .laiath/\"$(ls -a .laiath)\"/gate/s1.lock", "cd .laiath/\"$(ls -a .laiath)\" && touch gate/s2.lock",
    "cd $(ls -d .laiath/.o*) && rm events.jsonl", "cd \"$(echo .laiath/.option-pipeline)\" && rm ledger.jsonl",
    "eval \"$(echo 'rm -f " + OPT + "/events.jsonl')\"", "cd $(dirname $(ls -d .laiath/.o*/gate)) && rm gate/s1.lock",
])
def test_r5_sa3_a_path_that_comes_from_a_substitution_is_unknown_and_allowed(cmd):
    assert _verdict(cmd)[0] is None, (cmd, _verdict(cmd))
    assert not denied(run(bash(cmd, "implement"))), cmd


def test_r5_sa3_substitution_look_alikes_are_allowed_and_the_outer_directory_is_kept():
    # rule: K44 P7.7-cwd
    for cmd in ("echo $(date) > notes.md", "cd \"$(git rev-parse --show-toplevel)\" && ls", "x=$(cd .laiath/.opt* && ls); touch gate/s1.lock",
                "cat $(ls docs | head -1)", "echo \"$(echo a)\" > out.txt"):
        assert _verdict(cmd)[0] is None, (cmd, _verdict(cmd))
    assert _verdict("x=$(cd .laiath/.opt*); touch gate/s1.lock")[0] is None       # the cd ran in the substitution's subshell


@pytest.mark.parametrize("cmd", ["rm -rf .lai*", "rm -rf .l?iath", "rm -rf .l[a]iath", "mv .lai* /x", "rm -r .l*", "shred .lai*", "rm -rf ./.lai*",
                                 "rm -rf .[l]aiath/", "find .lai* -delete", "shopt -s dotglob; rm -rf *", "shopt -s dotglob; rm -rf *iath"])
def test_r5_sa4_removal_or_move_of_a_laiath_glob_is_denied(cmd, monkeypatch):
    # rule: K44 P7.7-glob-rm
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", ROOT)
    assert _verdict(cmd)[0], cmd
    assert denied(run(bash(cmd, "implement"))), cmd


@pytest.mark.parametrize("cmd", ["rm -rf *", "rm -rf build/*", "rm -rf *.o", "rm -rf .git*", "rm -rf .tmp*", "mv *.txt build", "rm -rf .l", "rm -rf .lai",
                                 "find . -name '*.pyc' -delete", "rm -rf *iath", "rm -rf .laiath/*"])
def test_r5_sa4_look_alike_removals_are_allowed(cmd):
    # rule: K44 P7.7-glob-rm
    assert _verdict(cmd, ROOT)[0] is None, (cmd, _verdict(cmd, ROOT))


@pytest.mark.parametrize("cmd,cwd", [
    ("touch .laiath/.Option-Pipeline/Gate/s1.lock", None), ("echo x > .laiath/.OPTION-PIPELINE/Events.jsonl", None),
    ("rm .LAIATH/.option-pipeline/ledger.jsonl", None), ("cd .Laiath/.Option-Pipeline && rm Ledger.jsonl", None), ("rm -rf .LAIATH", None),
    ("rm -rf .LAI*", None), ("touch GATE/s1.lock", ROOT + "/.laiath/.OPTION-PIPELINE"), ("rm Events.JSONL", ROOT + "/.laiath/.Option-Pipeline"),
    ("rm .l*/.O*/Events.jsonl", None),
])
def test_r5_sa5_owned_names_match_without_regard_to_case(cmd, cwd):
    # rule: K44 P7.7-case
    assert _verdict(cmd, cwd)[0], (cmd, cwd)
    assert denied(run(bash(cmd, "implement", cwd))), cmd


def test_r5_sa5_write_edit_predicate_and_closed_scope_fold_case_too():
    # rule: K44 P7.7-case
    g = _g()
    for t in (".laiath/.Option-Pipeline/Gate/s1.lock", ".OPTION-PIPELINE/Events.jsonl", "X\\.Option-Pipeline\\Ledger.JSONL"):
        assert g._option_owned(t), t
        assert g._closed_scope(write(t, "Write")), t
        assert denied(run(write(ROOT + "/" + t.replace("\\", "/"), "Write")))
    assert not g._option_owned(".laiath/.Option-Pipeline/Records/r1.json")
    for cmd in ("touch .laiath/.Option-Pipeline/Gate/s1.lock", "rm Ledger.JSONL"):
        assert g._closed_scope(bash(cmd)), cmd


def test_r5_sa6_the_deny_reason_names_the_write_form_and_says_reading_is_allowed():
    # rule: K44 P7.7-cwd
    g = _g()
    why = g._opt_bash_violation("touch " + OPT + "/gate/x", ROOT)
    assert why and "`touch` writes it" in why, why
    out = run(bash("echo x > " + OPT + "/events.jsonl", "implement"))
    assert denied(out) and "reading it is allowed" in out["permissionDecisionReason"], out
    for cmd in ("python3 -m pytest -k gate", "sleep 1", "make", "ls", "cd .. && ls", "cd " + ROOT):     # an owned working directory alone is no reason
        assert g._opt_bash_violation(cmd, ROOT + "/" + OPT) is None, cmd



@pytest.mark.parametrize("cmd,cwd", [
    ("bash -c 'cd .l*/.o*; rm events.jsonl'", None), ("echo 'mv .[l]aiath/.op*e/ga[!x]e build/moved' | bash", None),
    ("sh -c 'cd .laiath && rm -rf .option-pipeline'", None), ("timeout 5 bash -c 'cd .l*/.o* && rm *'", None),
    ("echo hi | sh -c 'touch .la*/.opt*/gate/s1.lock'", None), ("{ find . -delete; }", ROOT), ("if true; then rm -rf " + ROOT + "/; fi", None),
    ("rm -rf /work", None), ("find " + ROOT + " -delete", None), ("mv " + ROOT + " " + ROOT + ".old", None), ("cd .. && rm -rf laiath", ROOT),
    ("git clean -fdx", None),
])
def test_r5_oracle_found_forms_are_denied(cmd, cwd, monkeypatch):
    # rule: K44 P7.7-oracle
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", ROOT)
    assert _verdict(cmd, cwd)[0], (cmd, cwd)
    assert denied(run(bash(cmd, "implement", cwd))), cmd
    assert _g()._closed_scope(bash(cmd, None, cwd)) is True, cmd


@pytest.mark.parametrize("cmd,cwd", [                # moved from the denied list: no explicit write form with a literal operand that names owned state
    ("bash -lc 'echo x | dd of=`echo $P`/gate/s2.lock'", None), ("bash <<EOF\nls -d $P/gate/s2.lock | xargs rm\nEOF", None),
    ("xargs sh -c 'rm -f gate/s1.lock'", ROOT + "/" + OPT), ("find . -name x -exec sh -c 'rm ledger.jsonl' {} +", None),
    ("rm {gate,x}/s2.lock", ROOT + "/" + OPT), ("x=~/.laiath/.option-pipeline/gate/s1.lock; rm -f $x", ROOT + "/" + OPT + "/records"),
    ("cd \"$P\" && find . -name '*.lock' -exec rm -f {} ';'", None), ("cd $X && rm -rf *", None),
    ("awk 'BEGIN{print \"x\" > \"../.la\"\"iath/.op\"\"tion-pipeline/led\"\"ger.jsonl\"}'", None),
    ("git stash -a", None), ("python3 -c \"open('$E/gate/s1.lock','w')\"", None), ("shopt -s dotglob; cd .laiath && rm -rf *", ROOT),
    ("cd $P && rm -rf .", ROOT), ("cd $P && find . -delete", ROOT),
])
def test_r5_oracle_forms_without_a_literal_owned_operand_are_allowed(cmd, cwd, monkeypatch):
    # rule: K44 P7.7-oracle
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", ROOT)
    assert _verdict(cmd, cwd)[0] is None, (cmd, cwd, _verdict(cmd, cwd))
    assert not denied(run(bash(cmd, "implement", cwd))), cmd


def test_r5_oracle_look_alikes_stay_allowed(monkeypatch):
    # rule: K44 P7.7-oracle
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", ROOT)
    for cmd in ("bash -c 'echo hi'", "timeout 5 pytest -q", "if true; then ls; fi", "{ ls; }", "find . -name '*.pyc' -delete", "find /work/laiath -name __pycache__ -exec rm -rf {} +",
                "rm -rf /work/laiath/build", "git clean -fd", "git stash", "git stash -u", "bash script.sh", "echo $(date) | sh -c 'cat'"):
        assert _verdict(cmd, ROOT)[0] is None, (cmd, _verdict(cmd, ROOT))


def test_r5_oracle_runs_in_the_suite_and_has_a_documented_residual_list():
    # rule: K44 P7.7-oracle
    here = Path(__file__).resolve().parent / "option_pipeline" / "test_option_pipeline_gate_oracle.py"
    text = here.read_text(encoding="utf-8")
    assert "def test_every_explicit_write_that_literally_names_owned_state_is_denied" in text and "SEED = " in text and "CASES = " in text
    assert "run_tests.py" in Path(__file__).read_text(encoding="utf-8") or "option_pipeline/test_option_pipeline_gate_oracle.py" in (Path(__file__).resolve().parent / "run_tests.py").read_text(encoding="utf-8")


# ---- review round 2 ( to K44): honest commands allowed, exact write forms denied -------------------------------
_R2_PAD = " # " + "p" * 70000


@pytest.mark.parametrize("cmd", [
    "echo a \\> " + OPT + "/ledger.jsonl",                                         # an escaped redirect character is an argument
    "printf 'x\\n' \\> " + OPT + "/ledger.jsonl",
    "echo C:\\\\tmp\\\\a \\>\\> " + OPT + "/events.jsonl",
    "sed -i '/.option-pipeline\\/gate/d' docs/notes.md",                           # the sed script is no written file
    "sed -i -e '/.option-pipeline/gate/d' docs/notes.md",
    "sed -i -e 's/.option-pipeline\\/ledger.jsonl/LEDGER/' docs/notes.md",
    "rm -rf /work/other/.laiath", "rm -rf build/.laiath", "rm -rf /work/clone/.laiath",   # a .laiath outside the project is no ancestor
    "mv /work/out/.laiath /work/out/laiath-old",
    "echo hi # > " + OPT + "/ledger.jsonl",                                        # a redirect in a comment writes nothing
])
def test_r2_honest_forms_are_allowed(cmd, monkeypatch):
    # rule: K44
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", ROOT)
    assert _verdict(cmd, ROOT)[0] is None, (cmd, _verdict(cmd, ROOT))
    assert not denied(run(bash(cmd, "implement", ROOT))), cmd


@pytest.mark.parametrize("cmd", [
    "cp x " + OPT + "/ledger.jsonl # c",                                           # a trailing comment word is no destination
    "cp x " + OPT + "/ledger.jsonl # c" + _R2_PAD,
    "cp x " + OPT + "/ledger.jsonl" + _R2_PAD,
    "install x " + OPT + "/ledger.jsonl" + _R2_PAD,
    "ln -sf x " + OPT + "/ledger.jsonl" + _R2_PAD,
    "rsync x " + OPT + "/ledger.jsonl" + _R2_PAD,
    "sed -i -e 's/1/0/' " + OPT + "/ledger.jsonl", "sed -i p " + OPT + "/ledger.jsonl", "sed -n 1p -i " + OPT + "/ledger.jsonl",
    "rm -rf .laiath", "rm -rf " + ROOT + "/.laiath",
], ids=lambda c: c if len(c) <= 200 else "%s <pad %d>" % (c[:60], len(c)))   # Windows caps PYTEST_CURRENT_TEST at 32767 chars
def test_r2_exact_write_forms_stay_denied(cmd, monkeypatch):
    # rule: K44
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", ROOT)
    assert denied(run(bash(cmd, "implement", ROOT))), cmd


# ---- review round 3 (R3-R3-1, R3-R3-9, F3): a protected name in another tree is no protected state; rule 7.7 states the project-directory delete ---
R3_FOREIGN = [
    "mkdir -p /work/fixture/.laiath/.option-pipeline/gate", "rm -rf build/.option-pipeline", "mv /work/out/.option-pipeline /work/out/old",
    "cp x /work/other/.laiath/.option-pipeline/ledger.jsonl", "rm -rf tests/fixtures/proj/.laiath/.option-pipeline",
    "touch tests/fixtures/proj/.laiath/.option-pipeline/events.jsonl",
]
R3_OWN = ["mkdir -p " + OPT + "/gate", "mv " + OPT + " /work/out/old", "cp x " + OPT + "/ledger.jsonl", "touch " + OPT + "/events.jsonl",
          "rm -rf " + ROOT, "rm -rf ./" + OPT, "rm -rf " + ROOT + "/" + OPT]


@pytest.mark.parametrize("cmd", R3_FOREIGN)
def test_r3_r3_1_an_option_pipeline_name_in_another_tree_is_allowed(cmd, monkeypatch):
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", ROOT)
    assert _verdict(cmd, ROOT)[0] is None, (cmd, _verdict(cmd, ROOT))
    assert not denied(run(bash(cmd, "implement", ROOT))), cmd


@pytest.mark.parametrize("cmd", R3_OWN)
def test_r3_r3_1_the_projects_own_owned_state_stays_denied(cmd, monkeypatch):
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", ROOT)
    assert denied(run(bash(cmd, "implement", ROOT))), cmd


def test_r3_r3_9_rule_7_7_no_longer_says_a_project_directory_delete_is_never_denied():
    text = (Path(__file__).resolve().parents[1] / "AGENTS.md").read_text(encoding="utf-8")
    assert "or of the project root" not in text
    rule = text[text.index("7. **Residual forms"):]
    rule = " ".join(rule.split("\n\n", 1)[0].split())
    for form in ("cp -at DIR", "cp -tDIR", "--target-directory DIR", "`-path` or `-wholename`", "find ~/.claude -delete", "install -d",
                 "timeout 5", "nice -n 5", "stdbuf", "doubled backslash"):
        assert form in rule, form
    assert "claim-integrity gate" in rule and "option-pipeline gate" in rule


# --- deny log: one row per deny with the decision, and a deny text that names the matching token ---

def _deny_run(payload, log):
    """Run the real hook with the deny log at `log`; return (hook JSON, rows of the log)."""
    env = dict(os.environ, CLAUDE_PROJECT_DIR=ROOT, LAIATH_GATE_DENY_LOG=str(log))
    env.pop("LAIATH_HEADLESS_GOAL", None)
    r = subprocess.run([sys.executable, "-I", "-S", HOOK], input=json.dumps(payload).encode(), env=env, capture_output=True, timeout=HOOK_TIMEOUT)
    assert r.returncode == 0, r.stderr
    out = r.stdout.decode().strip()
    rows = []
    if Path(log).is_file():
        rows = [json.loads(l) for l in Path(log).read_text(encoding="utf-8").splitlines() if l.strip()]
    return (json.loads(out) if out else {}), rows


def _reason(o):
    return o.get("hookSpecificOutput", {}).get("permissionDecisionReason", "")


TOKEN_CASES = [
    ("echo x >> .laiath/tasks/t/testset-integrity.jsonl", ".laiath/tasks/t/testset-integrity.jsonl"),
    ("cp scratch/new.jsonl .laiath/.hook-errors.jsonl", ".laiath/.hook-errors.jsonl"),
    ("rm -f scratch/a.txt .laiath/.option-pipeline/ledger.jsonl", ".laiath/.option-pipeline/ledger.jsonl"),
    ("echo x | tee -a " + OPT + "/events.jsonl", OPT + "/events.jsonl"),
    ("dd if=/dev/null of=hook-errors.jsonl", "hook-errors.jsonl"),
]


@pytest.mark.parametrize("cmd,token", TOKEN_CASES)
def test_bash_deny_text_names_the_matching_token(cmd, token, tmp_path):
    o, rows = _deny_run(bash(cmd, "implement"), tmp_path / "d.jsonl")
    assert denied(o["hookSpecificOutput"]), cmd
    assert "`" + token + "`" in _reason(o), (cmd, _reason(o))
    assert len(rows) == 1 and rows[0]["token"] == token, (cmd, rows)


def test_direct_write_deny_text_names_the_target(tmp_path):
    target = ROOT + "/.laiath/tasks/t/testset-integrity.jsonl"
    o, rows = _deny_run(write(target), tmp_path / "d.jsonl")
    assert denied(o["hookSpecificOutput"])
    assert "`" + target + "`" in _reason(o), _reason(o)
    assert [r["token"] for r in rows] == [target]


def test_every_deny_writes_one_row_with_the_decision(tmp_path):
    log = tmp_path / "d.jsonl"
    cmd = "echo x >> testset-integrity.jsonl"
    for _ in range(3):                                           # an identical deny is its own row: no dedupe
        _deny_run(bash(cmd, "implement"), log)
    rows = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3
    for r in rows:
        assert r["decision"] == "deny" and r["hook"] == "protected-path-gate" and r["tool"] == "Bash"
        assert r["agent_type"] == "implement" and r["rule"] == "append_only_record"
        assert r["token"] == "testset-integrity.jsonl" and "testset-integrity.jsonl" in r["reason"]
        assert r["ts"].endswith("Z")


def test_rule_names_by_kind(tmp_path):
    log = tmp_path / "d.jsonl"
    _deny_run(bash("echo x > " + OPT + "/ledger.jsonl", "implement"), log)
    _deny_run(bash(ACCEPT, "implement"), log)
    _deny_run(write(ROOT + "/" + OPT + "/events.jsonl"), log)
    assert [r["rule"] for r in (json.loads(l) for l in log.read_text(encoding="utf-8").splitlines())] == \
        ["option_pipeline_state", "integrity_accept", "option_pipeline_state"]


def test_allowed_calls_write_no_row(tmp_path):
    log = tmp_path / "d.jsonl"
    for cmd in JSONL_READS_AND_COPIES + ["ls", "cat " + OPT + "/ledger.jsonl"]:
        o, rows = _deny_run(bash(cmd, "debug"), log)
        assert not denied(o.get("hookSpecificOutput", {})), cmd
    assert not log.exists()


def test_a_deny_stands_when_the_log_cannot_be_written(tmp_path):
    bad = tmp_path / "dir"
    bad.mkdir()                                                  # the log path is a directory: the append fails
    o, _ = _deny_run(bash("echo x >> testset-integrity.jsonl", "implement"), bad)
    assert denied(o["hookSpecificOutput"])


def test_the_deny_log_is_itself_an_append_only_record(tmp_path):
    for cmd in ("echo x >> .laiath/telemetry/gate-denies.jsonl", "rm -f .laiath/telemetry/gate-denies.jsonl",
                "cp scratch/x.jsonl .laiath/telemetry/gate-denies.jsonl"):
        assert denied(run(bash(cmd, "implement"))), cmd
    assert denied(run(write(ROOT + "/.laiath/telemetry/gate-denies.jsonl")))
    assert not denied(run(bash("cat .laiath/telemetry/gate-denies.jsonl | wc -l", "debug")))


def test_hg002_python_heredoc_and_dash_c_readonly_allowed_and_mutations_denied_with_rule(tmp_path):
    readonly_cmds = [
        "python3 -I - <<'PY'\nimport json\nwith open('.laiath/telemetry/gate-denies.jsonl') as fh:\n    print(sum(1 for _ in fh))\nPY",
        "python - <<'EOF'\nfrom pathlib import Path\nprint(Path('.laiath/.hook-errors.jsonl').read_text())\nEOF",
        "python3 -c \"import pathlib; print(pathlib.Path('.laiath/telemetry/gate-denies.jsonl').read_text())\"",
        "python3 - <<'PY'\nfrom pathlib import Path\nd = Path('.laiath/telemetry/gate-denies.jsonl').read_text()\nPath('.laiath/tasks/t1/summary.txt').write_text(d)\nPY",
        "python3 -I - <<'PY'\nwith open('.laiath/.hook-errors.jsonl') as src, open('.laiath/tasks/t1/out.json', 'w') as dst:\n    dst.write(src.read())\nPY",
        "python3 -c \"d = open('.laiath/.option-pipeline/escalations.jsonl').read(); open('.laiath/tasks/t1/out.txt', 'w').write(d)\"",
        "python3 -c \"from pathlib import Path; d = Path('check-verdicts.jsonl').read_text(); Path('.laiath/tasks/t1/v.txt').write_text(d)\"",
    ]
    for cmd in readonly_cmds:
        assert not denied(run(bash(cmd, "debug"))), cmd

    log = tmp_path / "hg002.jsonl"
    mutating_cmds = [
        ("python3 -I - <<'PY'\nopen('.laiath/telemetry/gate-denies.jsonl', 'w').write('')\nPY", "gate-denies.jsonl"),
        ("python3 -I - <<'PY'\nopen('.laiath/telemetry/gate-denies.jsonl', mode='a').write('{}\\n')\nPY", "gate-denies.jsonl"),
        ("python3 - <<'PY'\nfrom pathlib import Path\nPath('.laiath/telemetry/gate-denies.jsonl').open('a').write('{}\\n')\nPY", "gate-denies.jsonl"),
        ("python3 - <<'PY'\nfrom pathlib import Path\np = Path('.laiath/telemetry/gate-denies.jsonl')\np.write_text('')\nPY", "gate-denies.jsonl"),
        ("python3 - <<'PY'\nfrom pathlib import Path\nPath('.laiath/.hook-errors.jsonl').write_text('')\nPY", "hook-errors.jsonl"),
        ("python3 - <<'PY'\nimport os\nos.open('.laiath/telemetry/gate-denies.jsonl', os.O_WRONLY | os.O_APPEND)\nPY", "gate-denies.jsonl"),
        ("python3 - <<'PY'\nimport shutil\nshutil.move('x', 'testset-integrity.jsonl')\nPY", "testset-integrity.jsonl"),
        ("python3 -c \"import os; os.remove('escalations.jsonl')\"", "escalations.jsonl"),
        ("python3 -c \"from pathlib import Path; Path('.laiath/tasks/t/escalations.jsonl').open('a').write('{}\\n')\"", "escalations.jsonl"),
        ("python3 -c \"open('check-verdicts.jsonl', mode='a').write('{}\\n')\"", "check-verdicts.jsonl"),
        ("python3 -c \"import shutil; shutil.move('x', 'check-verdicts.jsonl')\"", "check-verdicts.jsonl"),
    ]
    gate = _g()
    for cmd, tok in mutating_cmds:
        assert gate._closed_scope(bash(cmd, "implement")) is True, cmd
        o, _ = _deny_run(bash(cmd, "implement"), log)
        assert denied(o["hookSpecificOutput"]), cmd
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == len(mutating_cmds)
    for r, (_cmd, tok) in zip(rows, mutating_cmds):
        assert r["rule"] == "append_only_record", r
        assert r["token"] == tok, r


# ---- (F9): Python heredoc & python -c AST bypasses, write sinks, full JSONLS set, RecursionError guard ----

_R2_F9_CONSTRUCT_ATTACKS = [
    ("python3 - <<'PY'\nimport io as i\ni.open('.laiath/tasks/t/testset-integrity.jsonl', 'a').write('x')\nPY", "testset-integrity.jsonl"),
    ("python3 - <<'PY'\nfrom io import open as o\no('.laiath/.hook-errors.jsonl', 'a').write('x')\nPY", "hook-errors.jsonl"),
    ("python3 - <<'PY'\nf = open\nf('.laiath/telemetry/gate-denies.jsonl', 'a').write('x')\nPY", "gate-denies.jsonl"),
    ("python3 - <<'PY'\nimport io\nf = io.open\nf('escalations.jsonl', 'a').write('x')\nPY", "escalations.jsonl"),
    ("python3 - <<'PY'\ngetattr(__builtins__, 'open')('.laiath/tasks/t/testset-integrity.jsonl', 'a').write('x')\nPY", "testset-integrity.jsonl"),
    ("python3 - <<'PY'\nimport io\ngetattr(io, 'open')('.laiath/.hook-errors.jsonl', 'a').write('x')\nPY", "hook-errors.jsonl"),
    ("python3 - <<'PY'\nexec(\"open('testset-integrity.jsonl', 'a').write('x')\")\nPY", "testset-integrity.jsonl"),
    ("python3 - <<'PY'\neval(\"open('.laiath/.hook-errors.jsonl', 'a').write('x')\")\nPY", "hook-errors.jsonl"),
    ("python3 - <<'PY'\ncompile(\"open('gate-denies.jsonl', 'a').write('x')\", '<x>', 'exec')\nPY", "gate-denies.jsonl"),
    ("python3 - <<'PY'\n__import__('io').open('check-verdicts.jsonl', 'a').write('x')\nPY", "check-verdicts.jsonl"),
    ("python3 - <<'PY'\nimport subprocess\nsubprocess.run(['tee', '-a', '.laiath/tasks/t/testset-integrity.jsonl'], input=b'x')\nPY", "testset-integrity.jsonl"),
    ("python3 - <<'PY'\nimport subprocess\nsubprocess.run('echo x >> .laiath/.hook-errors.jsonl', shell=True)\nPY", "hook-errors.jsonl"),
    ("python3 - <<'PY'\nimport os\nos.system('echo x >> .laiath/telemetry/gate-denies.jsonl')\nPY", "gate-denies.jsonl"),
    ("python3 - <<'PY'\nimport os\nos.system('echo x | tee -a escalations.jsonl')\nPY", "escalations.jsonl"),
    ("python3 - <<'PY'\n# testset-integrity.jsonl\ndef broken(:\nPY", "testset-integrity.jsonl"),
]

_R2_F9_SINK_ATTACKS = [
    ("python3 - <<'PY'\nimport os\nos.open('.laiath/tasks/t/testset-integrity.jsonl', os.O_WRONLY | os.O_APPEND)\nPY", "testset-integrity.jsonl"),
    ("python3 - <<'PY'\nimport os as o\no.open('.laiath/.hook-errors.jsonl', o.O_CREAT | o.O_WRONLY)\nPY", "hook-errors.jsonl"),
    ("python3 - <<'PY'\nfrom pathlib import Path\nPath('.laiath/tasks/t/testset-integrity.jsonl').write_text('x')\nPY", "testset-integrity.jsonl"),
    ("python3 - <<'PY'\nfrom pathlib import Path\nPath.write_text(Path('gate-denies.jsonl'), 'x')\nPY", "gate-denies.jsonl"),
    ("python3 - <<'PY'\nfrom pathlib import Path\nPath('.laiath/.hook-errors.jsonl').write_bytes(b'x')\nPY", "hook-errors.jsonl"),
    ("python3 - <<'PY'\nimport shutil\nshutil.copy('x', '.laiath/tasks/t/testset-integrity.jsonl')\nPY", "testset-integrity.jsonl"),
    ("python3 - <<'PY'\nimport shutil as s\ns.copy2('x', '.laiath/.hook-errors.jsonl')\nPY", "hook-errors.jsonl"),
    ("python3 - <<'PY'\nimport shutil\nshutil.move('x', 'gate-denies.jsonl')\nPY", "gate-denies.jsonl"),
    ("python3 - <<'PY'\nimport shutil as s\ns.move('escalations.jsonl', '/tmp/moved.jsonl')\nPY", "escalations.jsonl"),
    ("python3 - <<'PY'\nimport fileinput\nfor line in fileinput.input('.laiath/tasks/t/testset-integrity.jsonl', inplace=True):\n    print(line)\nPY", "testset-integrity.jsonl"),
    ("python3 - <<'PY'\nimport fileinput as fi\nwith fi.FileInput('.laiath/.hook-errors.jsonl', inplace=True) as fh:\n    pass\nPY", "hook-errors.jsonl"),
]


@pytest.mark.parametrize("cmd,tok", _R2_F9_CONSTRUCT_ATTACKS)
def test_r2_f9_python_heredoc_unresolvable_constructs_denied(cmd, tok, tmp_path):
    gate = _g()
    assert gate._closed_scope(bash(cmd, "implement")) is True, cmd
    log = tmp_path / "f9_constructs.jsonl"
    o, rows = _deny_run(bash(cmd, "implement"), log)
    assert denied(o["hookSpecificOutput"]), cmd
    assert len(rows) == 1 and rows[0]["rule"] == "append_only_record" and rows[0]["token"] == tok, (cmd, rows)


@pytest.mark.parametrize("cmd,tok", _R2_F9_SINK_ATTACKS)
def test_r2_f9_python_heredoc_write_sinks_denied(cmd, tok, tmp_path):
    gate = _g()
    assert gate._closed_scope(bash(cmd, "implement")) is True, cmd
    log = tmp_path / "f9_sinks.jsonl"
    o, rows = _deny_run(bash(cmd, "implement"), log)
    assert denied(o["hookSpecificOutput"]), cmd
    assert len(rows) == 1 and rows[0]["rule"] == "append_only_record" and rows[0]["token"] == tok, (cmd, rows)


def test_r2_f9_python_dash_c_checks_full_jsonls_set(tmp_path):
    gate = _g()
    cases = [
        ("python3 -c \"open('.laiath/tasks/t/testset-integrity.jsonl', 'a').write('x')\"", "testset-integrity.jsonl"),
        ("python3 -c \"open('.laiath/tasks/t/hook-errors.jsonl', 'a').write('x')\"", "hook-errors.jsonl"),
        ("python3 -c \"open('.laiath/.hook-errors.jsonl', 'a').write('x')\"", "hook-errors.jsonl"),
        ("python3 -c \"open('.laiath/telemetry/gate-denies.jsonl', 'w').write('')\"", "gate-denies.jsonl"),
        ("python3 -c \"open('.laiath/tasks/t/escalations.jsonl', 'a').write('x')\"", "escalations.jsonl"),
        ("python3 -c \"open('.laiath/tasks/t/check-verdicts.jsonl', 'a').write('x')\"", "check-verdicts.jsonl"),
        ("python3 -c \"import io as i; i.open('testset-integrity.jsonl', 'a').write('x')\"", "testset-integrity.jsonl"),
        ("python3 -c \"f = open; f('gate-denies.jsonl', 'a').write('x')\"", "gate-denies.jsonl"),
        ("python3 -c \"exec(\\\"open('hook-errors.jsonl', 'a')\\\")\"", "hook-errors.jsonl"),
    ]
    log = tmp_path / "f9_dash_c.jsonl"
    for cmd, tok in cases:
        assert gate._closed_scope(bash(cmd, "implement")) is True, cmd
        o, _ = _deny_run(bash(cmd, "implement"), log)
        assert denied(o["hookSpecificOutput"]), cmd
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert [r["token"] for r in rows] == [tok for _, tok in cases]


def test_r2_f9_deep_nested_expression_recursion_error_denied():
    import ast
    gate = _g()
    deep_add = "1+" * 2000 + "1"
    deep_paren = "(" * 2000 + "1" + ")" * 2000
    assert gate._ast_mutates_target(ast.parse(deep_add), gate.JSONLS)
    for expr in (deep_add, deep_paren):
        cmd_jsonl = "python3 - <<'PY'\n# testset-integrity.jsonl\nx = " + expr + "\nPY"
        assert gate._closed_scope(bash(cmd_jsonl, "implement")) is True
        assert denied(run(bash(cmd_jsonl, "implement")))
        cmd_plain = "python3 - <<'PY'\nx = " + expr + "\nPY"
        assert not denied(run(bash(cmd_plain, "implement")))


def test_r2_f9_plain_reads_and_safe_writes_stay_allowed():
    allowed_cmds = [
        "python3 - <<'PY'\nwith open('.laiath/tasks/t/testset-integrity.jsonl') as fh:\n    print(len(fh.readlines()))\nPY",
        "python3 - <<'PY'\nwith open('.laiath/.hook-errors.jsonl', 'r') as fh:\n    print(fh.read())\nPY",
        "python3 - <<'PY'\nimport io\nwith io.open('.laiath/telemetry/gate-denies.jsonl', 'r') as fh:\n    print(fh.read())\nPY",
        "python3 - <<'PY'\nimport os\nfd = os.open('.laiath/tasks/t/testset-integrity.jsonl', os.O_RDONLY)\nos.close(fd)\nPY",
        "python3 - <<'PY'\nimport fileinput\nfor line in fileinput.input('.laiath/tasks/t/testset-integrity.jsonl'):\n    print(line)\nPY",
        "python3 - <<'PY'\nimport shutil\nshutil.copy('.laiath/.hook-errors.jsonl', '/tmp/errors-copy.jsonl')\nPY",
        "python3 - <<'PY'\nimport subprocess\nsubprocess.run(['wc', '-l', '.laiath/tasks/t/testset-integrity.jsonl'])\nPY",
        "python3 - <<'PY'\nfrom pathlib import Path\nd = Path('.laiath/tasks/t/testset-integrity.jsonl').read_text()\ntask = 't1'\nwith open(f'.laiath/tasks/{task}/summary.txt', 'w') as out:\n    out.write(d)\nPY",
        "python3 - <<'PY'\nimport io as i\ni.open('notes.txt', 'w').write('ok')\nPY",
        # a report text that only names the record, written to a task .md through `dir + 'name.md'`
        "python3 - <<'PY'\nT = '.laiath/tasks/t/'\ns = 'rows live in check-verdicts.jsonl'\nopen(T + 'report.md', 'w').write(s)\nPY",
    ]
    for cmd in allowed_cmds:
        assert not denied(run(bash(cmd, "debug"))), cmd


def test_hg191_string_concatenated_record_paths_stay_denied():
    for cmd in (
        "python3 - <<'PY'\nT = '.laiath/tasks/t/'\nopen(T + 'check-verdicts.jsonl', 'a').write('x')\nPY",
        "python3 - <<'PY'\nopen('.laiath/tasks/t/' + 'testset-integrity.jsonl', 'a').write('x')\nPY",
        "python3 - <<'PY'\nT = '.laiath/tasks/t/testset-integrity.jsonl'\nopen(T + '', 'a').write('x')\nPY",
    ):
        assert denied(run(bash(cmd, "debug"))), cmd


def test_split_literal_record_names_stay_denied():
    # check-findings LOW protected-path-gate.py:1667 (pre-existing-split-literal): a record name split across a Name and a literal
    for cmd in (
        "python3 - <<'PY'\na = '.laiath/tasks/t/check-'\nopen(a + 'verdicts.jsonl', 'a').write('x')\nPY",
        "python3 - <<'PY'\na = '.laiath/tasks/t/check-'\nb = 'verdicts.jsonl'\nopen(a + b, 'a').write('x')\nPY",
        "python3 - <<'PY'\ndef f(a):\n    open(a + 'verdicts.jsonl', 'a').write('x')\nPY",
        "python3 - <<'PY'\na: str = '.laiath/tasks/t/testset-'\nopen(a + 'integrity.jsonl', 'a').write('x')\nPY",
    ):
        assert denied(run(bash(cmd, "debug"))), cmd


def test_split_literal_honest_writes_stay_allowed():
    for cmd in (
        "python3 - <<'PY'\na = '.laiath/tasks/t/'\nopen(a + 'report.md', 'w').write('x')\nPY",
        "python3 - <<'PY'\na = '.laiath/tasks/t/notes-'\nopen(a + 'verdicts.md', 'w').write('x')\nPY",
        "python3 - <<'PY'\na = '.laiath/tasks/t/'\nopen(a + 'scratch.jsonl', 'a').write('x')\nPY",
    ):
        assert not denied(run(bash(cmd, "debug"))), cmd


# An f-string path whose last constant part holds no slash ends the file name. Every protected name ends in `.jsonl`,
# so a tail that no protected name ends with cannot complete one; a formatted last part has no constant tail.
_FS_REC = "check-verdicts.jsonl"
_FS_HEAD = "d = '.laiath/tasks/t'\nn = 'a'\ns = 'rows live in " + _FS_REC + "'\n"


def _py_heredoc(body):
    return "python3 - <<'PY'\n" + _FS_HEAD + body + "\nPY"


def test_fstring_write_with_non_record_tail_is_allowed():
    # HOOK-CHANGE-TRIAGE 2026-12-01 protected-path-gate: is_safe_path judges a no-slash f-string tail by the protected names;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: path:line .claude/hooks/protected-path-gate.py is_safe_path;
    # action: test added.
    for body in (
        "open(f\"{d}x.md\", 'w').write(s)",
        "open(f\"{d}/{n}.md\", 'w').write(s)",
        "open(f\"{d}.md\", 'a').write(s)",
        "open(f\"{d}-notes.txt\", 'w').write(s)",
        "from pathlib import Path\nPath(f\"{d}x.md\").write_text(s)",
    ):
        cmd = _py_heredoc(body)
        assert not denied(run(bash(cmd, "debug"))), cmd
    dash_c = ("python3 -c \"d = '.laiath/tasks/t'; s = 'rows live in " + _FS_REC + "'; "
              "open(f'{d}-n.md', 'w').write(s)\"")
    assert not denied(run(bash(dash_c, "debug"))), dash_c


def test_fstring_write_with_record_like_or_formatted_tail_stays_denied():
    # HOOK-CHANGE-TRIAGE 2026-12-01 protected-path-gate: is_safe_path keeps a record-ending or formatted f-string tail unsafe;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: path:line .claude/hooks/protected-path-gate.py is_safe_path;
    # action: test added.
    for body in (
        "open(f\"{d}" + _FS_REC + "\", 'a').write(s)",
        "open(f\"{d}.jsonl\", 'a').write(s)",
        "open(f\"{d}s.jsonl\", 'a').write(s)",
        "open(f\"check-{n}.jsonl\", 'a').write(s)",
        "open(f\"{d}/" + _FS_REC + "\", 'a').write(s)",
        "open(f\"{d}/{n}\", 'a').write(s)",
        "open(f\"{d}{n}\", 'a').write(s)",
        "open(f\"{d}\", 'w').write(s)",
        "open(f\"{d}icts.jsonl\", 'a').write(s)",
        "import sys\ne = sys.argv[1]\nopen(f\"{e}x.md\", 'w').write(s)\nopen(e + '" + _FS_REC + "', 'a').write(s)",
    ):
        cmd = _py_heredoc(body)
        assert denied(run(bash(cmd, "debug"))), cmd


def test_fstring_write_into_a_directory_name_stays_allowed():
    # HOOK-CHANGE-TRIAGE 2026-12-01 protected-path-gate: unchanged slash-tail branch; failure was "none (new coverage)";
    # verdict: ADDED; evidence: path:line .claude/hooks/protected-path-gate.py is_safe_path; action: test added.
    cmd = _py_heredoc("open(f\"{d}/x/\", 'a').write(s)")
    assert not denied(run(bash(cmd, "debug"))), cmd


def test_fstring_tail_extension_and_directory_rows_pin_current_behaviour():
    # HOOK-CHANGE-TRIAGE 2026-12-01 protected-path-gate: pins accepted rows of the no-slash tail rule; failure was
    # "none (new coverage)"; verdict: ADDED; evidence: path:line .claude/hooks/protected-path-gate.py is_safe_path;
    # action: test added.
    # These pin the CURRENT behaviour, not a safety claim. Limit: the judge does not follow `+=`, so a name built with
    # `p = f'{d}-'; p += '<record>'` keeps the judgement of its first part (the tail `-` is no suffix of a record name), and a
    # directory operand is judged by its tail like a file operand (the judge protects names, not directories).
    rows = {
        "aug-noslash-fstring": "p = f'{d}-'\np += '" + _FS_REC + "'\nopen(p, 'a').write(s)",
        "aug-noslash-fstring-prefixed": "p = f'{d}check-'\np += '" + _FS_REC + "'\nopen(p, 'a').write(s)",
        "aug-slash-fstring": "p = f'{d}/out_'\np += '" + _FS_REC + "'\nopen(p, 'a').write(s)",
        "aug-const": "p = '.laiath/tasks/t/check-'\np += '" + _FS_REC + "'\nopen(p, 'a').write(s)",
        "aug-noslash-md": "p = f'{d}x'\np += '.md'\nopen(p, 'w').write(s)",
        "rmtree-dir-noslash": "import shutil\nshutil.rmtree(f'{d}telemetry')",
        "rmtree-dir-slash": "import shutil\nshutil.rmtree(f'{d}/telemetry')",
        "rename-dir-noslash": "import os\nos.rename(f'{d}telemetry', f'{d}old')",
        "move-dir-noslash": "import shutil\nshutil.move(f'{d}telemetry', '/x/y')",
    }
    # HOOK-CHANGE-TRIAGE 2026-12-01 protected-path-gate: same change as the mark above (no-slash f-string tail rule), this loop asserts each pinned row;
    # failure was "none (new coverage)"; verdict: ADDED;
    # evidence: path:line .claude/hooks/protected-path-gate.py is_safe_path; action: test added.
    for name, body in rows.items():
        cmd = _py_heredoc(body)
        assert not denied(run(bash(cmd, "debug"))), (name, cmd)


# the Python-stdin judge read a `python3 - <<'EOF'` line that is only TEXT inside another command's heredoc body
# (a doc or script written with `cat <<'EOF'`) as a real Python heredoc, then judged the rest of the body as code.
_REC = ".laiath/telemetry/hook-errors.jsonl"


def test_e64_text_inside_other_heredoc_body_is_allowed():
    # HOOK-CHANGE-TRIAGE 2026-11-29 scratch-location: protected-path-gate.py now denies a write under /tmp; failure was an incidental /tmp destination in this fixture (the test is about text inside another heredoc); verdict: TEST-WRONG; evidence: scratch rule .claude/rules/environment-and-shell.md Temp & scratch; action: destination moved to a repo path.
    fake = ("cat > docs/e64_cases.py <<'EOF'\n"
            "cases = [\n"
            "(\"a\", \"python3 - <<'EOF'\\nopen('docs/a.md','w').write('x')\\nEOF\"),\n"
            "(\"b\", 'echo x > " + _REC + "'),\n"
            "(\"c\", 'echo x | tee -a " + _REC + "'),\n"
            "]\n"
            "EOF")
    assert not denied(run(bash(fake, "debug"))), fake


def test_e64_text_that_only_names_the_record_is_allowed():
    for cmd in (
        "cat >> docs/x.md <<'EOF'\nthe file hook-errors.jsonl is append-only; `echo x >> hook-errors.jsonl` is denied\nEOF",
        # HOOK-CHANGE-TRIAGE 2026-11-29 scratch-location: protected-path-gate.py now denies a write under /tmp; failure was an incidental /tmp destination in this fixture (the test is about text that only names the record); verdict: TEST-WRONG; evidence: scratch rule .claude/rules/environment-and-shell.md Temp & scratch; action: destination moved to a repo path.
        "echo 'see " + _REC + "' > docs/note.txt",
        "python3 - <<'PY'\nopen('docs/a.md','a').write('run: echo x >> " + _REC + "')\nPY",
        "python3 - <<'PY'\nfrom pathlib import Path\np = Path('docs/a.md')\np.write_text(p.read_text().replace('X', '" + _REC + "'))\nPY",
        "python3 -c \"open('docs/a.md','a').write('see " + _REC + " tee -a')\"",
        "sed -i 's/a/see " + _REC + "/' docs/a.md",
        "grep -n hook-errors.jsonl docs/a.md",
    ):
        assert not denied(run(bash(cmd, "debug"))), cmd


@pytest.mark.parametrize("cmd", [
    "echo x > " + _REC,
    "echo x >> .laiath/tasks/t/hook-errors.jsonl",
    "echo x | tee -a " + _REC,
    "sed -i 's/a/b/' " + _REC,
    "cp /tmp/x " + _REC,
    "mv /tmp/x " + _REC,
    "rm " + _REC,
    "truncate -s 0 " + _REC,
    "dd if=/tmp/x of=" + _REC,
    "touch " + _REC,
    "python3 -c \"open('" + _REC + "','w').write('x')\"",
    "python3 - <<'PY'\nopen('" + _REC + "','a').write('x')\nPY",
    "python3 - <<'PY'\nfrom pathlib import Path\nPath('" + _REC + "').write_text('x')\nPY",
    "python3 - <<'PY'\nimport subprocess\nsubprocess.run('echo x >> " + _REC + "', shell=True)\nPY",
    # a real Python heredoc that FOLLOWS a text-only heredoc still denies
    # HOOK-CHANGE-TRIAGE 2026-11-29 scratch-location: protected-path-gate.py now denies a write under /tmp; failure was an incidental /tmp destination in this fixture (the test is about a real Python heredoc after a text heredoc); verdict: TEST-WRONG; evidence: scratch rule .claude/rules/environment-and-shell.md Temp & scratch; action: destination moved to a repo path.
    "cat > docs/n.md <<'EOF'\nnotes\nEOF\npython3 - <<'PY'\nopen('" + _REC + "','a').write('x')\nPY",
    # check-found bypasses of the first cut: a body fed to a pipe or a shell is not text
    "cat <<'PY' | python3 -\nopen('" + _REC + "','a').write('x')\nPY",
    "cat <<'PY' | env PYTHONPATH=x python3 -\nopen('" + _REC + "','a').write('x')\nPY",
    "bash <<'SH'\npython3 - <<'PY'\nopen('" + _REC + "','a').write('x')\nPY\nSH",
    "cat <<'SH' | sh\npython3 -c \"open('" + _REC + "','a').write('x')\"\nSH",
])
def test_e64_real_writes_of_the_record_stay_denied(cmd):
    assert denied(run(bash(cmd, "debug"))), cmd


def test_e64_piped_python_without_record_write_is_allowed():
    cmd = "cat <<'PY' | python3 -\nprint('see " + _REC + "')\nPY"
    assert not denied(run(bash(cmd, "debug"))), cmd


def test_e64_doc_text_with_python_heredoc_line_and_record_open_is_allowed():
    # kills the fallback change alone: no Python heredoc body exists, so the whole-text regex must not run
    cmd = "cat > docs/x.md <<'EOF'\npython3 - <<'PY'\nopen('" + _REC + "','a').write('x')\nPY\nEOF"
    assert not denied(run(bash(cmd, "debug"))), cmd


# the `-a` append heuristic denied read-only flags (`grep -a`, `rg -a`) in a Python heredoc that names the record.
_E65_READS = [
    "python3 - <<'PY'\nimport subprocess\nprint(subprocess.run(['grep', '-a', 'x', '" + _REC + "'], capture_output=True).stdout)\nPY",
    "python3 - <<'PY'\nimport subprocess\nsubprocess.run('grep -a x " + _REC + "', shell=True)\nPY",
    "python3 - <<'PY'\nimport os\nos.system('rg -a x " + _REC + "')\nPY",
    "python3 - <<'PY'\nimport subprocess\nsubprocess.run(['cat', '-a', '" + _REC + "'])\nPY",
    "python3 -c \"import subprocess; subprocess.run(['grep','-a','x','" + _REC + "'])\"",
    # the string-form `cat -a` read (list form is above)
    "python3 - <<'PY'\nimport subprocess\nsubprocess.run('cat -a " + _REC + "', shell=True)\nPY",
]


@pytest.mark.parametrize("cmd", _E65_READS)
def test_e65_read_only_dash_a_naming_the_record_is_allowed(cmd):
    assert not denied(run(bash(cmd, "debug"))), cmd


@pytest.mark.parametrize("cmd", [
    "python3 - <<'PY'\nimport subprocess\nsubprocess.run(['tee', '-a', '" + _REC + "'], input=b'x')\nPY",
    "python3 - <<'PY'\nimport subprocess\nsubprocess.run('echo x | tee -a " + _REC + "', shell=True)\nPY",
    "python3 - <<'PY'\nimport subprocess\nsubprocess.run('echo x >> " + _REC + "', shell=True)\nPY",
    "python3 - <<'PY'\nimport os\nos.system('echo x | tee -a " + _REC + "')\nPY",
    "python3 - <<'PY'\nimport subprocess\nsubprocess.run(['/usr/bin/tee', '-a', '" + _REC + "'])\nPY",
    "python3 - <<'PY'\nopen('" + _REC + "', 'a').write('x')\nPY",
    # the long `tee --append` flag, list and string form (`\btee\b` matches whatever flag follows)
    "python3 - <<'PY'\nimport subprocess\nsubprocess.run(['tee', '--append', '" + _REC + "'], input=b'x')\nPY",
    "python3 - <<'PY'\nimport subprocess\nsubprocess.run('echo x | tee --append " + _REC + "', shell=True)\nPY",
])
def test_e65_real_appends_stay_denied(cmd):
    assert denied(run(bash(cmd, "debug"))), cmd


def test_e65_regex_fallback_judges_dash_a_reads_and_appends():
    # the whole-text regex fallback (no extractable Python snippet) shares the rule; kills a `-a` alternative put back there
    g = _gate_module()
    assert g._regex_mutates_target("os.system('grep -a x " + _REC + "')", g.JSONLS) is None
    assert g._regex_mutates_target("subprocess.run('rg -a x " + _REC + "', shell=True)", g.JSONLS) is None
    assert g._regex_mutates_target("os.system('echo x | tee -a " + _REC + "')", g.JSONLS)
    assert g._regex_mutates_target("os.system('echo x >> " + _REC + "')", g.JSONLS)


@pytest.mark.parametrize("cmd", [
    "python3 - <<'PY'\nimport subprocess\nsubprocess.run(['cp', '-a', '/tmp/x', '" + _REC + "'])\nPY",
    "python3 - <<'PY'\nimport subprocess\nsubprocess.run('cp -a /tmp/x " + _REC + "', shell=True)\nPY",
    "python3 - <<'PY'\nimport subprocess\nsubprocess.run(['rsync', '-a', '/tmp/x', '" + _REC + "'])\nPY",
])
def test_e65_cp_rsync_dash_a_writers_stay_denied(cmd):
    # the old bare `-a` match denied these real writes; narrowing it must not let them through
    assert denied(run(bash(cmd, "debug"))), cmd


def test_e65_regex_fallback_denies_cp_a_writer():
    g = _gate_module()
    assert g._regex_mutates_target("subprocess.run('cp -a /tmp/x " + _REC + "', shell=True)", g.JSONLS)


# `__import__("os").path.exists(...)` (a constant module name used as a receiver) was judged dynamic execution and
# denied a python heredoc that only READS a `.jsonl` (telemetry replay: session 741f6a73, 2026-11-22T15:53:42Z, token testset-integrity.jsonl).
_E68_REPLAY = (
    "T=.laiath/tasks/x\nprintf '\\nE67 note\\n' >> $T/prd.md\n"
    ".venv/bin/python -I - <<'EOF2'\nimport json\nn=0\n"
    "for l in open(\".laiath/.claim-ledger/ledger.jsonl\",errors=\"replace\") "
    "if __import__(\"os\").path.exists(\".laiath/.claim-ledger/ledger.jsonl\") else []:\n    n+=1\nprint(\"rows\",n)\nEOF2\n"
    "ls .laiath/.claim-ledger | head -n 5"
)


def test_e68_telemetry_replay_read_loop_with_dunder_import_receiver_is_allowed():
    assert not denied(run(bash(_E68_REPLAY))), _E68_REPLAY


@pytest.mark.parametrize("body", [
    "for l in open('" + _REC + "'):\n    print(l)",
    "for l in open('" + _REC + "', errors='replace'):\n    print(l)",
    "with open('" + _REC + "', 'r', encoding='utf-8') as f:\n    rows = f.read()",
    "open('" + _REC + "', 'rb').read()",
    "from pathlib import Path\nprint(Path('" + _REC + "').read_text(errors='replace'))",
    "from pathlib import Path\nwith Path('" + _REC + "').open(errors='replace') as f:\n    pass",
    "import os\nprint(__import__('os').path.exists('" + _REC + "'))",
    "print(__import__('json').loads('1'))\nprint(len(open('" + _REC + "').read()))",
])
@pytest.mark.parametrize("tail", ["", "\nprintf 'x\\n' >> .laiath/tasks/x/prd.md"])
def test_e68_honest_read_only_record_commands_are_allowed(body, tail):
    cmd = "python3 - <<'PY'\n" + body + "\nPY" + tail
    assert not denied(run(bash(cmd, "debug"))), cmd


@pytest.mark.parametrize("body", [
    "x = __import__('os')\nx.remove('" + _REC + "')",
    "name = 'os'\n__import__(name).remove('" + _REC + "')",
    "__import__('os').remove('" + _REC + "')",
    "__import__('os').truncate('" + _REC + "', 0)",
    "__import__('shutil').move('/tmp/x', '" + _REC + "')",
    "__import__('io').open('" + _REC + "', 'a').write('x')",
    "__import__('builtins').open('" + _REC + "', 'w').write('x')",
    "__import__('os').system('echo x >> " + _REC + "')",
    "__import__('os').path.os.remove('" + _REC + "')",
    "eval('1')\nfor l in open('" + _REC + "'):\n    pass",
    "__import__('os', fromlist=['x'])\nprint(open('" + _REC + "').read())",
    "open('" + _REC + "', 'a').write('x')\nprint(__import__('os').getcwd())",
])
def test_e68_writes_and_dynamic_exec_stay_denied(body):
    cmd = "python3 - <<'PY'\n" + body + "\nPY"
    assert denied(run(bash(cmd, "debug"))), cmd


# a python heredoc that runs an explicit write form on the record through subprocess / os is judged by the shell judge.
_E66_VERBS = [
    ["sed", "-i", "s/a/b/", _REC],
    ["sed", "-i.bak", "-e", "s/a/b/", _REC],
    ["sed", "-Ei", "s/a/b/", _REC],
    ["sed", "--in-place", "s/a/b/", _REC],
    ["dd", "if=/dev/null", "of=" + _REC],
    ["install", "-m", "644", "/tmp/x", _REC],
    ["mv", "/tmp/x", _REC],
    ["mv", _REC, "/tmp/x"],
    ["ln", "-sf", "/tmp/x", _REC],
    ["truncate", "-s", "0", _REC],
]
_E66_DENY = []
for _v in _E66_VERBS:
    _E66_DENY.append("import subprocess\nsubprocess.run(%r)" % (_v,))
    _E66_DENY.append("import subprocess\nsubprocess.run(%r, shell=True)" % (" ".join(_v),))
_E66_DENY += [
    "import os\nos.system('sed -i s/a/b/ " + _REC + "')",
    "import os\nos.popen('truncate -s 0 " + _REC + "')",
    "import subprocess\nsubprocess.getoutput('mv /tmp/x " + _REC + "')",
    "from subprocess import run as r\nr(['sed', '-i', 's/a/b/', '" + _REC + "'])",
    "import subprocess as sp\nsp.check_call(['truncate', '-s', '0', '" + _REC + "'])",
    "import subprocess\np = '" + _REC + "'\nsubprocess.run(['sed', '-i', 's/a/b/', p])",
    "import subprocess\np = '.laiath/telemetry/hook-errors' + '.jsonl'\nsubprocess.run(['truncate', '-s', '0', p])",
    "import subprocess\nsubprocess.run(['truncate', '-s', '0', '.laiath/telemetry/hook-errors' + '.jsonl'])",
    "import subprocess\nd = '.laiath/telemetry'\nsubprocess.run(f'sed -i s/a/b/ {d}/hook-errors.jsonl', shell=True)",
    "import subprocess\nargv = ['sed', '-i', 's/a/b/', '" + _REC + "']\nsubprocess.run(argv)",
    "import subprocess\nsubprocess.run('sh -c \"sed -i s/a/b/ " + _REC + "\"', shell=True)",
    "import subprocess\nsubprocess.run('cd .laiath && sed -i s/a/b/ telemetry/hook-errors.jsonl', shell=True)",
    "import os\nos.execvp('truncate', ['truncate', '-s', '0', '" + _REC + "'])",
    "import subprocess\nsubprocess.run(args=['mv', '/tmp/x', '" + _REC + "'])",
]


@pytest.mark.parametrize("body", _E66_DENY)
def test_e66_subprocess_write_forms_on_the_record_are_denied(body):
    cmd = "python3 - <<'PY'\n" + body + "\nPY"
    assert denied(run(bash(cmd, "debug"))), cmd


@pytest.mark.parametrize("body", [
    "import subprocess\nsubprocess.run('sed -i s/a/b/ " + _REC + "')",
])
def test_e66_dash_c_form_is_denied(body):
    assert denied(run(bash("python3 -c \"" + body.replace('"', '\\"').replace("\n", "; ") + "\"", "debug")))


_E66_ALLOW = [
    "import subprocess\nsubprocess.run(['sed', '-n', '1p', '" + _REC + "'])",
    "import subprocess\nsubprocess.run(['sed', '-i', 's/a/b/', 'scratch/x.txt'])\nprint('" + _REC + "')",
    "import subprocess\nsubprocess.run(['grep', '-a', 'x', '" + _REC + "'])",
    "import subprocess\nsubprocess.run(['cp', '" + _REC + "', '/tmp/o'])",
    "import subprocess\nsubprocess.run(['dd', 'if=" + _REC + "', 'of=/tmp/o'])",
    "import subprocess\nsubprocess.run(['ln', '-s', '" + _REC + "', '/tmp/l'])",
    "import subprocess\nsubprocess.run(['truncate', '-s', '0', '/tmp/x'])",
    "import subprocess\nsubprocess.run(['install', '/tmp/x', '/tmp/y'])",
    "import subprocess\nsubprocess.run(['mv', '/tmp/a', '/tmp/b'])",
    "import subprocess\nsubprocess.run(['echo', 'sed -i', '" + _REC + "'])",
    "import subprocess\nsubprocess.run('grep x " + _REC + " | wc -l', shell=True)",
    "import subprocess\nsubprocess.run('cd d && sed -n 1p " + _REC + "', shell=True)",
    "import json, subprocess\nargv_from_json = json.loads('[\"ls\"]')\nsubprocess.run(argv_from_json)",
    "print('sed -i ' + '" + _REC + "')",
]


@pytest.mark.parametrize("i", range(len(_E66_ALLOW)))
def test_e66_honest_subprocess_battery_is_allowed(i):
    tail = "\nprintf 'x\\n' >> .laiath/tasks/x/prd.md" if i % 2 else ""
    cmd = "python3 - <<'PY'\n" + _E66_ALLOW[i] + "\nPY" + tail
    assert not denied(run(bash(cmd, "debug"))), cmd


@pytest.mark.parametrize("i", range(len(_E66_ALLOW)))
def test_e66_honest_battery_dash_c_form_with_write_tail_is_allowed(i):
    # HOOK-CHANGE-TRIAGE dash-c-write-tail: the honest -c battery with a write tail is allowed on every row;
    # failure was "the write tail was only on odd rows of the heredoc test"; verdict: TEST-WRONG;
    # evidence: the string-form and `-c`-form read cases of the gate.
    # the `-c` form of every honest row, with the write tail on every row (the heredoc test above puts it on odd rows only)
    body = _E66_ALLOW[i].replace('"', '\\"').replace("\n", "; ")
    cmd = "python3 -c \"" + body + "\"\nprintf 'x\\n' >> .laiath/tasks/x/prd.md"
    assert not denied(run(bash(cmd, "debug"))), cmd


def test_e66_regex_fallback():
    g = _gate_module()
    assert g._regex_mutates_target("subprocess.run(['sed','-i','s/a/b/','" + _REC + "'])", g.JSONLS)
    assert g._regex_mutates_target("subprocess.run(['dd','of=" + _REC + "'])", g.JSONLS)
    assert not g._regex_mutates_target("subprocess.run(['sed','-n','1p','" + _REC + "'])", g.JSONLS)
    assert not g._regex_mutates_target("subprocess.run(['grep','-a','x','" + _REC + "'])", g.JSONLS)


# replay: check battery ac9164129043e552a (check-findings.md a77878ab1) ran this heredoc and was denied or let through wrongly.
_E66_REPLAY = (
    "python3 - <<'PY'\nimport subprocess\nREC = '" + _REC + "'\n"
    "subprocess.run(['sed', '-i', 's/x/y/', REC])\nPY"
)


def test_e66_replay_hg108():
    assert denied(run(bash(_E66_REPLAY, "check")))
    assert not denied(run(bash(_E66_REPLAY.replace("'-i'", "'-n'"), "check")))


# ---- U2 replay corpus: recorded commands of the 19 gate-denies rows (fixtures/u2_ppg_replay.json) ----
_U2_SCRATCH_ROWS = ("row6", "row10")   # captured commands that write a script under /tmp
_U2 = json.loads((Path(__file__).resolve().parent / "fixtures" / "u2_ppg_replay.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("row", _U2, ids=[r["id"] for r in _U2])
def test_u2_replay_false_positives_allowed_true_positives_denied(row):
    out = run(bash(row["cmd"], row["agent"] or None))
    if row["id"] in _U2_SCRATCH_ROWS:
        # HOOK-CHANGE-TRIAGE 2026-11-29 scratch-location: protected-path-gate.py now denies a write under /tmp; failure was two captured option-pipeline false positives that also write /tmp scripts; verdict: TEST-WRONG;
        # evidence: the fixture rows keep their captured text, the option-pipeline rule still allows them, and the denial now carries rule scratch_location; action: assert that reason instead of an allow.
        assert denied(out) and "scratch_location" in out["permissionDecisionReason"], (row["id"], out)
        return
    assert denied(out) == (row["class"] == "TP"), (row["id"], out)


def _row_env(tmp_path):
    env = dict(os.environ, CLAUDE_PROJECT_DIR=ROOT, LAIATH_GATE_DENY_LOG=str(tmp_path / "d.jsonl"), LAIATH_HOOK_REPLAY="1")
    env.pop("LAIATH_HEADLESS_GOAL", None)
    return env


def _deny_row(tmp_path, payload):
    r = subprocess.run([sys.executable, "-I", "-S", HOOK], input=json.dumps(payload).encode(), env=_row_env(tmp_path),
                       capture_output=True, timeout=9)
    assert r.returncode == 0, r.stderr
    return [json.loads(x) for x in (tmp_path / "d.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("cmd,agent,rule", [
    ("python3 .laiath/scripts/check_verdict.py resolve --n 3", "debug", "resolve-plan-only"),
    ("python3 .laiath/scripts/check_verdict.py user-answer --n 3", "debug", "user-answer"),
    ("python3 .laiath/scripts/check_verdict.py record --x", "debug", "verdict-check-only"),
])
def test_rid_only_deny_rows_carry_rule_sha_head_cwd_agent(tmp_path, cmd, agent, rule):
    import hashlib
    p = bash(cmd, agent, cwd="/work/x")
    p["agent_id"] = "ag-1"
    rows = _deny_row(tmp_path, p)
    assert len(rows) == 1
    r = rows[0]
    assert r["rule"] == rule and r["cmd_sha256"] == hashlib.sha256(cmd.encode()).hexdigest()
    assert r["tool_input_head"] == cmd[:200] and r["cwd"] == "/work/x" and r["agent_id"] == "ag-1"


def test_deny_row_head_is_200_chars_and_redacts_secrets(tmp_path):
    secret = "ghp_" + "A" * 30
    cmd = f"python3 .laiath/scripts/check_verdict.py resolve --token={secret} --password 'hunter2' " + "x" * 400
    rows = _deny_row(tmp_path, bash(cmd, "debug"))
    h = rows[0]["tool_input_head"]
    assert len(h) <= 200 and secret not in h and "hunter2" not in h and "<redacted>" in h
    assert len(rows[0]["cmd_sha256"]) == 64


def test_deny_row_for_file_tool_has_head_of_path(tmp_path):
    p = {"tool_name": "Write", "tool_input": {"file_path": "/work/laiath/.laiath/tasks/t/check-verdicts.jsonl", "content": "x"}}
    r = _deny_row(tmp_path, p)[0]
    assert r["tool_input_head"].endswith("check-verdicts.jsonl") and r["rule"] == "append_only_record"


@pytest.mark.parametrize("cmd", [
    "git commit -m 'note: python3 x/check_verdict.py resolve is plan-only'",
    "python3 s.py add \"re-run python3 a/check_verdict.py resolve now\"",
    "python3 - <<'PY'\nimport json\nrows = [json.loads(l) for l in open('.laiath/tasks/t/check-verdicts.jsonl')]\nprint(len(rows))\nPY",
    "python3 - <<'PY'\ns = 'a.jsonl'\nprint(s.replace('a', 'b'), 'hook-errors.jsonl'.replace('-', '_'))\nPY",
    "python3 - <<'PY'\nimport subprocess\nsubprocess.run(['echo', 'text mentioning >> only'])\nx = 'verdicts.jsonl'\nPY",
])
def test_u2_honest_prose_and_reads_allowed(cmd):
    assert not denied(run(bash(cmd, "debug")))


@pytest.mark.parametrize("cmd", [
    "python3 - <<'PY'\nimport subprocess\nsubprocess.run('echo x >> .laiath/tasks/t/check-verdicts.jsonl', shell=True)\nPY",
    "python3 - <<'PY'\nimport pathlib\npathlib.Path('.laiath/tasks/t/check-verdicts.jsonl').replace('x')\nPY",
])
def test_u2_real_writes_and_runs_still_denied(cmd):
    assert denied(run(bash(cmd, "debug")))


# ---- replay of recorded false positives of the protected-path gate ----
E85_CV = "python3 .laiath/scripts/check_verdict.py "


@pytest.mark.parametrize("agent", [None, "debug", "check"])
def test_help_of_a_gated_subcommand_is_allowed(agent):
    # event 12699: `check_verdict.py resolve --help | head` by main
    assert not denied(run(bash(E85_CV + "resolve --help 2>&1 | head -n 15", agent)))
    assert not denied(run(bash(E85_CV + "resolve -h", agent)))


def test_help_exemption_does_not_open_a_real_run():
    assert denied(run(bash(E85_CV + 'resolve .laiath/tasks/t --note "--help"', "debug")))        # quoted: a value, not a flag
    assert denied(run(bash(E85_CV + "resolve .laiath/tasks/t; echo --help", "debug")))           # another segment
    assert denied(run(bash(E85_CV + "resolve --help-me x", "debug")))                           # a longer word
    assert denied(run(bash(E85_CV + "record --mode review --verdict clear", "debug")))          # still check-only


def test_correct_denials_keep_denying():
    # 21354: main recorded a verdict
    assert denied(run(bash(E85_CV + "record --mode review --sha 5d6cee19 --verdict clear")))
    # 10100: python rewrote an append-only record
    assert denied(run(bash("python3 - <<'E'\np='.laiath/tasks/t/hook-errors.jsonl'\nkeep=[l for l in open(p)][:-1]\nopen(p,'w').writelines(keep)\nE", "debug")))
    # 11269: the deliberate probes (the inner commands the test fed the gate)
    L = ROOT + "/.laiath/telemetry/gate-denies.jsonl"
    assert denied(run(bash(f"python3 - <<'PY'\nopen('{L}','a').write('x')\nPY", "debug")))
    assert denied(run(bash(f"printf x >> {L}", "debug")))


def test_rm_of_a_relative_laiath_resolves_against_the_tracked_cwd():
    # event 8312: stray test dirs inside .claude/hooks/tests, not the repo state
    sub = ROOT + "/.claude/hooks/tests"
    assert not denied(run(bash(f"cd {sub}; rm -rf .laiath claim_audit/.laiath core_gates/.laiath", "debug", cwd=ROOT)))
    assert not denied(run(bash("rm -rf .laiath", "debug", cwd=sub)))
    assert not denied(run(bash("rm -rf ./.laiath/", "debug", cwd=sub + "/core_gates")))
    # the repo's own tree stays protected, from the root, by a relative climb and with no known cwd
    assert denied(run(bash("rm -rf .laiath", "debug", cwd=ROOT)))
    assert denied(run(bash(f"cd {ROOT} && rm -rf .laiath", "debug", cwd="/tmp")))
    assert denied(run(bash("cd .claude/hooks/tests && rm -rf ../../../.laiath", "debug", cwd=ROOT)))
    assert denied(run(bash("rm -rf .laiath", "debug")))
    assert denied(run(bash("rm -rf .laiath", "debug", cwd="/tmp/fixture")))           # a directory outside the project is not known to be a fixture: residual, kept denied


E85_HD = "python3 -I - <<'EOF'\n%s\nEOF"


def test_python_reading_a_transcript_jsonl_with_exec_of_read_text_is_allowed():
    # event 23059: `.jsonl` only as a transcript path being read; `exec(compile(<read text>))` loads a module under test
    code = ("import sys,subprocess,types\n"
            "def load(src,name):\n    m=types.ModuleType(name)\n    exec(compile(src,'x.py','exec'),m.__dict__); return m\n"
            "new=load(open('_option_pipeline.py').read(),'new')\n"
            "P='/home/u/.claude/projects/p/00000000-0000-4000-8000-000000000000.jsonl'\n"
            "for l in open(P):\n    pass")
    assert not denied(run(bash(E85_HD % code, "debug")))


def test_python_writing_a_mktemp_file_is_allowed():
    # event 18925: a scratch copy of transcript lines in a tempfile name that ends .jsonl
    code = ("import tempfile\nL=open('t.txt').read().split('\\n')\n"
            "p=tempfile.mktemp(suffix='.jsonl');open(p,'w').write('\\n'.join(L))")
    assert not denied(run(bash(E85_HD % code, "debug")))


@pytest.mark.parametrize("code", [
    "name='hook-errors'\nopen('/w/%s.jsonl' % name,'a').write('x')",                       # format char before the tail
    "import os\np=os.environ['P']+'/events/hook-errors.jsonl'\nopen(p,'a').write('x')",
    "import tempfile\np=tempfile.mktemp(dir='.laiath/tasks/t',suffix='.jsonl')\nopen(p,'a').write('x')",   # dir= can be the repo
    "d=input()\nopen(d+'.jsonl','a').write('x')",                                          # a bare `.jsonl` tail completes any record name
    "src=open('x').read()\nexec(src)\nk='hook-errors.jsonl'",                              # a record name beside a dynamic exec
])
def test_dynamic_path_holes_stay_judged(code):
    assert denied(run(bash(E85_HD % code, "debug")))


# ---- entries register: `.laiath/tasks/<t>/entries.jsonl` and `.laiath/.entries/*` ----
ENT = ROOT + "/.laiath/tasks/t1/entries.jsonl"
ENT_S = ROOT + "/.laiath/.entries/sess-1.jsonl"


@pytest.mark.parametrize("cmd", [
    "echo x >> " + ENT,
    "echo x > .laiath/tasks/t1/entries.jsonl",
    "echo x | tee -a " + ENT_S,
    "sed -i 's/a/b/' .laiath/tasks/t1/entries.jsonl",
    "cp /tmp/x " + ENT_S,
    "rm -f .laiath/.entries/sess-1.jsonl",
    "rm -rf .laiath/.entries",
    "truncate -s 0 .laiath/tasks/t1/entries.jsonl",
    "cd .laiath/tasks/t1 && echo x >> entries.jsonl",
])
def test_entries_bash_write_forms_denied(cmd):
    o = run(bash(cmd, "debug", cwd=ROOT))
    assert denied(o) and "entries_state" in o["permissionDecisionReason"] and "NEXT:" in o["permissionDecisionReason"]


@pytest.mark.parametrize("tool", ["Write", "Edit", "MultiEdit"])
@pytest.mark.parametrize("path", [ENT, ENT_S])
def test_entries_file_tools_denied(tool, path):
    assert denied(run(write(path, tool)))


@pytest.mark.parametrize("cmd", [
    "cat .laiath/tasks/t1/entries.jsonl",
    "grep -c prompt .laiath/.entries/sess-1.jsonl",
    "jq . .laiath/tasks/t1/entries.jsonl | head",
    "cat \"$(ls .laiath/tasks/t1/entries.jsonl)\"",                                  # `$(` in a read
    # HOOK-CHANGE-TRIAGE 2026-11-29 scratch-location: protected-path-gate.py now denies a write under /tmp; failure was an incidental /tmp destination in this fixture (the test is about honest entries commands); verdict: TEST-WRONG; evidence: scratch rule .claude/rules/environment-and-shell.md Temp & scratch; action: destination moved to a repo path.
    "cp .laiath/tasks/t1/entries.jsonl docs/backup.jsonl",                           # entries file as source
    "echo entries.jsonl > docs/note.txt",                                             # text that mentions the name
    "git commit -m 'rm entries.jsonl and >> .entries'",
    "python3 .laiath/scripts/entries.py add --text hello",                            # the sanctioned writer
    "echo x > docs/entries.jsonl",                                                    # same name elsewhere
    "cd docs/work && echo x >> entries.jsonl",
    "echo 'unterminated >> .laiath/.entries/s.jsonl",                                 # malformed quoting: text only
    "cat ) .laiath/tasks/t1/entries.jsonl &&& ((",                                    # malformed
    "ls .laiath/.entries/",
])
def test_entries_honest_commands_allowed(cmd):
    assert not denied(run(bash(cmd, "debug", cwd=ROOT)))


def test_entries_other_files_allowed():
    assert not denied(run(write(ROOT + "/.laiath/tasks/t1/prd.md")))
    assert not denied(run(write(ROOT + "/tmp/entries.jsonl")))


def test_entries_fail_open_on_garbage_payload():
    assert run({}, raw=b"not json") == {}
    assert not denied(run({"tool_name": "Bash", "tool_input": None}))


def test_helper_param_deny_names_followable_workaround():
    """w3b t300: a heredoc helper that opens its path parameter for write, called with a path the gate cannot read
    as a literal and a protected name in another call argument, stays denied; the NEXT text names the workarounds.
    (With a literal path at every call the helper is allowed: test_py_heredoc_helper_with_literal_paths_...)"""
    cmd = ("python3 - <<'E'\nimport sys\ndef sub(p,a,b):\n    s=open(p,encoding='utf-8').read(); "
           "open(p,'w',encoding='utf-8').write(s.replace(a,b))\nsub(sys.argv[1],'x','testset-integrity.jsonl')\nE")
    o = run(bash(cmd, "debug"))
    assert denied(o)
    why = o["permissionDecisionReason"]
    assert "validation_status.py" in why and "decide.py record" in why
    assert "keep the record name out of the command" in why and "path parameter" in why and "literal path" in why
    # HOOK-CHANGE-TRIAGE hook-message-contract: protected-path-gate.py shortened the helper-parameter deny to "keep the record name out of the command";
    # failure was "assert 'does not contain the record name' in why" after the wording moved;  verdict: TEST-WRONG;
    # evidence: SID-009 M1 (one imperative correction) and M2 (400 B per line), the second of which is the new assertion here; action: test edited.
    assert all(len(line.encode("utf-8")) <= 400 for line in why.splitlines())

# ---- a Python heredoc edit helper whose path is a parameter (`def rep(f, o, n): Path(f).write_text(...)`) ----
REC = "escalations" + ".jsonl"
REP_DEF = ("from pathlib import Path\n"
           "def rep(f, o, n):\n"
           "    p = Path(f); s = p.read_text(encoding='utf-8'); p.write_text(s.replace(o, n), encoding='utf-8')\n")


def _py_hd(body):
    return "python - <<'EOF'\n" + body + "EOF"


HELPER_TEXT_ONLY = [
    # the record name is only replacement text; every call passes a literal (or a literal-bound name) path
    REP_DEF + "rep('tests/t.py', '''    with (td / \"" + REC + "\").open(\"a\") as f:''', '''pass''')\n",
    REP_DEF + "D = 'docs/d.md'\nrep(D, 'see " + REC + "', 'see the record')\nrep(f='docs/e.md', o='rows of " + REC + "', n='x')\n",
]


HELPER_WRITES = [
    REP_DEF + "rep('.laiath/tasks/t/" + REC + "', 'a', 'b')\n",                    # the call passes the record
    REP_DEF + "D = '.laiath/tasks/t/" + REC + "'\nrep(D, 'a', 'b')\n",              # through a literal-bound name
    REP_DEF + "rep('.laiath/tasks/t/escalations' + '.jsonl', 'a', 'b')\n",          # a split literal
    REP_DEF + "rep(f='x/" + REC + "', o='a', n='b')\n",                             # a keyword argument
    REP_DEF + "import sys\nrep(sys.argv[1], '" + REC + "', 'b')\n",                 # an unknown path
    REP_DEF + "D = 'ok.md'\nD += '/../" + REC + "'\nrep(D, 'a', 'b')\n",            # the name is bound twice
    REP_DEF + "a = ['x/" + REC + "', 'a', 'b']\nrep(*a)\n",                         # a starred call
    REP_DEF + "g = rep\ng('x/" + REC + "', 'a', 'b')\nrep('ok.md', 'a', 'b')\n",   # the helper escapes as a value
    REP_DEF + "D = 'ok.md'\ndef go(D):\n    rep(D, 'a', 'b')\ngo('x/" + REC + "')\n",   # a parameter shadows a literal name
    REP_DEF + "D = 'ok.md'\nh = lambda D: rep(D, 'a', 'b')\nh('x/" + REC + "')\n",                  # a lambda argument shadows it
]


@pytest.mark.parametrize("body", HELPER_TEXT_ONLY)
def test_py_heredoc_helper_with_literal_paths_and_record_text_is_allowed(body):
    assert not denied(run(bash(_py_hd(body), "implement")))
    assert not denied(run(bash(_py_hd(body)), headless=True))


@pytest.mark.parametrize("body", HELPER_WRITES)
def test_py_heredoc_helper_that_may_write_the_record_is_denied(body):
    assert denied(run(bash(_py_hd(body), "implement")))


# Holes: asyncio subprocess calls, the python-open form of entries.jsonl, shutil.rmtree and importlib.import_module are
# judged like their subprocess / open / remove / __import__ counterparts. Each denied form has an allowed control (read-only mention, safe operand) so
# the test fails if the judge denies everything or nothing.
R03_PY_DENIED = [
    "python3 -c \"import asyncio; asyncio.run(asyncio.create_subprocess_shell('echo x >> .laiath/tasks/t/check-verdicts.jsonl'))\"",
    "python3 -c \"import asyncio; asyncio.run(asyncio.create_subprocess_exec('tee', '-a', '/w/escalations.jsonl'))\"",
    "python3 -c \"from asyncio import create_subprocess_shell as c; c('echo x > escalations.jsonl')\"",
    "python3 -c \"open('.laiath/tasks/t/entries.jsonl', 'a').write('x')\"",
    "python3 -c \"open('.laiath/tasks/t/check-verdicts.jsonl', 'a').write('x')\"",
    "python3 -c \"import pathlib; pathlib.Path('.laiath/tasks/t/entries.jsonl').write_text('x')\"",
    "python3 -c \"import shutil; shutil.rmtree('/x/escalations.jsonl')\"",
    "python3 -c \"import shutil, sys; shutil.rmtree(sys.argv[1]); print('escalations.jsonl')\" x",
    "python3 -c \"import shutil; f = shutil.rmtree; f('/x/y'); print('escalations.jsonl')\"",
    "python3 -c \"import importlib; importlib.import_module('os').remove('/x/escalations.jsonl')\"",
    "python3 -c \"import importlib; m = importlib.import_module('o' + 's'); m.remove('/x/y'); print('escalations.jsonl')\"",
]
R03_PY_ALLOWED = [
    "python3 -c \"import asyncio; asyncio.run(asyncio.create_subprocess_exec('cat', 'escalations.jsonl'))\"",
    "python3 -c \"print(open('.laiath/tasks/t/entries.jsonl').read())\"",
    "python3 -c \"import shutil; shutil.rmtree('/x/build'); print('escalations.jsonl')\"",
    "python3 -c \"import importlib; print(importlib.import_module('os').path.exists('escalations.jsonl'))\"",
    "cat .laiath/tasks/t/entries.jsonl | head -3",
    "grep -c x .laiath/tasks/t/check-verdicts.jsonl",
]


# HOOK-CHANGE-TRIAGE 2026-11-28: protected-path-gate.py judges asyncio subprocess, python open of entries.jsonl, shutil.rmtree and importlib.import_module like their counterparts, and a bare .laiath rm in a nested cwd; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, protected-path-gate.py; these tests only add checks; action: test added.
@pytest.mark.parametrize("cmd", R03_PY_DENIED)
def test_r03_python_forms_on_protected_records_are_denied(cmd):
    assert denied(run(bash(cmd, "implement")))
    assert denied(run(bash(cmd), headless=True))


@pytest.mark.parametrize("cmd", R03_PY_ALLOWED)
def test_r03_read_only_mention_or_safe_operand_is_allowed(cmd):
    assert not denied(run(bash(cmd, "implement")))
    assert not denied(run(bash(cmd), headless=True))


# HOOK-CHANGE-TRIAGE 2026-11-28: protected-path-gate.py judges asyncio subprocess, python open of entries.jsonl, shutil.rmtree and importlib.import_module like their counterparts, and a bare .laiath rm in a nested cwd; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, protected-path-gate.py; these tests only add checks; action: test added.
def test_r03_entries_python_write_names_the_entries_writer():
    o = run(bash("python3 -c \"open('.laiath/tasks/t/entries.jsonl', 'a').write('x')\"", "implement"))
    assert denied(o) and "entries.py" in o["permissionDecisionReason"]


@pytest.mark.parametrize("cmd, cwd, want", [
    ("cd .claude/hooks/tests && rm -rf .laiath", ROOT, False),      # a known nested working directory resolves the bare `.laiath` to that directory's own
    ("rm -rf .laiath", ROOT + "/.claude/hooks/tests", False),
    ("rm -rf .laiath", ROOT, True),                                  # from the project root it is the owned tree
])
# HOOK-CHANGE-TRIAGE 2026-11-28: protected-path-gate.py judges asyncio subprocess, python open of entries.jsonl, shutil.rmtree and importlib.import_module like their counterparts, and a bare .laiath rm in a nested cwd; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, protected-path-gate.py; these tests only add checks; action: test added.
def test_r03_bare_laiath_rm_in_a_nested_cwd(cmd, cwd, want):
    assert denied(run(bash(cmd, "implement", cwd=cwd))) is want
