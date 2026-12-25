# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for headless-main-gate.py (V06 unit cases, V07 replay)."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[1] / "headless-main-gate.py"
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "newtest5" / "main_calls.jsonl"
PD = "/work/laiath"

spec = importlib.util.spec_from_file_location("headless_main_gate", HOOK)
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def run_hook(payload, headless=True):
    env = dict(os.environ)
    env.pop("LAIATH_HEADLESS_GOAL", None)
    if headless:
        env["LAIATH_HEADLESS_GOAL"] = "1"
    env["CLAUDE_PROJECT_DIR"] = PD
    r = subprocess.run(
        [sys.executable, str(HOOK)], input=json.dumps(payload).encode(),
        capture_output=True, env=env, timeout=30,
    )
    assert r.returncode == 0
    return r.stdout.decode().strip()


def bash(cmd, **kw):
    return {"tool_name": "Bash", "tool_input": {"command": cmd}, **kw}


def test_headless_unset_no_output():
    assert run_hook(bash("cargo build"), headless=False) == ""


def test_subagent_no_output():
    assert run_hook(bash("cargo build", agent_id="a1")) == ""


def test_main_denied_json_shape():
    out = json.loads(run_hook(bash("cargo build")))
    h = out["hookSpecificOutput"]
    assert h["permissionDecision"] == "deny"
    assert h["permissionDecisionReason"].startswith("headless-main-gate:")


DENY_BASH = [
    "cd /work/laiath/laiath ; timeout 400 cargo build --features sycl,http",
    "grep -n x /work/laiath/laiath/crates/a/src/b.rs",
    "cd .laiath/tasks/T/scenarios && sed -n '1,50p' canary.py",
    "sed -i 's/a/b/' .laiath/tasks/T/scenarios/fixtures/x.log",
    '/work/scripts/remote_client_exec.sh "cd /work/repo && tail server.log"',
    '"$LAIATH_GPU_EXEC" "cat > /work/repo/x.rs"',
    "find /work/laiath -iname x",
]

ALLOW_BASH = [
    'python3 .laiath/scripts/subtasks.py set t5 --evidence "cargo test ... radix.rs:12"',
    "git add laiath/crates/a.rs && git commit -m \"$(cat <<'EOF'\nfix radix.rs\n\nEOF\n)\"",
    "git diff -- laiath/crates/x.rs",
    "tail -60 /tmp/claude-1000/-w/s/tasks/abc.output",
    "sleep 240; echo done",
    "for i in $(seq 1 27); do if [ -f .laiath/tasks/T/runs/x.log ] && grep -q X "
    ".laiath/tasks/T/runs/x.log; then break; fi; sleep 10; done",
    'echo "abc',  # unbalanced quote -> fail open
    "cat .laiath/tasks/T/prd.md",
]


@pytest.mark.parametrize("cmd", DENY_BASH)
def test_bash_deny(cmd):
    assert gate.bash_verdict(cmd, PD)


@pytest.mark.parametrize("cmd", ALLOW_BASH)
def test_bash_allow(cmd):
    assert gate.bash_verdict(cmd, PD) is None


def test_is_source():
    assert gate.is_source("laiath/crates/x/src/y.rs", PD)
    assert gate.is_source("/work/laiath/laiath/engines.toml", PD)
    assert gate.is_source(".laiath/tasks/T/scenarios/common.py", PD)
    assert not gate.is_source(".laiath/scripts/subtasks.py", PD)
    assert not gate.is_source(".laiath/tasks/T/plan.md", PD)
    assert not gate.is_source("docs/architecture/authoritative-architecture.md", PD)


def _v(name, **ti):
    return gate.verdict({"tool_name": name, "tool_input": ti})


def test_tool_verdicts(monkeypatch):
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", PD)
    assert _v("Read", file_path="laiath/crates/x/src/y.rs")
    assert _v("Edit", file_path=".laiath/tasks/T/scenarios/common.py")
    assert _v("Grep", pattern="x")  # no path = repo root
    assert _v("Grep", pattern="x", path="laiath/crates")
    assert "explicit non-root `path`" in _v("Grep", pattern="x")
    assert "explicit non-root `path`" in _v("Glob", pattern="*.md", path=".")
    assert "research" in _v("Grep", pattern="x", path="laiath/crates")
    assert _v("Read", file_path=".laiath/tasks/T/plan.md") is None
    assert _v("Edit", file_path=".laiath/tasks/T/debug-graph.json") is None
    assert _v("Edit", file_path="docs/architecture/authoritative-architecture.md") is None


def test_replay(monkeypatch, capsys):
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", PD)
    rows = [json.loads(l) for l in FIXTURE.read_text(encoding="utf-8").splitlines() if l.strip()]
    book = [r for r in rows if r["label"] == "book"]
    explore = [r for r in rows if r["label"] == "explore"]
    den = lambda r: bool(gate.verdict({"tool_name": r["tool_name"], "tool_input": r["tool_input"]}))
    fp = [r["idx"] for r in book if den(r)]
    hit = sum(den(r) for r in explore)
    with capsys.disabled():
        print(f"REPLAY book_fp={len(fp)}/{len(book)} explore_recall={hit}/{len(explore)} fp_idx={fp}")
    assert not fp
    assert hit / len(explore) >= 0.90
    sleeps = [r for r in rows if r["label"] == "sleep_no_timeout"]
    assert sleeps and all(den(r) for r in sleeps)


SLEEP_ROWS = {
    "sleep_240_no_timeout_denies": ("sleep 240; echo done", None, "timeout` parameter = 300000"),
    "sleep_250_timeout_300000_allows": ("sleep 250; echo tick", 300000, None),
    "sleep_600_denies_split": ("sleep 600", 600000, "split"),
    "sleep_in_echo_string_allows": ('echo "sleep 300"', None, None),
    "sleep_5_allows": ("sleep 5; echo x", None, None),
}


def _sleep_row(row):
    def t(monkeypatch):
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", PD)
        cmd, tmo, expect = SLEEP_ROWS[row]
        ti = {"command": cmd, **({"timeout": tmo} if tmo else {})}
        v = gate.verdict({"tool_name": "Bash", "tool_input": ti})
        if expect is None:
            assert v is None
        else:
            assert v and expect in v
    t.__name__ = "test_" + row
    return t


for _row in SLEEP_ROWS:
    globals()["test_" + _row] = _sleep_row(_row)


def test_subagent_sleep_no_output():
    assert run_hook(bash("sleep 240; echo done", agent_id="a1")) == ""


VDIR = ".laiath/tasks/T"


def test_main_record_cli_denied():
    for c in (f"python .laiath/scripts/check_verdict.py record {VDIR} --mode gate --sha abc1234 --verdict clear",
              f"cd x && python3 .laiath/scripts/check_verdict.py record {VDIR} --mode review"):
        assert "check" in gate.verdict(bash(c))


def test_main_write_verdict_file_denied():
    for tool in ("Write", "Edit", "MultiEdit"):
        assert _v(tool, file_path=f"{VDIR}/check-verdicts.jsonl", content="x")


def test_main_redirect_into_verdict_file_denied():
    assert _v("Bash", command=f"echo '{{}}' >> {VDIR}/check-verdicts.jsonl")
    assert _v("Bash", command=f"echo x | tee -a {VDIR}/check-verdicts.jsonl")


def test_main_subtasks_verdict_evidence_denied():
    assert _v("Bash", command="python .laiath/scripts/subtasks.py set t5 --evidence 'verdict=clear'")
    assert _v("Bash", command="python .laiath/scripts/subtasks.py set t5 --evidence 'ok'") is None


def test_main_plan_escalation_resolved_denied():
    assert _v("Write", file_path=f"{VDIR}/plan.md", content="x ESCALATION-RESOLVED t1")
    assert _v("Edit", file_path=f"{VDIR}/plan.md", old_string="a", new_string="ESCALATION-RESOLVED")
    assert _v("Write", file_path=f"{VDIR}/plan.md", content="plain") is None


PLAN_WRITES = [
    f"sed -i 's/a/b/' {VDIR}/plan.md",
    f"sed -i.bak s/a/b/ {VDIR}/plan.md",
    f"sed --in-place s/a/b/ {VDIR}/plan.md",
    f"cat >> {VDIR}/plan.md <<'EOF'\nnote\nEOF",
    f"echo note > {VDIR}/plan.md",
    f"echo note &> {VDIR}/plan.md",
    f"printf x | tee -a {VDIR}/plan.md",
    f"cp /tmp/p.md {VDIR}/plan.md",
    f"cd {VDIR} && sed -i s/a/b/ plan.md",
    f"true; perl -pi -e 's/a/b/' {VDIR}/plan.md",
]
PLAN_READS = [
    f"sed -n 1,20p {VDIR}/plan.md",
    f"cat {VDIR}/plan.md",
    f"cat {VDIR}/plan.md > out.txt",
    f"grep -n Q1 {VDIR}/plan.md 2>&1",
    f"cp {VDIR}/plan.md /tmp/plan-copy.md",
    f"tee out.txt < {VDIR}/plan.md",   # check review: the plan is read as stdin, the tee target is another file
    f"echo 'a note: sed -i x {VDIR}/plan.md'",
    "sed -i s/a/b/ .claude/agents/plan.md",
]


# HOOK-CHANGE-TRIAGE 2026-11-28: headless-main-gate.py denies a Bash write of a task plan.md for main (plan-bash-edit); failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, headless-main-gate.py; these tests only add checks; action: test added.
def test_main_bash_plan_md_write_denied():
    # sed -i, cat >>, redirects, tee and cp into a task plan.md are denied for main (agent id absent)
    for c in PLAN_WRITES:
        r = _v("Bash", command=c)
        assert r and "plan-bash-edit" in r, c


# HOOK-CHANGE-TRIAGE 2026-11-28: headless-main-gate.py denies a Bash write of a task plan.md for main (plan-bash-edit); failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, headless-main-gate.py; these tests only add checks; action: test added.
def test_main_bash_plan_md_reads_and_other_files_allowed():
    # control: reads, a quoted mention and a non-task plan.md are not the denied write
    for c in PLAN_READS:
        r = _v("Bash", command=c)
        assert not r or "plan-bash-edit" not in r, c


# HOOK-CHANGE-TRIAGE 2026-11-28: headless-main-gate.py denies a Bash write of a task plan.md for main (plan-bash-edit); failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, headless-main-gate.py; these tests only add checks; action: test added.
def test_main_write_edit_plan_md_still_allowed():
    # coordination notes through Write/Edit stay allowed
    assert _v("Write", file_path=f"{VDIR}/plan.md", content="plain") is None
    assert _v("Edit", file_path=f"{VDIR}/plan.md", old_string="a", new_string="b") is None


def test_subagent_bash_plan_md_write_allowed():
    assert run_hook(bash(f"sed -i s/a/b/ {VDIR}/plan.md", agent_id="a1")) == ""


def test_subagent_record_allowed():
    c = f"python .laiath/scripts/check_verdict.py record {VDIR} --mode gate --sha abc1234 --verdict clear"
    assert run_hook(bash(c, agent_id="a1")) == ""
    assert run_hook({"tool_name": "Write", "tool_input": {"file_path": f"{VDIR}/check-verdicts.jsonl"},
                     "agent_id": "a1"}) == ""


def test_main_show_allowed():
    assert _v("Bash", command=f"python .laiath/scripts/check_verdict.py show {VDIR}") is None
    assert _v("Read", file_path=f"{VDIR}/check-verdicts.jsonl") is None


SCOPE_DIR = ".laiath/tasks/T/scope"


def test_main_scope_json_write_deferred_denied(monkeypatch):
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", PD)
    for f in ("scope.json", "scope.seal.json"):
        for tool in ("Write", "Edit", "MultiEdit"):
            r = _v(tool, file_path=f"{SCOPE_DIR}/{f}", content="x", new_string="x")
            assert r and "plan" in r
    assert _v("NotebookEdit", notebook_path=f"{SCOPE_DIR}/scope.json")
    assert _v("Write", file_path=f"{SCOPE_DIR}/request.md", content="x") is None
    payload = {"tool_name": "Edit", "agent_id": "a1",
               "tool_input": {"file_path": f"{SCOPE_DIR}/scope.json", "new_string": "x"}}
    assert run_hook(payload) == ""


def test_main_deferred_row_plan_md_denied(monkeypatch):
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", PD)
    p = ".laiath/tasks/T/plan.md"
    row = "## Deferred decisions\n| Q1 | exclude | exclude | by: auto-decide | basis |\n"
    for r in (_v("Write", file_path=p, content=row), _v("Edit", file_path=p, new_string=row, old_string="a")):
        assert r and "plan" in r
    assert _v("Edit", file_path=p, new_string="| R1 | req |\n", old_string="a") is None


def test_main_seal_bash_deferred_denied(monkeypatch):
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", PD)
    assert _v("Bash", command="python .laiath/scripts/scope_validate.py .laiath/tasks/T --gate --seal")
    assert _v("Bash", command=f"echo x > {SCOPE_DIR}/scope.json")
    assert _v("Bash", command=f"echo x | tee {SCOPE_DIR}/scope.seal.json")
    assert _v("Bash", command="python .laiath/scripts/scope_validate.py .laiath/tasks/T --gate") is None


VS = "python3 .laiath/scripts/validation_status.py"


@pytest.mark.parametrize("cmd", [
    VS + " run .laiath/tasks/t --tier smoke",
    "cd x && " + VS + " run t id",
    "python .laiath/scripts/validation_status.py --quiet run t",
    "bash -c '" + VS + " run t'",
    "sh -c \"cd x; " + VS + " run t\"",
])
def test_run_denied(cmd):
    out = run_hook(bash(cmd))
    assert "dispatch `runner`" in out and "deny" in out


def test_main_gate_denies_detached_run():
    """Regression pin (DA-9): main's `run ... --detach` is still denied by run_verdict.

    Pre-fix failure: none at base (code unchanged); this fails if a future edit adds a
    `--detach` carve-out to run_verdict, which would let main run sweeps itself."""
    out = run_hook(bash(VS + " run .laiath/tasks/t --detach"))
    assert "dispatch `runner`" in out and "deny" in out
    assert gate.run_verdict(VS + " run t --detach") is not None


def test_run_denied_via_script(tmp_path):
    s = tmp_path / "x.sh"
    s.write_text("#!/bin/sh\necho hi\n" + VS + " run t id\n")
    for cmd in ("bash %s" % s.as_posix(), "sh %s" % s.as_posix()):
        assert "dispatch `runner`" in run_hook(bash(cmd))
    s.chmod(0o755)
    assert "dispatch `runner`" in run_hook(bash(s.as_posix()))


@pytest.mark.parametrize("fmt", [
    "timeout 3000 bash {f}", "nohup bash {f}", "X=1 bash {f}", "env X=1 sh {f}",
    "time bash {f}", "for i in 1; do bash {f}; done", "source {f}", ". {f}",
])
def test_run_denied_via_wrapped_script(tmp_path, fmt):
    s = tmp_path / "w.sh"
    s.write_text("#!/bin/sh\n" + VS + " run t id\n")
    out = run_hook(bash(fmt.format(f=s.as_posix())))
    assert "dispatch `runner`" in out and "deny" in out


def test_run_wrapped_script_without_run_allowed(tmp_path):
    s = tmp_path / "ok.txt"
    s.write_text("#!/bin/sh\n" + VS + " lint t\n")
    for fmt in ("timeout 30 bash {f}", "source {f}", "nohup bash /nonexistent/m.sh"):
        assert run_hook(bash(fmt.format(f=s.as_posix()))) == ""


_RUN_LINE = "python3 .laiath/scripts/validation_status.py run t V06\n"
_SHELL_FORMS = [
    "exec bash {f}", "command bash {f}", "nice bash {f}", "nice -n 5 bash {f}", "stdbuf -oL bash {f}",
    "sudo bash {f}", "env -i bash {f}", "env -u X bash {f}", "time -p bash {f}", "timeout -k 5 300 bash {f}",
]
_STDIN_FORMS = ["bash < {f}", "sh -s < {f}", "cat {f} | bash", "xargs -a {f} -I{{}} sh -c {{}}"]


# HOOK-CHANGE-TRIAGE 2026-12-23: headless-main-gate.py deny texts now name `executor` next to `runner` (RUN_REASON, DENY_REASON, _specific_deny); the `dispatch `runner`` assertions above stay valid (text keeps that token); verdict: ADDED; action: tests added.
def test_run_deny_names_executor_and_runner():
    out = run_hook(bash(VS + " run .laiath/tasks/t --tier smoke"))
    # HOOK-CHANGE-TRIAGE 2026-12-24: deny text drops the "4 min" figure and cites the waiting-time playbook; verdict: TEST-WRONG; action: assertion updated.
    assert "dispatch `runner`" in out and "`executor`" in out and "waiting-time-playbook" in out


def test_bash_source_deny_names_executor_and_runner():
    out = run_hook(bash("cargo build"))
    assert "`runner`" in out and "`executor`" in out and "`research`" in out


@pytest.mark.parametrize("fmt", _SHELL_FORMS + _STDIN_FORMS)
def test_run_denied_via_shell_wrapper_or_stdin(tmp_path, fmt):
    f = tmp_path / "r.txt"
    f.write_text(_RUN_LINE)
    out = run_hook(bash(fmt.format(f=f.as_posix())))
    assert "dispatch `runner`" in out and "deny" in out


@pytest.mark.parametrize("flag", ["-lc", "-euc", "-c"])
@pytest.mark.parametrize("sh", ["bash", "sh"])
def test_run_denied_via_combined_c_flag(sh, flag):
    out = run_hook(bash(f"{sh} {flag} '{VS} run t V06'"))
    assert "dispatch `runner`" in out and "deny" in out


@pytest.mark.parametrize("fmt", _SHELL_FORMS + _STDIN_FORMS)
def test_run_shell_wrapper_without_run_line_allowed(tmp_path, fmt):
    f = tmp_path / "ok.txt"
    f.write_text("python3 .laiath/scripts/validation_status.py lint t\n")
    assert run_hook(bash(fmt.format(f=f.as_posix()))) == ""


_INLINE_FORMS = [
    "echo '{r}' | bash", "printf '%s\n' '{r}' | sh", "bash <<EOF\n{r}\nEOF",
    "bash -o pipefail {f}", "bash /dev/stdin < {f}", "bash - < {f}",
    "zsh {f}", "dash {f}", "ksh {f}", "bash -- {f}", 'bash -c "$(cat {f})"', "bash -c \"`cat {f}`\"",
]


def _inline_cmd(fmt, f, r):
    return fmt.format(f=f.as_posix(), r=r)


@pytest.mark.parametrize("fmt", _INLINE_FORMS + ["bash {f} -c x"])
def test_run_denied_via_inline_or_operand_forms(tmp_path, fmt):
    f = tmp_path / "r.txt"
    f.write_text(_RUN_LINE)
    out = run_hook(bash(_inline_cmd(fmt, f, VS + " run t V06")))
    assert "dispatch `runner`" in out and "deny" in out


@pytest.mark.parametrize("fmt", _INLINE_FORMS + ["bash {f} -c x", "echo '{r}'", "cat <<EOF\n{r}\nEOF"])
def test_run_inline_or_operand_forms_without_run_allowed(tmp_path, fmt):
    f = tmp_path / "ok.txt"
    f.write_text("python3 .laiath/scripts/validation_status.py lint t\n")
    r = VS + (" run t V06" if fmt in ("echo '{r}'", "cat <<EOF\n{r}\nEOF") else " lint t")
    assert run_hook(bash(_inline_cmd(fmt, f, r))) == ""


_HASH_PREFIXES = ["echo a#b; ", "echo $#; ", "echo ${x#y}; ", "echo a\\\n#b; ", "echo `echo a # c`; ", "# note\n"]


@pytest.mark.parametrize("prefix", _HASH_PREFIXES)
def test_run_denied_after_hash_inside_a_word(prefix):
    """A `#` inside a word (or a comment line before the call) hides none of the words after it from the stdin scan."""
    text = prefix + "echo '" + VS + " run t' | bash"
    # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG (the earlier test set did not pin the changed scan); evidence:
    # docs/standards/hook-script-programming-standard.md section 8 M1; the command splitter of headless-main-gate.py used to drop
    # everything after any `#` as a comment, so a `#` inside a word hid a later `run` call from the stdin scan; it now treats `#` as a
    # comment only at the start of a word; action: this test is added and expects the scan to see the call.
    assert gate._run_in_named_files(text, "", 0) is True
    assert "dispatch `runner`" in run_hook(bash(text))


@pytest.mark.parametrize("text", [
    "# echo '" + VS + " run t' | bash\necho done",
    "echo a \\\n#b; echo '" + VS + " run t' | bash",
])
def test_run_named_only_in_a_comment_allowed(text):
    # same change as in the test above (a `#` now starts a comment only at the start of a word), and this test is added with it;
    # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG; evidence: docs/standards/hook-script-programming-standard.md section 8 M1; action: pins that a call named only in a real comment stays allowed.
    assert gate._run_in_named_files(text, "", 0) is False
    assert run_hook(bash(text)) == ""


def test_run_script_heredoc_stripped_allowed(tmp_path):
    s = tmp_path / "y.sh"
    s.write_text("cat <<EOF\n" + VS + " run t\nEOF\n")
    assert run_hook(bash("bash %s" % s.as_posix())) == ""


@pytest.mark.parametrize("cmd", [
    VS + " lint t",
    VS + " promote t --target a",
    VS + " impact t --target a",
    "bash /nonexistent/missing.sh",
    "echo validation_status.py run",
])
def test_run_allowed(cmd):
    assert run_hook(bash(cmd)) == ""


RUN = "python3 .laiath/scripts/validation_status.py run t V06"


@pytest.mark.parametrize("cmd", [
    'which bash && echo "RUN"',
    'git commit -m "RUN"; command -v sh',
    'type bash; git log --grep "RUN"',
])
def test_run_allowed_shell_name_as_which_arg(cmd):
    assert run_hook(bash(cmd)) == ""


@pytest.mark.parametrize("cmd", [
    "echo '" + RUN + "' | bash",
    "bash -c '" + RUN + "'",
    "command bash -c '" + RUN + "'",
])
def test_run_still_denied_shell_exec(cmd):
    assert "deny" in run_hook(bash(cmd))


@pytest.mark.parametrize("cmd", [
    VS + " repo-ult .laiath/tasks/t",
    "cd x && " + VS + " repo-ult t",
    "bash -c '" + VS + " repo-ult t'",
])
def test_repo_ult_denied_for_main(cmd):
    out = run_hook(bash(cmd))
    assert "REPO-ULT: <task>" in out and "deny" in out


@pytest.mark.parametrize("cmd", [
    VS + " summary t",
    VS + " lint t",
    VS + " repo-ult --help",
])
def test_repo_ult_neighbours_allowed(cmd):
    assert run_hook(bash(cmd)) == ""


def test_run_allowed_for_subagent():
    assert run_hook(bash(VS + " run t id", agent_id="a1")) == ""
