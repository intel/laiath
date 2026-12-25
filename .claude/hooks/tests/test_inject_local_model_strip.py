# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V05: inject-subagent-context.py drops a dispatch `model:` for local agent types.

Env LAIATH_LOCAL_AGENT_TYPES (comma list) names the agent types pinned to the local
model through --agents; an Agent call of such a type must come out of the hook as an
`updatedInput` without `model` (plan.md C-HOOK), on every exit path. Each test runs the
hook as registered (`python -I -S <hook>`), one subprocess per call, against a scratch
repo. No loops, no re-invocation: terminates by construction.
"""

import json
import os
import subprocess
import sys

from _hookharness import HOOKS_DIR, _scratch_repo

HOOK = os.path.join(HOOKS_DIR, "inject-subagent-context.py")
ENV_KEY = "LAIATH_LOCAL_AGENT_TYPES"


def run_hook(subagent_type, model, local_types, cwd=None):
    """Return (stdout_json_or_None, stderr, input_dict) for one Agent dispatch."""
    tool_input = {"subagent_type": subagent_type, "description": "d", "prompt": "do the thing"}
    if model is not None:
        tool_input["model"] = model
    cwd = cwd or _scratch_repo()
    os.makedirs(os.path.join(cwd, "telemetry_local"), exist_ok=True)  # append_event writes only into an existing dir
    payload = {"tool_name": "Agent", "tool_input": tool_input, "cwd": cwd}
    env = {k: v for k, v in os.environ.items() if k != ENV_KEY}
    env["CLAUDE_PROJECT_DIR"] = cwd
    if local_types is not None:
        env[ENV_KEY] = local_types
    p = subprocess.run([sys.executable, "-I", "-S", HOOK], input=json.dumps(payload),
                       text=True, capture_output=True, env=env, timeout=60)
    assert p.returncode == 0, p.stderr
    out = p.stdout.strip()
    return (json.loads(out) if out else None), p.stderr, tool_input


def notes(cwd):
    """`hook.note` rows `_hook_errors.append_event` wrote under the scratch CLAUDE_PROJECT_DIR."""
    path = os.path.join(cwd, "telemetry_local", "events.ndjson")
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [r for r in rows if r.get("event_name") == "hook.note"]


def updated(decision):
    hso = decision["hookSpecificOutput"]
    assert hso["permissionDecision"] == "allow"
    return hso["updatedInput"]


def test_strip_model_for_listed_type():
    cwd = _scratch_repo()
    dec, err, ti = run_hook("research", "sonnet", "research,runner", cwd)
    ui = updated(dec)
    assert "model" not in ui
    assert ui["prompt"] != ti["prompt"] and "do the thing" in ui["prompt"]  # context injected as today
    assert ui["subagent_type"] == "research" and ui["description"] == "d"
    # HOOK-CHANGE-TRIAGE: was `"dropped model=... " in err` (stderr text); verdict: HOOK-WRONG (stderr is no model or user channel);
    # evidence: inject-subagent-context.py _emit_and_exit now records the note via _hook_errors.record_note, stdout/stderr stay clean.
    assert err.strip() == ""  # the strip is visible as the missing "model" key above
    assert [n for n in notes(cwd) if n["key"] == "local-strip"]  # the strip note is recorded
    # control: with the env unset the same call keeps its model
    base, base_err, _ = run_hook("research", "sonnet", None, cwd)
    assert updated(base)["model"] == "sonnet" and "dropped model" not in base_err
    assert {k: v for k, v in updated(base).items() if k != "model"} == ui


def test_strip_on_early_exit_path():
    # runner and executor are in AGENTS_ALL but have no task context in a bare scratch repo: no injection, the strip still applies
    cwd = _scratch_repo()
    dec, err, ti = run_hook("runner", "sonnet", "research,runner", cwd)
    ui = updated(dec)
    assert ui == {k: v for k, v in ti.items() if k != "model"}
    # HOOK-CHANGE-TRIAGE: was `"dropped model=... " in err` (stderr text); verdict: HOOK-WRONG (stderr is no model or user channel);
    # evidence: inject-subagent-context.py _emit_and_exit now records the note via _hook_errors.record_note, stdout/stderr stay clean.
    assert err.strip() == ""
    assert [n for n in notes(cwd) if n["key"] == "local-strip"]  # the strip note is recorded
    # control: unset env stays silent on this path
    base, _, _ = run_hook("runner", "sonnet", None, cwd)
    assert base is None


# HOOK-CHANGE-TRIAGE 2026-12-23: inject-subagent-context.py puts `executor` in AGENTS_ALL and serves it from the runner branch (get_runner_context); failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff AGENT_EXECUTOR; tests added, the runner assertions above are unchanged.
def test_executor_strip_and_no_task_silent():
    cwd = _scratch_repo()
    dec, err, ti = run_hook("executor", "haiku", "research,executor", cwd)
    assert updated(dec) == {k: v for k, v in ti.items() if k != "model"}
    assert [n for n in notes(cwd) if n["key"] == "local-strip"]
    base, _, _ = run_hook("executor", "haiku", None, cwd)
    assert base is None  # no task context in a bare scratch repo: silent, as for runner


def _task_repo():
    cwd = _scratch_repo()
    scope = os.path.join(cwd, ".laiath", "tasks", "item-one", "scope")
    os.makedirs(scope)
    with open(os.path.join(scope, "machine-facts.json"), "w", encoding="utf-8") as f:
        f.write('{"target": {"exec": "local"}}')
    return cwd


def _dispatch_prompt(agent, cwd):
    tool_input = {"subagent_type": agent, "description": "d",
                  "prompt": "SUBTASK: .laiath/tasks/item-one/x\nrun it"}
    os.makedirs(os.path.join(cwd, "telemetry_local"), exist_ok=True)
    payload = {"tool_name": "Agent", "tool_input": tool_input, "cwd": cwd}
    env = {k: v for k, v in os.environ.items() if k != ENV_KEY}
    env["CLAUDE_PROJECT_DIR"] = cwd
    p = subprocess.run([sys.executable, "-I", "-S", HOOK], input=json.dumps(payload),
                       text=True, capture_output=True, env=env, timeout=60)
    assert p.returncode == 0, p.stderr
    out = p.stdout.strip()
    return updated(json.loads(out))["prompt"] if out else None


def test_executor_receives_runner_injection():
    cwd = _task_repo()
    runner = _dispatch_prompt("runner", cwd)
    executor = _dispatch_prompt("executor", cwd)
    assert runner and "machine-facts.json" in runner
    assert executor and "machine-facts.json" in executor
    assert "Injected Task Context (executor)" in executor
    assert executor.replace("(executor)", "(runner)") == runner  # same injection, only the label differs


def test_unknown_agent_type_still_silent():
    # control: an agent type outside AGENTS_ALL gets no injection even with the same task context
    cwd = _task_repo()
    assert _dispatch_prompt("executor-nonexistent", cwd) is None


def test_unlisted_type_unchanged():
    cwd = _scratch_repo()
    listed, err, _ = run_hook("plan", "sonnet", "research,runner", cwd)
    unset, _, _ = run_hook("plan", "sonnet", None, cwd)
    assert listed == unset and listed is not None
    assert updated(listed)["model"] == "sonnet"
    assert "dropped model" not in err
    # an empty env value behaves as unset
    empty, _, _ = run_hook("plan", "sonnet", "", cwd)
    assert empty == unset


def test_no_env_output_unchanged():
    cwd = _scratch_repo()
    dec, err, ti = run_hook("research", "sonnet", None, cwd)
    assert updated(dec)["model"] == "sonnet"
    assert err.strip() == ""
    silent, serr, _ = run_hook("runner", "sonnet", None, cwd)
    assert silent is None and serr.strip() == ""


def test_no_model_key_unchanged():
    cwd = _scratch_repo()
    dec, err, _ = run_hook("research", None, "research,runner", cwd)
    unset, _, _ = run_hook("research", None, None, cwd)
    assert dec == unset and "model" not in updated(dec)
    assert "dropped model" not in err
    silent, serr, _ = run_hook("runner", None, "research,runner", cwd)
    assert silent is None and "dropped model" not in serr


def test_strip_survives_exception(monkeypatch, capsys):
    """RT-7: an exception after the strip still emits the stripped input (allow, exit 0); without
    a strip note the exception propagates as before. In-process, one call per case, no loops."""
    import importlib.util
    import io

    spec = importlib.util.spec_from_file_location("inject_subagent_context_under_test", HOOK)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def boom(_root):
        raise RuntimeError("boom-after-strip")

    monkeypatch.setattr(mod, "get_current_task", boom)
    tool_input = {"subagent_type": "runner", "description": "d", "prompt": "do the thing", "model": "sonnet"}
    payload = json.dumps({"tool_name": "Agent", "tool_input": tool_input, "cwd": _scratch_repo()})

    monkeypatch.setenv(ENV_KEY, "runner")
    cwd = json.loads(payload)["cwd"]
    os.makedirs(os.path.join(cwd, "telemetry_local"))
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", cwd)
    monkeypatch.delenv("LAIATH_HOOK_REPLAY", raising=False)
    monkeypatch.setattr(sys, "stdin", io.StringIO(payload))
    try:
        mod.main()
    except SystemExit as e:
        assert e.code == 0
    else:
        raise AssertionError("main() returned without exiting")
    cap = capsys.readouterr()
    ui = json.loads(cap.out.strip())["hookSpecificOutput"]["updatedInput"]
    assert "model" not in ui and ui["prompt"] == "do the thing"
    # HOOK-CHANGE-TRIAGE: was `"dropped model=... " in err` (stderr text); verdict: HOOK-WRONG (stderr is no model or user channel);
    # evidence: inject-subagent-context.py _emit_and_exit now records the note via _hook_errors.record_note, stdout/stderr stay clean.
    assert cap.err.strip() == ""  # fault goes to record_note, not stderr
    keys = {n["key"] for n in notes(cwd)}
    assert {"local-strip", "main-exception"} <= keys

    # control: with the env unset the same exception propagates
    monkeypatch.delenv(ENV_KEY)
    monkeypatch.setattr(sys, "stdin", io.StringIO(payload))
    try:
        mod.main()
    except RuntimeError as e:
        assert "boom-after-strip" in str(e)
    else:
        raise AssertionError("RuntimeError was swallowed with no strip note")
