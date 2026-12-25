# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""inject-subagent-context.py tells `check` about the headless escalate cap up front.

After HEADLESS_ESCALATE_MAX escalates in a headless run the check context starts with
check_verdict.HEADLESS_CAP_NOTICE (review to the relaxed bar); otherwise it carries none.
The hook module is loaded by path and get_check_context called on a scratch task dir.
No loops, no re-invocation: terminates by construction.
"""

import importlib.util
import json
import os
import tempfile

from _hookharness import HOOKS_DIR, REPO_ROOT

HOOK = os.path.join(HOOKS_DIR, "inject-subagent-context.py")


def _load():
    spec = importlib.util.spec_from_file_location("inject_subagent_context_cap", HOOK)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _task(n_escalates):
    td = tempfile.mkdtemp(prefix="inject-cap-")
    rows = [{"ts": "2026-01-0%dT00:00:00Z" % (i + 1), "mode": "review", "sha": "0" * 40, "verdict": "escalate",
             "reason": "r" * 40, "fix": [], "gate_clear": None, "dirty": False} for i in range(n_escalates)]
    with open(os.path.join(td, "check-verdicts.jsonl"), "w", encoding="utf-8") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))
    return td


def _ctx(mod, td, headless, monkeypatch):
    monkeypatch.setenv("LAIATH_HEADLESS_GOAL", "1" if headless else "")
    return mod.get_check_context(REPO_ROOT, td)


def test_notice_first_after_cap_in_headless(monkeypatch):
    mod = _load()
    ctx = _ctx(mod, _task(2), True, monkeypatch)
    assert ctx.startswith("=== HEADLESS ESCALATE CAP ===")
    assert "relaxed bar" in ctx


def test_no_notice_below_cap_or_interactive(monkeypatch):
    mod = _load()
    assert "HEADLESS ESCALATE CAP" not in _ctx(mod, _task(1), True, monkeypatch)
    assert "HEADLESS ESCALATE CAP" not in _ctx(mod, _task(2), False, monkeypatch)


def test_finish_context_carries_notice_after_cap_in_headless(monkeypatch):
    mod = _load()
    monkeypatch.setenv("LAIATH_HEADLESS_GOAL", "1")
    # HOOK-CHANGE-TRIAGE hook-message-contract: inject-subagent-context.py get_finish_context now prepends the headless escalate cap notice as step 0;
    # failure was "no assertion covered the finish context, so a missing cap notice there passed unnoticed"; verdict: TEST-WRONG;
    # evidence: inject-subagent-context.py get_finish_context adds the notice when _headless_cap_notice is non-empty and the test pins both the headless and the interactive case; action: test added.
    ctx = mod.get_finish_context(REPO_ROOT, _task(2))
    assert ctx.startswith("=== HEADLESS ESCALATE CAP ===")
    monkeypatch.setenv("LAIATH_HEADLESS_GOAL", "")
    assert "HEADLESS ESCALATE CAP" not in mod.get_finish_context(REPO_ROOT, _task(2))


def test_injected_notice_is_the_single_owner_text(monkeypatch):
    # the injected notice is check_verdict.HEADLESS_CAP_NOTICE itself: the hook holds no second copy of the cap sentence
    # HOOK-CHANGE-TRIAGE hook-message-contract: the refusal line of check_verdict.py no longer repeats HEADLESS_CAP_NOTICE (line 1 names only the cap value, the notice stays in the injected context); verdict: TEST-WRONG; evidence: this test compares the hook's injected text to the notice constant, and the constant is not edited; action: every assertion below is unchanged.
    mod = _load()
    monkeypatch.setenv("LAIATH_HEADLESS_GOAL", "1")
    injected = mod._headless_cap_notice(REPO_ROOT, _task(2))
    import check_verdict  # on sys.path after the call above (the hook inserts the scripts dir)

    assert injected == check_verdict.HEADLESS_CAP_NOTICE
    monkeypatch.setenv("LAIATH_HEADLESS_GOAL", "")
    assert mod._headless_cap_notice(REPO_ROOT, _task(2)) is None
