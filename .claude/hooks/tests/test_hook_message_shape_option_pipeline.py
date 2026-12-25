# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shape test of the hook message contract (docs/standards/hook-script-programming-standard.md section 8, SID-009) for the option-pipeline hooks:
option-pipeline-dispatch (3 reasons), stop-gate (SubagentStop S5 and S3 holds, via _option_pipeline.py).
The other option-pipeline hooks emit no denial or block text."""
from __future__ import annotations

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from _hookharness import HOOKS_DIR, load_hook  # noqa: E402

LIMIT = 1300
# HOOK-CHANGE-TRIAGE 2026-11-30 stop block head names the hook: _option_pipeline.py head string of the SubagentStop holds;
# failure was "option-pipeline-stop: blocked (SubagentStop S5) — your return ends" (first line did not match HEAD); verdict: TEST-WRONG;
# evidence: SID-009 M1 (the verdict line starts with the hook name), STOP_HOOK in _option_pipeline.py; action: test edited (dispatch heads still match the old alternatives).
# HOOK-CHANGE-TRIAGE 2026-12-09 stop-gate-tag: the Stop hook id is now stop-gate; failure was the old id option-pipeline-stop in this assertion; verdict: TEST-WRONG; evidence: _option_pipeline.py STOP_HOOK; action: id updated, assertion kept as strict.
HEAD = r"^(option-pipeline-dispatch|stop-gate|Option pipeline): (denied|blocked)( again)? \("


def check_shape(text: str, loopable: bool = False) -> None:
    lines = text.split("\n")
    assert re.match(HEAD, lines[0]), lines[0]
    assert lines[1].startswith("NEXT: "), lines[:2]
    assert len(text.encode("utf-8")) <= LIMIT, len(text.encode("utf-8"))
    assert all(len(ln.encode("utf-8")) <= 400 for ln in lines), [len(ln.encode("utf-8")) for ln in lines]
    if loopable:
        assert any(ln.startswith("STOP: ") for ln in lines)


def test_option_pipeline_dispatch():
    m = load_hook("option-pipeline-dispatch.py")
    sub = m.violation({"tool_input": {"subagent_type": "option-scout", "prompt": "MODE: T1"}, "agent_id": "a"})
    scout = m.violation({"tool_input": {"subagent_type": "option-scout", "prompt": "x" * 500}})
    rev = m.violation({"tool_input": {"subagent_type": "option-reviewer", "prompt": "review"}})
    check_shape(sub, True)
    check_shape(scout)
    check_shape(rev)
    assert len({sub, scout, rev}) == 3
    assert "MODE: T1" in scout and "DIRECTION: feasibility" in rev


def test_option_pipeline_stop_subagent_holds():
    lib = load_hook("_option_pipeline.py")
    check_shape(lib.SUBAGENT_STOP_REASON % ("Shall I go on?" + " x" * 100), True)
    ids = ["d-x-%d" % i for i in range(60)]
    for inline in ("0", "1"):
        os.environ["LAIATH_HOOK_DETAIL_INLINE"] = inline
        try:
            t = lib.subagent_decision_reason(ids)
        finally:
            os.environ.pop("LAIATH_HOOK_DETAIL_INLINE", None)
        lines = t.split("\n")
        assert re.match(HEAD, lines[0]) and lines[1].startswith("NEXT: ") and any(ln.startswith("STOP: ") for ln in lines)
        assert all(len(ln.encode("utf-8")) <= 400 for ln in lines)
        assert "decisions json block" in t
        if inline == "0":
            assert len(t.encode("utf-8")) <= LIMIT
