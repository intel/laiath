#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Rule card injector (sibling of option-pipeline-conduct.py). Never merged into its text.

Emits `hookSpecificOutput.additionalContext` (text from `_rule_card`) at the moment of action:
  SessionStart (every source), SubagentStart      -> whole card
  PostToolUse Agent, no payload agent_id, tool_response.status == "async_launched"
                                                  -> RC1 line + `live id: <agentId>`
  PostToolUse Agent, subagent_type option-scout / option-reviewer, no payload agent_id,
  tool_response.status == "completed"             -> the 6-line pipeline-record checklist (agentId filled)
Any other payload prints nothing. Stdlib only; fail-open (any exception prints nothing).
"""
import json
import os
import sys

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

POST_MAX = 4000
OTHER_MAX = 8500
_PIPELINE_AGENTS = ("option-scout", "option-reviewer")


def _checklist(agent_type, aid):
    scout = f" (this option-scout result: agentId {aid})" if agent_type == "option-scout" else ""
    rev = f" (this option-reviewer result: agentId {aid})" if agent_type == "option-reviewer" else ""
    return "\n".join([
        "PIPELINE RECORD CHECKLIST (before decide.py record):",
        "1. record.session_id = the session_id line of the conduct text.",
        "2. record.tier = T1 (one reviewer) or T2 (three reviewers).",
        "3. scout.agent_id = the agentId of the option-scout Agent result." + scout,
        "4. each review.agent_id = the agentId of its option-reviewer Agent result." + rev,
        "5. T1: one review with direction general; T2: feasibility, reversibility-blast, intent-scope.",
        "6. synthesis.chosen = a candidate id = decide.py --chosen; then decide.py record ... --pipeline-ref <record_id>.",
    ])


def _text(payload):
    import _rule_card as rc
    event = payload.get("hook_event_name")
    if event in ("SessionStart", "SubagentStart"):
        return rc.card_text(), OTHER_MAX
    if event == "PostToolUse" and payload.get("tool_name") == "Agent":
        if payload.get("agent_id"):
            return "", 0
        tr = payload.get("tool_response")
        ti = payload.get("tool_input")
        if not isinstance(tr, dict):
            return "", 0
        ti = ti if isinstance(ti, dict) else {}
        status = tr.get("status")
        aid = str(tr.get("agentId") or "").strip()[:120]
        if status == "async_launched":
            l1 = rc.line("RC1")
            return (f"{l1}\nlive id: {aid}" if l1 and aid else ""), POST_MAX
        if status == "completed" and str(ti.get("subagent_type") or "").strip() in _PIPELINE_AGENTS and aid:
            return _checklist(str(ti["subagent_type"]).strip(), aid), POST_MAX
    return "", 0


def main():
    try:
        payload = json.loads(sys.stdin.buffer.read().decode("utf-8"))
        if not isinstance(payload, dict):
            return 0
        text, cap = _text(payload)
        if not text or len(text) > cap:
            return 0
        out = {"hookSpecificOutput": {"hookEventName": payload.get("hook_event_name"), "additionalContext": text}}
        sys.stdout.write(json.dumps(out, ensure_ascii=False))
    except BaseException:
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
