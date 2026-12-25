#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Option pipeline dispatch check (docs/harness/option-pipeline-v2.md K50).

PreToolUse on Agent|Task. Denies a dispatch of `option-scout` or `option-reviewer` when
  - the payload carries `agent_id` (a subagent dispatching them: the parent runs /laiath:option-pipeline), or
  - an `option-scout` prompt has no standalone line `MODE: T1` or `MODE: T2`, or has both (conflicting modes), or
  - an `option-reviewer` prompt has no line `DIRECTION: general|feasibility|reversibility-blast|intent-scope`.
Any other dispatch is allowed silently. OPTION_PIPELINE_BYPASS=1 and the library kill switch allow silently; every
failure path allows (the catch-all records a hook error and exits 0).

Hook input (stdin JSON): {"hook_event_name": "PreToolUse", "tool_name": "Agent", "tool_input": {"subagent_type", "prompt"},
  optional "agent_id"}
Hook output (stdout JSON, only when denying):
  {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": "..."}}
"""

from __future__ import annotations

import json
import os
import re
import sys

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from _hook_errors import fault_point, hook_error, repeat_form
except Exception as _e:
    print(json.dumps({"systemMessage": f"HOOK-ERROR option-pipeline-dispatch helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)

NAME = "option-pipeline-dispatch"
MODE_RE = re.compile(r"^\s*MODE:\s*T[12]\s*$", re.M)
DIRECTION_RE = re.compile(r"^\s*DIRECTION:\s*(?:general|feasibility|reversibility-blast|intent-scope)\s*$", re.M)


def _rule(rid):
    """`RULE RC<n>: <card text>\\n`, or "" when the card cannot be loaded (fail-open: the deny stays)."""
    try:
        import _rule_card
        t = _rule_card.line(rid)
        return t + "\n" if t else ""
    except Exception:
        return ""


# HOOK-CHANGE-TRIAGE hook-message-contract: the scout/reviewer deny NEXT texts name the `SUBTASK: t<N>` line headless dispatches need; failure was "NEXT names only the MODE/DIRECTION line, the re-dispatch is then denied for a missing SUBTASK line"; verdict: HOOK-WRONG; evidence: a headless dispatch needs the SUBTASK line, so the NEXT text must name it. Text only, decisions unchanged.
def violation(payload):
    """The deny reason for an option-scout or option-reviewer dispatch that breaks a rule, else None."""
    ti = payload.get("tool_input")
    if not isinstance(ti, dict):
        return None
    kind = ti.get("subagent_type")
    if kind not in ("option-scout", "option-reviewer"):
        return None
    if "agent_id" in payload:
        return ("option-pipeline-dispatch: denied (subagent-dispatch) \u2014 a subagent may not dispatch %s.\n"
                "NEXT: return the option set and your recommendation to your parent; the parent runs /laiath:option-pipeline.\n"
                "STOP: do not dispatch again from this subagent; report that the dispatch was refused." % kind)
    prompt = ti.get("prompt")
    prompt = prompt if isinstance(prompt, str) else ""
    if kind == "option-scout":
        if not MODE_RE.search(prompt):
            return ("option-pipeline-dispatch: denied (scout-mode-line) \u2014 the option-scout prompt has no standalone line "
                    "`MODE: T1` or `MODE: T2`.\n"
                    "NEXT: add one standalone line MODE: T1 (or MODE: T2) to the prompt. In a headless run the prompt also carries exactly one line `SUBTASK: t<N>` (the item registered with `subtasks.py add --owner <agent>`), after the MODE line.\n"
                    + _rule("RC4") +
                    "STOP: a refused dispatch is not repeated unchanged or routed around (another subagent_type); report the blocked dispatch.\n"
                    "REF: /laiath:option-pipeline Step 1.")
        elif len(set(re.findall(r"^\s*MODE:\s*(T[12])\s*$", prompt, re.M))) > 1:
            return ("option-pipeline-dispatch: denied (scout-mode-conflict) \u2014 the option-scout prompt has both a `MODE: T1` and a "
                    "`MODE: T2` line.\n"
                    "NEXT: keep exactly one standalone MODE line (T1 or T2) in the prompt. In a headless run the prompt also carries exactly one line `SUBTASK: t<N>` (the item registered with `subtasks.py add --owner <agent>`), after the MODE line.\n"
                    + _rule("RC4") +
                    "STOP: a refused dispatch is not repeated unchanged or routed around (another subagent_type); report the blocked dispatch.\n"
                    "REF: /laiath:option-pipeline Step 1.")
    elif not DIRECTION_RE.search(prompt):
        return ("option-pipeline-dispatch: denied (reviewer-direction-line) \u2014 the option-reviewer prompt needs a standalone "
                "`DIRECTION:` line.\n"
                "NEXT: add one standalone line DIRECTION: general (T1) or DIRECTION: feasibility / reversibility-blast / intent-scope (T2). In a headless run the prompt also carries exactly one line `SUBTASK: t<N>` (the item registered with `subtasks.py add --owner <agent>`), after the DIRECTION line.\n"
                + _rule("RC5") +
                "STOP: a refused dispatch is not repeated unchanged or routed around (another subagent_type); report the blocked dispatch.\n"
                "REF: /laiath:option-pipeline Step 1.")
    return None


def main():
    payload = None
    try:
        try:
            import _option_pipeline as L
        except Exception as e:
            hook_error(NAME, e, payload, "open")
        if not L.OPTION_PIPELINE_ENABLED:
            sys.exit(0)
        try:
            _raw = sys.stdin.buffer.read().decode("utf-8", errors="replace")
            if not _raw.strip():
                sys.exit(0)                            # empty/blank stdin: no payload, a silent no-op
            payload = json.loads(_raw)
            if not isinstance(payload, dict):
                raise ValueError("payload is not an object")
        except Exception as e:
            hook_error(NAME, e, None, "open")
        fault_point(NAME)
        if payload.get("tool_name") not in (None, "Agent", "Task"):
            sys.exit(0)
        if os.environ.get("OPTION_PIPELINE_BYPASS") == "1":
            sys.exit(0)
        why = violation(payload)
        if why:
            print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                                     "permissionDecisionReason": repeat_form(NAME, payload, why)},
                              "systemMessage": "Option pipeline: dispatch stopped; see the reason."}, ensure_ascii=False))
        sys.exit(0)
    except SystemExit:
        raise
    except Exception as e:
        hook_error(NAME, e, payload, "open")


if __name__ == "__main__":
    main()
