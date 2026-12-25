#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PreToolUse hook (Agent, Task): audit-recursion-guard (registered in `.claude/settings.json`).

Enforces hierarchical dispatch depth and prevents recursion or bypass loops across workflows:
- Step A: Forbids claim-audit-dispatcher, claim-reviewer, and task-done-audit from spawning claim-audit-dispatcher or task-done-audit (`recursion_forbidden`).
- Step B: Forbids claim-reviewer seats from spawning any subagent (`hierarchy_violation`).
- Step C: Restricts claim-audit-dispatcher strictly to spawning `claim-reviewer` seats (`hierarchy_violation`).
- Step D: Restricts `claim-reviewer` launches strictly to `claim-audit-dispatcher` — neither `main` nor any other subagent may spawn `claim-reviewer` directly (`hierarchy_violation`).
- Step E: An author agent (`author_agents` from `_claim_schema`) may launch only `claim-audit-dispatcher`; `option-scout` and `option-reviewer` are main-only (`option-pipeline.md:17`); other subagents dispatch nothing; return open work and options to main (`hierarchy_violation`). Subagent payloads are identified by `_sidechain.is_subagent_payload` (`agent_id` or a subagent transcript path; `agent_type` alone is a main session).
Fails closed (`permissionDecision="deny"`) for a subagent payload carrying `agent_id` when evaluation raises, and fails open with `HOOK-ERROR` for main or an unreadable payload; prints nothing on allow path.
"""

import json
import os
import sys

NAME = "audit-recursion-guard"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from _hook_errors import fault_point, hook_error, repeat_form
    import _claim_schema as _S
    from _sidechain import is_subagent_payload
except Exception as _e:
    print(json.dumps({"systemMessage": f"HOOK-ERROR {NAME} helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)

AUDIT_ROLES = ("claim-audit-dispatcher", "claim-reviewer", "task-done-audit")


OFF_TEXT = ("claim audit is off: subagents dispatch nothing (no claim-audit-dispatcher); "
            "option-scout and option-reviewer are main-only; return open work and options to main.")


def _audit_off(payload) -> bool:
    """True when the claim-audit mode is off; read only on the Step E deny path; any failure means the full text."""
    try:
        import _claim_ledger as L
        cwd = payload.get("cwd") if isinstance(payload, dict) else None
        return bool(L.claim_audit_off(L.project_root(cwd)))
    except Exception:
        return False


def _author_agents() -> tuple[str, ...]:
    return tuple(_S.schema()["author_agents"])


def build_text(kind: str, what: str, nxt: str, detail: str = "") -> str:
    """Hook message contract (SID-009 M1): verdict, NEXT on line 2, DETAIL, STOP."""
    return "\n".join(x for x in (
        f"{NAME}: denied ({kind}) \u2014 {what}", f"NEXT: {nxt}", f"DETAIL: {detail}" if detail else "",
        "STOP: a denied dispatch is not retried under another agent type or through another tool; return your result to your caller.") if x)


def emit_deny(reason: str, kind: str = "recursion_forbidden", payload=None) -> None:
    reason = repeat_form(NAME, payload, reason)
    sys.stdout.write(json.dumps({
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        },
    }) + "\n")


def decide(payload: dict) -> dict:
    """Evaluate strict caller->target hierarchy rules (Steps A-E) for PreToolUse:Agent/Task calls."""
    tool_name = payload.get("tool_name")
    if tool_name not in ("Agent", "Task"):
        return {"decision": "allow"}

    ti = payload.get("tool_input")
    if not isinstance(ti, dict):
        return {"decision": "allow"}

    raw_target = ti.get("subagent_type")
    target = raw_target.strip() if isinstance(raw_target, str) else ""

    caller = payload.get("agent_type")  # None or "main" for top-level (or --agent <type> main session)
    is_subagent = is_subagent_payload(payload)

    # Step A: Audit roles cannot spawn audit dispatchers or task-done-audit
    if caller in AUDIT_ROLES and target in ("claim-audit-dispatcher", "task-done-audit"):
        return {
            "decision": "deny",
            "kind": "recursion_forbidden",
            "text": build_text(
                "recursion_forbidden", f"agent '{caller}' is an audit role and is strictly forbidden from dispatching '{target}'.",
                "finish your own audit step and return your result to the agent that called you; dispatch no audit role.")
        }

    # Step B: claim-reviewer is purely evaluative (leaf) and cannot spawn any subagent
    if caller == "claim-reviewer":
        shown = target or "<unspecified>"
        return {
            "decision": "deny",
            "kind": "hierarchy_violation",
            "text": build_text(
                "hierarchy_violation", f"'claim-reviewer' is an evaluation seat and is forbidden from spawning downstream subagents ('{shown}').",
                "evaluate the claim yourself and return your verdict to the dispatcher; spawn no subagent.")
        }

    # Step C: claim-audit-dispatcher can ONLY spawn claim-reviewer seats
    if caller == "claim-audit-dispatcher":
        if target != "claim-reviewer":
            shown = target or "<unspecified>"
            return {
                "decision": "deny",
                "kind": "hierarchy_violation",
                "text": build_text(
                    "hierarchy_violation", f"'claim-audit-dispatcher' is authorized only to spawn 'claim-reviewer' seats, not '{shown}'.",
                    "dispatch a 'claim-reviewer' seat instead, or return your result to your caller.")
            }
        return {"decision": "allow"}

    # Step D: ONLY claim-audit-dispatcher can spawn claim-reviewer (closes main ceiling-bypass workaround)
    # Step D also matches a plugin-prefixed or differently cased name (`laiath:claim-reviewer`, `Claim-Reviewer`), which Step C's exact test would not.
    if target.lower().rsplit(":", 1)[-1] == "claim-reviewer" and caller != "claim-audit-dispatcher":
        who = caller if isinstance(caller, str) and caller else "main"
        return {
            "decision": "deny",
            "kind": "hierarchy_violation",
            "text": build_text(
                "hierarchy_violation", f"only 'claim-audit-dispatcher' may spawn 'claim-reviewer' seats (caller '{who}' is not authorized).",
                "dispatch 'claim-audit-dispatcher' with your claim batch or eligible claim_id list instead of calling 'claim-reviewer' directly.")
        }

    # Step E: Only author subagents (author_agents from _claim_schema) may launch claim-audit-dispatcher;
    # all other subagents (including unknown subagents without agent_type) dispatch nothing.
    if is_subagent:
        authors = _author_agents()
        if not (isinstance(caller, str) and caller in authors and target == "claim-audit-dispatcher"):
            who = caller if isinstance(caller, str) and caller else "subagent"
            shown = target or "<unspecified>"
            return {
                "decision": "deny",
                "kind": "hierarchy_violation",
                "text": build_text(
                    "hierarchy_violation",
                    f"subagent '{who[:40]}' cannot launch '{shown[:40]}': " + OFF_TEXT,
                    OFF_TEXT) if _audit_off(payload) else build_text(
                    "hierarchy_violation",
                    f"subagent '{who[:40]}' cannot launch '{shown[:40]}': "
                    "an author agent may launch only claim-audit-dispatcher.",
                    "option-scout and option-reviewer are main-only (option-pipeline.md:17); "
                    "return open work and options to main.")
            }

    return {"decision": "allow"}


def _is_subagent_fail_closed(payload) -> bool:
    if not isinstance(payload, dict):
        return False
    raw_aid = payload.get("agent_id")
    if isinstance(raw_aid, str) and raw_aid.strip():
        return True
    try:
        return is_subagent_payload(payload)
    except Exception:
        return False


def main() -> None:
    payload = None
    try:
        try:
            import _claim_stdin
            payload = _claim_stdin.read_payload(sys.stdin.buffer)
        except Exception as e:
            if type(e).__name__ == "EmptyPayload":
                return                                 # empty/blank stdin: no payload, a silent no-op
            hook_error(NAME, e, None, "open")
            return
        if not isinstance(payload, dict):
            hook_error(NAME, ValueError("hook payload is not a JSON object"), None, "open")
            return

        fault_point(NAME)
        res = decide(payload)
        if res.get("decision") == "deny":
            emit_deny(res.get("text", "denied"), res.get("kind", "recursion_forbidden"), payload)
    except SystemExit:
        raise
    except Exception as e:
        mode = "closed" if _is_subagent_fail_closed(payload) else "open"
        hook_error(NAME, e, payload if isinstance(payload, dict) else None, mode)


if __name__ == "__main__":
    main()
    sys.exit(0)
