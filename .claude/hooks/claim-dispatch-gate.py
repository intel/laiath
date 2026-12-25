#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PreToolUse hook (Agent, Task, Skill): claim-audit dispatch gate, slice S1 (registered in `.claude/settings.json`).

Decides three kinds of call and nothing else: a claim registration or second dispatch by id (a `claim-audit-dispatcher`
Agent/Task call or the `claim-audit` Skill) and a `claim-reviewer` launch. The decision is `_claim_gate.gate_decision`
(pure, shared with `claim_funnel.py replay`); this file is the shell: stdin, kill switch, the read of `ext_ref` targets,
`_claim_ledger.transact` (lock, read, decide, one append), per-task YAML `claim_id` stamping (`_claim_register.persist_batch`)
and inline batch file-back (`_claim_register.file_inline_batch`),
and the deny JSON. A deny is exit 0 with `hookSpecificOutput.permissionDecision = "deny"`; an allow prints nothing. Fails open
on any exception, a lock timeout and a kill by the timeout (the harness treats a killed hook as no decision).
"""

import json
import os
import sys
import time

NAME = "claim-dispatch-gate"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from _hook_errors import append_event, fault_point, hook_error
except Exception as _e:
    try:                                                 # N9: the gap record of this fail-open exit (the ledger library does not import the failed helper)
        import _claim_ledger as _L
        _L.import_gap(NAME, "helper-import", _e)
    except Exception:
        pass
    print(json.dumps({"systemMessage": f"HOOK-ERROR {NAME} helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)


STEP_ONE_KINDS = ("registered", "amended", "superseded")      # the deny kinds that carry the step-1 reply (`other_deny_kinds` of claim_schema.json)
_OBSERVED_AUTHORS = set()


def _record_deny(payload, result):
    """One `hook.deny` telemetry line (`_hook_errors.record_deny`) for a deny this hook prints; an import or write failure changes nothing."""
    if result.get("kind") in STEP_ONE_KINDS:              # "step 1 of 2, not an error" (I-04): the registration call is not a refusal, so no `hook.deny` line
        return
    try:
        import _hook_errors
        _hook_errors.record_deny(NAME, "deny", payload, result["text"])
    except Exception:
        pass


# Denial kinds whose NEXT line tells the agent to resend a hook-built prompt that the text carries (telemetry 20261113: a repeated "registered" denial
# lost the id array and the agent could not comply by copy). Their text is never shortened to the repeat form.
PAYLOAD_KINDS = ("registered", "unchanged", "amended", "superseded", "blocks_missing")


def _fit(result, payload=None):
    """The deny text in the hook message contract, its DETAIL lines moved to a file when it runs long (playbook R12), in the repeat form (R4) for a
    repeated denial of the same reason and lineage; the text as it is when anything fails."""
    try:
        import _claim_schema as S
        import _hook_errors
        fitted = S.fit_message(result["text"], NAME, result.get("kind"))
        if result.get("kind") in PAYLOAD_KINDS:          # the NEXT line says "send the prompt below": the repeat form drops that payload (the id array), so keep the full text
            return fitted
        return _hook_errors.repeat_form(NAME, payload, fitted)
    except Exception:
        return result["text"]


def emit_deny(result, note="", payload=None):
    if payload is not None:                              # the hook's own deny paths pass the call's payload; a bare call records nothing
        _record_deny(payload, result)
    out = {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                  "permissionDecisionReason": _fit(result, payload)}}
    if note and note.strip():                            # only a closed fault line (HOOK-ERROR ...) rides as a systemMessage
        out["systemMessage"] = note.strip()[:200]
    sys.stdout.write(json.dumps(out) + "\n")


def emit_allow_updated(result, note=""):
    hso = {"hookEventName": "PreToolUse", "permissionDecision": "allow",
           "updatedInput": result["updated_input"]}
    if result.get("id_lines"):
        hso["additionalContext"] = "claim-audit registered:\n" + "\n".join(result["id_lines"])
    out = {"hookSpecificOutput": hso}
    if note and note.strip().startswith("HOOK-ERROR"):   # closed fault lines only; other notes are not printed
        out["systemMessage"] = note.strip()
    sys.stdout.write(json.dumps(out) + "\n")


def _is_json_container(text):
    """True when `text` is a bare JSON value or carries a fenced `json` block (which takes precedence over `CLAIMS-YAML:`)."""
    import _claim_schema as S
    t = (text or "").strip()
    try:
        json.loads(t)
        return True
    except Exception:
        return bool(S._FENCE.search(t))


def _yaml_spec_from_payload(payload):
    """Single `CLAIMS-YAML:` file path from `payload` when not overridden by a JSON container, else None."""
    import _claim_schema as S
    text, unread = S.container_text(payload)
    if unread or not isinstance(text, str) or _is_json_container(text):
        return None
    yaml_lines = S._YAML_LINE.findall(text)
    if len(yaml_lines) != 1:
        return None
    spec = yaml_lines[0].split("#", 1)[0].strip()
    return spec or None


def _check_claims_yaml_prefix(payload, tool):
    """Refusal result dict with `claims-yaml-prefix` when `CLAIMS-YAML:` fails caller prefix, else None."""
    spec = _yaml_spec_from_payload(payload)
    if spec is None:
        return None
    import _claim_register as CR
    import _claim_schema as S
    import _sidechain
    err = CR.claims_yaml_prefix_error(spec, payload)
    if err is None:
        return None
    caller_cls = "subagent" if _sidechain.is_subagent_payload(payload) else "main"
    if not S.combo_proved(caller_cls, tool, os.environ):
        return None
    expected = err.split(", got ")[0]
    if expected.startswith("expected "):
        expected = expected[len("expected "):]
    cause = f"CLAIMS-YAML path prefix mismatch ({err})."
    fix = f"write and send the claim batch at {expected} with your own caller prefix."
    return {
        "decision": "deny",
        "kind": "claims-yaml-prefix",
        "text": S.contract_message(NAME, "denied", "claims-yaml-prefix", cause, fix),
        "system": S.contract_system(NAME, "denied", "claims-yaml-prefix", fix),
    }


def _check_claims_yaml_task(payload, tool, root):
    """Refusal result dict with `claims-yaml-task` when the `CLAIMS-YAML:` path names a task dir without `task.json`, else None."""
    spec = _yaml_spec_from_payload(payload)
    if spec is None:
        return None
    import _claim_register as CR
    import _claim_schema as S
    import _sidechain
    err = CR.claims_yaml_task_error(spec, root)
    if err is None:
        return None
    caller_cls = "subagent" if _sidechain.is_subagent_payload(payload) else "main"
    if not S.combo_proved(caller_cls, tool, os.environ):
        return None
    cause, _, fix = err.partition("; fix: ")
    return {
        "decision": "deny",
        "kind": "claims-yaml-task",
        "text": S.contract_message(NAME, "denied", "claims-yaml-task", cause + ".", fix),
        "system": S.contract_system(NAME, "denied", "claims-yaml-task", fix),
    }


def _check_inline_batch(payload, tool, root):
    """Pre-registration checks for an inline JSON `claims` batch naming an explicit task: refuse by-id entries and unwritable entries as `entry`."""
    import _claim_register as CR
    import _claim_schema as S
    import _sidechain
    text, unread = S.container_text(payload)
    if unread or not isinstance(text, str) or not _is_json_container(text):
        return None
    entries, bad = S.parse_entries(text, root)
    if bad or not entries or S.batch_kind(entries) != "claims":
        return None
    task_rel = CR.inline_task(text, root)
    if not task_rel:
        return None
    caller_cls = "subagent" if _sidechain.is_subagent_payload(payload) else "main"
    if not S.combo_proved(caller_cls, tool, os.environ):
        return None
    caller = CR.caller_prefix(payload) or "<agent_type>"
    if any(isinstance(e, dict) and "claim_id" in e for e in entries):
        cause = "a by-id entry is changed in the batch file that holds the claim: edit it there and send CLAIMS-YAML:."
        fix = f"edit the batch file under {task_rel}/claims/{caller}-<slug>.yaml and send CLAIMS-YAML:."
    else:
        prob = CR.inline_writable(entries)
        if prob is None:
            return None
        cause = f"this inline entry cannot be written to a claims YAML file ({prob})."
        fix = f"write it to claims/{caller}-<slug>.yaml and use CLAIMS-YAML: {task_rel}/claims/{caller}-<slug>.yaml."
    return {
        "decision": "deny",
        "kind": "entry",
        "text": S.contract_message(NAME, "denied", "entry", cause, fix),
        "system": S.contract_system(NAME, "denied", "entry", fix),
    }


def _author_observed_seen(root, session, atype):
    """True when `claim.author_agent_observed` for `(session, atype)` was already recorded in this process or existing telemetry."""
    key = (os.path.realpath(root), session, atype)
    if key in _OBSERVED_AUTHORS:
        return True
    import _safe_io as IO
    for d in (os.path.join(root, "telemetry_local"), os.path.join(root, ".laiath", "telemetry")):
        ep = os.path.join(d, "events.ndjson")
        if not os.path.isfile(ep):
            continue
        try:
            raw, cut = IO.read_tail(ep, 4 * 1024 * 1024)
            text = (raw.partition(b"\n")[2] if cut else raw).decode("utf-8", "replace")
            for ln in text.splitlines():
                if "claim.author_agent_observed" not in ln or atype not in ln:
                    continue
                try:
                    ev = json.loads(ln)
                except (ValueError, RecursionError):
                    continue
                if not isinstance(ev, dict) or ev.get("event_name") != "claim.author_agent_observed":
                    continue
                if ev.get("session_id") != session:
                    continue
                ev_at = ev.get("agent_type") or (ev.get("data") if isinstance(ev.get("data"), dict) else {}).get("agent_type")
                if ev_at == atype:
                    _OBSERVED_AUTHORS.add(key)
                    return True
        except OSError:
            continue
    return False


def _observe_author_agent(root, session, payload, now):
    """Append `claim.author_agent_observed {agent_type}` once per author type via `_hook_errors.append_event`."""
    import _claim_schema as S
    import _sidechain
    if not isinstance(root, str) or not root:
        return
    is_sub, _aid, atype, _tp = _sidechain.resolve_sidechain(payload)
    if not is_sub or not atype or atype not in S.schema()["author_agents"]:
        return
    if _author_observed_seen(root, session, atype):
        return
    _OBSERVED_AUTHORS.add((os.path.realpath(root), session, atype))
    append_event(root, {
        "event_name": "claim.author_agent_observed",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
        "session_id": session,
        "agent_type": atype,
        "data": {"agent_type": atype},
    })


def _lost_records(payload, deny=None):
    """A spool write that failed (the gaps file is a FIFO, full or unwritable) leaves an allow with no recorded gap: say so
    (R3-Y-3). With a deny in hand the notice rides in its systemMessage, so the decision is never lost to it."""
    mod = sys.modules.get("_claim_ledger")
    lost = mod.take_failures() if mod is not None else []
    if not lost:
        return False
    if deny is not None:
        emit_deny(deny, " HOOK-ERROR %s record-lost: %s" % (NAME, lost[0]), payload)
        return True
    hook_error(NAME, lost[0], payload if isinstance(payload, dict) else None, "open")
    return True


def _record_dispatches(root, session, payload, result, now):
    """Record one `dispatches:` item per claim of an allowed dispatcher call, in the claim file that holds it (fail-open, one more lock hold)."""
    try:
        tuid = payload.get("tool_use_id")
        if not (isinstance(tuid, str) and tuid.strip()):
            return
        import _claim_ledger as L
        import _claim_register as CR
        import _claim_schema as S
        cids = [cid for _lb, cid in (result.get("id_pairs") or [])]
        if not cids:                                   # an id-only retry: the ids come from the prompt's `{claim_id}` array
            text, unread = S.container_text(payload)
            if not unread and isinstance(text, str):
                entries, bad = S.parse_entries(text, root)
                cids = [e.get("claim_id") for e in (entries or []) if isinstance(e, dict) and set(e) == {"claim_id"}] if not bad else []
        if not cids:
            return
        caller = L.owner_key(session, payload.get("agent_id"))
        at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now))
        CR.record_dispatches(root, _yaml_spec_from_payload(payload), cids, tuid.strip()[:200], at, caller)
    except Exception as e:
        hook_error(NAME, e, payload if isinstance(payload, dict) else None, "open")


def main() -> None:
    payload = None
    try:
        fault_point(NAME)
        try:
            import _claim_stdin
            payload = _claim_stdin.read_payload(sys.stdin.buffer)
        except Exception as e:
            if type(e).__name__ == "EmptyPayload":
                return                                 # empty/blank stdin: no payload, a silent no-op
            hook_error(NAME, e, None, "open")
            return
        if not isinstance(payload, dict):              # valid JSON but no object ([1], null, 5): a recorded outcome, never a silent allow
            hook_error(NAME, ValueError("hook payload is not a JSON object: " + type(payload).__name__), None, "open")
            return
        import _claim_gate as G
        import _claim_ledger as L
        hit = G.classify(payload)
        if hit is None:
            return
        session = payload.get("session_id")
        root = L.project_root(payload.get("cwd"))
        if L.claim_audit_off(root):                    # mode off: pass silently, before any ledger write or kill-switch
            return
        if not L.session_ok(session):                  # unprobed field: fail open, record the gap, no shared ledger
            L.unreadable(root, None, "session_id")
            _lost_records(payload)
            return
        now = time.time()
        ks = L.kill_switch_eval(root, "S1", now, sid=L.payload_sid(payload))
        if hit[0] == "register" and not ks[0]:
            _observe_author_agent(root, session, payload, now)
            prefix_deny = _check_claims_yaml_prefix(payload, hit[1])
            if prefix_deny is not None:
                emit_deny(prefix_deny, payload=payload)
                return
            task_deny = _check_claims_yaml_task(payload, hit[1], root)
            if task_deny is not None:
                emit_deny(task_deny, payload=payload)
                return
            inline_deny = _check_inline_batch(payload, hit[1], root)
            if inline_deny is not None:
                emit_deny(inline_deny, payload=payload)
                return
        ext = {}
        if hit[0] == "register" and not ks[0]:         # read-only look at other ledgers, outside the own lock hold
            for ref in G.ext_refs(payload, root):
                dossier, w1 = L.ext_target(root, ref)
                inherit, w2 = L.ext_inherit(root, ref)
                ext[ref] = (dossier, inherit, w1 or w2)
        errs = []
        result, _written = L.transact(
            root, session,
            lambda rows, fold: G.gate_decision(payload, rows, fold, now, ext, root=root, ks=ks, env=os.environ),
            now=now, errors=errs)
        if errs:                                       # a decide or write fault failed open: say so (HOOK-ERROR), never silently
            hook_error(NAME, errs[0], payload, "open")
        note = ""
        if result and result.get("block_files") and _written is not None:
            try:                                       # the files the id-only dispatch prompt names (R1-rework-1): written after the append
                import _claim_render as R
                R.write_block_files(root, session, result["block_files"])
            except Exception as e:                     # the dispatcher then fails loudly on the missing file; the user sees why
                note = " HOOK-ERROR %s block-files %s: %s" % (NAME, type(e).__name__, e)
        if hit[0] == "register" and result and result.get("id_pairs") and _written is not None:
            spec = _yaml_spec_from_payload(payload)
            if spec:
                import _claim_register as CR
                CR.persist_batch(root, spec, result["id_pairs"])
            else:
                import _claim_register as CR
                import _claim_schema as S
                text, unread = S.container_text(payload)
                if not unread and isinstance(text, str) and _is_json_container(text):
                    entries, bad = S.parse_entries(text, root)
                    task_rel = CR.inline_task(text, root) if (not bad and entries and S.batch_kind(entries) == "claims") else ""
                    if task_rel:
                        declared_ids = {r.get("claim_id") for r in _written if isinstance(r, dict) and r.get("kind") == "declared"}
                        new_pairs = [(lb, cid) for lb, cid in result["id_pairs"] if cid in declared_ids]
                        if new_pairs:
                            pair_cids = {cid for _lb, cid in new_pairs}
                            new_entries = [e for e, (_lb, cid) in zip(entries, result["id_pairs"]) if cid in pair_cids]
                            caller = CR.caller_prefix(payload)
                            CR.file_inline_batch(root, task_rel, caller, new_entries, new_pairs, hook_name=NAME, payload=payload)
        if hit[0] == "register" and hit[1] == "Agent" and result and result.get("decision") != "deny":
            _record_dispatches(root, session, payload, result, now)
        if hit[0] == "register" and result and result.get("dedupe_hits") and _written is not None:
            ts_str = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now))
            for dh in result["dedupe_hits"]:
                L.emit_custom_telemetry(root, session, "claim.dedupe_hit", ts_str, result.get("owner"), dh)
        deny = result if result and result.get("decision") == "deny" else None
        if not _lost_records(payload, deny) and deny is not None:
            fi_note = _flag_invalid_note(ks)
            if fi_note:
                try:
                    import _hook_errors
                    _hook_errors.record_note(NAME, "flag-invalid", fi_note)
                except Exception:
                    pass
            emit_deny(deny, note, payload=payload)
        elif result and result.get("updated_input"):
            emit_allow_updated(result, note)
    except SystemExit:
        raise
    except Exception as e:
        hook_error(NAME, e, payload if isinstance(payload, dict) else None, "open")


def _flag_invalid_note(ks):
    """Telemetry note (record_note, nothing printed) when an invalid kill-switch entry was ignored and the gate denied."""
    if not isinstance(ks, tuple) or len(ks) < 3 or ks[0]:
        return ""
    for item in ks[2] or ():
        if isinstance(item, tuple) and len(item) >= 2 and item[0] == "bypass":
            d = item[1]
            if isinstance(d, dict) and d.get("kind") == "flag-invalid":
                return "flag-invalid ignored (gates stay ON)"
    return ""


if __name__ == "__main__":
    main()
    sys.exit(0)
