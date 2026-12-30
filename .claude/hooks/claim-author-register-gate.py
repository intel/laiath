#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""SubagentStop hook (matcher: the agents of `author_agents` in claim_schema.json): the author registers its own claims (registered in `.claude/settings.json`).

`claim-author-hold` holds only an author that already owns a declared claim, so an author that wrote a claim file (`<task>/claims/<agent>-<slug>.yaml`) and
never called `claim-audit-dispatcher` was allowed to stop (`no-hold`) and the call fell to the main thread at the implement
dispatch. This hook closes that gap: when the ledger holds no `declared` row owned by this author, its stop is blocked ONCE with the one JSON
`{"decision":"block","reason":...}`: for a claim file that lists a claim (`REASON`), for one that lists none (`REASON_EMPTY`: `claims: []`
is invalid), and for an author that wrote no claims at all (`REASON_NONE`: a claim is mandatory, a no-claim claim is itself a claim). A
write counts when the transcript shows a Write, Edit or MultiEdit of a claim file or a Bash command that writes one. The author list is
`author_agents` of the schema (one owner, `AUTHORS` is derived from it). The second stop is allowed (`stop_hook_active`, or a `hold_block` row of
kind `register-gate` of this owner in the ledger: the gate counts its own blocks there, never in the transcript, where the platform may store a
block as an attachment instead of a hook-feedback entry); the `claim-step-gate` at the implement dispatch stays the backstop. A block writes a `hold_block` row and a
`handed_to_main` row (cause `register-gate`, evidence only: the fold ignores both for an owner without a live hold). Every fail-open branch
writes a gap instead of returning silently: a `hook_gap` row once per session for the kill switch, a missing `agent_transcript_path`, an
unreadable transcript and any exception, and for a payload with no usable `session_id` (no ledger to hold a row) a `session: null` line of the
ledger spool `gaps.jsonl`. The two import-failure exits (helper import, schema import) run before the ledger library is loaded, so
`_import_gap` (stdlib only) appends their `hold_not_judged` line (`register_helper_import`, `register_schema_import`) to the same spool with
the session id of the payload when it has one; the next ledger write mirrors it as a `hook_gap` row. The transcript is read from its tail (`TRANSCRIPT_MAX_BYTES`, the newest records), so an oversize one still
decides. It fails open on any exception and never prints `additionalContext`.

An author whose dispatcher call was allowed unenforced (`hook_gap combo_unproved` for `subagent:Agent`, a `child_launched` row, no `declared`
row) never received a refusal that carries claim ids, and a repeated call cannot register anything. For that author this hook is no silent allow:
it reads the claim entries of the author's own dispatcher calls (`_prompt_claim_calls`, the dispatch gate's parser), else the claim files (`claims/<agent>-<slug>.yaml`) the transcript shows (`_claim_register.yaml_entries`), declares the claims for the author itself in one ledger transaction, stamps each `claim_id` into the claim file (no id map file is written) and blocks the stop once with the label -> id lines and that dispatch prompt (the fenced id array plus the `CLAIM-BLOCKS:` line of the hook-written block files), to send unchanged, then name the ids in the return `claims` array. Entries the hook cannot register (none found, an entry that
fails the entry check) are blocked once with `REASON_UNINTERCEPTED`: do not repeat the call, name each claim in the `claims` array.

Issue 33 change 3A: the registration is per stop, not per owner. An author that already owns a `declared` row or was already blocked by
this gate (a `SendMessage` resume keeps its agent id; a second batch follows the first) is registered again at a stop under the same
unproved combination: the entries of its dispatcher calls in the transcript that it has not declared yet (`_pending_entries`: same text,
evidence set and downstream agent = declared, skipped) are registered, so a re-run is idempotent. A stop with no new entry is allowed as
before (`registered` / `already-blocked`). A block of refused entries is bounded (`may_block`): never twice for the same pending set, and at
most `C8_author_hold_ceiling` blocks of this gate per owner; `stop_hook_active` still allows the stop. The first stop reads the
dispatcher calls with the same per-entry plan (`_per_stop`), so a set refused there is keyed as the next stop checks it (review v2).
"""

import json
import os
import re
import sys
import time

NAME = "claim-author-register-gate"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
IMPORT_GAP_MAX_BYTES = 1024 * 1024      # the spool size cap of `_claim_ledger.GAPS_MAX_BYTES`: a full spool takes no line
IMPORT_STDIN_MAX_BYTES = 1024 * 1024


def _live_children_now(payload):
    """Live non-audit children of the stopping agent (fail-open `[]`): a report judged while a child runs is premature."""
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import _subagent_live
        return _subagent_live.stop_live_ids(payload)
    except Exception:
        return []



def _import_gap(what, exc):
    """The gap record of an import-failure exit (R2-ca1r2-1), stdlib only because the ledger library may be what failed to load; never
    raises. It replicates the path rule of `_claim_ledger` (`project_root`, `ledger_dir`, `_safe`, `_gap`): the root is CLAUDE_PROJECT_DIR,
    else the nearest ancestor of the payload `cwd` (else the process cwd) that holds `.laiath/`; the line goes to
    `<root>/.laiath/.claim-ledger/gaps.jsonl` with `session` the sanitised payload `session_id` (None when it has none), kind
    `hold_not_judged`, what `register_<what>`, so the drain of the next ledger write mirrors it as a `hook_gap` row. A regular file only,
    under the spool size cap."""
    try:
        try:
            payload = json.loads(sys.stdin.buffer.read(IMPORT_STDIN_MAX_BYTES).decode("utf-8", "replace"))
        except Exception:
            payload = None
        payload = payload if isinstance(payload, dict) else {}
        sid = payload.get("session_id")
        sid = re.sub(r"[^A-Za-z0-9_.-]", "_", sid.strip())[:120] if isinstance(sid, str) and sid.strip() else None
        root = os.environ.get("CLAUDE_PROJECT_DIR")
        if root:
            root = os.path.abspath(root)
        else:
            start = payload.get("cwd") if isinstance(payload.get("cwd"), str) and payload.get("cwd") else os.getcwd()
            root = d = os.path.abspath(start)
            while not os.path.isdir(os.path.join(d, ".laiath")) and os.path.dirname(d) != d:
                d = os.path.dirname(d)
            root = d if os.path.isdir(os.path.join(d, ".laiath")) else root
        spool_dir = os.path.join(root, ".laiath", ".claim-ledger")
        os.makedirs(spool_dir, exist_ok=True)
        line = json.dumps({"ts": time.time(), "session": sid, "kind": "hold_not_judged", "what": "register_" + what.replace("-", "_"),
                           "event": "hook_gap", "hook": NAME, "reason": f"{type(exc).__name__}: {exc}"[:300]}, sort_keys=True) + "\n"
        fd = os.open(os.path.join(spool_dir, "gaps.jsonl"),
                     os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0), 0o644)
        try:
            st = os.fstat(fd)
            if (st.st_mode & 0o170000) == 0o100000 and st.st_size + len(line.encode()) <= IMPORT_GAP_MAX_BYTES:
                os.write(fd, line.encode())
        finally:
            os.close(fd)
    except Exception:
        pass


try:
    from _hook_errors import fault_point, hook_error, record_deny, repeat_form, system_cap
except Exception as _e:
    _import_gap("helper-import", _e)                     # the gap record of this fail-open exit (no ledger library: the spool line)
    print(json.dumps({"systemMessage": f"HOOK-ERROR {NAME} helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)
try:
    import _claim_schema as _S
    AUTHORS = tuple(_S.schema()["author_agents"])        # the one owner of the author list (G12); a test pins the equality
    BATCH_CAP = int(_S.const("batch_cap"))               # the one owner of the entries a registration call holds (R2-ca4r2-3); a test pins that REASON states it
    HOLD_CEILING = int(_S.const("C8_author_hold_ceiling"))      # issue 33 change 3A: the bound of this gate's blocks of one owner (`may_block`)
except Exception as _e:
    _import_gap("schema-import", _e)                     # the gap record of this fail-open exit (no ledger library: the spool line)
    print(json.dumps({"systemMessage": f"HOOK-ERROR {NAME} schema-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)
TRANSCRIPT_MAX_BYTES = 16 * 1024 * 1024
MARK = "claim-author-register-gate"


def _msg(kind, cause, fix, detail=(), stop=None, payload=()):
    """The hook message contract (verdict line, `NEXT:`, `STOP:`, `DETAIL:`) of one block of this hook."""
    return _S.contract_message(NAME, "blocked", kind, cause, fix, detail, payload, stop)


_DISPATCH_CALL = (
    "Agent(subagent_type=\"claim-audit-dispatcher\", "
    "prompt=\"CLAIMS-YAML: .laiath/tasks/<task>/claims/<caller>-<slug>.yaml[#<label>,<label>...]\" "
    f"(1 to {BATCH_CAP} entries per call))"
)
_ONE_ENTRY_CALL = "Agent(subagent_type=\"claim-audit-dispatcher\", prompt=\"CLAIMS-YAML: .laiath/tasks/<task>/claims/<caller>-<slug>.yaml[#<label>]\")"
_NAME_IN_RETURN = "if the dispatcher call returns and no claim was registered, do not repeat it: name each claim in the `claims` array of the return block (its claim text or its label)."
REASON = _msg(
    "claims-unregistered", "you wrote a claim file (`claims/<agent>-<slug>.yaml`) but registered no claim.",
    f"register them now with {_DISPATCH_CALL}, then end your final report with the return block naming the registered claim ids in `claims`.",
    [f"One call holds at most {BATCH_CAP} entries, so a longer plan registers in several such calls. The main thread does not make these calls for you."],
    stop=_NAME_IN_RETURN)
REASON_EMPTY = _msg(
    "claims-empty", "your claim file lists no claim, and `claims: []` is invalid.",
    f"write ONE claim entry that states what you checked and why no further design claim is needed, make the one call {_ONE_ENTRY_CALL}, and end "
    "your final report with the return block naming its claim id in `claims`.",
    ["If you have no design claim, that statement is the claim."])


REASON_NONE = _msg(
    "claims-none", "you registered no claim and wrote no claim file; a claim is mandatory.",
    f"write ONE claim entry that states what you checked and why no further design claim is needed, make the one call {_ONE_ENTRY_CALL}, and end your "
    "final report with the return block naming its claim id in `claims`.",
    ["A no-claim claim is audited like any other."])


def _unintercepted_msg(detail=()):
    return _msg(
        "dispatch-unintercepted",
        "your claim-audit-dispatcher call went out but registered no claim and issued you no id, and this hook could not register the claim entries of your dispatcher calls or claim files for you.",
        "name each claim in the `claims` array of the return block (its claim text or its label).",
        detail, stop="do not repeat the dispatcher call.")


REASON_UNINTERCEPTED = _unintercepted_msg()


def _unintercepted_problems(problems):
    """REASON_UNINTERCEPTED with the problems the entry check found, as DETAIL lines."""
    return _unintercepted_msg(["Problem: " + "; ".join(problems)[:600]])


SOURCE_TEXT = {"dispatcher": "your claim-audit-dispatcher call", "yaml": "your claim file"}      # the source the entries were read from
WRITE_MARKS = (">", "tee ", "sed -i", "cp ", "mv ", "touch ", "python", "open(", "write")


def _lists_a_claim(text):
    """True when a line of the YAML text starts a claim item (`claim:` or `- claim:`); a linear scan, no regex."""
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("-"):
            s = s[1:].lstrip()
        if s.startswith("claim") and s[5:].lstrip().startswith(":"):
            return True
    return False


_CLAIMS_SUBDIR_YAML_RE = re.compile(r"^[\w.-]+\.yaml$")


def _is_claims_yaml_path(fp):
    """True for `<task>/claims/<agent>-<slug>.yaml` (any `.yaml` directly under a `claims/` directory)."""
    if not isinstance(fp, str) or not fp:
        return False
    norm = fp.replace("\\", "/")
    base = os.path.basename(norm)
    parent = os.path.basename(os.path.dirname(norm))
    return parent == "claims" and bool(_CLAIMS_SUBDIR_YAML_RE.fullmatch(base))


def _bash_claims_paths(command):
    """Targets named `<task>/claims/<agent>-<slug>.yaml` in a Bash command that writes: path tokens, no more."""
    if not any(m in command for m in WRITE_MARKS):
        return []
    out = []
    for tok in command.replace("'", " ").replace('"', " ").replace(";", " ").replace(">", " ").replace("|", " ").replace("=", " ").split():
        if _is_claims_yaml_path(tok) and tok not in out:
            out.append(tok)
    return out


def _written_claims_paths(transcript_text):
    """Targets of the Write, Edit, MultiEdit and Bash calls on `<task>/claims/<agent>-<slug>.yaml` in the transcript."""
    out = []
    for line in transcript_text.splitlines():
        if "claims" not in line or ".yaml" not in line:
            continue
        try:
            obj = json.loads(line)
        except (ValueError, RecursionError):
            continue
        content = (obj.get("message") or {}).get("content") if isinstance(obj, dict) else None
        for part in content if isinstance(content, list) else ():
            if not (isinstance(part, dict) and part.get("type") == "tool_use"):
                continue
            inp = part.get("input") if isinstance(part.get("input"), dict) else {}
            if part.get("name") in ("Write", "Edit", "MultiEdit"):
                found = [inp.get("file_path")]
            elif part.get("name") == "Bash" and isinstance(inp.get("command"), str):
                found = _bash_claims_paths(inp["command"])
            else:
                continue
            for fp in found:
                if _is_claims_yaml_path(fp) and fp not in out:
                    out.append(fp)
    return out


def _already_blocked(rows, owner):
    """R1-rework-2 (CL-5): has this gate already blocked this owner? The ledger is the record: every block of the gate writes a `hold_block` row
    of kind `register-gate` (`_block_rows`), so one such row of the owner means the next stop is allowed (and its `handed_to_main register-gate`
    row is already written). The transcript is never read for it: the platform stores a block either as a user hook-feedback entry or as an
    attachment of type `hook_blocking_error`, and a text quoted in a command or a file is no block."""
    return any(isinstance(r, dict) and r.get("kind") == "hold_block" and r.get("owner") == owner
               and isinstance(r.get("data"), dict) and r["data"].get("kind") == "register-gate" for r in rows)


def dispatcher_launched(rows, owner):
    """G1 (CA-10): has this owner already launched an audit agent (the dispatcher) while owning no claim, with no refusal of the dispatch gate? The
    one rule is `_claim_author.dispatcher_launched` (it applies the usable-row filter, the step-gate denial pairing and the refusal rows), so the hold
    and this gate never decide it apart (R1-A-2). The helper module loads lazily: a failed import returns False, the earlier behavior (block with REASON)."""
    try:
        import _claim_author as _A
        return bool(_A.dispatcher_launched(rows, owner))
    except Exception:
        return False


def combo_unproved(rows):
    """Did the dispatch gate record that a subagent's Agent call is outside `deny_delivery_proved` (`hook_gap` kind `combo_unproved`, combo `subagent:Agent`)?"""
    return any(isinstance(r, dict) and r.get("kind") == "hook_gap" and (r.get("data") or {}).get("kind") == "combo_unproved"
               and (r.get("data") or {}).get("combo") == "subagent:Agent" for r in rows)


DISPATCHER = "claim-audit-dispatcher"
CLAIMS_YAML_HEAD = "CLAIMS-YAML:"


def _is_json_container(text):
    t = (text or "").strip()
    try:
        json.loads(t)
        return True
    except Exception:
        return bool(_S._FENCE.search(t))


def _prompt_claim_calls_ex(transcript_text, root, payload=None):
    """Read author dispatcher calls and return `(calls, problems, where, yaml_files, call_sources)`.

    `calls` holds `(call_index, entry, task)` where `task = _claim_register.batch_task(...)` and
    `call_sources` maps `call_index` to `("yaml", ypath, task)` or `("inline", call_index, task)`.
    """
    import _claim_register as _A
    calls, problems, where, yaml_files, call_sources, n = [], [], None, [], {}, 0
    for line in transcript_text.splitlines():
        if DISPATCHER not in line:
            continue
        try:
            obj = json.loads(line)
        except (ValueError, RecursionError):
            continue
        content = (obj.get("message") or {}).get("content") if isinstance(obj, dict) else None
        for part in content if isinstance(content, list) else ():
            if not (isinstance(part, dict) and part.get("type") == "tool_use" and part.get("name") in ("Agent", "Task")):
                continue
            inp = part.get("input") if isinstance(part.get("input"), dict) else {}
            if inp.get("subagent_type") != DISPATCHER:
                continue
            text, _unread = _S.container_text({"tool_name": part.get("name"), "tool_input": inp})
            is_inline = _is_json_container(text)
            if payload is not None and isinstance(text, str) and not is_inline:
                yls = _S._YAML_LINE.findall(text)
                if len(yls) == 1:
                    spec = yls[0].split("#", 1)[0].strip()
                    perr = _A.claims_yaml_prefix_error(spec, payload)
                    if perr is not None:
                        problems.append(f"dispatcher call: claims-yaml-prefix: {perr}")
                        continue
                    terr = _A.claims_yaml_task_error(spec, root)
                    if terr is not None:
                        problems.append(f"dispatcher call: claims-yaml-task: {terr}")
                        continue
            why = []
            got, bad = _S.parse_entries(text, root, why)
            if bad:
                problems.append("dispatcher call: " + (why[0] if why else bad))
                continue
            if _S.batch_kind(got) != "claims":
                continue
            n += 1
            task = _A.batch_task(text, root)
            if not is_inline:
                yls = _S._YAML_LINE.findall(text)
                rel = yls[0].split("#", 1)[0].strip() if len(yls) == 1 else ""
                if rel:
                    ypath = os.path.join(root, rel) if root else rel
                    if ypath not in yaml_files:
                        yaml_files.append(ypath)
                    call_sources[n] = ("yaml", ypath, task)
                    if where is None:
                        pdir = os.path.dirname(ypath)
                        where = os.path.dirname(pdir) if os.path.basename(pdir) == "claims" else pdir
                else:
                    call_sources[n] = ("yaml", None, task)
            else:
                call_sources[n] = ("inline", n, task)
                if where is None and task and root:
                    where = os.path.join(root, task)
            calls += [(n, e, task) for e in got]
    return calls, problems, where, yaml_files, call_sources


def _prompt_claim_calls(transcript_text, root, payload=None):
    """Return the claim entries of the author's own `claim-audit-dispatcher` calls (each `tool_use` named Agent or Task with that
    `subagent_type`), read with the dispatch gate's one parser (`_claim_schema.container_text` and `parse_entries`, the `CLAIMS-YAML:` path form
    included). A batch of ids (a dispatch, not a registration) or a mixed batch adds nothing; no label is invented (an entry without one is
    refused by the entry check). Returns `(calls, problems, where, yaml_files)`: `calls` the `(call index, entry, task)` tuples of every claims batch in
    transcript order, repeats kept (`_pending_entries` needs to know which call came later: a resend supersedes, an exact repeat counts once);
    `where` the task directory of the claim file or explicit inline task a call named, else None."""
    calls, problems, where, yaml_files, _sources = _prompt_claim_calls_ex(transcript_text, root, payload=payload)
    return calls, problems, where, yaml_files


def _unintercepted(root, rows, owner, transcript_text, payload=None):
    """The stop of an author whose dispatcher call was allowed unenforced and who owns no claim: `register` with the entries the author sent
    (lookup order: (1) its own dispatcher calls, (2) else the claim files it wrote) and the task directory for the ids command hint,
    so the hook registers them itself and no deny has to reach the subagent; else `block` with REASON_UNINTERCEPTED and the problem (the
    return block names the claims, route R4). The dispatcher calls go through `_per_stop` (review v2 FINDINGS 1 and 3): supersede and the
    per-entry rules apply, a `register` always registers at least one entry (dry run), and a refused set is blocked under the key the next
    stop checks, so it is never blocked twice."""
    import _claim_register as _A
    _calls, calls_problems, where, call_yaml_files = _prompt_claim_calls(transcript_text, root, payload=payload)
    if _calls or calls_problems:
        got = _per_stop(root, rows, owner, transcript_text, payload=payload)
        if got is not None:
            return got
    entries, problems, yaml_files, tasks, entry_sources = [], [], list(call_yaml_files), [], []
    only_outside = not (_calls or calls_problems)      # True while every problem is a claim file path outside `root`
    for fp in _written_claims_paths(transcript_text):
        path = fp if os.path.isabs(fp) else os.path.join(root, fp)
        if payload is not None:
            outside = False
            try:
                rel_fp = os.path.relpath(os.path.realpath(path), os.path.realpath(root)).replace(os.sep, "/")
                outside = rel_fp == ".." or rel_fp.startswith("../")
            except (OSError, ValueError):
                rel_fp = fp.replace("\\", "/")
            perr = _A.claims_yaml_prefix_error(rel_fp, payload)
            if perr is not None:
                problems.append(f"claims-yaml-prefix: {perr}")
                only_outside = only_outside and outside
                continue
            terr = _A.claims_yaml_task_error(rel_fp, root)
            if terr is not None:
                problems.append(f"claims-yaml-task: {terr}")
                only_outside = only_outside and outside
                continue
        only_outside = False                           # this path reads: any problem it adds is not a path-outside-root problem
        try:
            with open(path, encoding="utf-8") as f:
                got, bad = _A.yaml_entries(f.read(1024 * 1024))
        except (OSError, UnicodeError):
            problems.append(f"{os.path.basename(path) or 'claim file'}: not readable")
            continue
        ftask = _A.task_of_file(path, root)
        entries += got
        tasks += [ftask] * len(got)
        entry_sources += [("yaml", path)] * len(got)
        problems += bad
        yaml_files.append(path)
        if not where and ftask:
            where = os.path.join(root, ftask)
    if not entries and not problems:      # review v4 N2b: dispatcher calls that held something are named, never "no claim entry found"
        problems = list(calls_problems) or ["the refused entries of your dispatcher calls are already recorded in the ledger (entry_dropped)" if _calls
                                            else "no claim entry found in your dispatcher calls or a claim file"]
    if problems:
        reason = _unintercepted_problems(problems)
        # A claim file outside the repo root is refused every time (an author in a worktree cannot fix that path from inside it).
        # When every problem is such a path and this gate already blocked this owner for the same set (the block key is the key
        # `main` wrote on that block), the stop is handed to main (R4 `needs-main`, `_claim_author._handed`) and not blocked again.
        # HOOK-CHANGE-TRIAGE 2026-11-28: claim-author-register-gate.py a repeated outside-root claims-yaml problem hands off;
        # failure was "none (new coverage)"; verdict: HOOK-WRONG; evidence: the author was blocked five stops for a path it cannot fix;
        # action: hook fixed.
        if only_outside and not entries and _same_block_before(rows, owner, _block_key([[], reason])):
            return "allow", "needs-main"
        return "block", reason
    return "register", (entries, where or "", "yaml", [], yaml_files, tasks, entry_sources)


def _same_block_before(rows, owner, key):
    """Did this gate already block `owner` with the pending set `key` (a `register-gate` `hold_block` row of the owner that carries it)?"""
    return any(isinstance(r, dict) and r.get("kind") == "hold_block" and r.get("owner") == owner
               and isinstance(r.get("data"), dict) and r["data"].get("kind") == "register-gate" and r["data"].get("key") == key for r in rows)


AMEND_FIELDS = ("text", "evidence", "downstream", "claim_kind", "critical", "irrev")


def _own_claims(rows, owner):
    """`(cur, versions)` of each claim this owner declared: `cur` the current content (`declared` data overlaid by the later `amended`
    rows), `versions` every content key the claim has had (declared and after each amendment): the author's transcript still holds the
    entry of the declared version after an amendment, and that entry is the claim, not a clash (review FINDING 2)."""
    cur, versions = {}, {}
    for r in rows:
        if not (isinstance(r, dict) and isinstance(r.get("data"), dict) and isinstance(r.get("claim_id"), str)):
            continue
        if r.get("kind") == "declared" and r.get("owner") == owner:
            cur[r["claim_id"]] = dict(r["data"])
            versions[r["claim_id"]] = [_data_key(cur[r["claim_id"]])]
        elif r.get("kind") == "amended" and r["claim_id"] in cur:
            cur[r["claim_id"]].update({k: v for k, v in r["data"].items() if k in AMEND_FIELDS})
            versions[r["claim_id"]].append(_data_key(cur[r["claim_id"]]))
    return cur, versions


def _content_key(text, evidence, downstream):
    return (_S.norm_text(text), tuple(sorted(_S.norm_text(x) for x in _S.as_list(evidence) if isinstance(x, str))), str(downstream))


def _data_key(d):
    """`(content key, attributes)` of stored claim data (`entry_to_data` form)."""
    return (_content_key(d.get("text"), d.get("evidence"), d.get("downstream")),
            (str(d.get("claim_kind")), d.get("critical") is True, d.get("irrev") is True))


def _entry_key(e):
    """`(content key, attributes)` of an author entry, in the form `entry_to_data` stores (review LOW: claim_kind, criticality and the
    irreversible flag are part of the claim, so a resend that changes only those is no longer taken as declared)."""
    return (_content_key(e.get("claim"), e.get("evidence"), e.get("downstream_agent")),
            (str(e.get("claim_kind")), e.get("criticality") == "critical", e.get("irreversible_downstream") is True))


def _pending_entries(rows, owner, entries, calls=None, root=None, tasks=None, call_sources=None, entry_sources=None, sources_out=None):
    """Issue 33 change 3A: `(new, clashes)` (or `(new, clashes, new_tasks)` when `tasks` is given) of the entries against the claims this owner already declared. An entry with the content and
    attributes of an own claim (any version, amendments included) is declared already (skipped, so a re-run registers nothing twice); an
    entry with the content of an own claim but other attributes, or whose label names an own claim with other content, is a clash (named,
    never registered: this hook mints new claims only); the rest is new.
    `calls` (the call index of each entry, `_prompt_claim_calls`) applies the rules between the author's calls: an entry is superseded by a
    LATER call that sends an entry under the same label (the resend of a fix: the old entry is neither registered nor reported again,
    review FINDING 3); an exact repeat counts once; inside ONE call a repeated label, and across calls the claim text, evidence and
    downstream agent of an earlier pending entry under another label, are named and not registered (the dispatch gate's `batch_problems`
    rules `label` and `duplicate`, applied per entry as the stop fallback registers per entry, review item 6). Without `calls` (the
    re-check inside the ledger transaction, and a claim file) only the rules against the declared claims apply. An entry that carries a
    `claim_id` (the amend form, no label needed) is named, never passed on (review v2 FINDING 2: `register_specs` needs a label). With
    `calls`, the dispatch gate's other within-batch rules (`batch_problems`: duplicate with the evidence order kept, the same `supersedes` or
    `ext_ref` target) are applied per entry against the entries kept before it (review v2 FINDING 4); only an entry that passes the entry
    check (`validate_claim`) is kept, the order of `register_specs_partial`, so an invalid entry never shadows a valid one (review v3
    FINDING 2: it still goes to `new`, where `register_specs_partial` names it dropped)."""
    import time as _time
    import _claim_fold as _F
    import _claim_register as _A
    cur, versions = _own_claims(rows, owner)
    full = {v: cid for cid, vs in versions.items() for v in vs}
    base = {v[0]: cid for cid, vs in versions.items() for v in vs}
    fold_claims = _F.fold(rows, _time.time()).claims
    by_label = {
        _S.norm_text(d.get("label")): cid
        for cid, d in cur.items()
        if d.get("label") and (cid not in fold_claims or fold_claims[cid].state not in _F.CLOSED)
    }
    last = {}
    if calls is not None:
        for c, e in zip(calls, entries):
            if isinstance(e, dict) and _S.norm_text(e.get("label")):
                last[_S.norm_text(e.get("label"))] = c
    all_cur, all_decl_keys, decl_owner = {}, {}, {}
    for r in rows:
        if not (isinstance(r, dict) and isinstance(r.get("data"), dict) and isinstance(r.get("claim_id"), str)):
            continue
        rcid = r["claim_id"]
        if r.get("kind") == "declared":
            all_cur[rcid] = dict(r["data"])
            all_decl_keys[rcid] = [_data_key(all_cur[rcid])]
            decl_owner[rcid] = r.get("owner")
        elif r.get("kind") == "amended" and rcid in all_cur:
            all_cur[rcid].update({kf: vf for kf, vf in r["data"].items() if kf in AMEND_FIELDS})
            all_decl_keys[rcid].append(_data_key(all_cur[rcid]))
    new, new_tasks, clashes, exact, labels, kept = [], [], [], set(), {}, []
    for k, e in enumerate(entries, 1):
        t_val = tasks[k - 1] if tasks is not None and k - 1 < len(tasks) else ""
        src = None
        if calls is not None and call_sources is not None:
            src = call_sources.get(calls[k - 1])
        elif entry_sources is not None and k - 1 < len(entry_sources):
            src = entry_sources[k - 1]
        if not isinstance(e, dict):
            new.append(e)
            if tasks is not None:
                new_tasks.append(t_val)
            if sources_out is not None:
                sources_out.append(src)
            continue
        label, key = _S.norm_text(e.get("label")), _entry_key(e)
        if calls is not None:
            c = calls[k - 1]
            if label and last.get(label) != c:
                continue                                  # superseded: a later call resent this label
            ex = json.dumps(e, sort_keys=True)
            if ex in exact:
                continue
            exact.add(ex)
        ecid = e.get("claim_id").strip() if isinstance(e.get("claim_id"), str) else ""
        if ecid and ecid in decl_owner and decl_owner[ecid] != owner:
            clashes.append(f"entry {k} ({label or ecid}): author-foreign-id: claim {ecid} belongs to {decl_owner[ecid]}")
            continue
        if key in full:
            continue
        if ecid and key in all_decl_keys.get(ecid, ()):
            continue
        if "claim_id" in e:
            cid_val = e.get("claim_id")
            clashes.append(f"entry {k} ({label or cid_val}): names the claim {cid_val} by claim_id; this hook registers new "
                           "claims only, so the change was not applied: a by-id entry (an amend or a withdraw) is applied only by your "
                           "dispatcher call `CLAIMS-YAML: <this file>` (canon clause 17); send that call")
            continue
        if calls is not None and label and (c, label) in labels:
            clashes.append(f"entry {k} ({label}): repeats the label of entry {labels[(c, label)]} in the same dispatcher call; give each claim its own label")
            continue
        if key[0] in base:
            clashes.append(f"entry {k} ({label}): has the claim text, evidence and downstream agent of your claim {base[key[0]]} with another "
                           "claim_kind, criticality or irreversible flag; this hook registers new claims only, so the change was not applied")
            continue
        if label and label in by_label:
            clashes.append(f"entry {k} ({label}): the label already names your claim {by_label[label]} with other content; this hook "
                           "registers new claims only: to change that claim add its `claim_id` and an `amendment` and send `CLAIMS-YAML:` "
                           "(canon clause 17); for a new claim choose a label no claim of yours holds")
            continue
        if src and src[0] == "inline" and src[2]:
            iw_prob = _A.inline_writable([e])
            if iw_prob is not None:
                clashes.append(f"entry {k} ({label}): {iw_prob}")
                continue
        if calls is not None:
            if _S.validate_claim(e, root, owner.rsplit(":", 1)[0]):
                new.append(e)                             # refused by the entry check: no batch rule, named by `register_specs_partial`
                if tasks is not None:
                    new_tasks.append(t_val)
                if sources_out is not None:
                    sources_out.append(src)
                continue
            more = _S.batch_problems([x for _k, x in kept] + [e])      # only entry len(kept) + 1 can be named: the kept ones passed already
            if more:
                pos = [kk for kk, _x in kept] + [k]
                clashes.append(f"entry {k} ({label}): " + re.sub(r"entry (\d+)", lambda m: f"entry {pos[int(m.group(1)) - 1]}"
                                                                 if 0 < int(m.group(1)) <= len(pos) else m.group(0), more[0]))
                continue
            kept.append((k, e))
            if label:
                labels[(c, label)] = k
        new.append(e)
        if tasks is not None:
            new_tasks.append(t_val)
        if sources_out is not None:
            sources_out.append(src)
    if tasks is not None:
        return new, clashes, new_tasks
    return new, clashes


def _block_key(items):
    """The identity of what a per-stop block reports (the pending entries and problems), so the same set is never blocked twice."""
    import hashlib
    return hashlib.sha256(json.dumps(items, sort_keys=True, default=str).encode()).hexdigest()[:16]


def may_block(rows, owner, key):
    """The bound of the per-stop blocks (issue 33 change 3A): a `register-gate` block of this owner for the same pending set (`key`) is never
    repeated, and the owner's `register-gate` blocks stop at `C8_author_hold_ceiling`. A successful registration writes no block row: it is
    bounded by its entries (each is declared once, so the same transcript at the next stop registers nothing)."""
    mine = [r for r in rows if isinstance(r, dict) and r.get("kind") == "hold_block" and r.get("owner") == owner
            and isinstance(r.get("data"), dict) and r["data"].get("kind") == "register-gate"]
    return len(mine) < HOLD_CEILING and not any(r["data"].get("key") == key for r in mine)


def _per_stop(root, rows, owner, transcript_text, payload=None):
    """Issue 33 change 3A: the stop of an author that already owns a claim or was already blocked once (a `SendMessage` resume keeps its agent
    id; a second batch comes after the first registration). The dispatcher calls since the last stop are the entries of the author's own
    dispatcher calls in the transcript that are not declared yet (`_pending_entries` against the ledger), so the read is idempotent and needs
    no stop marker in the transcript. New entries that register (at least one; a dry run of `register_specs_partial`, which reads the rows
    and the evidence files only) -> `register` (the problems of other calls go with them as dropped lines); a pending set that would be
    refused as a whole, or only problems -> `block` once per pending set (`may_block`), else `allow entries-refused`: the stop is NOT owned by
    this gate, so `claim-author-hold` judges it (review FINDING 1: a `register` that `main` then drops silently let both hooks step aside),
    and `main` records the refused entries (`entry_dropped` rows); nothing pending -> None (the caller allows)."""
    p = _per_stop_plan(root, rows, owner, transcript_text, payload=payload)
    if p["refused"] is None:
        return "register", (p["new"], p["where"] or "", "dispatcher", p["extra"], p.get("yaml_files") or [], p.get("tasks"), p.get("sources"))
    if p["refused"]:
        reason = _unintercepted_problems(p["refused"])
        if may_block(rows, owner, _block_key([[], reason])):      # the same key `main` writes for a block of this reason
            return "block", reason
        return "allow", "entries-refused"
    return None


def _per_stop_plan(root, rows, owner, transcript_text, payload=None):
    """The pending set of `_per_stop`: `new` entries, `where` (task dir for ids command hint), `extra` (problems of other calls and clashes) and
    `refused`: None when the new entries register, else the problems a block reports (the refusal of `register_specs_partial` first, then
    `extra`: the order `main` used, so the block key is unchanged; an empty list when nothing is pending). A problem this owner already recorded as
    `entry_dropped` (`_dropped_seen`; reported with an earlier registration, or recorded after its block) is not reported again (review v3 FINDING 1), so a
    stop whose pending set holds only such problems returns `refused = []` and the hold judges it."""
    import _claim_register as _A
    calls, problems, where, yaml_files, call_sources = _prompt_claim_calls_ex(transcript_text, root, payload=payload)
    sources_out = []
    new, clashes, new_tasks = _pending_entries(
        rows, owner, [e for _c, e, _t in calls], [c for c, _e, _t in calls], root,
        tasks=[t for _c, _e, t in calls], call_sources=call_sources, sources_out=sources_out,
    )
    extra = problems + clashes
    refused = []
    if new:
        _specs, pairs, _dropped, refused = _A.register_specs_partial(rows, owner, new, root, tasks=new_tasks)
        if pairs and not refused:
            return {"new": new, "where": where, "extra": extra, "yaml_files": yaml_files,
                    "tasks": new_tasks, "sources": sources_out, "refused": None}
    seen = _dropped_seen(rows, owner)
    return {"new": new, "where": where, "extra": extra, "yaml_files": yaml_files,
            "tasks": new_tasks, "sources": sources_out,
            "refused": [p for p in list(refused) + extra if _drop_ident(p) not in seen]}


def _valid_pause_hit(payload, role, kinds=None):
    """A valid pause (live agent, ...) means the stop is a wait, not a report: emit `valid_pause.hit`
    and return True. `kinds` limits the honoured kinds. Any failure returns False and the old check runs (fail open)."""
    try:
        import time
        from _valid_pause import valid_pause
        p = valid_pause(payload, role)
        if p is None or (kinds is not None and p.kind not in kinds):
            return False
        try:
            from _hook_errors import append_event
            sid = payload.get("session_id")
            append_event(os.environ.get("CLAUDE_PROJECT_DIR") or payload.get("cwd") or "",
                         {"event_name": "valid_pause.hit", "timestamp": time.time(), "session_id": sid if isinstance(sid, str) else "",
                          "hook": NAME, "role": role, "kind": p.kind,
                          **(getattr(p, "extra", None) or {})})
        except Exception:
            pass
        return True
    except Exception:
        return False


def decide(payload, root, rows, transcript_text):
    """`block` or `allow` with the reason; pure on its inputs."""
    if payload.get("agent_type") not in AUTHORS or payload.get("stop_hook_active") is True:
        return "allow", "not-author-or-repeat"
    if _live_children_now(payload):
        return "allow", "child-live"                  # A live child or task: claim-author-hold owns this stop; the next real stop registers
    if _valid_pause_hit(payload, "author", ("live-agent", "live-shell", "wait-line")):
        return "allow", "valid-pause"                 # live-only kinds release the end-turn-while-live path; author-no-claim stays
    owner = f"{payload.get('session_id')}:{payload.get('agent_id') or 'agent-unknown'}"[:200]
    blocked = _already_blocked(rows, owner)
    owns = any(r.get("kind") == "declared" and r.get("owner") == owner for r in rows if isinstance(r, dict))
    if blocked and combo_unproved(rows):
        # The second stop with the same outside-root claim file problem is handed to main (`_unintercepted` decides; any other verdict falls through as before)
        try:
            if _unintercepted(root, rows, owner, transcript_text, payload=payload) == ("allow", "needs-main"):
                return "allow", "needs-main"
        except Exception:
            pass
    if blocked or owns:                               # issue 33 change 3A: per stop, not per owner: a resume or a second batch is registered
        got = _per_stop(root, rows, owner, transcript_text, payload=payload) if combo_unproved(rows) else None
        if got is not None:
            return got
        return ("allow", "already-blocked") if blocked else ("allow", "registered")
    if dispatcher_launched(rows, owner):              # G1 (CA-10): the call went out and `claim-dispatch-gate` did not intercept it (`hook_gap combo_unproved`): REASON would order the same call again
        if not combo_unproved(rows):
            return "allow", "dispatch-unintercepted"      # `claim-author-hold` takes over and sends the claims through the final `claims` array
        return _unintercepted(root, rows, owner, transcript_text, payload=payload)      # a dispatcher call the gate left unintercepted (`subagent:Agent` is in `deny_delivery_proved` at HEAD, so this arises under an override): register claim file here, or block once (never a silent allow)
    empty = unread = False
    for fp in _written_claims_paths(transcript_text):
        path = fp if os.path.isabs(fp) else os.path.join(root, fp)
        try:
            with open(path, encoding="utf-8") as f:
                if _lists_a_claim(f.read(1024 * 1024)):
                    return "block", REASON
                empty = True
        except OSError:
            unread = True                       # written, but its content cannot be checked: the author still has to register
    if unread:
        return "block", REASON
    if empty:
        return "block", REASON_EMPTY
    return "block", REASON_NONE


def _gap_once(root, session, L, kind, what):
    """One `hook_gap` row per (kind, what) and session for a fail-open branch (never raises: the gate fails open)."""
    def decision(rows, fold):
        for r in rows:
            d = r.get("data") or {}
            if r.get("kind") == "hook_gap" and d.get("kind") == kind and d.get("what") == what:
                return None, []
        return None, [("hook_gap", None, None, {"kind": kind, "what": what, "slice": "S3"}, None)]
    try:
        L.transact(root, session, decision)
    except Exception:
        pass


def _gap_on_error(payload):
    """The gap record of an exception (best effort, never raises): a `hook_gap` row in the ledger of a usable session, else a `session: null`
    spool line (the payload is unreadable or has no session id, so no ledger can hold the row)."""
    try:
        import _claim_ledger as L
        sid = payload.get("session_id") if isinstance(payload, dict) else None
        root = L.project_root(payload.get("cwd") if isinstance(payload, dict) else None)
        if L.session_ok(sid):
            _gap_once(root, sid, L, "hold_not_judged", "register_hook_error")
        else:
            L.unreadable(root, None, "session_id")
    except Exception:
        pass


def _block_rows(root, session, L, owner, key=None):
    """The ledger record of a block: a `hold_block` row (n counts this gate's earlier blocks of the owner; `key` names the pending set a
    per-stop block reported, `may_block`) and a `handed_to_main` row."""
    def decision(rows, fold):
        n = 1 + sum(1 for r in rows if r.get("kind") == "hold_block" and r.get("owner") == owner and (r.get("data") or {}).get("kind") == "register-gate")
        data = {"n": n, "kind": "register-gate", "claims": []}
        if key is not None:
            data["key"] = key
        return None, [("hold_block", None, owner, data, None),
                      ("handed_to_main", None, owner, {"cause": "register-gate", "claims": []}, None)]
    try:
        L.transact(root, session, decision)
    except Exception:
        pass


def _handed_rows(root, session, L, owner):
    """The `handed_to_main` row (cause `needs-main`, no names: the claim path is the defect, no claim name is left to register) of the repeated
    outside-root claim file problem; the row of `_claim_author._handed` (never raises)."""
    try:
        L.transact(root, session, lambda rows, fold: (None, [("handed_to_main", None, owner, {"cause": "needs-main", "claims": [], "names": []}, None)]))
    except Exception:
        pass


def dispatch_prompts(fold, ids, session=None):
    """The by-id dispatch prompts of `ids`, one per batch of at most `BATCH_CAP` ids: the fenced json id array, an empty line, then the line
    `CLAIM-BLOCKS: <dir>` of the hook-written block files (with a `session`; without one, the hook-built claim blocks inline). The same text
    as `_claim_gate.dispatch_prompt` (a test pins the equality; this hook does not import the gate module), which the dispatch gate checks
    (`blocks_missing`), so the author never copies a block (R1-xcheckS-1 (a), BD-1, R1-rework-1)."""
    import _claim_render as _R

    def one(batch):
        head = "```json\n" + json.dumps([{"claim_id": cid} for cid in batch]) + "\n```"
        if session is not None:
            return head + "\n\nCLAIM-BLOCKS: " + _S.blocks_dir_rel(session)
        return "\n\n".join([head] + [_R.reviewer_block(fold.dossier(cid)) for cid in batch])
    return [one(ids[i:i + BATCH_CAP]) for i in range(0, len(ids), BATCH_CAP)]


_ENTRY_POS = re.compile(r"^entry \d+ ")


DROP_STORED = 300      # the stored length of an `entry_dropped` problem
DROP_IDENT = 288       # below the shortest stored text minus its position (`entry 99999 ` is 12 chars): the ident of both sides is equal


def _drop_ident(problem):
    """The identity of a dropped-entry problem without its position (`entry k `): the same entry at another position is the same drop. The
    text is cut at the stored length first, then the position is stripped, then cut at `DROP_IDENT`, so a live problem longer than the stored
    text and its stored row have the same ident (review v4 FINDING 1)."""
    return _ENTRY_POS.sub("", str(problem or "")[:DROP_STORED])[:DROP_IDENT]


def _dropped_seen(rows, owner):
    """The idents of the `entry_dropped` rows of this owner (review v4 FINDING 2: one author's drop never silences another author's). A row
    without an owner (written before the owner slot was filled) matches no owner: such a problem is reported once more, bounded by `may_block`."""
    return {_drop_ident((r.get("data") or {}).get("problem")) for r in rows
            if isinstance(r, dict) and r.get("kind") == "hook_gap" and r.get("owner") == owner
            and (r.get("data") or {}).get("what") == "entry_dropped"}


def _drop_specs(rows, dropped, owner):
    """The `hook_gap entry_dropped` rows (owner = the author) of the dropped entries this owner has not recorded yet (once per problem,
    position-free, review LOW)."""
    seen = _dropped_seen(rows, owner)
    out = []
    for d in dropped:
        if _drop_ident(d) not in seen:
            seen.add(_drop_ident(d))
            out.append(("hook_gap", None, owner, {"kind": "hold_not_judged", "what": "entry_dropped", "problem": str(d)[:DROP_STORED]}, None))
    return out


def _record_dropped(root, session, L, owner, dropped):
    """Write `_drop_specs` in one transaction (the record of refused entries this gate does not block on; never raises)."""
    try:
        L.transact(root, session, lambda rows, fold: (None, _drop_specs(rows, dropped, owner)))
    except Exception:
        pass


def _register_claims(root, session, L, owner, entries, where, source="yaml", extra=(), yaml_files=(), tasks=None, entry_sources=None, caller="", payload=None):
    """Write the `declared` rows of the entries (owner = the author) in one transaction and stamp each `claim_id` into its claim file under
    the per-task claims lock (`persist_batch`; no id map file is written) or file back tasked inline batches (`file_inline_batch`). Returns `(reason, problems)`: the block reason with the
    hook-built dispatch prompt(s) and `claim_funnel.py ids` hint, or None and the problems of a refused file (nothing is written then).
    Issue 33 change 3A: the entries are filtered inside the transaction against the claims the owner already declared (`_pending_entries`),
    so an entry is registered once, a re-run or a concurrent registration writes nothing more, and a resume or a second batch registers only
    its new entries. `extra`: problems of the author's other dispatcher calls, reported with the dropped entries."""
    import _claim_register as _A
    import _claim_fold as _F
    out = {}

    def decision(rows, fold):
        kept_sources = []
        eff_tasks = list(tasks) if tasks is not None else [""] * len(entries)
        new, clashes, new_tasks = _pending_entries(
            rows, owner, entries, root=root, tasks=eff_tasks,
            entry_sources=entry_sources, sources_out=kept_sources,
        )
        if not new:
            out["pairs"] = None
            if clashes:                                 # review v3 FINDING 3: entries named only as clashes are refused, never silent
                out["problems"] = clashes
                return None, _drop_specs(rows, clashes, owner)
            return None, []
        specs, pairs, dropped, problems = _A.register_specs_partial(rows, owner, new, root, tasks=new_tasks)
        reg_dropped = list(dropped)
        problems = list(problems) + clashes if problems else problems      # a refused set names its clashes too
        dropped = list(dropped) + list(extra) + clashes if pairs and not problems else dropped
        out["pairs"], out["problems"], out["dropped"] = pairs, problems, dropped
        if dropped and pairs and not problems:      # issue 33 change 3A (DR-C): a dropped entry is never silent: one ledger row each (once per problem)
            specs = list(specs) + _drop_specs(rows, dropped, owner)
        if pairs and not problems:
            now = time.time()
            after = _F.fold(L.pseudo_rows(rows, specs, now), now)      # the blocks come from the rows this transaction writes
            out["prompts"] = dispatch_prompts(after, [cid for _lb, cid in pairs], session)
            out["blocks"] = {cid: _R.reviewer_block(after.dossier(cid)) for _lb, cid in pairs}
            per_file_pairs = {}
            inline_batches = {}
            if entry_sources is not None:
                dropped_idx = set()
                for d in reg_dropped:
                    parts = d.split(" ", 2)
                    if len(parts) >= 2 and parts[1].isdigit():
                        dropped_idx.add(int(parts[1]) - 1)
                kept_items = [(e, src) for idx, (e, src) in enumerate(zip(new, kept_sources)) if idx not in dropped_idx]
                for (e, src), (lb, cid) in zip(kept_items, pairs):
                    if src and src[0] == "yaml" and src[1]:
                        per_file_pairs.setdefault(src[1], []).append((lb, cid))
                    elif src and src[0] == "inline" and src[2]:
                        b_entries, b_pairs = inline_batches.setdefault((src[1], src[2]), ([], []))
                        b_entries.append(e)
                        b_pairs.append((lb, cid))
            out["per_file_pairs"] = per_file_pairs
            out["inline_batches"] = inline_batches
            out["has_entry_sources"] = entry_sources is not None
        return None, specs
    import _claim_render as _R
    L.transact(root, session, decision)
    if out.get("problems"):
        return None, out["problems"]
    pairs = out.get("pairs")
    if not pairs:
        return None, []
    prompts = out.get("prompts") or []
    if out.get("blocks"):
        _R.write_block_files(root, session, out["blocks"])      # the files the CLAIM-BLOCKS line names (R1-rework-1); a failure is the hook's fail-open
    if out.get("has_entry_sources"):
        for yf in yaml_files or ():
            fpairs = (out.get("per_file_pairs") or {}).get(yf)
            if fpairs:
                _A.persist_batch(root, yf, fpairs)
    else:
        for yf in yaml_files or ():
            _A.persist_batch(root, yf, pairs)
    if source == "dispatcher":
        for (_call_idx, task_rel), (b_entries, b_pairs) in (out.get("inline_batches") or {}).items():
            _A.file_inline_batch(root, task_rel, caller, b_entries, b_pairs, hook_name=NAME, payload=payload)
    task_hint = "<task>"
    if where:
        try:
            task_dir = os.path.dirname(where) if os.path.basename(where) == "claims" else where
            task_hint = os.path.relpath(task_dir, root).replace(os.sep, "/")
        except Exception:
            task_hint = "<task>"
    also = f"stamped into the claim file; print ids and prompts any time with `python .laiath/scripts/claim_funnel.py ids {task_hint} --prompt`"
    lines = [f"{lb} -> {cid} (REGISTERED)" for lb, cid in pairs]
    calls = "once" if len(prompts) <= 1 else f"in several calls, {len(prompts)} in all, once per prompt below in order,"
    body = []
    for i, pr in enumerate(prompts, 1):
        body += ["", f"Dispatch prompt {i} of {len(prompts)}:" if len(prompts) > 1 else "Dispatch prompt:"] + pr.split("\n")
    nxt = ("call Agent(subagent_type=\"claim-audit-dispatcher\") " + calls + " with exactly the dispatch prompt below, unchanged, then name these ids in the "
           "`claims` array of your return block and end your turn after the last call returns.")
    det = ["The ledger ids are hook-assigned (a label is not an id): " + "; ".join(lines),
           "The prompt is the fenced json block with the id array, then the CLAIM-BLOCKS line (the hook wrote the claim blocks there); " + also
           + f"; one call holds at most {BATCH_CAP} ids."]
    dropped = out.get("dropped") or []
    if dropped:                                      # the `hook_gap entry_dropped` rows are the record: no `hold_block` row, which would spend a C8 stop of the now-live hold
        det.append(f"{len(dropped)} entr{'y was' if len(dropped) == 1 else 'ies were'} NOT registered (recorded in the ledger): "
                   + " | ".join(dropped) + "; fix only those and send them in a new dispatcher call: this hook registers the new entries "
                   "at your next stop.")
    srcs = SOURCE_TEXT.get(source, SOURCE_TEXT["yaml"])
    return _msg("claims-registered", f"the claim entries of {srcs} were registered by this hook, because your dispatcher call went out without registering them and issued you no id.",
                nxt, det, stop="do not register the claims again; send the dispatch prompt once: it is the second call of the registration, not a repeat of the first.", payload=body), []


def _fit(reason):
    """Playbook R12: the DETAIL lines go to a file when the text runs long; the text as it is when anything fails."""
    try:
        import re
        m = re.match(r"^[^(]*\(([^)]*)\)", reason)
        return _S.fit_message(reason, NAME, m.group(1) if m else "block")
    except Exception:
        return reason


def main() -> None:
    payload = None
    try:
        import _claim_stdin
        try:
            payload = _claim_stdin.read_payload(sys.stdin.buffer)   # read first: the gap record of an injected fault needs the session
        except Exception as e:
            if type(e).__name__ == "EmptyPayload":
                return                                 # empty/blank stdin: no payload, a silent no-op
            raise
        fault_point(NAME)
        if isinstance(payload, dict) and payload.get("agent_type") not in AUTHORS:
            return
        import _claim_ledger as L
        import _safe_io as IO
        root = L.project_root(payload.get("cwd") if isinstance(payload, dict) else None)
        if L.claim_audit_off(root):                      # mode off: pass silently, before any ledger write, gap or kill-switch
            return
        session = payload.get("session_id") if isinstance(payload, dict) else None
        if not (isinstance(payload, dict) and L.session_ok(session)):
            L.unreadable(root, None, "session_id")       # gap: no usable session id has no ledger, so the spool line (`session: null`) is the record
            return
        if L.kill_switch(root, session, "S3")[0]:
            _gap_once(root, session, L, "hold_not_judged", "register_kill_switch")
            return
        tpath = payload.get("agent_transcript_path")
        if not isinstance(tpath, str) or not tpath:
            _gap_once(root, session, L, "field_unreadable", "agent_transcript_path")
            return
        try:
            raw, cut = IO.read_tail(tpath, TRANSCRIPT_MAX_BYTES)       # the newest records: an oversize transcript still decides
        except OSError:                                                # missing, a FIFO or device, unreadable: a gap row, not silence
            _gap_once(root, session, L, "hold_not_judged", "register_transcript_unreadable")
            return
        text = (raw.partition(b"\n")[2] if cut else raw).decode("utf-8", "replace")      # a cut tail starts inside a line: drop that line
        rows, _problems = L.read_rows(root, session)
        verdict, reason = decide(payload, root, rows, text)
        owner = f"{session}:{payload.get('agent_id') or 'agent-unknown'}"[:200]
        key = None
        if verdict == "register":
            reg_tuple = reason
            entries, where, source, extra = reg_tuple[:4]
            yaml_files = reg_tuple[4] if len(reg_tuple) > 4 else ()
            tasks = reg_tuple[5] if len(reg_tuple) > 5 else None
            entry_sources = reg_tuple[6] if len(reg_tuple) > 6 else None
            reason, problems = _register_claims(
                root, session, L, owner, entries, where, source, extra, yaml_files,
                tasks=tasks, entry_sources=entry_sources, caller=payload.get("agent_type") or "", payload=payload,
            )
            if reason is None and problems:
                refused = list(problems) + list(extra)
                verdict, reason = "block", _unintercepted_problems(refused)
                key = _block_key([[], reason])                # review v2 FINDING 1: the key `_per_stop` checks for this reason at the next stop
                if not may_block(rows, owner, key):           # issue 33 change 3A: the same refused set is blocked once, the owner's blocks are capped
                    _record_dropped(root, session, L, owner, refused)      # rows changed since `decide` (its dry run said `register`): never silent
                    return
            elif reason is None:
                return                                # a concurrent registration of this author: nothing more to say
            else:
                record_deny(NAME, "block", payload, reason)
                print(json.dumps({"decision": "block", "reason": _fit(reason)}))
                return
        if verdict == "allow" and reason == "needs-main":           # The R4 hand-off (`_claim_author._handed`): the hold ends, main registers nothing by name
            _handed_rows(root, session, L, owner)
            return
        if verdict == "allow" and reason == "entries-refused":      # not blocked again (same set, or the cap): the hold judges, the ledger records
            _record_dropped(root, session, L, owner, _per_stop_plan(root, rows, owner, text, payload=payload)["refused"] or [])
            return
        if verdict == "block":
            if key is None and isinstance(reason, str):
                key = _block_key([[], reason])                # a block decided by `decide` is keyed by its reason (`_per_stop` checks the same key)
            _block_rows(root, session, L, owner, key)
            record_deny(NAME, "block", payload, reason)
            print(json.dumps({"decision": "block", "reason": repeat_form(NAME, payload, _fit(reason))}))
    except SystemExit:
        raise
    except Exception as e:
        _gap_on_error(payload)                  # the gap row of this fail-open path (hook_error exits, so it comes first)
        hook_error(NAME, e, payload if isinstance(payload, dict) else None, "open")


if __name__ == "__main__":
    main()
    sys.exit(0)
