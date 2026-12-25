# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Decision function of `claim-pass-gate` (claim-audit plan sections 4.2 rows 5 and 6, 5.2 and 6.1, slice S7).

`pass_gate_decision(payload, rows, fold, now, root=None, ks=None, env=None)` is the decide function of `_claim_ledger.transact` for a
PreToolUse `Agent` or `Task` call: pure (no I/O, no clock), total over any payload and any ledger, and the one function
`claim_funnel.py replay` calls on a corpus entry of kind `pass_gate`. The hook file `claim-pass-gate.py` is the thin shell (stdin, kill
switch, `transact`, the deny JSON and the `updatedInput` allow JSON). It returns `(result, specs)` as `_claim_gate.gate_decision` does:
`result` = `{decision: allow|deny, kind, text, system, updated_input}` (`updated_input` is the new `tool_input` of the one case that
delivers the supplement by `updatedInput`, else None; `notes` is set on allow when pinned evidence drifted), `specs` = the
`(kind, claim_id, owner, data, at)` rows of ONE append.

THE DECISION (the reference model's predicate `Model.has_standing` is the oracle, `test_claim_fold_differential.py` runs both):
  * the call is in scope when it is an `Agent` or `Task` call whose `tool_input.subagent_type` is a string of the schema list
    `guarded_downstream_set` (exact, no strip); every other call is untouched: no ledger is opened, read or created (P01);
  * a guarded dispatch is allowed only when its citation (`_claim_cite.cited_ids`, the parser the step gate shares: the FIRST non-blank line
    of its prompt `claim_ids: c1,c2`, one line, or else the `## Claims` section of a wp/ or fix/ brief the prompt names, read under `root`; at
    most `cite_cap` ids) lists at least one claim that is PASS, not superseded, with `downstream_agent` equal to the target type
    and, before `Claim.pinned`, whose recorded `evidence_hash` has not drifted under `root` (`standing_check`); a missing or malformed header,
    an empty list, and ids without standing deny `pass_denied` (there is no waiver, W13); a listed id never allows by itself (an id that is not
    a standing PASS adds nothing);
  * the first allowed dispatch citing a standing PASS with recorded `evidence_hash` appends one `pass_pinned {claim_id}` row (once per
    claim, before `Claim.pinned` is set); after the pin, evidence drift does not remove standing and the allow carries a drift note;
  * a dispatch that has standing carries the `VERIFIED CLAIMS` block built from the ledger only (`_claim_render.supplement_block`): added to
    the prompt by `updatedInput` where that delivery is proved (`updated_input_proved`), else denied ONCE with the exact block
    (`supplement_fallback`), and allowed without it when the same dispatch comes again (the gate is satisfied, the block is the aid; the key is
    owner and type plus either the prompt sha (a claim that changes state between the deny and the second call cannot make a second deny, DR-S7-15)
    or the sorted standing ids with the block sha (a re-worded retry with the same claims and block is the same dispatch, R1-rework-7); another
    owner, type or claim set is denied once too, `_same_dispatch`); a prompt that already
    holds the exact block is allowed unchanged (never appended twice);
  * outside `deny_delivery_proved` (and `CLAIM_GATE_PROVE`) nothing is enforced and no supplement is delivered: allow, one
    `hook_gap(combo_unproved)` (R60 by analogy, DR-S7-4);
  * no counter, no ladder, no HOLD: the rows written (`pass_denied`, `supplement_injected`, `supplement_fallback`, `pass_pinned`) are audit-only
    or pin-only in the fold, carry no `call`, and are neutral to C2, C3 and T1; blocker state is S4's and is never read here (W4: both gates must allow).
Order of the checks: not in scope; unusable session; kill switch; the ledger trust seam (a detected hash-chain break fails open at most `chain_break_failopen_max` times per session, then `chain_break_gate` denies); the field gap
of `tool_use_id`; the unproved combination; the header; the standing check; the block. Stdlib only.
"""
import hashlib

import _claim_cite as C
import _claim_gate as G
import _claim_ledger as L
import _claim_render as R
import _claim_schema as S

SLICE = "S7"
TOOL = "Agent"                      # `Task` is the same tool under its older name (`_claim_gate.classify`)
BLOCK_SHA_CHARS = 12
PROMPT_SHA_CHARS = 12
ID_MAX_CHARS = 80
REASON_MAX_CHARS = 120
NO_HEADER_DETAIL = ("the prompt does not start with a `claim_ids:` line and names no wp/ or fix/ brief whose `## Claims` section lists a claim id. "
                    "Cite the claims in one of two forms: a first non-blank line `claim_ids: c1,c2` (or a one-line JSON array), or the brief's "
                    "`## Claims` section; at most {n} ids (`cite_cap`).")
BAD_HEADER_DETAIL = ("the `claim_ids:` line or the brief's `## Claims` citation is malformed: the header list must be on that one line, ids of 1 to 80 "
                     "characters without spaces, commas, brackets or quotes, no empty item; at most {n} ids (`cite_cap`) in either form.")
EMPTY_DETAIL = "the `claim_ids` list is empty: a guarded dispatch has no waiver, it needs one verified claim."


def classify(payload, env=None):
    """The guarded downstream type of a call this hook decides, else None: an `Agent` or `Task` call whose `tool_input.subagent_type` is a
    string in `guarded_downstream_set` (exactly that schema list: the old `CLAIM_GUARDED_DOWNSTREAM_ADD` environment variable is ignored, G11,
    so no environment can narrow or widen what is guarded). `env` is kept for the callers' signature. Total."""
    if not isinstance(payload, dict) or payload.get("tool_name") not in ("Agent", "Task"):
        return None
    ti = payload.get("tool_input")
    st = ti.get("subagent_type") if isinstance(ti, dict) else None
    if not isinstance(st, str):
        return None
    return st if st in S.schema()["guarded_downstream_set"] else None


def _one(x, n):
    return " ".join(R._s(x).split())[:n]


def _drifted_paths(c, root):
    """Sorted list of evidence paths whose hash differs from `c.evidence_hash` under `root`, else []. Total."""
    eh = getattr(c, "evidence_hash", None)
    if not isinstance(eh, dict) or not eh or not isinstance(root, str) or not root:
        return []
    cur = S.evidence_hashes(getattr(c, "evidence", ()), root)
    if cur == eh:
        return []
    keys = sorted(k for k in (set(eh) | set(cur)) if isinstance(k, str))
    return [k for k in keys if cur.get(k) != eh.get(k)]


def _claim_reason(c, typ, root=None):
    """Why claim `c` gives no standing for `typ`, or None when it does (the predicate of `Fold.has_standing`, one claim,
    plus pre-pin evidence drift when `root` is provided)."""
    if c is None:
        return "unknown to this session"
    if c.state != "PASS":
        return f"state {_one(c.state, 40)}, not PASS"
    if c.pass_superseded_by is not None:
        return "PASS superseded by " + _one(c.pass_superseded_by, ID_MAX_CHARS)
    if c.downstream != typ:
        return "PASS is for " + (_one(c.downstream, 40) if isinstance(c.downstream, str) and c.downstream else "no downstream agent")
    if not getattr(c, "pinned", False):
        drifted = _drifted_paths(c, root)
        if drifted:
            return "evidence drifted: " + ", ".join(_one(p, ID_MAX_CHARS) for p in drifted)
    return None


def standing_check(fold, typ, listed, root=None):
    """`(standing ids, reasons)` of a dispatch to `typ` that lists `listed`: the ids (in order, without repeats) whose claim is a PASS, not
    superseded, with `downstream_agent == typ` (and un-drifted before pin when `root` is set), and `(id, reason)` for every other listed id.
    `any(standing)` equals `fold.has_standing(typ, listed)` when `root` is None (a differential test pins it); S6 imports it. Total over any list."""
    ok, why, seen = [], [], set()
    for key in S.as_list(listed):
        if not isinstance(key, str) or key in seen:                 # a fold id is a string: any other value names no claim and adds no reason line
            continue
        seen.add(key)
        reason = _claim_reason(fold.claims.get(key), typ, root=root)
        if reason is None:
            ok.append(key)
        else:
            why.append((key, reason))
    return ok, why


def pass_ids_for(fold, typ, limit=None, root=None):
    """The ids of the claims that give standing for `typ` (PASS, not superseded, `downstream_agent == typ`, and un-drifted before pin when
    `root` is set), in creation order, at most `limit` (default `batch_cap`): the answer to "which claim would have allowed this"."""
    limit = S.const("batch_cap") if limit is None else limit
    return [cid for cid, c in fold.claims.items() if _claim_reason(c, typ, root=root) is None][:limit]


def _pin_specs(fold, ids, owner, now):
    """First-allow `pass_pinned` specs for cited, standing, unpinned PASS claims with recorded `evidence_hash`."""
    specs, seen = [], set()
    for cid in ids:
        if cid in seen:
            continue
        seen.add(cid)
        c = fold.claims.get(cid)
        if c is not None and getattr(c, "evidence_hash", None) and not getattr(c, "pinned", False):
            specs.append(("pass_pinned", cid, owner, {}, now))
    return specs


def _drift_notes(fold, ids, root):
    """After-pin drift note lines for standing, pinned PASS claims whose evidence drifted under `root`."""
    notes = []
    for cid in ids:
        c = fold.claims.get(cid)
        if c is not None and getattr(c, "pinned", False):
            drifted = _drifted_paths(c, root)
            if drifted:
                notes.append(f"{cid}: evidence drifted after pin: {', '.join(_one(p, ID_MAX_CHARS) for p in drifted)}")
    return notes


def block_sha(block):
    """The first `BLOCK_SHA_CHARS` hex digits of the sha256 of the block in the comparison form (`norm_prompt`: line endings and trailing
    spaces do not count), the identity a ledger row and `claim_funnel.py supplement-check` carry."""
    return hashlib.sha256(R.norm_prompt(block).encode("utf-8", "replace")).hexdigest()[:BLOCK_SHA_CHARS]


def prompt_sha(prompt):
    """The first `PROMPT_SHA_CHARS` hex digits of the sha256 of a dispatch prompt in the comparison form (`norm_prompt`): the identity of the
    dispatch a `supplement_fallback` deny was for. The one-time deny is kept per dispatch (R1-A-2, DR-S7-15, DR-B-18): the same prompt sent again
    for the same type is the second dispatch of the same task; any other prompt (another task with the same standing ids) is a first dispatch and sees the
    block. Total over any value."""
    return hashlib.sha256(R.norm_prompt(prompt).encode("utf-8", "replace")).hexdigest()[:PROMPT_SHA_CHARS]


def _same_dispatch(r, owner, typ, psha, standing, sha):
    """True when ledger row `r` is a `supplement_fallback` of this owner and type for the same dispatch: the same prompt (`prompt_sha`, so a
    claim that changed state between the deny and the retry makes no second deny, R4-I-1) or the same content the block vouches for (the sorted
    standing ids and the block sha, so a re-worded retry with the same claims is no new dispatch, R1-rework-7). Total over any row."""
    if not isinstance(r, dict):
        return False
    d = r.get("data")
    if r.get("kind") != "supplement_fallback" or not isinstance(d, dict) or r.get("owner") != owner or d.get("downstream") != typ:
        return False
    if d.get("prompt_sha") == psha:
        return True
    ids = d.get("ids")
    return (isinstance(ids, list) and all(isinstance(i, str) for i in ids) and sorted(ids) == sorted(standing)
            and d.get("block_sha") == sha)


def pass_gate_decision(payload, rows, fold, now, root=None, ks=None, env=None):
    """The decision of one hooked call (see the module text). `ks` is `kill_switch_eval(root, "S7")`, a triple `(off, source, wanted)` (None:
    no switch); `env` the environment `CLAIM_GATE_PROVE` and `CLAIM_GATE_PROVE_UPDATE` are read from (None: the process environment);
    `root` selects the counter file of the bounded chain-break fail-open (`L.chain_break_gate`: at most `chain_break_failopen_max` fail-opens per session,
    then a deny), reads brief citations (`C.brief_claims`), and checks evidence drift (`S.evidence_hashes`); no other path is read."""
    typ = classify(payload, env=env)
    if typ is None or not L.session_ok(payload.get("session_id")) or not S.finite_number(now):
        return dict(G.ALLOW), []
    off, _why, wanted = ks if ks else (False, "", [])
    if off:                                            # an honoured kill switch always wins (the one bypass, W13)
        return dict(G.ALLOW), L.kill_switch_specs(rows, wanted)
    verdict, cb = L.chain_break_gate(fold, payload.get("session_id"), "pass_gate", rows, root, env, SLICE)
    if verdict == "allow":                             # a hash-chain break: the rows may be forged, nothing rests on them (OQ-S7-5); bounded and recorded (DR-F2)
        return dict(G.ALLOW), cb
    ctx = G.Ctx(payload, rows, fold, now, None, root, env, TOOL)
    ctx.hook = "claim-pass-gate"
    if verdict == "deny":                              # the bound `chain_break_failopen_max` is spent: a plain deny
        return ctx.deny("chain_break_denied")
    ctx.slice_id = SLICE                               # S7's gap rows carry `slice` and are seen only by S7 (DR-S4-28)
    ctx.extra.extend(L.kill_switch_specs(rows, wanted))      # an invalid value is recorded once, in the decision's append
    if not ctx.call:
        ctx.field_gap("tool_use_id")                   # no S7 row carries a `call`, the gap is the canary's signal for the field
    if not S.combo_proved(ctx.caller, TOOL, env):      # a deny reaching no caller is not enforced, so no supplement is promised either
        return ctx.unproved()
    ti = payload["tool_input"]
    prompt = ti.get("prompt")
    ids, problem = C.cited_ids(prompt, C.brief_claims(payload, root))      # R1-rework-6: the header or the brief's `## Claims`, the step gate's parser
    if problem is not None or not ids:
        why = problem or "no_standing"
        detail = (NO_HEADER_DETAIL.format(n=S.const("cite_cap")) if problem == "no_header" else BAD_HEADER_DETAIL.format(n=S.const("cite_cap"))
                  if problem == "bad_header" else EMPTY_DETAIL)
        return ctx.deny("pass_denied", [detail], [],
                        [("pass_denied", None, ctx.owner, {"downstream": typ, "why": why, "listed": []}, now)])
    standing, not_verified = standing_check(fold, typ, ids, root=root)
    if not standing:
        have = pass_ids_for(fold, typ, root=root)
        tail = [f"{_one(i, ID_MAX_CHARS)}: {_one(w, REASON_MAX_CHARS)}" for i, w in not_verified[:S.const("batch_cap")]]
        tail.append(f"pass ids for {typ}: " + (", ".join(_one(i, ID_MAX_CHARS) for i in have) if have else "none"))
        return ctx.deny("pass_denied", [f"none of the listed claims gives standing for {typ}."], tail,
                        [("pass_denied", None, ctx.owner,
                          {"downstream": typ, "why": "no_standing", "listed": [i for i, _w in not_verified]}, now)])
    block, cut = R.supplement_block([fold.dossier(cid) for cid in standing], not_verified)
    sha = block_sha(block)
    psha = prompt_sha(prompt)
    base = {"downstream": typ, "ids": standing, "block_sha": sha, "chars": len(block), "cut": cut}
    pin = _pin_specs(fold, standing, ctx.owner, now)
    drift_notes = _drift_notes(fold, standing, root)

    def _finish_allow(row_spec, updated_input=None):
        res, specs = ctx.allow([row_spec] + pin)
        if drift_notes:
            res = dict(res, notes=drift_notes)
        if updated_input is not None:
            res = dict(res, updated_input=updated_input)
        return res, specs

    if R.norm_prompt(block) in R.norm_prompt(prompt):  # already there (an author pasted it, or a re-dispatch after the fallback)
        return _finish_allow(("supplement_injected", None, ctx.owner, {**base, "mode": "pasted"}, now))
    if S.updated_input_proved(ctx.caller, TOOL, env):
        new = dict(ti, prompt=prompt + "\n\n" + block)
        return _finish_allow(("supplement_injected", None, ctx.owner, {**base, "mode": "updated_input"}, now), updated_input=new)
    asked = any(_same_dispatch(r, ctx.owner, typ, psha, standing, sha) for r in ctx.usable)
    row = {**base, "prompt_sha": psha}
    if asked:                                          # this dispatch was denied once: the gate is satisfied, a second deny would make the loop depend on the author
        return _finish_allow(("supplement_fallback", None, ctx.owner, {**row, "outcome": "allowed_without"}, now))
    return ctx.deny("supplement_fallback", [], block.split("\n"),
                    [("supplement_fallback", None, ctx.owner, {**row, "outcome": "denied"}, now)])
