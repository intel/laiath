# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Decision function of `claim-dispatch-gate` (claim-audit plan sections 2, 2.1, 3, 5 and 9, slice S1).

`gate_decision(payload, rows, fold, now, ext)` is the decide function of `_claim_ledger.transact`: pure (no I/O, no
clock), total over any payload and any ledger the library hands it, and the one function that `claim_funnel.py replay`
calls on a corpus entry. The hook file `claim-dispatch-gate.py` is the thin shell (stdin, kill switch, `ext_ref` reads,
`transact`, the deny JSON); its name has a hyphen and cannot be imported, so the decision lives here. Stdlib only.

It returns `(result, specs)`: `result` = `{decision: allow|deny, kind, text, system}` (`kind` is the message kind of a deny,
a kind of `reg_denied_kinds`, `launch_denied_kinds` or `other_deny_kinds`), `specs` = the (kind, claim_id, owner, data, at)
rows of ONE append (the section 2.1 table says which rows each case writes). Order of the checks (section 2.1 precedence):
kill switch, detected hash-chain break, unreadable Skill `args`, the decision proper (unproved combination, C2 spent), with
the field-gap rows and the kill-switch rows joining the one append.
"""
import json
import os
import re

import _claim_fold as F
import _claim_ledger as L
import _claim_register as Rg
import _claim_render as R
import _claim_schema as S
from _claim_schema import is_material

DISPATCHER = "claim-audit-dispatcher"
REVIEWER = "claim-reviewer"
SLICE = "S1"
_SKILL = re.compile(r"^(?:[^\s:]+:)?claim-audit$")
_CID = re.compile(r"^c(\d{1,9})$")

ALLOW = {"decision": "allow", "kind": None, "text": "", "system": None}


def _int(v, default=0):
    """An int from untrusted data: a bool, a non-number or a number beyond the int range is `default`."""
    try:
        return default if isinstance(v, bool) else int(v)
    except (TypeError, ValueError, OverflowError):
        return default


def classify(payload):
    """`(path, tool)` of a call this hook decides, else None: path `register` (the dispatcher Agent or Task, or the
    claim-audit Skill: a registration or a second dispatch by id) or `launch` (a `claim-reviewer` Agent or Task call). `tool`
    is `Agent` for Agent and Task alike (one tool, two names) or `Skill`. The Skill name field of `tool_input` is `skill`
    (unprobed: the S1 canary case `Skill name field` records the real one, plan section 9.1)."""
    if not isinstance(payload, dict):
        return None
    name, ti = payload.get("tool_name"), payload.get("tool_input")
    ti = ti if isinstance(ti, dict) else {}
    if name in ("Agent", "Task"):
        st = ti.get("subagent_type")
        return ("register", "Agent") if st == DISPATCHER else ("launch", "Agent") if st == REVIEWER else None
    if name == "Skill":
        sk = ti.get("skill")
        return ("register", "Skill") if isinstance(sk, str) and _SKILL.match(sk.strip()) else None
    return None


def ext_refs(payload, root=None):
    """The `ext_ref` targets named by the entries of a registration call (stripped strings), in order and without repeats:
    what the shell reads from the other ledgers before the decision. `root` is the repo root the `CLAIMS-YAML:` path form is
    read from (the same root `_register` passes); without it a path-form prompt names none. Total: an unreadable container names none."""
    text, _ = S.container_text(payload)
    try:
        entries, _bad = S.parse_entries(text, root) if isinstance(text, str) else (None, None)
    except Exception:                                  # the path form reads a file: no fault of it reaches the shell
        entries = None
    out = []
    for e in entries or []:
        v = S.target_of(e.get("ext_ref")) if isinstance(e, dict) else None
        if isinstance(v, str) and v and v not in out:
            out.append(v)
    return out


class _Ctx:
    """What one decision knows about its call."""

    def __init__(self, payload, rows, fold, now, ext, root, env, tool):
        self.payload, self.rows, self.fold, self.now, self.ext = payload, rows, fold, now, ext or {}
        self.root, self.env, self.tool = root, env, tool
        self.session = payload.get("session_id")
        self.caller = "subagent" if payload.get("agent_id") else "main"
        self.owner = L.owner_key(self.session, payload.get("agent_id"))
        self.combo = f"{self.caller}:{tool}"
        c = L.call_id(payload)
        self.call = {"call": c} if c else {}
        self.slice_id = SLICE                # the slice whose gate decides (S1 here; S4, S6 and S7 set theirs): it writes its own gap rows (`slice`) and sees only its own (R1-B-1)
        self.hook = "claim-dispatch-gate"    # the hook whose name leads the deny text (the step, pass and guard decisions set theirs)
        self.extra = []                      # rows that join the one append whatever the decision (field gaps, kill switch)
        self.usable = F.usable_rows(rows)

    def gap_seen(self, kind, key, value):
        seen = any(r.get("kind") == "hook_gap" and (r.get("data") or {}).get("kind") == kind
                   and (r.get("data") or {}).get(key) == value and (r.get("data") or {}).get("slice") == self.slice_id
                   for r in self.usable)
        if not seen and self.slice_id == SLICE:        # rows written before DEF-M1 carry no `slice`: they are S1's
            seen = any(r.get("kind") == "hook_gap" and (r.get("data") or {}).get("kind") == kind
                       and (r.get("data") or {}).get(key) == value and "slice" not in (r.get("data") or {}) for r in self.usable)
        return seen

    def _gap_row(self, data):
        return ("hook_gap", None, None, dict(data, slice=self.slice_id) if self.slice_id else data, None)

    def field_gap(self, what):
        """`hook_gap(field_unreadable, what)` once per (session, field): one row in the ledger, joined to this append."""
        if not self.gap_seen("field_unreadable", "what", what) and not any(
                s[0] == "hook_gap" and s[3].get("what") == what for s in self.extra):
            self.extra.append(self._gap_row({"kind": "field_unreadable", "what": what}))

    def finish(self, result, specs):
        return result, list(specs) + self.extra

    def allow(self, specs=()):
        return self.finish(dict(ALLOW), specs)

    def deny(self, kind, head_extra=(), tail=(), specs=(), text_key=None):
        """A deny in the hook message contract: line 1 `<hook>: denied (<kind>) - <cause>`, line 2 `NEXT: <fix>` (`deny_text`), line 3 `STOP:`, then
        the optional detail line (`DETAIL:`), then `tail` (id map lines, reviewer blocks, an exact prompt) verbatim, one line each."""
        cause, fix = S.schema()["deny_text"][text_key or kind]      # `text_key`: a kind with several causes words each (F-18, `supersedes`)
        text = S.contract_message(self.hook, "denied", kind, cause, fix, head_extra, tail)
        return self.finish({"decision": "deny", "kind": kind, "text": text},      # no user-only copy
                           specs)

    def refuse(self, kind, rows_, head_extra=(), tail=(), counted=True, specs_gap=(), text_key=None):
        """A refusal. Outside `deny_delivery_proved` nothing is enforced: allow with one `combo_unproved` gap and no other
        row (a deny reaching no author is not enforced, so nothing it would write is written). While C2 is spent a
        COUNTED would-be refusal is allowed and writes one `bypass(<kind>)` row per call id (a call without an id: the first of the episode only). Otherwise deny
        and write `rows_` (the `reg_denied`, `launch_denied`, `lineage_cap` or `rev_exhausted` rows)."""
        if not S.combo_proved(self.caller, self.tool, self.env):
            return self.unproved()
        if counted and F.c2_state(self.rows, owner=self.owner)["spent"]:
            call = self.call.get("call")
            if call is not None:                      # one row per bypassed call, none for a repeat of the same call (DEF-R3A-9)
                if call in F.c2_bypass_calls(self.rows):
                    return self.allow()
                return self.allow([("bypass", None, self.owner, {"kind": kind, "call": call}, None)])
            if F.c2_state(self.rows, owner=self.owner)["bypass_written"]:
                return self.allow()
            return self.allow([("bypass", None, self.owner, {"kind": kind}, None)])
        return self.deny(kind, head_extra, tail, list(specs_gap) + list(rows_), text_key)

    def unproved(self):
        """Row 1 of the section 2.1 table: the combination is not in `deny_delivery_proved`; allow, one gap per
        (session, combination), the claim stays unregistered (W15)."""
        if self.gap_seen("combo_unproved", "combo", self.combo):
            return self.allow()
        return self.allow([self._gap_row({"kind": "combo_unproved", "combo": self.combo})])


Ctx = _Ctx      # the one decision context (caller class, owner, call id, field gaps, deny text, the unproved-combination gap); `_claim_step` (S4) builds on it


def gate_decision(payload, rows, fold, now, ext=None, root=None, ks=None, env=None):
    """The decision of one hooked call (see the module text). `ext` maps each `ext_ref` string of the call to
    `(dossier, inherit, what)` as the shell read it (`what` None when both reads worked); `root` is the repo root (evidence
    existence, confinement and hashes; None skips the path checks); `ks` is `kill_switch_eval(root, "S1")`, a triple
    `(off, source, wanted)` (None: no switch); `env` the environment that `CLAIM_GATE_PROVE` is read from."""
    hit = classify(payload)
    if hit is None or not L.session_ok(payload.get("session_id")):
        return dict(ALLOW), []
    path, tool = hit
    off, _why, wanted = ks if ks else (False, "", [])
    if off:                                            # (1) an honoured kill switch always wins
        return dict(ALLOW), L.kill_switch_specs(rows, wanted)
    verdict, cb = L.chain_break_gate(fold, payload.get("session_id"), "gate", rows, root, env, SLICE)
    if verdict == "allow":                             # (2b) a hash-chain break: the rows may be forged, nothing rests on them; bounded and recorded (DR-F2)
        return dict(ALLOW), cb
    ctx = _Ctx(payload, rows, fold, now, ext, root, env, tool)
    if verdict == "deny":                              # the bound `chain_break_failopen_max` is spent: a plain deny
        return ctx.deny("chain_break_denied")
    ctx.extra.extend(L.kill_switch_specs(rows, wanted))      # an invalid value is recorded once, in the decision's append
    if tool == "Skill" and S.container_text(payload)[1] == "skill_args":
        ctx.field_gap("skill_args")                    # (2c) a registration and an id dispatch cannot be told apart: allow
        return ctx.allow()
    if not ctx.call:
        ctx.field_gap("tool_use_id")                   # (2c) rows of this call carry no `call`, each is its own call
    return _register(ctx) if path == "register" else _launch(ctx)


# ---- registration and second dispatch (plan steps 2, 2a, 2b, 3) ------------------------------------------------------
def _norm_ev(ev):
    return [S.norm_text(x) for x in S.as_list(ev)]


def _next_ids(ctx, n):
    """`n` fresh claim ids `c<k>` (one token without comma, space or colon: the header, block and `ext_ref` parsers
    constrain the form), above every id the ledger or its fold holds, so the decision names its claims itself and the
    deny text is built from the rows that are written (R21-B-2, R21-C-2)."""
    taken = {k for k in ctx.fold.claims if isinstance(k, str)} | {r["claim_id"] for r in ctx.usable
                                                                   if isinstance(r.get("claim_id"), str)}
    top = max([int(m.group(1)) for m in map(_CID.match, taken) if m] or [0])
    return [f"c{top + i}" for i in range(1, n + 1)]


def _register(ctx):
    text, _ = S.container_text(ctx.payload)
    why = []
    entries, bad = S.parse_entries(text, ctx.root, why)
    if bad == "entry":
        return _refusal(ctx, why or ["entry: no JSON array of entry objects (bare, or the first fenced json block)"])
    if bad == "batch":
        return _refusal(ctx, why or [f"batch: the array must hold 1 to {S.const('batch_cap')} entries"])
    kind = S.batch_kind(entries)
    if kind == "mixed":
        return _refusal(ctx, ["mixed: claim entries and {claim_id} objects in one call"])
    return _dispatch(ctx, entries) if kind == "ids" else _registration(ctx, entries)


SUPERSEDES_CAUSES = (("is not a PASS", "supersedes_not_pass"), ("is not yours", "supersedes_not_yours"),
                     ("already has a successor", "supersedes_has_successor"))      # the end of a `supersedes:` problem -> its `deny_text` key (F-18)
ENTRY_CAUSES = (("evidence path outside the repo root: ", "entry_evidence_outside_root"),
                ("downstream_agent unknown", "entry_downstream_agent"))      # an `entry` problem text -> its `deny_text` key (entry deny variant)


def _text_key(kind, problems):
    """The `deny_text` key of a refusal: the kind itself, but a `supersedes` refusal words the first of its problems that names one of the three
    causes of the target (not a PASS, not yours, already has a successor); a target that names no claim keeps the kind's own sentence. An
    `entry` refusal whose every entry problem is one cause of `ENTRY_CAUSES` (an evidence path outside the repo root) words that cause and
    its fix (the repo-relative rule); mixed problems keep the kind's own sentence."""
    if kind == "supersedes":
        for p in problems:
            for tail, key in SUPERSEDES_CAUSES:
                if S.problem_kind(p) == kind and p.endswith(tail):
                    return key
    if kind == "entry":
        mine = [p for p in problems if S.problem_kind(p) == kind]
        for head, key in ENTRY_CAUSES:
            if mine and all(head in p for p in mine):
                return key
    return kind


def _refusal(ctx, problems, rows_=None, **kw):
    kind = S.refusal_kind(problems)
    detail = S.deny_detail(problems)
    rdata = {"kind": kind, **ctx.call}
    if detail:
        rdata["detail"] = detail[:160]
    row = ("reg_denied", None, ctx.owner, rdata, None)
    return ctx.refuse(kind, [row] if rows_ is None else rows_, [detail] if detail else [], text_key=_text_key(kind, problems), **kw)


def _round_cap_detail(fold, capped, fit=()):
    owners = sorted({fold.claims[cid].audit_owner or fold.claims[cid].owner for cid in capped})
    used = ", ".join(f"{o} {fold.rounds_by_owner.get(o, 0)}/{S.const('C4_rounds_per_owner')}" for o in owners)
    detail = f"owner rounds used: {used}; at the cap: {', '.join(capped)}"
    if fit:                                             # the refusal is whole: name the retry that works
        detail += f"; dispatch again with only: {', '.join(fit)}"
    return detail


def _dispatch(ctx, entries):
    fold, caller_main = ctx.fold, ctx.caller == "main"
    problems = S.batch_problems(entries, resolve=lambda e: e.get("claim_id") if isinstance(e.get("claim_id"), str) else None)
    ids = []
    for e in entries:
        cid = e["claim_id"]
        if not isinstance(cid, str) or not cid.strip():
            problems.append("label: claim_id is blank or not a string")
        else:
            ids.append(cid)
    if problems:
        return _refusal(ctx, problems)
    ident = [f"unknown_id: {cid} names no claim of this session" for cid in ids if cid not in fold.claims]
    ident += [f"owner: {cid} belongs to another agent" for cid in ids
              if cid in fold.claims and not caller_main and fold.claims[cid].owner != ctx.owner]
    idmap = [f"{fold.claims[cid].label} -> {cid} ({fold.claims[cid].state})" for cid in ids if cid in fold.claims]
    if ident:
        return _refusal(ctx, ident, tail=idmap)
    bad = S.dispatch_problems({cid: fold.claims[cid].state for cid in ids})
    if bad:
        return _refusal(ctx, bad, tail=idmap)
    if not S.combo_proved(ctx.caller, ctx.tool, ctx.env):
        # BD-2: an unproved combination changes no claim state (one gap per session and combination, nothing else). No round opens
        # here; the dispatcher's first conforming reviewer launch opens it (`_launch`, lazy round open), so a dispatcher that launches
        # nobody leaves the claims REGISTERED instead of a round that nobody can run (NF-02).
        return ctx.unproved()
    c9 = S.const("C9_rounds_lifetime")
    lt_taken, lt_capped, lt_fit = {}, [], []
    for cid in ids:
        c = fold.claims[cid]
        lk = fold._lifetime_key(c)
        used_lt = fold.lifetime.get(lk, 0) + lt_taken.get(lk, 0)
        is_agent_ao = isinstance(c.audit_owner, str) and bool(c.audit_owner) and not F._is_main_owner(c.audit_owner)
        if is_agent_ao and used_lt >= c9:
            lt_capped.append(cid)
        else:
            lt_taken[lk] = lt_taken.get(lk, 0) + 1
            lt_fit.append(cid)
    if lt_capped:
        owners = sorted({fold.claims[cid].owner for cid in lt_capped})
        used = ", ".join(
            f"{o} {max(fold.lifetime.get((o, fold.claims[cid].task or ''), 0) for cid in lt_capped if fold.claims[cid].owner == o)}/{c9}"
            for o in owners
        )
        detail = f"lifetime rounds used: {used}; at the cap: {', '.join(lt_capped)}"
        if lt_fit:
            detail += f"; dispatch again with only: {', '.join(lt_fit)}"
        row = ("reg_denied", None, ctx.owner, {"kind": "lifetime_cap", "detail": detail[:160], **ctx.call}, None)
        return ctx.refuse("lifetime_cap", [row], [detail], idmap, counted=False)
    results, specs = L.plan_open_batch(fold, ids, ctx.now, second=True)       # one decision on the state each id leaves
    capped = [cid for cid, r in zip(ids, results) if r == "round_cap"]
    if capped:
        fit = [cid for cid, r in zip(ids, results) if r != "round_cap"]
        detail = _round_cap_detail(fold, capped, fit)
        row = ("reg_denied", None, ctx.owner, {"kind": "round_cap", "detail": detail[:160], **ctx.call}, None)
        return ctx.refuse("round_cap", [row], [detail], idmap, counted=False)
    missing = _blocks_missing(ctx, ids)
    if missing:
        # R1-xcheckS-1 (b): the dispatcher launches reviewers only from the hook-built blocks; a call without them (inline, or through the
        # CLAIM-BLOCKS line with an intact file per id) opens no round and the deny carries the id-only prompt; the shell writes the block
        # files again, so the retry with that prompt conforms (R1-rework-1).
        detail = f"claim blocks missing for: {', '.join(missing)}"
        row = ("reg_denied", None, ctx.owner, {"kind": "blocks_missing", "detail": detail[:160], **ctx.call}, None)
        res, out = ctx.refuse("blocks_missing", [row], [detail], [""] + dispatch_prompt(fold, ids, ctx.session).split("\n"))
        return _with_blocks(res, {cid: R.reviewer_block(fold.dossier(cid)) for cid in ids}), out
    return ctx.allow(specs)


def dispatch_prompt(fold, ids, session=None):
    """The by-id dispatch prompt of `ids` (one batch): a fenced json block with the id array, an empty line, then the line
    `CLAIM-BLOCKS: <S.blocks_dir_rel(session)>`, the directory where the hook shells write the reviewer block of each id
    (`_claim_render.write_block_files`; the dispatcher Reads `<dir>/<id>.txt`). The one producer of the prompt the gates hand out (the
    registration reply, the `blocks_missing` deny, the register gate's stop block and the S1 rewrite). Without a `session` it is the inline
    form (the id array, then each hook-built block, one empty line apart), which `_blocks_missing` still accepts."""
    head = "```json\n" + json.dumps([{"claim_id": cid} for cid in ids]) + "\n```"
    if session is not None:
        return head + "\n\nCLAIM-BLOCKS: " + S.blocks_dir_rel(session)
    return "\n\n".join([head] + [R.reviewer_block(fold.dossier(cid)) for cid in ids])


def _with_blocks(res, blocks):
    """`res` with `block_files` (claim id -> block text) when it is a deny or a rewrite: the files the shell writes after the append."""
    if blocks and (res.get("decision") == "deny" or res.get("updated_input")):
        res = dict(res, block_files=blocks)
    return res


def _blocks_missing(ctx, ids):
    """The ids of a by-id call whose hook-built block the call does not carry, else []. A call carries the block of an id either inline
    (compared in the normalized prompt form) or through exactly one `CLAIM-BLOCKS: <dir>` line whose `<dir>` is this session's block
    directory; with a repo root the block file of each id must then hold that block (a missing, planted or stale file is no block).
    Without a root (a pure replay) the line alone counts. No proof list waives the check (the S7 key `updated_input_proved` rewrites no
    by-id prompt)."""
    text, _ = S.container_text(ctx.payload)
    text = text if isinstance(text, str) else ""
    dirs = S.blocks_line_dirs(text)
    if len(dirs) == 1 and dirs[0] == S.blocks_dir_rel(ctx.session):
        if ctx.root is None:
            return []
        return [cid for cid in ids if R.norm_prompt(R.block_file_text(ctx.root, ctx.session, cid) or "")
                != R.norm_prompt(R.reviewer_block(ctx.fold.dossier(cid)))]
    have = R.norm_prompt(text)
    return [cid for cid in ids if R.norm_prompt(R.reviewer_block(ctx.fold.dossier(cid))) not in have]


def _named_claim(ctx, e):
    """The claim id a registration entry names: its `claim_id`, else (no `supersedes` or `ext_ref`, which mint a claim) the
    non-closed claim of this owner whose label it carries, the same lookup `_registration` applies per entry."""
    cid = e.get("claim_id")
    if isinstance(cid, str) and cid.strip():
        return cid
    if S.target_of(e.get("supersedes")) or S.target_of(e.get("ext_ref")) or not S.norm_text(e.get("label")):
        return None
    label = S.norm_text(e.get("label"))
    return next((c.claim_id for c in ctx.fold.claims.values()
                 if c.owner == ctx.owner and c.label == label and c.state not in F.CLOSED), None)


def _normalize_stamped_entry(e, fold):
    """Strip historical `supersedes` / `ext_ref` / `reason_pass_wrong` from a shallow copy when `e["claim_id"]` names an existing claim in
    `fold` whose recorded predecessor / ext_ref and rev-1 reason match `e`. Unmatched or forged combinations remain untouched so
    `validate_claim` / `batch_problems` still reject them."""
    if not (isinstance(e, dict) and isinstance(e.get("claim_id"), str)):
        return e
    if not any(k in e for k in ("supersedes", "ext_ref", "reason_pass_wrong")):
        return e
    if "supersedes" in e and "ext_ref" in e:
        return e
    target = fold.claims.get(e["claim_id"].strip())
    if target is None:
        return e
    has_sup, has_ext = "supersedes" in e, "ext_ref" in e
    if not (has_sup or has_ext) or "reason_pass_wrong" not in e:
        return e
    if has_sup and not (target.predecessor is not None and S.target_of(e.get("supersedes")) == target.predecessor):
        return e
    if has_ext and not (target.ext_ref is not None and S.target_of(e.get("ext_ref")) == target.ext_ref):
        return e
    orig_reason = (target.history[0].get("reason") if target.history else target.reason) or ""
    if not S.norm_text(e.get("reason_pass_wrong")) or S.norm_text(e.get("reason_pass_wrong")) != S.norm_text(orig_reason):
        return e
    return {k: v for k, v in e.items() if k not in ("supersedes", "ext_ref", "reason_pass_wrong")}


def _withdraw_problems(e):
    """Shape check for a `{claim_id, [label,] withdraw: {reason}}` entry; every failure maps to `entry`."""
    if not isinstance(e, dict):
        return ["entry must be an object"]
    extra = [k for k in e if k not in ("claim_id", "label", "withdraw")]
    if extra:
        return [f"entry: withdraw entry has disallowed field(s): {', '.join(extra)}"]
    cid = e.get("claim_id")
    if not isinstance(cid, str) or not cid.strip():
        return ["entry: withdraw requires a non-blank claim_id string"]
    if "label" in e and (not isinstance(e["label"], str) or not e["label"].strip()):
        return ["entry: withdraw label must be a non-blank string"]
    w = e.get("withdraw")
    if not isinstance(w, dict) or set(w) - {"reason"} or not isinstance(w.get("reason"), str) or not w["reason"].strip():
        return ["entry: withdraw requires a mapping with a non-blank reason"]
    return []


def _registration(ctx, entries):
    fold, owner, main = ctx.fold, ctx.owner, ctx.caller == "main"
    cons = S.const
    entries = [_normalize_stamped_entry(e, fold) for e in entries]
    call_task = Rg.batch_task(S.container_text(ctx.payload)[0], ctx.root)
    non_withdraw = [e for e in entries if not (isinstance(e, dict) and "withdraw" in e)]
    problems = S.batch_problems(non_withdraw, resolve=lambda e: _named_claim(ctx, e))
    non_wd_named = {ident for e in non_withdraw for ident in [_named_claim(ctx, e)] if ident is not None}
    seen_wd_cids = set()
    for e in entries:
        if isinstance(e, dict) and "withdraw" in e and isinstance(e.get("claim_id"), str) and e["claim_id"].strip():
            wcid = e["claim_id"].strip()
            if wcid in seen_wd_cids or wcid in non_wd_named:
                problems.append(f"entry: claim {wcid} appears more than once in this batch")
            seen_wd_cids.add(wcid)
    used = set(fold.ext_seen)
    plan, capped_rev, capped_lineage, gaps = [], [], [], []      # plan: (entry, outcome, target claim or None, inherit)
    succ_of = {}                                                 # id(entry) -> the decided claim that entry succeeds (R1-rework-12)
    for e in entries:
        if isinstance(e, dict) and "withdraw" in e:
            wprobs = _withdraw_problems(e)
            if wprobs:
                problems += wprobs
                plan.append((e, None, None, None))
                continue
            cid = e["claim_id"].strip()
            target = fold.claims.get(cid)
            if target is None:
                problems.append(f"entry: withdraw unknown claim_id {cid}")
            elif target.owner != owner:
                problems.append(f"entry: withdraw {cid} belongs to another owner")
            elif "label" in e and S.norm_text(e["label"]) != target.label:
                problems.append(f"entry: withdraw label disagrees with {cid}")
            elif target.state not in ("REGISTERED", "PENDING"):
                problems.append(f"entry: withdraw {cid} is {target.state}, not REGISTERED or PENDING")
            elif not fold.never_judged(target):
                problems.append(f"entry: withdraw {cid} has already been judged")
            elif any(amt > 0 for amt in target.carried.values()):
                problems.append(f"entry: withdraw {cid} carries a predecessor charge")
            else:
                plan.append((e, "withdraw", target, S.norm_text(e["withdraw"]["reason"])))
                continue
            plan.append((e, None, None, None))
            continue
        shape = S.validate_claim(e, root=ctx.root, session=ctx.session, used_ext_refs=used, cwd=ctx.payload.get("cwd"))
        problems += shape
        if shape:
            plan.append((e, None, None, None))
            continue
        cid, sup, ext_ref = e.get("claim_id"), S.target_of(e.get("supersedes")), S.target_of(e.get("ext_ref"))
        target = None
        if cid is not None:
            target = fold.claims.get(cid)
            n0 = len(problems)
            if target is None:
                problems.append(f"unknown_id: {cid} names no claim of this session")
            elif not main and target.owner != owner:
                problems.append(f"owner: {cid} belongs to another agent")
            elif "label" in e and S.norm_text(e["label"]) != target.label:
                problems.append(f"label: the label of entry {cid} disagrees with the claim's label")
            elif target.state in F.CLOSED:             # R20-A-4 (DR-S1-3): a closed claim is refused, identical content included
                problems.append(f"closed: {cid} is {target.state}")
            if len(problems) > n0:
                plan.append((e, None, None, None))
                continue
        elif not (sup or ext_ref):
            label = S.norm_text(e["label"])
            target = next((c for c in fold.claims.values()
                           if c.owner == owner and c.label == label and c.state not in F.CLOSED), None)
        e_mat = dict(e, evidence_hash=S.evidence_hashes(e["evidence"], ctx.root)) if ctx.root is not None else e
        if target is not None:
            d = fold.dossier(target.claim_id)
            cur = S.current_from_dossier(d)
            cur_mat = dict(cur, evidence_hash=target.evidence_hash) if ctx.root is not None else cur
            e_for_cls = dict(e_mat, claim_id=target.claim_id)
            judged_peers = [c for c in fold.claims.values() if c.claim_id != target.claim_id and not fold.never_judged(c)]
            cls = S.classify_redeclaration(
                e_for_cls, cur_mat, peers=judged_peers,
                task=call_task, owner=owner, downstream=e.get("downstream_agent"),
                judged=not fold.never_judged(target),
            )
            if cls == "same":
                plan.append((e, S.registration_outcome("same", target.state), target, None))
                continue
            if target.state == "PENDING":
                problems.append(f"amend_pending: {target.claim_id} has an open round")
                plan.append((e, None, None, None))
                continue
            if target.state == "AWAITING_MAIN" and target.decided and target.decided not in F.FIX_DECISIONS:
                problems.append(f"amend_decided: {target.claim_id} is decided ({target.decided})")
                plan.append((e, None, None, None))
                continue
            if cls == "not_material":
                problems.append(f"not_material: {target.claim_id} requires a material change")
                plan.append((e, None, None, None))
                continue
            probs = S.validate_amendment(e, cur) + (S.validate_addresses(e, d) if cls == "amend" else [])
            if probs:
                problems += probs
            elif target.amends >= cons("C7_amend_cap"):
                problems.append(f"rev_exhausted: {target.claim_id} has used its {cons('C7_amend_cap')} amendments")
                capped_rev.append(target)
            plan.append((e, "amend", target, None))
            continue
        label = S.norm_text(e["label"])
        inherit = None
        if sup or ext_ref:
            if any(c.label == label and c.state not in F.CLOSED for c in fold.claims.values()):
                problems.append(f"label_in_use: {label}")
        if sup:
            old = fold.claims.get(sup)
            if old is None:
                problems.append(f"supersedes: {sup} names no claim of this session")
            elif old.state != "PASS":                                    # F-18: one cause per refusal, in this order
                problems.append(f"supersedes: {sup} is not a PASS")
            elif not (owner == old.owner or main):
                problems.append(f"supersedes: {sup} is not yours")
            elif old.pass_superseded_by is not None:
                problems.append(f"supersedes: {sup} already has a successor")
            elif not fold.lineage_room(old):
                capped_lineage.append(old.claim_id)
            elif not S._is_no_claim_exempt(e_mat) and not fold.never_judged(old) and not is_material(old, e_mat):
                problems.append(f"not_material: entry {label} is not a material change over {old.claim_id}")
        elif ext_ref:
            dossier, inherit, what = ctx.ext.get(ext_ref) or (None, None, "read_error")
            if what:
                problems.append(f"ext_ref: the target of {ext_ref} is unreadable ({what})")
                gaps.append(("hook_gap", None, None, {"kind": "ext_ref_unreadable", "what": what, "slice": SLICE}, None))
            else:
                bad = S.ext_target_problems(dossier)
                problems += bad
                if not bad and _int((inherit or {}).get("lineage_len"), cons("C5_lineage_cap")) >= cons("C5_lineage_cap"):
                    capped_lineage.append(ext_ref)
        # R1-rework-3 (CL-7): the key is text, evidence and downstream agent: the same text gating another type is another claim
        dup = next((c for c in fold.claims.values() if c.state not in F.CLOSED and S.norm_text(c.text) == S.norm_text(e["claim"])
                    and _norm_ev(c.evidence) == _norm_ev(e["evidence"]) and c.downstream == F._ds(e.get("downstream_agent"))), None)
        if dup is not None and not (sup or ext_ref) and (dup.owner == owner or main):
            # R1-rework-4 (CL-6): the owner, or main, re-sending the entry of an open claim gets that claim's id back (`same`/`same_stuck`)
            plan.append((e, S.registration_outcome("same", dup.state), dup, None))
            continue
        if dup is not None:                                      # NF-05: the reply names the matching claim, so its id need not be guessed
            problems.append(f"duplicate: entry {label} is claim {dup.claim_id} ({dup.state}): a non-closed claim of this session has the same text and evidence")
        elif not (sup or ext_ref):
            # R1-rework-12: a new entry with the evidence set and downstream agent of a claim decided fix-full or fix-staged that is not
            # closed is that claim's fix and succeeds it (`succeeds`; the fold closes the old claim CORRECTED, cause superseded). Main or the
            # old claim's owner only; the oldest such claim; one successor per claim, also inside one batch; capped claims are skipped.
            want, ds = set(_norm_ev(e["evidence"])), F._ds(e.get("downstream_agent"))
            pred = next((c for c in fold.claims.values() if c.claim_id not in succ_of.values() and c.state not in F.CLOSED
                         and c.decided in F.FIX_DECISIONS and (c.owner == owner or main) and fold.lineage_room(c)
                         and set(_norm_ev(c.evidence)) == want and c.downstream == ds), None)
            mat_failed = False
            if pred is not None:
                succ_of[id(e)] = pred.claim_id
                if not S._is_no_claim_exempt(e_mat) and not fold.never_judged(pred) and not is_material(pred, e_mat):
                    problems.append(f"not_material: entry {label} is not a material change over {pred.claim_id}")
                    mat_failed = True
            if not mat_failed:
                judged_peers = [c for c in fold.claims.values() if not fold.never_judged(c)]
                if S.classify_redeclaration(
                    e_mat, None, peers=judged_peers, task=call_task, owner=owner, downstream=e.get("downstream_agent")
                ) == "not_material":
                    problems.append(f"not_material: entry {label} is not a material change over a judged claim")
        plan.append((e, "supersede" if (sup or ext_ref) else "new", None, inherit))
    named = {t.claim_id for _e, _o, t, _i in plan if t is not None}    # a decided claim the batch also re-sends or amends under its own id
    succ_of = {k: v for k, v in succ_of.items() if v not in named}     # gets no successor in that batch (R1-rework-12)
    if problems:
        if S.refusal_kind(problems) == "rev_exhausted":          # the cap refusal that moves the claim: its own event row
            firsts = [c for c in capped_rev if not c.rev_exhausted]
            if firsts:
                rows_ = [("rev_exhausted", c.claim_id, c.owner, {"revision": c.revision}, ctx.now) for c in firsts]
                return _refusal(ctx, problems, rows_, counted=False)
        return _refusal(ctx, problems, specs_gap=gaps)
    if capped_lineage:                                           # the third supersede of a lineage: counted, its own row
        target = capped_lineage[0]
        row = ("lineage_cap", target if target in fold.claims else None, owner, {"target": target, **ctx.call}, None)
        return ctx.refuse("lineage_cap", [row])
    reply = S.registration_reply([o for _e, o, _t, _i in plan])
    if reply == "not_registered":
        ids = [f"{S.norm_text(e.get('label')) or t.label} -> {t.claim_id} ({t.state})" for e, _o, t, _i in plan if t is not None]
        row = ("reg_denied", None, owner, {"kind": "not_registered", "detail": "; ".join(ids)[:160], **ctx.call}, None)
        return ctx.refuse("not_registered", [row], [], ids)
    fresh = iter(_next_ids(ctx, sum(1 for _e, o, _t, _i in plan if o in ("new", "supersede"))))
    specs, ids, all_ids, succeeded, dedupe_hits = [], [], [], [], []
    for e, outcome, target, inherit in plan:
        if outcome == "withdraw":
            specs.append(("withdrawn", target.claim_id, owner, {"reason": inherit}, ctx.now))
            lbl = S.norm_text(e.get("label")) or target.label
            all_ids.append((lbl, target.claim_id))
            continue
        hashes = S.evidence_hashes(e["evidence"], ctx.root) if ctx.root else {}
        if outcome in ("new", "supersede"):
            cid = next(fresh)
            data = S.entry_to_data(e, "declared", hashes, task=call_task)
            if inherit is not None:
                data["ext_inherit"] = {k: (inherit or {}).get(k) for k in S.schema()["ext_inherit_fields"]}
            if id(e) in succ_of:
                data["succeeds"] = succ_of[id(e)]
                succeeded.append((succ_of[id(e)], cid))
            specs.append(("declared", cid, owner, data, ctx.now))
            sup = S.target_of(e.get("supersedes"))
            if sup:
                specs.append(("pass_superseded", sup, fold.claims[sup].owner, {"by": cid}, ctx.now))
            pair = (S.norm_text(e["label"]), cid)
            ids.append(pair)
            all_ids.append(pair)
        elif outcome == "amend":
            specs.append(("amended", target.claim_id, target.owner, S.entry_to_data(e, "amended", hashes), ctx.now))
            pair = (S.norm_text(e.get("label")) or target.label, target.claim_id)
            ids.append(pair)
            all_ids.append(pair)
        else:
            lbl = S.norm_text(e.get("label")) or target.label
            pair = (lbl, target.claim_id)
            ids.append(pair)
            all_ids.append(pair)
            dedupe_hits.append({"label": lbl, "existing_id": target.claim_id, "existing_state": target.state, "outcome": outcome})
    if not S.combo_proved(ctx.caller, ctx.tool, ctx.env):         # a valid registration is no exception: nothing is written
        return ctx.unproved()
    if reply is None:                                               # withdraw-only batch: nothing to dispatch
        return ctx.allow(specs)
    after = _after(ctx, specs)
    id_lines = [f"{label} -> {cid} ({after.claims[cid].state})" for label, cid in all_ids]
    id_lines += [f"{after.claims[o].label} -> {o} ({after.claims[o].state}: superseded by {n})" for o, n in succeeded]
    reg = [cid for _l, cid in ids if after.claims[cid].state == "REGISTERED"]
    amended_ids = {sp[1] for sp in specs if sp[0] == "amended"}      # an amendment regenerates its block file whatever the state after it
    blocks = {cid: R.reviewer_block(after.dossier(cid)) for cid in dict.fromkeys(reg + [c for _l, c in ids if c in amended_ids])}
    prompt = dispatch_prompt(after, reg, ctx.session) if reg else ""
    tail = id_lines + ([""] + prompt.split("\n") if reg else [])
    extra_meta = {"id_pairs": ids}
    if dedupe_hits:
        extra_meta["dedupe_hits"] = dedupe_hits
        extra_meta["owner"] = owner
    if reg and S.registration_update_proved(ctx.caller, ctx.tool, ctx.env) and reply in ("registered", "amended", "superseded", "unchanged"):
        # By-id dispatch: the call itself becomes the dispatch (its prompt is the id-only prompt). No round opens here: round 1 opens at the
        # dispatcher's first conforming reviewer launch (`_launch`, lazy open), so a rewrite that never reaches the dispatcher leaves the
        # claims REGISTERED instead of a PENDING round that nobody runs.
        ti = ctx.payload.get("tool_input")
        new_ti = dict(ti) if isinstance(ti, dict) else {}
        new_ti["prompt"] = prompt
        res = dict(ALLOW, updated_input=new_ti, kind=reply, id_lines=id_lines, **extra_meta,
                   system=f"claim-audit: registered {len(ids)} claim(s) and injected prompt")
        return _with_blocks(res, blocks), specs
    res, out = ctx.deny(reply, [], tail, specs)
    return _with_blocks(dict(res, **extra_meta), blocks), out


def _after(ctx, specs):
    """The fold of the ledger plus the rows `specs` would write (built here, so the deny text and the reviewer blocks come
    from the rows that are written, not from a second source). The pseudo rows carry only what the fold reads."""
    base = max([r["seq"] for r in ctx.usable if isinstance(r.get("seq"), int)] or [0])
    v = S.schema()["schema_version"]
    extra = [{"v": v, "seq": base + i, "at": at if at is not None else ctx.now, "kind": k, "claim_id": cid,
              "owner": o, "data": d} for i, (k, cid, o, d, at) in enumerate(specs, 1)]
    return F.fold(list(ctx.rows) + extra, ctx.now)


# ---- reviewer launch (plan step 4) -----------------------------------------------------------------------------------
LAUNCH_RECONCILE_WALL_S = 0.3
_LAUNCH_RECONCILE_KEEP = ("verdict", "round_complete", "closed_quorum", "late_quorum", "hook_gap")


def subagents_dir_from_payload(payload):
    """Existing subagent transcripts directory derived from `agent_transcript_path` or `transcript_path`, else None.
    If the basename starts with `agent-`, returns its dirname; otherwise `<path minus .jsonl>/subagents`. Total."""
    if not isinstance(payload, dict):
        return None
    p = None
    for key in ("agent_transcript_path", "transcript_path"):
        v = payload.get(key)
        if isinstance(v, str) and v:
            p = v
            break
    if not p or "\x00" in p:
        return None
    base = os.path.basename(p)
    if base.startswith("agent-"):
        sub = os.path.dirname(p)
    elif p.endswith(".jsonl"):
        sub = os.path.join(p[:-len(".jsonl")], "subagents")
    else:
        return None
    try:
        return sub if sub and os.path.isdir(sub) else None
    except (OSError, ValueError):
        return None


def _filter_launch_reconcile(specs):
    """Keep verdict, completion, `reconciled(recovered)`, and `hook_gap` specs; drop `reconciled(none_found)`: at a launch the round has just
    opened (age 0), so a reconcile that found nothing is premature, not a fact worth a ledger row. The drop is deliberate and pinned by
    `test_claim_round_open.py` (`test_launch_reconcile_none_found_not_persisted`)."""
    out = []
    for spec in specs:
        if not isinstance(spec, tuple) or not spec:
            continue
        k = spec[0]
        if k == "reconciled":
            d = spec[3] if len(spec) > 3 and isinstance(spec[3], dict) else {}
            if d.get("outcome") == "recovered":
                out.append(spec)
        elif k in _LAUNCH_RECONCILE_KEEP:
            out.append(spec)
    return out


def _should_reconcile_round(ctx, kind, hdr, named, rnd):
    if kind != "round" or hdr is None or not isinstance(rnd, int) or isinstance(rnd, bool) or rnd < 2:
        return False
    return all(
        (c := ctx.fold.claims.get(cid)) is not None
        and c.state == "PENDING"
        and isinstance(c.round, int)
        and not isinstance(c.round, bool)
        and c.round < rnd
        for cid in named
    )


def _launch(ctx):
    prompt = (ctx.payload.get("tool_input") or {}).get("prompt")
    prompt = prompt if isinstance(prompt, str) else ""
    launcher, what = S.launcher_of(ctx.payload)
    hdr = R.parse_reviewer_header(prompt)
    named, rnd, revs = hdr if hdr else ([], None, {})

    def non_vote(kind):
        out = [("reviewer_launched", cid, ctx.owner, {"round": rnd, "revision": revs[cid], "launcher": launcher,
                                                       "vote": False, **ctx.call}, ctx.now) for cid in named]
        um = {"kind": kind, "launcher": launcher, **ctx.call}
        if hdr:
            um["round"] = rnd
        out.append(("unmatched", None, ctx.owner, um, ctx.now))
        return out

    if what:                                           # an unreadable `agent_type`: the gap joins the same append
        ctx.field_gap(what)
    if launcher != DISPATCHER:                         # (1) any other launcher: header and round are not checked
        return ctx.allow(non_vote("launcher"))
    kind, detail = R.check_launch(prompt, ctx.fold)
    open_specs, reconcile_specs, gap_specs = [], [], []
    eff_fold = ctx.fold
    if kind == "round" and hdr and rnd == 1 and all(cid in ctx.fold.claims and ctx.fold.claims[cid].state == "REGISTERED" for cid in named):
        # R1-xcheckS-1 (c), lazy round open: round 1 of a REGISTERED claim opens at the dispatcher's first conforming launch, not at the
        # dispatcher call, so a dispatcher that launches nobody leaves the claims REGISTERED (NF-02, BD-2). The C4 cap still applies.
        results, open_specs = L.plan_open_batch(ctx.fold, named, ctx.now, second=True)
        if all(r == "opened" for r in results):
            opened_fold = _after(ctx, open_specs)
            kind, detail = R.check_launch(prompt, opened_fold)
            if kind is not None:
                open_specs = []                        # a non-conforming launch opens nothing
                if kind == "prompt_mismatch":          # the round would open, so the refusal is the prompt mismatch with the fresh prompt (never "no open round")
                    eff_fold = opened_fold
                else:
                    kind, detail = R.check_launch(prompt, ctx.fold)
        else:
            capped = [cid for cid, r in zip(named, results) if r == "round_cap"]
            cap_detail = _round_cap_detail(ctx.fold, capped or named)
            row = ("launch_denied", None, ctx.owner, {"kind": "round", "tool_name": ctx.tool, "cause": "round_cap", **ctx.call}, None)
            return ctx.refuse("round", [row], [cap_detail], counted=False, text_key="round_cap")
    elif _should_reconcile_round(ctx, kind, hdr, named, rnd):
        # Reconcile recovery: a round>=2 launch refused `round` while claims are PENDING in an earlier round repairs lost/unflushed seats once.
        sub = subagents_dir_from_payload(ctx.payload)
        if sub is None:
            if ctx.root is not None and not ctx.gap_seen("hold_not_judged", "what", "no_subagents_dir"):
                gap_specs.append(ctx._gap_row({"kind": "hold_not_judged", "what": "no_subagents_dir"}))
        else:
            raw_specs = L.reconcile(ctx.root, ctx.session, ctx.fold, ctx.now, ctx.rows, sub,
                                    age_s=0, wall_s=LAUNCH_RECONCILE_WALL_S)
            reconcile_specs = _filter_launch_reconcile(raw_specs)
            if reconcile_specs:
                eff_fold = _after(ctx, reconcile_specs)
                kind, detail = R.check_launch(prompt, eff_fold)
    if kind is None:
        taken = {}
        r2_capped = []
        for cid in named:
            c = eff_fold.claims.get(cid)
            if c is not None and c.charge_due and rnd == c.round:
                if eff_fold.at_cap(c, taken):
                    r2_capped.append(cid)
                else:
                    k = L._charge_key(c)
                    taken[k] = taken.get(k, 0) + 1
        if r2_capped:
            cap_detail = _round_cap_detail(eff_fold, r2_capped)
            row = ("launch_denied", None, ctx.owner, {"kind": "round", "tool_name": ctx.tool, "cause": "round_cap", **ctx.call}, None)
            return ctx.refuse("round", [row], [cap_detail], counted=False, specs_gap=reconcile_specs, text_key="round_cap")
        return ctx.allow(open_specs + reconcile_specs + [("reviewer_launched", cid, ctx.owner, {"round": rnd, "revision": revs[cid],
                           "launcher": launcher, "vote": True, **({"model": m} if (m := S.model_of(ctx.payload)) else {}), **ctx.call}, ctx.now) for cid in named])
    if not S.combo_proved(ctx.caller, ctx.tool, ctx.env):          # downgraded: a non-vote, never a refusal (R60)
        return ctx.allow(reconcile_specs + non_vote("launch_" + kind))
    tail = []
    if kind == "prompt_mismatch":                      # a round is open, so the exact prompt exists
        tail = [""] + R.reviewer_prompt([eff_fold.dossier(cid) for cid in named], rnd).split("\n")
    row = ("launch_denied", None, ctx.owner, {"kind": kind, "tool_name": ctx.tool, "cause": S.norm_text(detail)[:80], **ctx.call}, None)
    # a `round` refusal is never bypassed by a spent C2: relaunching a round that is not open cannot succeed (REG-I016)
    res, out = ctx.refuse(kind, [row], [S.norm_text(detail)[:S.DETAIL_MAX_CHARS]], tail, counted=kind != "round",
                          specs_gap=reconcile_specs + gap_specs)
    if kind == "prompt_mismatch":                      # a dispatcher that Reads the block file must find the hook-built block, so the shell rewrites it
        res = _with_blocks(res, {cid: R.reviewer_block(eff_fold.dossier(cid)) for cid in named})
    return res, out
