# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Decision function of `claim-author-hold` (claim-audit plan sections 3, 4.0, 4.1 and 5.3, slice S3).

`author_decision(view, rows, fold, now, ks=None, reconcile=None)` is the decide function of `_claim_ledger.transact` for a
SubagentStop of an author agent: pure apart from the two things the shell injects (`reconcile`, the scan of the subagent
transcripts, and `view["fs"]`, the repository file facts), total over any view and any ledger the library hands it, and the one
function that `claim_funnel.py replay` calls on a corpus entry of kind `hold` (with a stub `fs` and no `reconcile`). The hook
file `claim-author-hold.py` is the thin shell (stdin, kill switch, the report, the wait loop, `transact`, the one block JSON).
It returns `(result, specs)`: `result` = `{decision: none|flag_off|fail_open|allow|wait|block|handed, kind?, reason?, notice?}`, `specs` =
the (kind, claim_id, owner, data, at) rows of ONE append.

THE HOLD (one author, `owner` = session:agent_id; the fold keeps `Fold.holds[owner]`): live from the owner's first `declared`, or
from the `hold_opened_author` row of an author that stops with no claim at all (G14, G43; never for `main`). At a stop of the
author, in this order (each step is one row of the S3 outcome table, ids H-nn):
  1. a hold that ended: allow, nothing (H-28);
  2. no claim of the owner (no hold, or a hold with no claim): a claim is mandatory, so the stop is a block of kind
     `author-no-claim`. When the dispatcher was launched without interception (route R4), the author names its
     claims in its return; when main has registered every claim named the hold closes, else the stop is handed to main at once
     (`handed_to_main`, cause `needs-main`, the names in `names`; main is not running while the author's stop is held)
     and the main Stop blocks main until those names are registered (`_no_claim`);
  3. an own round is open (a claim PENDING): past T4 since its latest opening the hold is released; with the return
     `waiting` a block; else the hook waits (the shell polls) and, when the wait ended with the round still
     open, a block of kind `author-round-open` (non-free when the round has no vote seat). After a delivered SubagentHandback
     (`view["handback_delivered"]`) and with no running child, a round with no vote seat, and else a REGISTERED claim (no round:
     the dispatcher launched no reviewer), goes to main at once (`handed_to_main`, cause `idle-after-report`);
  4. the return is read ALWAYS (`parse_author_return`): the first defect found is ONE block with its kind (the fixed order
     of `RETURN_KINDS`: grammar, empty claims, foreign id, unknown finding, no ref, corrected not
     allowed, acknowledged not allowed / refuted not allowed, outstanding claim, waiting without a child, artifact missing;
     among the dispositions the kind that comes first in that order wins, never the list order); a return without defect
     writes a `closed_disposition` row for every state (`done`, `blocked` and `waiting` alike) that closes the claims its
     dispositions dispose of, and ends the hold or, for `waiting` with a non-audit child, leaves it live;
     the WARN and NOTE verdicts it closes are handed to main in a `handed_to_main` row of cause `verdict-notice`.
     A `done` return that names an own claim still `AWAITING_MAIN` or `ORPHANED` adds one evidence-only `handed_to_main` row of cause
     `status-mismatch` (never a block). After a delivered handback a wait that ends with a seated round open hands the claims to
     main (`idle-after-report`) instead of the free `author-round-open` block; all three `idle-after-report` routes wait (then a free
     `author-round-open` block, never a count) while the dispatcher the author launched is live (view key `dispatcher_live`).
THE CEILING: every stop the hold blocked counts (`hold_state(...)["stops"]`: one per `hold_block` row), except the free
`author-round-open` block of a round that has a live vote seat (a slow audit is not the author's loop; T4 bounds it). Idle blocks (no seat) and defect blocks count.
When the hold has stopped `C8_author_hold_ceiling` times, the next stop that WOULD block is released instead: an `author_released_unverified` row and a
`handed_to_main` row (cause `ceiling`), never silently. A stop with no defect is never released by a count, so an admissible
return still closes at any count. T4 still releases an open round that no reviewer finishes (H-18).
The model `claim_model.py` (`Model.author_stop`) is the oracle of steps 2 to 4; `test_claim_author_differential.py` runs both on
the same traces. A block is the JSON `{"decision":"block","reason":...}` of the shell; this module never builds output text
other than the reason from `author_block_text` and schema hand-off texts. Stdlib only.
"""
import bisect
import functools
import json
import math
import os
import stat
import time

import _claim_fold as F
import _claim_ledger as L
import _claim_schema as S
import _sidechain

SLICE = "S3"
REPORT_SCAN_CHARS = 8_000_000       # a report the fence scan reads whole (over this: no block, a grammar error); the scan jumps from
#                                     fence line to fence line, so its cost follows the number of fence lines, not of lines
BLOCK_MAX_CHARS = 262_144           # a fenced block parsed as JSON (over this: grammar error)
ITEMS_MAX = 200                     # claims and dispositions of one return (over this: grammar error)
FIELD_MAX_CHARS = 1024              # one string field of the return
IDS_IN_ROW_MAX = 50                 # claim ids named in one row's `claims`
FS_WALL_S = 2.0                     # wall budget of the file checks of ONE decision (over it: fail open); every decision builds its own
VOLATILE_DIRS = (".git", ".laiath/.claim-ledger")     # the system touches these on its own: never a `corrected` ref
VOLATILE_NAMES = ("hook-errors.jsonl", ".hook-errors.jsonl")
STATES = ("done", "waiting", "blocked")
ACTIONS = ("corrected", "acknowledged", "refuted")
HANDED_ROUTES = (("revision-cap", "R5"), ("handed-timer", "R7"))
NO_ERR = None
C8_DEFAULT = 5                       # the safety ceiling when the schema has no `C8_author_hold_ceiling` (DR-F1)
_monotonic = time.monotonic          # the clock of every `RepoFs` that is not given one (a test replaces it)
# The block kinds of a return, in the order in which a defect wins (DR-S3-20): the schema's `author_block_kinds` without the two
# kinds that are not defects of a return (`author-waiting-own-round`, `author-round-open`).
RETURN_KINDS = ("author-grammar", "author-empty-claims", "author-foreign-id", "author-unknown-finding", "author-no-ref",
                "author-corrected-not-allowed", "author-ack-not-allowed", "author-outstanding-claims", "author-waiting-no-child",
                "author-artifact-missing")


class Budget(Exception):
    """The file checks of one decision ran out of wall budget: the decision fails open (a deliberate branch)."""


def _is_closed(state):
    return state in F.CLOSED or state == "REFUTED"


# ---- the grammar -----------------------------------------------------------------------------------------------------
def _last_fenced_block(text):
    """Text of the last closed fenced block of `text` (no regular expression: no backtracking), else None. An opening fence is
    a line of three or more backticks whose info string (the rest of the line) holds no backtick, as CommonMark says (a line
    such as three backticks, text, three backticks is an inline span, not a fence); it closes at the next line of at least as
    many backticks and nothing else. A fence that never closes is no block. The whole report is scanned (an earlier block can
    never flip the parity of the rest), from fence line to fence line; a report over `REPORT_SCAN_CHARS` has no block."""
    if not isinstance(text, str) or len(text) > REPORT_SCAN_CHARS:
        return None
    return _scan_fences(text)


@functools.lru_cache(maxsize=2)           # the wait loop judges the same report at every poll
def _scan_fences(text):
    n, pos, last, body, n_open = len(text), 0, None, None, 0
    while True:
        i = text.find("```", pos)
        if i < 0:
            return last
        ls = text.rfind("\n", 0, i) + 1
        le = text.find("\n", i)
        le = n if le < 0 else le
        pos = le + 1
        s = text[ls:le].strip()
        ticks = len(s) - len(s.lstrip("`"))
        if body is None:
            if "`" not in s[ticks:]:
                body, n_open = min(le + 1, n), ticks
        elif ticks >= n_open and ticks == len(s):
            last, body = text[body:ls - 1] if ls - 1 > body else "", None


def _str_ok(v, empty_ok=False):
    return isinstance(v, str) and len(v) <= FIELD_MAX_CHARS and "\x00" not in v and (empty_ok or v != "")


def parse_author_return(text):
    """`(return, error)`: the author return of a final report, else `(None, "author-grammar")`. The return is the LAST fenced
    block of the report, a JSON object with `claims` (a list of claim id strings), `claim-dispositions` (a list of objects
    `{claim_id, finding_id, action, ref}`, `action` one of `corrected`, `acknowledged` and `refuted`, `ref` a string, empty allowed here)
    and `status` (an object `{state, artifact}`, `state` one of `done`, `waiting`, `blocked`, `artifact` a string or absent).
    Total: any text, huge numbers, deep nesting, non-UTF-8 (already decoded text), forged field types give the error kind, never
    an exception. The result is `{claims: [str], dispositions: [{claim_id, finding_id, action, ref}], status: {state,
    artifact}}`."""
    block = _last_fenced_block(text)
    if block is None or len(block) > BLOCK_MAX_CHARS:
        return None, "author-grammar"
    try:
        obj = json.loads(block)
    except (ValueError, RecursionError):
        return None, "author-grammar"
    if not isinstance(obj, dict):
        return None, "author-grammar"
    claims, disp, status = obj.get("claims"), obj.get("claim-dispositions"), obj.get("status")
    if not isinstance(claims, list) or not isinstance(disp, list) or not isinstance(status, dict):
        return None, "author-grammar"
    if len(claims) > ITEMS_MAX or len(disp) > ITEMS_MAX or not all(_str_ok(c) for c in claims):
        return None, "author-grammar"
    out = []
    for d in disp:
        if not isinstance(d, dict) or not _str_ok(d.get("claim_id")) or not _str_ok(d.get("finding_id")) \
                or d.get("action") not in ACTIONS:
            return None, "author-grammar"
        ref = d.get("ref", "")
        if ref is None:
            ref = ""
        if not _str_ok(ref, empty_ok=True):
            return None, "author-grammar"
        out.append({"claim_id": d["claim_id"], "finding_id": d["finding_id"], "action": d["action"], "ref": ref})
    state, art = status.get("state"), status.get("artifact", "")
    if state not in STATES:
        return None, "author-grammar"
    if art is None:
        art = ""
    if not _str_ok(art, empty_ok=True):
        return None, "author-grammar"
    return {"claims": list(claims), "dispositions": out, "status": {"state": state, "artifact": art}}, NO_ERR


# ---- the repository file facts -----------------------------------------------------------------------------------------
class RepoFs:
    """The file facts the decision needs, confined to the repository `root` (a path that leaves it, by `..`, an absolute path
    or a symlink, does not exist for the hook) and bounded by a wall budget (`Budget` when it runs out). The budget starts when
    the object is built, so ONE decision builds one (the shell does so per poll, R1-A-1). `clock` defaults to the module's
    `_monotonic`, replaceable by a test."""

    def __init__(self, root, wall_s=FS_WALL_S, clock=None):
        self.root, self.wall_s = root, wall_s
        self.clock = clock if clock is not None else _monotonic
        self.t0 = self.clock()

    def _stat(self, path):
        if self.clock() - self.t0 > self.wall_s:
            raise Budget()
        if not isinstance(path, str) or not path or len(path) > FIELD_MAX_CHARS or "\x00" in path or not isinstance(self.root, str):
            return None, None
        try:
            root = os.path.realpath(self.root)
            real = os.path.realpath(path if os.path.isabs(path) else os.path.join(root, path))
            if os.path.commonpath([root, real]) != root:
                return None, None
            return os.stat(real), os.path.relpath(real, root).replace(os.sep, "/")
        except (OSError, ValueError):
            return None, None

    def exists(self, path):
        """Is `path` an existing file or directory inside the repository (an artifact may be a directory)?"""
        return self._stat(path)[0] is not None

    def newer_than(self, path, ts):
        """Is `path` a regular file inside the repository with a modification time after `ts`? A directory, a file the system
        touches on its own (`.git`, the claim ledger, the hook-error log) and a non-finite `ts` never count (R1-A-6)."""
        st, rel = self._stat(path)
        if st is None or not stat.S_ISREG(st.st_mode) or not S.finite_number(ts) or _volatile(rel):
            return False
        return bool(st.st_mtime > ts)


def _volatile(rel):
    """Is the repository-relative path `rel` one the system keeps touching (so its mtime says nothing about the author)?"""
    return any(rel == d or rel.startswith(d + "/") for d in VOLATILE_DIRS) or rel.rsplit("/", 1)[-1] in VOLATILE_NAMES


# ---- the decision -------------------------------------------------------------------------------------------------------
def _schema_text(key):
    """Read schema `text[key]` directly by key; a missing or blank key raises instead of falling back to a literal."""
    raw = S.schema()["text"][key]
    text = "\n".join(str(x) for x in raw) if isinstance(raw, (list, tuple)) else str(raw)
    if not text.strip():
        raise ValueError(f"empty schema text: {key}")
    return text


def _format_placeholders(text, vals):
    out, i, n = [], 0, len(text)
    while i < n:
        j = text.find("{", i)
        if j < 0:
            out.append(text[i:])
            break
        out.append(text[i:j])
        k = text.find("}", j + 1)
        if k < 0:
            out.append(text[j:])
            break
        key = text[j + 1:k]
        if key and all(ch.isalnum() or ch == "_" for ch in key):
            out.append(str(vals[key]) if key in vals else text[j:k + 1])
            i = k + 1
        else:
            out.append("{")
            i = j + 1
    return "".join(out)


def _render_handoff_text(key, route, claim_ids):
    ids = _ids(claim_ids)
    ids_str = ", ".join(ids) if ids else "none"
    vals = {"route": route, "ids": ids_str, "claims": ids_str}
    text = _format_placeholders(_schema_text(key), vals)
    text = text.replace("<route>", route).replace("<ids>", ids_str)
    missing = []
    if route not in text:
        missing.append(f"route {route}")
    if any(cid not in text for cid in ids):
        missing.append(f"claims: {ids_str}")
    if "re-audit owner: main" not in text:
        missing.append("re-audit owner: main")
    if missing:
        text = text.rstrip() + " (" + "; ".join(missing) + ")"
    return text


WAIT_BLOCK_KINDS = ("author-round-open", "author-waiting-own-round", "author-waiting-no-child")


# RC19 (rule card): the wait text a held author sees (`author-background-live`, `upward_background_live`) says "end your turn with an EMPTY reply"; the sentence lives in claim_schema.json (the schema owns the text once).
def block_text(kind, claim_ids=None, seconds_left=None, child_launched=False, live_ids=None, unresolved=False):
    """The reason text of an author block kind in the hook message contract (line 1 verdict and cause, `NEXT:` the fix, `STOP:`), from
    `author_block_text` of the schema."""
    cause, fix = S.schema()["author_block_text"][kind]
    if kind == "author-outstanding-claims" and child_launched:
        fix = _schema_text("author-outstanding-claims-launched")
    if kind == "author-outstanding-claims" and unresolved:
        ids_str = ", ".join(str(i) for i in (claim_ids or [])[:IDS_IN_ROW_MAX]) or "none"
        c7, c8 = S.const("C7_amend_cap"), S.const("C8_author_hold_ceiling")
        detail = (_schema_text("author-amend-cap-line").replace("{const:C7_amend_cap}", str(c7)).replace("{n_next}", str(c7 + 1)),
                  _schema_text("author-ceiling-line").replace("{const:C8_author_hold_ceiling}", str(c8)))
        return S.contract_message("claim-author-hold", "blocked", kind, _schema_text("author-unresolved-cause").replace("{ids}", ids_str),
                                  _schema_text("author-unresolved-fix").replace("{ids}", ids_str), detail=detail, stop=None)
    stop = "ending the turn again is expected; the hook re-checks at each stop" if kind in WAIT_BLOCK_KINDS else None
    if kind == "author-background-live":
        ids_str = ", ".join(str(i) for i in (live_ids or [])[:IDS_IN_ROW_MAX]) or "unknown"
        cause = _format_placeholders(cause, {"ids": ids_str})
        fix = _format_placeholders(fix, {"ids": ids_str})
        return S.contract_message("claim-author-hold", "blocked", kind, cause, fix, stop=None)
    if kind == "author-round-open" and seconds_left is not None:
        ids = _ids(claim_ids or [])
        ids_str = ", ".join(ids) if ids else "none"
        sec = str(seconds_left)
        vals = {"ids": ids_str, "claims": ids_str, "seconds": sec, "seconds_left": sec, "left_s": sec, "remaining": sec, "t4_left": sec}
        cause = _format_placeholders(cause, vals)
        fix = _format_placeholders(fix, vals)
        return S.contract_message("claim-author-hold", "blocked", kind, cause, fix, stop=stop)
    return S.contract_message("claim-author-hold", "blocked", kind, cause, fix, stop=stop)


def _ids(claims):
    return [c for c in claims][:IDS_IN_ROW_MAX]


def denied_launches(rows):
    """R1-w7fixa-5, R2-w7review2a-3: the indexes (into `rows`) of the `child_launched` rows that are no launch because the step gate denied the call. The write
    observer and the step gate are parallel PreToolUse hooks, so the launch row and the `step_denied` row of one call arrive in either order and carry no call id.
    A row's time is its `at` (seconds, `time.time()` of the write). Per (owner, type) a `step_denied` row cancels the launch row of that owner and type that is
    nearest to it in time, within `DENY_PAIR_SECONDS` of the schema (`launch_pairing`); a tie goes to the earlier time, then the earlier row. A launch row is
    cancelled at most once; a deny with no launch row in the window cancels nothing and is never carried over to a later launch. Denies are taken in order
    of time (then row), so the result depends on the times and not on which hook wrote first. A malformed row (a string, NaN or infinite `at`) is dropped by
    the usable-row filter and counts nowhere; only a row with `at: null` stays counted. Rows that name no owner or type (a str each) pair with nothing. Total.
    NF-06 (R1-s3): a launch row carries the call's `tool_use_id` and a refusal row of the dispatch or step gate carries it as `call` (or `tool_use_id`); a `reg_denied` or
    `step_denied` row with an id cancels the launch row of the SAME owner and id, whatever the time and the type (a `reg_denied` row names no type, so it pairs by id only). The
    time rule above applies only to a `step_denied` row with no id, and it pairs with any launch row of its type not cancelled by id, whether or not the launch row has an id."""
    window = S.schema()["launch_pairing"]["DENY_PAIR_SECONDS"]
    launches, denies, by_id, id_denies = {}, [], {}, []
    for i, r in enumerate(rows):
        if not isinstance(r, dict):
            continue
        d = r.get("data") if isinstance(r.get("data"), dict) else {}
        owner, at = r.get("owner"), r.get("at")
        if not isinstance(owner, str) or not S.finite_number(at):                 # finite_number refuses a bool, NaN and Infinity
            continue
        cid = d.get("call") if isinstance(d.get("call"), str) and d.get("call").strip() else d.get("tool_use_id")
        cid = cid if isinstance(cid, str) and cid.strip() else None
        if r.get("kind") in ("step_denied", "reg_denied") and cid is not None:
            id_denies.append((at, i, (owner, cid)))
        elif r.get("kind") == "step_denied" and isinstance(d.get("type"), str):
            denies.append((at, i, (owner, d["type"])))
        elif r.get("kind") == "child_launched" and isinstance(d.get("child_type"), str):
            launches.setdefault((owner, d["child_type"]), []).append((at, i))
            tid = d.get("tool_use_id")
            if isinstance(tid, str) and tid.strip():
                by_id.setdefault((owner, tid), []).append(i)
    for lst in launches.values():
        lst.sort()
    times = {k: [t for t, _i in lst] for k, lst in launches.items()}
    cancelled = set()
    for _dat, _di, key in sorted(id_denies):
        for li in by_id.get(key, []):                  # an id names one call: its launch row is cancelled once, never carried over
            cancelled.add(li)
    for dat, _di, key in sorted(denies):
        if key not in launches:
            continue
        best = None                                    # (distance, launch time, launch row)
        for lat, li in launches[key][bisect.bisect_left(times[key], dat - window):bisect.bisect_right(times[key], dat + window)]:
            if li in cancelled:
                continue
            cand = (abs(lat - dat), lat, li)
            if best is None or cand < best:
                best = cand
        if best is not None:
            cancelled.add(best[2])
    return cancelled


def entry_live(e):
    """True for a `background_tasks` entry that counts as live: a non-dict entry, or a dict whose status is absent or 'running'."""
    return not isinstance(e, dict) or e.get("status") is None or e.get("status") == "running"


def _live_ids(view):
    """Ids of the live non-audit children of the author that hold its stop (view key `live_children`, built by the shell from
    `_subagent_live.live_children`), `[]` when the view has none or the wall bound `T5_bg_hold_s` is spent (`bg_left_s` <= 0: the hold ends,
    never by a count). Total."""
    ids = view.get("live_children")
    if not isinstance(ids, list) or not ids:
        return []
    left = view.get("bg_left_s")
    if isinstance(left, (int, float)) and not isinstance(left, bool) and left <= 0:
        return []
    return [str(i) for i in ids]


def _dispatcher_live(view, ids):
    """Is the dispatcher of any claim in `ids` live? View key `dispatcher_live`: callable `claim id -> (live, dead)` (the shape of
    `_claim_stop._default_dispatcher_pred`). Total: an absent key, a non-callable one or any failure is False (the old policy applies)."""
    pred = view.get("dispatcher_live")
    if not callable(pred):
        return False
    try:
        return any(bool(pred(cid)[0]) for cid in ids)
    except Exception:
        return False


def _view_background(view):
    if view.get("background") is True:
        return True
    bg = view.get("background_tasks")
    return isinstance(bg, list) and any(entry_live(e) for e in bg)


def non_audit_launched(rows, owner):
    """Does the ledger hold a `child_launched` row of the owner whose `child_type` is not an audit agent, and is that row no launch of a call the step
    gate denied (`denied_launches`)? The one signal that names the child's TYPE, so the only one a hold text may use to say a non-audit child was dispatched
    (a live payload entry of unknown type may be the author's own audit dispatcher). It says a child was launched, not that it still runs."""
    audit = set(S.schema()["audit_agents"])
    rows = F.usable_rows(rows)
    gone = denied_launches(rows)
    for i, r in enumerate(rows):
        d = r.get("data") if isinstance(r.get("data"), dict) else {}
        ct = d.get("child_type")
        if r.get("kind") == "child_launched" and r.get("owner") == owner and isinstance(ct, str) and i not in gone and ct not in audit:
            return True
    return False


def non_audit_child(rows, owner, view):
    """Does this agent have a child that is not an audit agent: a live `background_tasks` entry of the payload (`entry_live`) or
    a `child_launched` row of the owner whose `child_type` is not an audit agent (`non_audit_launched`)? The ledger records launches only and no end of a
    child, so the second signal says that a child was launched, not that it still runs (the schema text says so). The observer
    writes its row for a call the step gate then denies (W7 F-5a), in either order of the two hooks, so a `child_launched` row that is
    the launch of a denied call is no child (`denied_launches`: the launch row nearest in time to the deny, per owner and type)."""
    return bool(_view_background(view)) or non_audit_launched(rows, owner)


def _ref_ok(fs, ref, since):
    """Is `ref` a file inside the repository that is newer than `since` (the one check of a `corrected` disposition, first closure and restatement)?"""
    return fs is not None and bool(fs.newer_than(ref, since))


def _disposition_defect(fold, owner, fs, dsp):
    """The block kind of one disposition, else None."""
    cid, fid, act, ref = dsp["claim_id"], dsp["finding_id"], dsp["action"], dsp["ref"]
    c = fold.claims.get(cid)
    if c is None or c.owner != owner or fid not in fold.finding_ids(cid)[0]:
        return "author-unknown-finding"
    if act == "corrected" and ref.strip() == "":
        return "author-no-ref"
    if act == "corrected" and c.state == "CORRECTED" and c.cause == "corrected" and c.sev == 2:
        # G19: a waiting return closed it already; the resumed author restates it (idempotent). The restated ref meets the same check as
        # the first closure: a file that exists inside the repository and is newer than the claim's last move (R1-ca3-5)
        return None if _ref_ok(fs, ref, c.closed_from_ts) else "author-corrected-not-allowed"
    if act == "acknowledged" and c.state == "DEFERRED" and c.cause == "acknowledged" and c.sev == 1:
        return None
    if act == "refuted" and c.state == "REFUTED" and c.cause == "refuted" and c.sev in (1, 2):
        return None
    if act == "corrected" and (c.state != "FAIL" or c.sev != 2 or fold.blocking(c) or not _ref_ok(fs, ref, c.last_ts)):
        return "author-corrected-not-allowed"
    if act == "acknowledged" and (c.state != "FAIL" or c.sev != 1 or fold.blocking(c)):
        return "author-ack-not-allowed"
    if act == "refuted" and (c.state != "FAIL" or c.sev not in (1, 2) or fold.blocking(c)):
        return "author-ack-not-allowed"
    return None


def _first_problem(view, fold, owner, ret, mine):
    """`(kind, claim ids)` of the first defect of a parsed return, else `(None, closed)` where `closed` maps a claim id to its
    valid dispositions (only the claims whose open findings are all disposed of). Among the dispositions the defect that comes
    first in `RETURN_KINDS` wins, whatever the list order (R1-A-4); its claim ids are every claim with a defect of that kind."""
    fs = view.get("fs")
    if not ret["claims"]:
        return "author-empty-claims", []
    if any(c not in mine for c in ret["claims"]):
        return "author-foreign-id", [c for c in ret["claims"] if c not in mine]
    per, bad = {}, []
    for dsp in ret["dispositions"]:
        kind = _disposition_defect(fold, owner, fs, dsp)
        if kind is None:
            per.setdefault(dsp["claim_id"], []).append(dsp)
        else:
            bad.append((RETURN_KINDS.index(kind), kind, dsp["claim_id"]))
    if bad:
        kind = min(bad)[1]
        return kind, list(dict.fromkeys(cid for _r, k, cid in bad if k == kind))
    closed = {}
    for cid, dl in per.items():
        need = set(fold.finding_ids(cid)[1])
        if need <= {d["finding_id"] for d in dl}:
            closed[cid] = dl
    return None, closed


def author_decision(view, rows, fold, now, ks=None, reconcile=None):
    """The decision of one SubagentStop of an author (see the module text). `view`: `agent_type`, `agent_id`, `session_id`,
    `report` (text, `_handback.report_text` only), `background` (the payload's `background_tasks` is a non-empty list), `fs`
    (`RepoFs` or a stub with `exists` and `newer_than`), `waited` (the shell's in-hook wait is over), `reconcile_now` (run the
    reconcile scan in this call), `subagents_dir`, `root`. `ks`: `kill_switch_eval(root, "S3")`. Never raises on a view or a
    ledger of any shape."""
    v = view if isinstance(view, dict) else {}
    sch = S.schema()
    if v.get("agent_type") not in sch["author_agents"] or not L.session_ok(v.get("session_id")) or not S.finite_number(now):
        return {"decision": "none"}, []
    off, _why, wanted = ks if ks else (False, "", [])
    if off:
        return {"decision": "flag_off"}, L.kill_switch_specs(rows, wanted)
    verdict, cb = L.chain_break_gate(fold, v.get("session_id"), "author", rows, v.get("root"), None, SLICE, release_after=S.const("C8_author_hold_ceiling"))
    if verdict == "allow":                                # a hash-chain break: the rows may be forged, nothing rests on them; bounded and recorded (DR-F2)
        return {"decision": "fail_open"}, cb
    if verdict == "deny":                                 # the bound `chain_break_failopen_max` is spent: a block, released after `C8_author_hold_ceiling` of them
        cause, fix = S.schema()["deny_text"]["chain_break_denied"]
        return {"decision": "block", "kind": "chain_break_denied", "reason": S.contract_message("claim-author-hold", "blocked", "chain_break_denied", cause, fix), "free": True}, []
    specs = []
    try:
        return _decide(v, rows, fold, now, wanted, reconcile, specs)
    except Budget:
        return _not_judged(rows, specs, now)


OPEN_HANDBACK_STATES = ("REGISTERED", "PENDING", "UNRESOLVED")
NO_CLAIM_CAUSE = "You cannot hand back yet: you registered no claim."
# a FAIL claim the author can still close (grade 1 or 2, not blocking) is open too until the hand-back message disposes of its findings
HANDBACK_FIX_FAIL = "Per finding id (f<rev>.<round>.<k> in the dispatcher result) list corrected, acknowledged or refuted in claim-dispositions."


def handback_decision(payload, rows, fold, now, ks=None, dlive=None):
    """The decision of one SubagentHandback call of an author (`claim-handback-gate` PreToolUse hook): a deny
    while a claim of the caller's own owner is REGISTERED, PENDING or UNRESOLVED. Returns `(result, specs)`: `result` is
    `{"decision": "allow", "why": ...}` or `{"decision": "deny", "kind": "handback_open", "text": ..., "ids": [...]}`. Never raises.
    Bound (an allow-direction bound, not a latch): `handback_denied` rows of the same owner whose ids meet the open ids count; at
    `C10_handback_denies` (1 when every open claim is UNRESOLVED) the call is allowed with a `hook_gap(handback_gate_ceiling)`. A PENDING claim with
    a seated round is not charged against the hand-back deny cap (`C10_handback_denies`): when only such claims are open the deny holds until the verdict, `C8_author_hold_ceiling` denies on the same ids since the round opened
    (`what=valve`); mixed with other open claims the seated PENDING round still holds the hand-back (the deny cap of the others never releases it).
    Combined worst case with the Stop hold: hand-back deny cap (`C10_handback_denies`) denies + `C8_author_hold_ceiling` stop blocks per set of open claims. A chain break never denies here."""
    try:
        return _handback_decision(payload, rows, fold, now, ks, dlive)
    except Exception:
        return {"decision": "allow", "why": "error"}, []


def _fail_undisposed(fold, c, cid, ret):
    """A FAIL claim of the caller that the author can still close (grade 1 or 2, not blocking) and whose open findings the hand-back
    message does not dispose of. A FAIL already handed to main is AWAITING_MAIN (never FAIL); a blocking or grade 3 FAIL cannot be
    closed by the author (the Stop hold hands it to main), so a deny could not be answered and it stays allowed."""
    if c.state != "FAIL" or c.sev not in (1, 2) or fold.blocking(c):
        return False
    need = set(fold.finding_ids(cid)[1])
    given = {d["finding_id"] for d in (ret["dispositions"] if ret is not None else []) if d.get("claim_id") == cid}
    return not need <= given


def _handback_decision(payload, rows, fold, now, ks, dlive=None):
    if not isinstance(payload, dict):
        return {"decision": "allow", "why": "not-dict"}, []
    is_sub, aid, atype, _tp = _sidechain.resolve_sidechain(payload)
    if not is_sub or atype not in S.schema()["author_agents"]:
        return {"decision": "allow", "why": "not-author"}, []
    session = payload.get("session_id")
    if not L.session_ok(session) or not S.finite_number(now):
        return {"decision": "allow", "why": "unusable"}, []
    off, _why, wanted = ks if ks else (False, "", [])
    if off:
        return {"decision": "allow", "why": "flag-off"}, L.kill_switch_specs(rows, wanted)
    verdict, cb = L.chain_break_gate(fold, session, "handback", rows, payload.get("root"), None, SLICE)
    if verdict in ("allow", "deny"):
        return {"decision": "allow", "why": "chain-break"}, (cb if verdict == "allow" else [])
    specs = L.kill_switch_specs(rows, wanted)
    owner = L.owner_key(session, aid or "agent-unknown")
    mine = {cid: c for cid, c in fold.claims.items() if c.owner == owner}
    ti = payload.get("tool_input")
    msg = ti.get("message") if isinstance(ti, dict) else None
    ret = _canonicalize_return(parse_author_return(msg)[0], mine) if isinstance(msg, str) else None
    open_ids = sorted((cid for cid, c in mine.items() if c.state in OPEN_HANDBACK_STATES or _fail_undisposed(fold, c, cid, ret)),
                      key=lambda x: (len(x), x))
    if not mine:
        # HOOK-CHANGE-TRIAGE: PIN-CHANGE: a zero-claim waiting return with a launched non-audit child is allowed silently (one-text rule: the author reads a single text, as in the
        # open-claim path below); the live gate owns the text. A live shell/task is not visible here (no transcript read): that case still gets the denied-like-an-open-claim branch below.
        if isinstance(msg, str) and ret is not None and ret["status"]["state"] == "waiting" and non_audit_child(rows, owner, {}):
            return {"decision": "allow", "why": "waiting-with-child"}, specs
        # an author that registered no claim has not taken the required steps: denied like an open claim, counted against the hand-back deny cap, then the cap allows
        count = sum(1 for r in F.usable_rows(rows) if r.get("kind") == "handback_denied" and r.get("owner") == owner
                    and isinstance(r.get("data"), dict) and r["data"].get("ids") == [])
        if count >= S.const("C10_handback_denies"):
            specs.append(("hook_gap", None, None, {"kind": "handback_gate_ceiling", "what": "deny_cap", "n": count, "slice": SLICE}, None))
            return {"decision": "allow", "why": "ceiling"}, specs
        sch0 = S.schema()
        text0 = S.contract_message("claim-handback-gate", "denied", "handback_open", NO_CLAIM_CAUSE, sch0["handback_fix"]["none"])
        specs.append(("handback_denied", None, owner, {"ids": []}, now))
        return {"decision": "deny", "kind": "handback_open", "text": text0, "ids": [], "why": "no-claim"}, specs
    if not open_ids:
        return {"decision": "allow", "why": "nothing-open"}, specs
    if isinstance(msg, str):
        if ret is not None and ret["status"]["state"] == "waiting" and non_audit_child(rows, owner, {}):
            # One text: `subagent-live-gate.py` denies this same call with its own text; this gate stays silent so the author reads ONE text
            return {"decision": "allow", "why": "waiting-with-child"}, specs
    if _dispatcher_live({"dispatcher_live": dlive}, open_ids):
        # The dispatcher the author launched for an open claim still runs (`dispatcher_live`: bound by
        # `T6_dispatcher_wall_s` and `T6_idle_s`, fails open), so the hand-back is held and the deny is never counted against the hand-back deny cap (no `handback_denied` row).
        # A dead, unreadable or T6-expired dispatcher reads as not live and falls through to the bounds below.
        cause_l, _g = S.schema()["deny_text"]["handback_open"]
        cause_l = cause_l.replace("{ids}", ", ".join(open_ids)).replace("{states}", ", ".join("%s %s" % (c, mine[c].state) for c in open_ids))
        fix_l = S.schema()["handback_fix"]["pending"]
        return {"decision": "deny", "kind": "handback_open", "text": S.contract_message("claim-handback-gate", "denied", "handback_open", cause_l, fix_l),
                "ids": open_ids, "why": "dispatcher-live"}, specs
    # a PENDING claim with a seated round waits for its verdict: it is never charged against the hand-back deny cap (`C10_handback_denies`); the C8 valve on the same id set bounds it
    # (counting only the denies since its round opened). The round age never bounds it here: the fold ends a round at T2 (600 s) and T4 (1320 s) lies past it, so a T4 arm was dead (R2 owns it in the Stop hold).
    pend = [c for c in open_ids if mine[c].state == "PENDING" and mine[c].votes.get(mine[c].round)]
    rest = [c for c in open_ids if c not in pend]
    want = set(open_ids if pend else rest)
    opened = [mine[c].opened[mine[c].round] for c in pend if mine[c].round in mine[c].opened]
    since = min(opened) if opened else None
    count = valve_count = 0
    for r in F.usable_rows(rows):
        if r.get("kind") == "handback_denied" and r.get("owner") == owner:
            d = r.get("data") if isinstance(r.get("data"), dict) else {}
            ids = d.get("ids")
            if isinstance(ids, list) and want & {x for x in ids if isinstance(x, str)}:
                count += 1
                at = r.get("at")
                if since is None or not S.finite_number(at) or at >= since:
                    valve_count += 1
    if not pend:
        cap = 1 if all(mine[c].state == "UNRESOLVED" for c in rest) else S.const("C10_handback_denies")
        if count >= cap:
            specs.append(("hook_gap", None, None, {"kind": "handback_gate_ceiling", "what": "deny_cap", "n": count, "slice": SLICE}, None))
            return {"decision": "allow", "why": "ceiling"}, specs
    elif valve_count >= S.const("C8_author_hold_ceiling"):
        # a seated PENDING round open (alone or mixed): only its verdict or the C8 valve releases; the deny cap of the others never does
        specs.append(("hook_gap", None, None, {"kind": "handback_gate_ceiling", "what": "valve", "n": valve_count, "slice": SLICE}, None))
        return {"decision": "allow", "why": "ceiling"}, specs
    sch = S.schema()
    states = {c: mine[c].state for c in open_ids}
    # the worst state decides the fix: PENDING with a seated round waits, REGISTERED (or a PENDING with no seat) needs a dispatch, UNRESOLVED an amendment
    kinds_ = set()
    for c in open_ids:
        cl = mine[c]
        if cl.state == "PENDING" and cl.votes.get(cl.round):
            kinds_.add("pending")
        elif cl.state == "UNRESOLVED":
            kinds_.add("unresolved")
        elif cl.state == "FAIL":
            kinds_.add("fail")
        else:
            kinds_.add("registered")
    for k in ("registered", "unresolved", "fail", "pending"):
        if k in kinds_:
            fix = HANDBACK_FIX_FAIL if k == "fail" else sch["handback_fix"][k]
            break
    cause_t, _fix_generic = sch["deny_text"]["handback_open"]
    cause = cause_t.replace("{ids}", ", ".join(open_ids)).replace("{states}", ", ".join("%s %s" % (c, states[c]) for c in open_ids))
    text = S.contract_message("claim-handback-gate", "denied", "handback_open", cause, fix)
    specs.append(("handback_denied", None, owner, {"ids": open_ids}, now))
    return {"decision": "deny", "kind": "handback_open", "text": text, "ids": open_ids}, specs


def _not_judged(rows, specs, now):
    """The file checks ran out of wall budget: the stop is allowed (a deliberate fail-open) but never silently (R4-C-5). The rows the
    decision had gathered stay (kill switch, due and reconcile rows) and ONE `hook_gap(hold_not_judged, what=fs_budget)` per session
    records that the hold was skipped."""
    seen = any(r.get("kind") == "hook_gap" and (r.get("data") or {}).get("kind") == "hold_not_judged"
               and (r.get("data") or {}).get("what") == "fs_budget" for r in F.usable_rows(rows))
    if not seen:
        specs.append(("hook_gap", None, None, {"kind": "hold_not_judged", "what": "fs_budget", "slice": SLICE}, None))
    return {"decision": "fail_open"}, specs


def _canon_own_id(raw_id, mine):
    """Canonicalize an author-local `label` to its own `c<n>` claim id in `mine` when `raw_id` is not already in `mine`
    Disambiguates reused labels by preferring the newest non-closed own claim, else the highest-numbered own claim."""
    if not isinstance(raw_id, str) or raw_id in mine:
        return raw_id
    norm = S.norm_text(raw_id)
    if not norm:
        return raw_id
    matches = [(cid, c) for cid, c in mine.items() if c.label and c.label == norm]
    if not matches:
        return raw_id

    def _num(cid):
        return int(cid[1:]) if cid[:1] == "c" and cid[1:].isdigit() else -1

    open_matches = [(cid, c) for cid, c in matches if not _is_closed(c.state)]
    pool = open_matches if open_matches else matches
    return max(pool, key=lambda pair: (_num(pair[0]), pair[0]))[0]


def _canonicalize_return(ret, mine):
    if ret is None:
        return None
    claims = list(dict.fromkeys(_canon_own_id(c, mine) for c in ret["claims"]))
    dispositions = [dict(d, claim_id=_canon_own_id(d["claim_id"], mine)) for d in ret["dispositions"]]
    return dict(ret, claims=claims, dispositions=dispositions)


def _return_of(v):
    """`(return, error)` of the view's report: the pair the shell parsed BEFORE it took the session lock (`view["parsed"]`, R4-C-6), else
    parsed here (a replay or a test, which hold no lock)."""
    p = v.get("parsed")
    if isinstance(p, tuple) and len(p) == 2:
        return p
    return parse_author_return(v.get("report"))


def _already_handed_noticed(rows, owner):
    seen = set()
    for r in F.usable_rows(rows):
        if r.get("owner") != owner:
            continue
        if r.get("kind") == "handed_notice" or (r.get("kind") == "handed_to_main"
                                               and isinstance(r.get("data"), dict)
                                               and r["data"].get("cause") == "handed_notice"):
            for cid in S.as_list((r.get("data") or {}).get("claims")):
                if isinstance(cid, str):
                    seen.add(cid)
    return seen


def _apply_handed_notice(rows, owner, mine, res, specs):
    if res.get("decision") == "wait" or not mine:
        return res, specs
    seen = _already_handed_noticed(rows, owner)
    parts, newly = [], []
    for cause, route in HANDED_ROUTES:
        cids = [cid for cid, c in mine.items() if c.state == "AWAITING_MAIN" and c.cause == cause and cid not in seen]
        if cids:
            parts.append(_render_handoff_text("author-handed", route, cids))
            newly.extend(cids)
    if not newly:
        return res, specs
    text = "\n".join(parts)
    specs.append(("handed_to_main", None, owner, {"cause": "handed_notice", "claims": _ids(newly)}, None))
    res = dict(res)
    if res.get("decision") == "block":
        res["reason"] = res["reason"] + "\n" + text
    else:
        res["notice"] = (res["notice"] + "\n" + text) if res.get("notice") else text
    return res, specs


def _bg_anchor_left(v, rows, owner, h, now):
    """The view `_live_ids` reads: when the launch time of the live children is unknown (`bg_left_s` None), `bg_left_s` is `T5_bg_hold_s` minus the age of the
    first `author-background-live` hold_block row of this owner since its current hold opened (no row: the whole bound). A copy, never `v`."""
    if not v.get("live_children") or v.get("bg_left_s") is not None:
        return v
    opened = h["opened"] if h is not None else None
    ats = [r["at"] for r in rows if r.get("kind") == "hold_block" and r.get("owner") == owner
           and (r.get("data") or {}).get("kind") == "author-background-live" and (opened is None or r["at"] >= opened)]
    w = dict(v)
    w["bg_left_s"] = S.const("T5_bg_hold_s") - (now - min(ats)) if ats else S.const("T5_bg_hold_s")
    return w


def _decide(v, rows, fold, now, wanted, reconcile, specs):
    # the owner key of every claim hook (`owner_key`: a non-string `agent_id` is `agent-unreadable`, R4-C-3); a stop with no id is no main
    aid = v.get("agent_id")
    owner = L.owner_key(v.get("session_id"), aid if aid else "agent-unknown")
    specs.extend(L.kill_switch_specs(rows, wanted))
    specs += L.write_due_rows(fold, now, rows)                                          # H-23
    from _claim_record import round_complete_rows
    specs += round_complete_rows(fold, rows)
    sub = v.get("subagents_dir")
    if reconcile is not None and v.get("reconcile_now", True) and isinstance(sub, str) and sub:   # H-23b
        rows2 = L.pseudo_rows(rows, specs, now)
        specs += reconcile(v.get("root"), v.get("session_id"), F.fold(rows2, now), now, rows2, sub)
    rows2 = L.pseudo_rows(rows, specs, now)
    f2 = F.fold(rows2, now)                                                              # the state the rows above lead to
    h = f2.hold_state(owner)
    live = _live_ids(_bg_anchor_left(v, rows, owner, h, now))                           # a live non-audit child of this author holds its stop
    if h is not None and not h["live"] and not live:
        return {"decision": "allow", "why": "ended"}, specs                                  # H-28
    rg = v.get("register_gate")
    if callable(rg) and rg(rows) in ("block", "register"):
        # RC-S7 (extra-4, BD-3): one decider per stop. The register gate (a parallel SubagentStop hook) owns this stop: it registers the
        # author's `claims/<agent>-<slug>.yaml` batch or blocks with its own text, so the hold adds no second block text and no hold row (the shell builds `rg`
        # from the register gate's own `decide`, over the rows written before this stop began)
        return {"decision": "allow", "why": "register-gate"}, specs
    mine = {cid: c for cid, c in f2.claims.items() if c.owner == owner}
    if h is None or not mine:
        # G14, G43 (UD-1: a claim is mandatory, "no claim" is itself a claim): an author that owns no claim has no way to be judged, so
        # its stop is held like any other until it registers one (or names its claims in the return block, route R4)
        h = h or {"live": True, "stops": 0, "blocks": 0, "opened": now, "row": False}
        if not h["row"]:
            specs.append(("hold_opened_author", None, owner, {"owner": owner, "claims": []}, now))     # H-03a
        if live:
            # An author with no claim and a live non-audit child is held by the wall bound `T5_bg_hold_s` only: a free
            # block counted nowhere, so the C8 count cannot release it while the child lives; a spent bound falls back to `_no_claim`
            if not v.get("waited"):
                return {"decision": "wait"}, specs      # the hook itself waits for the child (bounded `in_hook_wait_s`), one model call instead of one per block
            return _block(specs, owner, h, "author-background-live", [], {}, free=True, live_ids=live)
        return _no_claim(v, rows, f2, owner, h, now, specs)
    if not h["row"]:
        specs.append(("hold_opened_author", None, owner, {"owner": owner, "claims": _ids(mine)}, now))       # H-03
    if v.get("handback_delivered") and _handback_cap_allowed(rows, owner, mine):
        # the hand-back deny cap let the hand-back through (`hook_gap what=deny_cap`): the next stop for those ids is plain, not a counted block;
        # the claims go to main as NOT-PASS (route R1 semantics)
        open_h = [cid for cid, c in mine.items() if c.state in OPEN_HANDBACK_STATES]
        specs.append(("author_released_unverified", None, owner, {"cause": "handback-cap", "claims": _ids(open_h), "stops": h["stops"]}, None))
        return _apply_handed_notice(rows, owner, mine, *_handed(specs, owner, "ceiling", mine))
    ret, err = _return_of(v)
    ret = _canonicalize_return(ret, mine)
    # an UNRESOLVED claim is decided (round 2 ended without quorum): a dispatcher of it that still looks live (T6 idle bound) is no open round
    open_c = [cid for cid, c in mine.items() if c.state in OPEN_HANDBACK_STATES and c.state != "UNRESOLVED"]
    if open_c and _dispatcher_live(v, open_c):
        h = dict(h, dl=True)                # A live dispatcher of the author defers the C8 ceiling release (`_block`); T6 wall and idle in `dispatcher_live` end it
    pending = [cid for cid, c in mine.items() if c.state == "PENDING"]
    expired = bool(pending) and now - h["opened"] >= S.const("T4_author_wait_s")
    if expired and h["live"]:
        return _apply_handed_notice(rows, owner, mine, *_handed(specs, owner, "t4", mine))
    if live:
        # A live non-audit child holds the stop whatever the return says (`waiting`, `done`, a delivered hand-back): a FREE block
        # (counted nowhere, never released by the C8 count: only the wall bound `T5_bg_hold_s` ends it, as `_live_ids` reads it)
        if not v.get("waited"):
            return {"decision": "wait"}, specs          # wait inside the hook (the shell re-reads liveness each poll); block only after the bound or never if it ends
        return _apply_handed_notice(rows, owner, mine, *_block(specs, owner, h, "author-background-live", list(mine)[:IDS_IN_ROW_MAX], mine,
                                                              free=True, live_ids=live))
    if pending:
        dl = _dispatcher_live(v, pending)
        if ret is not None and ret["status"]["state"] == "waiting" and not dl:
            return _apply_handed_notice(rows, owner, mine, *_block(specs, owner, h, "author-waiting-own-round", pending, mine))
        # A `waiting` return while the author's own dispatcher is LIVE is not a contradiction of the ledger (the round is being
        # worked): it takes the wait / free `author-round-open` path below (the hook waits), not a counted block the C8 count could release
        bg_live = _view_background(v)
        idle = all(not mine[cid].votes.get(mine[cid].round) for cid in pending)       # CAND-03: no vote seat was launched for the round
        if idle and (bg_live or dl):
            idle = False                    # BD-4: a child of this author still runs (it may be the dispatcher about to launch), so the stop waits once
        if idle and v.get("handback_delivered") and not dl:
            # NF-03: the author already delivered its final report (a SubagentHandback call): no later stop will dispatch, so the claim goes
            # to main at once instead of C8 counted blocks of an author that has nothing left to do
            # (This route and the two below wait while the dispatcher the author launched is live; T4 bounds the pending round)
            return _apply_handed_notice(rows, owner, mine, *_handed(specs, owner, "idle-after-report", mine))
        if not v.get("waited") and not idle:
            return {"decision": "wait"}, specs                                            # H-15 (waiting on a round with no seat is no wait)
        if idle:
            # H-16b (extra-2, NF-01): no reviewer runs, so the text asks for the dispatch and never claims a wait; counted, the ceiling bounds the loop
            return _apply_handed_notice(rows, owner, mine, *_block(specs, owner, h, "author-round-idle", pending, mine, idle=True))
        if v.get("handback_delivered") and not bg_live and not dl:
            # RCA fix 2 (H2/H3): the wait has ended with a seated round still open and the author already delivered its one-shot
            # SubagentHandback: a free block asks an author with nothing left to say to "stop again", which it cannot answer (the stop
            # chain spent C8 blocks on it). The claim goes to main at once; the round stays open, so its reviewer still decides it.
            return _apply_handed_notice(rows, owner, mine, *_handed(specs, owner, "idle-after-report", mine))
        left_s = max(0, int(S.const("T4_author_wait_s") - (now - h["opened"])))
        return _apply_handed_notice(rows, owner, mine, *_block(specs, owner, h, "author-round-open", pending, mine, free=True, seconds_left=left_s))
    outstanding = [cid for cid, c in mine.items() if c.state in ("REGISTERED", "UNRESOLVED")]
    if outstanding and _dispatcher_live(v, [cid for cid in outstanding if mine[cid].state == "REGISTERED"]):      # no hand-back precondition: a live own dispatcher is an open round (no `_view_background` condition: a live non-audit child returned above, and an unrecognized background entry is the dispatcher itself)
        # The dispatcher the author launched still runs, so nothing is idle: wait once, then a free block; the dispatcher's own
        # wall bounds (`T6_*`, in `dispatcher_live`) end it, never a count. A dead dispatcher takes the hand-off below
        if not v.get("waited"):
            return {"decision": "wait"}, specs
        left_s = max(0, int(S.const("T4_author_wait_s") - (now - h["opened"])))
        return _apply_handed_notice(rows, owner, mine, *_block(specs, owner, h, "author-round-open", outstanding, mine, free=True, seconds_left=left_s))
    if (err == "author-grammar" and not v.get("handback_delivered") and outstanding
            and all(c.state == "UNRESOLVED" for c in mine.values() if c.state in ("REGISTERED", "UNRESOLVED", "FAIL"))):
        # no return block while every outstanding claim is UNRESOLVED: the grammar text says "wait", but nothing can arrive; name the two actions
        return _apply_handed_notice(rows, owner, mine, *_block(specs, owner, h, "author-outstanding-claims", outstanding, mine))
    if (err == "author-grammar" and not v.get("handback_delivered")
            and any(mine[cid].state == "REGISTERED" for cid in outstanding) and dispatcher_launched(rows, owner)):
        # A stop with no return block while the author's own dispatcher call is made but its round has no seat yet (REGISTERED, the second
        # by-id call not sent): the author has no report to give and "give no report" is not its next step. One consistent rule: the hold names the
        # missing second registration call (`author-round-idle`, counted, C8-bounded), never a grammar block that contradicts the empty-reply text
        return _apply_handed_notice(rows, owner, mine, *_block(specs, owner, h, "author-round-idle", outstanding, mine, idle=True))
    if v.get("handback_delivered") and not _view_background(v) and outstanding:
        # REGISTERED/UNRESOLVED after the lazy round open: a by-id call whose dispatcher launched no reviewer leaves the claims REGISTERED (no
        # round). A REGISTERED claim is always outstanding (no disposition closes it), so every stop would be a counted block; once the one-shot
        # SubagentHandback is delivered no later stop dispatches, so the claims go to main at once (ORPHANED never-dispatched, re-audit eligible).
        # A running child of the author (it may be the dispatcher about to launch) keeps the block, as BD-4 keeps the wait above
        return _apply_handed_notice(rows, owner, mine, *_handed(specs, owner, "idle-after-report", mine))
    defects = [cid for cid, c in mine.items() if c.state in ("REGISTERED", "UNRESOLVED", "FAIL")]
    # G18: the return is read whatever the claims say: with nothing outstanding the same checks run, minus the outstanding-claims one
    kind, ids, closed = _judge(v, rows, f2, owner, mine, defects, ret, err)
    if kind is not None:
        # the text that says a non-audit child was dispatched needs a launch row naming a non-audit type; a live payload entry of unknown type may be the author's own audit dispatcher
        launched = kind == "author-outstanding-claims" and non_audit_launched(rows, owner)
        return _apply_handed_notice(rows, owner, mine, *_block(specs, owner, h, kind, ids, mine, child_launched=launched))
    st = ret["status"]
    disp = [d for dl in closed.values() for d in dl]
    notice = _verdict_notice(owner, mine, disp)
    if notice is not None:
        specs.append(notice)                                                              # G21: WARN and NOTE verdicts go to main
    mismatch = _status_notice(owner, mine, st["state"], ret["claims"])
    if mismatch is not None:
        specs.append(mismatch)                                                            # RCA fix 3: the report says done, the ledger does not
    specs.append(("closed_disposition", None, owner, {"dispositions": disp, "state": st["state"]}, now))     # H-02, H-09, H-14, H-11 (G19)
    res = {"decision": "allow", "why": "closed" if st["state"] == "done" and not disp else st["state"]}
    return _apply_handed_notice(rows, owner, mine, res, specs)


def _registered_by_main(fold, owner, name, since):
    """Did the main thread of this session register, after `since` (the time this author's hold opened), a claim that the author's return names
    and that the audit has not decided? The one rule is `Fold.registered_by_main` (R1-ca3-3, R1-ca3-4)."""
    return fold.registered_by_main(owner, name, since)


def dispatcher_launched(rows, owner):
    """G1 (CA-10): did this owner launch an audit agent (the dispatcher) and still own no claim? A call that the dispatch gate intercepts and accepts
    leaves a `declared` row, so a launch without one is a call the gate let through unenforced (a caller combination outside `deny_delivery_proved`, logged as
    `hook_gap combo_unproved`). Calling the dispatcher again cannot register anything then: such an author takes route R4 (canon clause 13):
    its return block names the claims and no ledger row holds them. Two cases are no unintercepted launch: a launch whose call the step gate denied is no
    launch (`denied_launches`), and an owner with a refusal row of the dispatch gate (`C2_COUNTED`: `reg_denied`, `launch_denied`, `lineage_cap`) was
    intercepted and refused, so it must repeat a corrected call and stays held. `claim-author-register-gate` calls this function (R1-A-1, R1-A-2).
    A malformed `child_launched` row (a string, NaN or infinite `at`) is dropped by the usable-row filter and never counts as a launch; a row with `at: null` counts."""
    audit = set(S.schema()["audit_agents"])
    rows = F.usable_rows(rows)
    if any(r.get("kind") in F.C2_COUNTED and r.get("owner") == owner for r in rows if isinstance(r, dict)):
        return False
    gone = denied_launches(rows)
    return any(r.get("kind") == "child_launched" and r.get("owner") == owner and i not in gone
               and isinstance(r.get("data"), dict) and r["data"].get("child_type") in audit for i, r in enumerate(rows))


def _handback_cap_allowed(rows, owner, mine):
    """Did the hand-back deny cap allow the hand-back of this owner's open claims (the same count `_handback_decision` uses)? A seated PENDING round is never capped."""
    open_ids = [cid for cid, c in mine.items() if c.state in OPEN_HANDBACK_STATES]
    if not open_ids or any(mine[c].state == "PENDING" and mine[c].votes.get(mine[c].round) for c in open_ids):
        return False
    cap = 1 if all(mine[c].state == "UNRESOLVED" for c in open_ids) else S.const("C10_handback_denies")
    count = 0
    for r in F.usable_rows(rows):
        if r.get("kind") == "handback_denied" and r.get("owner") == owner:
            d = r.get("data") if isinstance(r.get("data"), dict) else {}
            ids = d.get("ids")
            if isinstance(ids, list) and set(open_ids) & {x for x in ids if isinstance(x, str)}:
                count += 1
    return count >= cap


def _no_claim(v, rows, fold, owner, h, now, specs):
    """The stop of an author that owns no claim. Block kind `author-no-claim` until it registers one. When its dispatcher call was
    not intercepted (route R4), it names its claims in the `claims` array of its final return block. When main has registered every
    named claim since the hold opened (an older claim of main, or one already decided, does not count) the hold closes. Otherwise the
    stop is handed to main at once: main is not running while the author's stop is held, so a hold could only run to the
    ceiling. The `handed_to_main` row (cause `needs-main`) names the claims not yet registered, the hold ends, and the `register` section
    of the main Stop blocks main until those names are registered. The ceiling `C8_author_hold_ceiling` bounds the blocks of the return
    defects (the stop is then released unverified)."""
    plain = bool(v.get("handback_delivered"))       # after a delivered hand-back (the gate denied it, then the deny cap allowed it) the stop passes plainly
    if not dispatcher_launched(rows, owner):
        return ({"decision": "allow", "why": "handback-delivered"}, specs) if plain else _block(specs, owner, h, "author-no-claim", [], {})
    ret, err = _return_of(v)
    if err is not None:
        return ({"decision": "allow", "why": "handback-delivered"}, specs) if plain else _block(specs, owner, h, err, [], {})
    if not ret["claims"]:
        return ({"decision": "allow", "why": "handback-delivered"}, specs) if plain else _block(specs, owner, h, "author-no-claim", [], {})
    left = [n for n in dict.fromkeys(ret["claims"]) if not _registered_by_main(fold, owner, n, h["opened"])]
    if left:
        return _handed(specs, owner, "needs-main", {}, names=left[:IDS_IN_ROW_MAX])      # R1-rework-1: no wait, no block
    st, fs = ret["status"], v.get("fs")
    if st["state"] == "waiting":
        if not non_audit_child(rows, owner, v):
            return _block(specs, owner, h, "author-waiting-no-child", [], {})
    elif fs is None or not fs.exists(st["artifact"]):
        return _block(specs, owner, h, "author-artifact-missing", [], {})
    specs.append(("closed_disposition", None, owner, {"dispositions": [], "state": st["state"]}, now))
    return {"decision": "allow", "why": "registered-by-main" if st["state"] != "waiting" else "waiting"}, specs


def _verdict_notice(owner, mine, disp):
    """The WARN (grade 2, `corrected` or `refuted`) and NOTE (grade 1, `acknowledged` or `refuted`) verdicts that the dispositions
    close are closed at the author, so main never saw them. One `handed_to_main` row, cause `verdict-notice` (evidence only: the fold ends
    no hold on it), lists them."""
    out = []
    for d in disp:
        c = mine.get(d["claim_id"])
        if c is not None and c.state == "FAIL" and c.sev in (1, 2):      # a restated, already closed disposition is no new notice
            out.append({"claim_id": d["claim_id"], "finding_id": d["finding_id"], "grade": "WARN" if c.sev == 2 else "NOTE",
                        "action": d["action"], "ref": d["ref"]})
    if not out:
        return None
    ids = list(dict.fromkeys(x["claim_id"] for x in out))
    return ("handed_to_main", None, owner, {"cause": "verdict-notice", "claims": _ids(ids), "verdicts": out[:IDS_IN_ROW_MAX]}, None)


STATUS_MISMATCH_STATES = ("AWAITING_MAIN", "ORPHANED")


def _status_notice(owner, mine, state, named):
    """RCA fix 3 (H-c4: the author narrated "all confirmed" while the ledger held `no_quorum`, later ORPHANED): an author whose return says
    `done` and names a claim of its own that sits in a state main still has to decide (`AWAITING_MAIN`, `ORPHANED`) is let go as before, and one
    `handed_to_main` row, cause `status-mismatch` (evidence only: the fold ends no hold on it, as for `verdict-notice`), names those claims
    so main reads the ledger and not the narration. Never blocks: the check only reads states that earlier stops already wrote."""
    if state != "done":
        return None
    ids = [cid for cid, c in mine.items() if c.state in STATUS_MISMATCH_STATES and cid in named]
    if not ids:
        return None
    return ("handed_to_main", None, owner, {"cause": "status-mismatch", "claims": _ids(ids)}, None)


def _judge(v, rows, fold, owner, mine, defects, ret, err):
    """`(kind, claim ids, closed)`: the first defect of the return (the block kind that comes first in `RETURN_KINDS`) or None, and the claims
    the return's dispositions close (claim id to its dispositions). Reads the file facts of `view["fs"]`."""
    if err is not None:
        return err, defects, {}                                                           # H-05
    kind, closed = _first_problem(v, fold, owner, ret, mine)
    if kind is not None:
        return kind, closed, {}
    left = [cid for cid in defects if cid not in closed]
    if left:
        return "author-outstanding-claims", left, {}                                      # H-02b, H-20
    st, fs = ret["status"], v.get("fs")
    if st["state"] == "waiting":
        if not non_audit_child(rows, owner, v):
            return "author-waiting-no-child", defects, {}                                 # H-13
        return None, [], closed
    if fs is None or not fs.exists(st["artifact"]):
        return "author-artifact-missing", defects, {}                                     # H-10
    return None, [], closed


def _ceiling():
    """The safety ceiling of one hold (DR-F1): the number of blocks after which the next stop is released unverified."""
    v = S.schema()["constants"].get("C8_author_hold_ceiling", C8_DEFAULT)
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 1 else C8_DEFAULT


def _block(specs, owner, h, kind, claim_ids, mine, free=False, idle=False, seconds_left=None, child_launched=False, live_ids=None):
    """One block (a `hold_block` row), or, when the hold has already counted `C8_author_hold_ceiling` stops (a free seated-round block does not count), the
    release of the stop: an `author_released_unverified` row and a `handed_to_main` row (cause `ceiling`). A stop with no defect never gets
    here, so a return that closes everything still closes at any count. On the C8-th stop, appends `author-last-stop` and `author-handoff-next`."""
    if h["stops"] >= _ceiling() and not live_ids and not h.get("dl"):       # the C8 count never releases a hold while a live child or a live dispatcher (`h["dl"]`) holds it
        return _released(specs, owner, h, mine)
    n = h["blocks"] if free else h["blocks"] + 1
    claim_ids = claim_ids if isinstance(claim_ids, list) else []
    data = {"n": n, "kind": kind, "claims": _ids(claim_ids)}
    if idle:
        data["idle"] = True                                   # a round with no vote seat: the fold counts it although its kind is free
    specs.append(("hold_block", None, owner, data, None))
    unres = (kind == "author-outstanding-claims" and isinstance(mine, dict) and bool(claim_ids)
             and all(getattr(mine.get(c), "state", None) == "UNRESOLVED" for c in claim_ids))
    reason = block_text(kind, claim_ids=claim_ids, seconds_left=seconds_left, child_launched=child_launched, live_ids=live_ids, unresolved=unres)
    if not free and h["stops"] + 1 == _ceiling() and not h.get("dl"):
        open_ids = [cid for cid, c in mine.items() if not _is_closed(c.state)] if isinstance(mine, dict) else []
        handoff_ids = open_ids or _ids(claim_ids) or (_ids(mine) if isinstance(mine, dict) else [])
        reason = reason + "\n" + _schema_text("author-last-stop") + "\n" + _render_handoff_text("author-handoff-next", "R1", handoff_ids)
    return {"decision": "block", "kind": kind, "reason": reason, "free": free}, specs


def _released(specs, owner, h, mine):
    """The safety ceiling: the author is let go with its claims unverified, never silently."""
    open_ids = [cid for cid, c in mine.items() if not _is_closed(c.state)]
    audit = _release_audit(mine, open_ids)
    specs.append(("author_released_unverified", None, owner, dict({"cause": "ceiling", "claims": _ids(open_ids), "stops": h["stops"]}, **audit), None))
    return _handed(specs, owner, "ceiling", mine, audit=audit)


def _release_audit(mine, open_ids):
    """How much audit the open claims had at the ceiling release (audit diagnostics, data only; routing is unchanged): `round` (highest open round),
    `seat_verdicts` (real seat verdicts in the open round of each open claim, summed) and `lost_seat` (a `no_seat` seat exists in any round of an open claim)."""
    rnd, n, lost = 0, 0, False
    for cid in open_ids:
        c = mine.get(cid) if isinstance(mine, dict) else None
        seats = getattr(c, "seats", None)
        if c is None or not isinstance(seats, dict):
            continue
        r = getattr(c, "round", 0)
        r = r if isinstance(r, int) and not isinstance(r, bool) else 0
        rnd = max(rnd, r)
        for (sr, _), v in seats.items():
            if v == "NOSEAT":
                lost = True                             # the fold fills a seat that got no verdict by T2 (the `no_seat` row), any round
            elif sr == r:
                n += 1
    return {"round": rnd, "seat_verdicts": n, "lost_seat": lost}


def _handed(specs, owner, cause, mine, names=None, audit=None):
    data = {"cause": cause, "claims": _ids(mine)}
    if audit:
        data.update(audit)                              # ceiling release only: round, seat_verdicts, lost_seat
    if names is not None:
        data["names"] = list(names)                     # `needs-main`: the claims main must register (S5 section `register`)
    specs.append(("handed_to_main", None, owner, data, None))
    res = {"decision": "handed", "cause": cause}
    if cause == "idle-after-report":
        open_ids = [cid for cid, c in mine.items() if not _is_closed(c.state)] if isinstance(mine, dict) else []
        res["notice"] = _render_handoff_text("author-handoff-next", "R3", open_ids or _ids(mine))
    return res, specs
