# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Deterministic fold of a claim ledger into claim states and claim dossiers (claim-audit plan sections 2, 3 and 6.1, slices S0-S2).

`fold(rows, now)` is a pure function: the same rows and `now` always give the same result. Time-driven
transitions (T1 idle, T2 round, round 2 opening, ceiling) are derived here from the row times, so the audit rows
that hooks write for them (`orphaned`, `no_seat`, `round_complete`, ...) never change state; they are idempotent
evidence. Round 2 has NO `dispatched` row at all: only the fold derives it (DR-G1-3), every reader sees it.

State-changing rows handled here: declared, amended, dispatched, ceiling (historic replay), reviewer_launched (audit-only), verdict,
rev_exhausted (amend cap reached: the claim goes to AWAITING_MAIN and an open round is voided). `pass_superseded` is derived from `declared` with
`supersedes`; its own row is idempotent evidence. S3 rules (the author hold, `Fold.holds`): the hold of an owner is live
from the owner's first `declared`, or from a `hold_opened_author` row of an owner with no claim (G14; never for `main`; a `declared` of an owner whose hold has ended opens a fresh one, R4-C-2), T4 restarts at every round opening of one of its claims,
every `hold_block` row counts as one stop toward the safety ceiling `C8_author_hold_ceiling` (`stops`) except the free `author-round-open` row of a seated round (free block), which counts toward neither `stops` nor the old C1 count `blocks`, `closed_disposition` closes the named FAIL claims
(`corrected` for a non-blocking grade 2, `acknowledged` for a non-blocking grade 1, `refuted` for a non-blocking grade 1 or 2) and ends the hold unless its state is `waiting`, `handed_to_main`
with a `HAND_CAUSES` cause (`ceiling`, `t4`, `idle-after-report`, `needs-main`, or historic `c1`) ends the hold and moves the owner's REGISTERED claims to ORPHANED(never-dispatched) and its
UNRESOLVED or grade 2 and 3 or blocking FAIL claims to AWAITING_MAIN(handed), each checked against `Model.author_stop`
by `test_claim_author_differential.py`. S5 rules (the main thread, checked against `Model.main_stop` and `Model.record_outcome`
by `test_claim_stop_differential.py`): `decision` (the decided mark, DEFERRED for contain and defer, REFUTED for refute, REGISTERED for re-audit, AWAITING_MAIN(decided)),
`hold_opened_main` and the per-hold block count of `main_block` (which never moves `last_ts`), `discuss` c3 (the main hold ends,
ORPHANED(no-decision)), `handed_to_main` main-stop and `closed_hook_rule` (the main hand-offs), the dispatch-step HOLD of
`hold_opened_step` (T3 and release on close derived here, C3 expiry by `hold_expired`), the rejection budgets of `main_block`
target `reject` and the re-read key `rec_seen` of `decision` and `ladder_rejected`; `amended` clears the main hold, the decided
mark and the rejection state. Rows of later slices (step gates, pass gates) are kept in `audit` and do not change state until
their slice's rules are added to this module with a model-differential test. Unknown kinds are ignored; rows of a newer `v` than this reader knows (`unknown_version`), with no upcaster
(`no_upcaster`) or malformed (`malformed_row:seq<n>`) are skipped and recorded in `problems` (fail open for that row;
`apply` never raises). A verdict counts only with a `revision` equal to the claim's current revision and
`prompt_ok: true` (the writer confirmed the reviewer's own first prompt equals the hook-built prompt, DR-G1-2) and a `seat` that
is a non-blank string (the reviewer's `agent_id`, the one join key of a verdict: a row without one is audit-only `seat_invalid`). The logic
mirrors `claim_model.py` of the planning record; the differential test in
tests/claim_audit replays random model traces through this fold.

One claim id keeps its identity for its whole life while it is not PASS: an `amended` row appends a revision
(the old one is kept in `history`, never edited). PASS is terminal; a false PASS is corrected by a NEW claim whose
`declared` row carries `supersedes`; the old PASS is flagged `pass_superseded_by` and is no longer listable for the positive downstream gate.
A claim that main decided `fix-full` or `fix-staged` is closed by its fix: a NEW claim whose `declared` row carries `succeeds` (written by
the gate only, R1-rework-12) moves it to CORRECTED with cause `superseded` (no new state). A fix registered BEFORE the decision is
linked by the decision itself: a `decision` row of `fix-full` or `fix-staged` whose `successor` names it (`successor_ok`, the one rule
of the main Stop and of this re-check) closes the decided claim the same way (C round 2d, F-1 of the C round 2a3 build).
`dossier(claim_id)` is the pure fold of one claim for the renderings of `_claim_render.py`.
"""
from dataclasses import dataclass, field

import _claim_schema as S

CLOSED = {"PASS", "REFUTED", "DEFERRED", "CORRECTED"}
_NEVER_DUE = CLOSED | {"ORPHANED"}      # states for which `Fold._due` is always None (no T2 round, no T1 idle deadline)
BLOCK_STATES_S3 = {"FAIL", "UNRESOLVED", "AWAITING_MAIN", "ORPHANED"}
FREE_BLOCK = "author-round-open"            # the `hold_block` kind that historic C1 did not count (counts toward neither `stops` nor `blocks`; a stop that only waits on an open round)
HAND_CAUSES = ("c1", "t4", "ceiling", "idle-after-report", "needs-main")       # `handed_to_main` causes of S3 (`c1`: old ledgers only; `ceiling`: the safety ceiling `C8_author_hold_ceiling`; `idle-after-report`: an idle round after a delivered handback, NF-03; `needs-main`: an author that cannot register names claims only main can register, R1-rework-1); S5 adds `main-stop` (a main hand-off) and `timer` (evidence only)
DECIDABLE = ("FAIL", "UNRESOLVED", "AWAITING_MAIN", "ORPHANED")      # the states a main decision can be taken in (the model's DECIDABLE)
PREDS_MAX = 4                                    # DR-B (issue 33 change 4b): the most claims one successor closes
FIX_DECISIONS = ("fix-full", "fix-staged")       # the decisions whose claim a new claim with the same evidence and downstream agent succeeds (R1-rework-12)
AUTHOR_ROWS = {"hold_opened_author": "_hold_opened", "hold_block": "_hold_block", "closed_disposition": "_closed_disposition",
               "handed_to_main": "_handed"}       # row kind -> method (it returns whether the row had an effect)
MAIN_ROWS = {"hold_opened_main": "_hold_opened_main", "main_block": "_main_block", "decision": "_decision",
             "ladder_rejected": "_ladder_rejected", "discuss": "_discuss", "closed_hook_rule": "_closed_hook_rule",
             "hold_opened_step": "_hold_opened_step", "hold_expired": "_hold_expired"}      # S5, same convention as AUTHOR_ROWS


def _c(name):
    return S.const(name)


def _fold_norm(text):
    """A claim name compared whitespace- and case-folded (`registered_by_main`); a non-string is no name."""
    return " ".join(text.split()).casefold() if isinstance(text, str) else ""


def row_problem(row):
    """`malformed_row` when the row is not a well-formed ledger row (a dict with a string `kind`, an int `v` (missing means
    1), a finite numeric or null `at` and a dict or null `data`), else None. The one definition of a malformed row."""
    ok = (isinstance(row, dict) and isinstance(row.get("kind"), str)
          and isinstance(row.get("v", 1), int) and not isinstance(row.get("v", 1), bool)
          and (row.get("at") is None or S.finite_number(row.get("at")))
          and (row.get("data") is None or isinstance(row.get("data"), dict)))
    return None if ok else "malformed_row"


class _Usable(dict):
    """A row that `usable` already validated and upcast (made only by `mark_usable`): `usable` takes it as it is, so a decision that
    reads the ledger several times validates each row once (R4-E-4)."""
    __slots__ = ()


def mark_usable(rows):
    """`rows` with every usable row replaced by its validated, upcast `_Usable` form and every other row kept as it is (still skipped by
    every reader, in the same place): the same rows for the fold, `usable_rows` and each reader, validated once."""
    out = []
    for x in rows:
        r, problem = usable(x)
        out.append(_Usable(r) if problem is None else x)
    return out


def usable(row):
    """Returns `(row, None)` with the row upcast to the reader's schema_version, or `(None, problem)` for a row every reader
    skips: `malformed_row`, `unknown_version` (newer than this reader) or `no_upcaster`."""
    if type(row) is _Usable:
        return row, None
    problem = row_problem(row)
    if problem:
        return None, problem
    return S.upcast(dict(row))


def usable_rows(rows):
    """The one row filter of every reader of raw ledger rows (the fold, `c2_state`, the gap drain, the once-only check
    and the funnel): malformed rows and rows of a newer or un-upcastable version are skipped, the others are upcast. The
    fold records what it skips as `problems`; the other readers skip silently, so all of them see the same rows."""
    return [r for r in (usable(x)[0] for x in rows) if r is not None]


def _finding_ok(f):
    """Is `f` a finding the severity can be computed from: an object whose `scope`, `impact` and `cost` are each a value of the enum of
    that field (the order of the enum decides the severity)? Any other value never reaches `S.severity`, which indexes the enums."""
    if not f or not isinstance(f, dict):
        return False
    enums = S.schema()["enums"]
    return all(isinstance(f.get(k), str) and f[k] in enums["finding_" + k] for k in ("scope", "impact", "cost"))


def _ds(v):
    """`downstream` data value to claim value: the string `none` and null both mean no downstream agent."""
    return None if v in (None, "none") else v


@dataclass
class Claim:
    claim_id: str
    owner: str
    critical: bool
    irrev: bool
    downstream: str = None
    sev_floor: int = 1
    sev: int = 1
    state: str = "REGISTERED"
    cause: str = ""
    round: int = 0
    seats: dict = field(default_factory=dict)       # (round, seat) -> verdict
    findings: dict = field(default_factory=dict)    # (round, seat) -> finding dict
    reasons: dict = field(default_factory=dict)     # (round, seat) -> reviewer reason text
    opened: dict = field(default_factory=dict)      # round -> time of opening
    charge_due: bool = False            # round 2 opened by the fold: its C4 charge and T4 restart wait for the first reviewer launch
    launched: set = field(default_factory=set)
    last_ts: float = 0
    closed_from_ts: float = 0           # `last_ts` as it stood when an author's `corrected` disposition closed the claim: a restated ref is checked against it (R1-ca3-5)
    declared_at: float = 0              # the time of the `declared` row (never moves; `last_ts` does): `registered_by_main(..., since=)` reads it
    lineage_len: int = 0
    quorate: bool = False
    predecessor: str = None             # the false PASS this claim corrects (declared.supersedes)
    succeeds: str = None                # the decided fix-full or fix-staged claim this claim is the fix of (declared.succeeds, R1-rework-12)
    successor: str = None               # the claim that succeeded this one (this one is then CORRECTED, cause `superseded`)
    preds: list = field(default_factory=list)   # every decided claim this claim closed (DR-B, issue 33 change 4b): `succeeds` is the first
    rev_exhausted: bool = False
    label: str = None
    text: str = ""
    evidence: list = field(default_factory=list)
    revision: int = 1
    amends: int = 0
    opened_ever: bool = False
    history: list = field(default_factory=list)     # frozen entries (dicts) of earlier revisions, never edited
    reason: str = ""                                # amendment reason of the current revision
    pass_rev: int = None
    pass_confirmers: list = field(default_factory=list)
    pass_at: float = None
    pass_superseded_by: str = None
    ext_ref: str = None
    claim_kind: str = "other"
    declared_crit: bool = False          # the author's own flag; derived criticality is sticky but not "declared"
    round_void: bool = False             # the open round was voided by the amend cap: later verdicts are audit-only
    launchers: dict = field(default_factory=dict)   # round -> launcher strings of reviewer_launched rows
    evidence_hash: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)
    amend_info: dict = None              # {reason, addresses, changed_fields} of the current revision (from rev 2)
    decl: dict = field(default_factory=dict)        # DECLARED values {claim_kind, critical, irrev, downstream}: what the
    #                                                 author last submitted (flags raise-only); the entry guard compares
    #                                                 these, never the derived `critical` or the inherited downstream
    votes: dict = field(default_factory=dict)       # round -> vote launches (reviewer_launched with vote true)
    decided: str = ""                                # S5: the option of the accepted main decision ("" none; cleared at `fix-unregistered`, at an amendment)
    decided_seq: int = 0                             # The 1-based number of the claim-decisions turn (distinct decision row times) that recorded `decided`; 0 none; read only while `decided` is set
    dtype: str = None                                # the downstream type of a hold-step decision
    mhold: dict = None                               # the main-decision HOLD {blocks, opened} (None: none open)
    mhold_done: bool = False                         # the main-decision episode is over (decided, expired or idle): no second notice
    step: dict = field(default_factory=dict)         # dispatch-step HOLDs: type -> {opened, blocks, state open|released|dropped, cause, at}
    rej: int = 0                                     # counted blocks spent on rejections that met no main hold (budget C3)
    rec_seen: set = field(default_factory=set)       # rec_hash of the records already judged for this claim (idempotent re-read)
    t1_end: float = None                             # when T1 ended an open main hold (evidence row `discuss` t1)
    charged: int = 0                                 # C4 open audit debt rounds this claim charged to its audit_owner
    charged_rev: int = 0                             # C4 rounds charged in the current revision (reset on amend)
    task: str = None                                 # declared task name (None if key absent on old rows, "" if taskless)
    audit_owner: str = ""                            # key owner charged for C4 debt (authoring owner, or <session>:main on hand-off/inherit)
    contain: bool = False                            # containment marker on blocking REFUTED claims
    carried: dict = field(default_factory=dict)      # (audit_owner, task) -> count carried from superseded predecessor(s)
    pinned: bool = False                             # stale-evidence pin: pass_pinned row sets True
    refute_ref: int = None                           # row seq (closing row's index) of the row that closed the claim REFUTED
    unjudged_refunded: bool = False                  # legacy field kept for compatibility
    covers_inherited: bool = False                   # True when covers_wp was inherited from a predecessor via _succeed


class Fold:
    def __init__(self):
        self.claims = {}
        self.debt = {}           # (audit_owner, task) -> open audit debt rounds
        self.lifetime = {}       # (owner, task) -> C9 lifetime charged rounds (never released)
        self.audit = []          # (seq, kind, claim_id) for rows without a state effect
        self.problems = []       # strings `<problem>:seq<n>` (one per bad row; hooks spool them as hook_gap rows)
        self.ext_seen = set()    # ext_ref targets that already have a successor in this ledger
        self.holds = {}          # owner -> author hold {opened, stops, blocks, live, row} (S3; `hold_state`, `owner_hold_live`)
        self.dturns = []         # The distinct row times of the accepted decision rows, in order (a claim-decisions turn is one time; `decided_seq` is an index here)
        self.norec = 0           # S5: counted blocks spent on rejections that name no claim and met no main hold (budget C3)
        self.needs_main = {}     # author owner -> {names, blocks}: the claims a `needs-main` hand-off asks main to register (S5 section `register`, budget C3)
        self.now = 0.0

    @property
    def rounds_by_owner(self):
        """Read-only owner-level view of open audit debt summed across tasks."""
        out = {}
        for (owner, _task), v in self.debt.items():
            out[owner] = out.get(owner, 0) + v
        return out

    @staticmethod
    def _debt_key(c):
        return (c.audit_owner, c.task or "")

    @staticmethod
    def _lifetime_key(c):
        return (c.owner, c.task or "")

    def at_cap(self, c, delta=None):
        """True when opening a round for claim `c` would meet or exceed C4 open audit debt on `(c.audit_owner, task)`."""
        k = self._debt_key(c)
        d = 0 if delta is None else delta.get(k, 0)
        return self.debt.get(k, 0) + d - c.carried.get(k, 0) >= _c("C4_rounds_per_owner")

    # ---- helpers ------------------------------------------------------------
    def blocking(self, c):
        if c.state in CLOSED:
            return False
        return (c.critical or c.irrev or c.sev_floor == 3
                or (c.sev == 3 and c.state in BLOCK_STATES_S3))

    @staticmethod
    def decision_open(c):
        """Can a main decision still be taken for claim `c`? A decidable state and not already decided (a decided claim in AWAITING_MAIN waits
        for its fix: a second decision is refused, `_decision`). The one reading the fold, the S4 deny text and the S5 step-hold line share."""
        return c.state in DECIDABLE and not (c.decided and c.state == "AWAITING_MAIN")

    def hold_fix_open(self, c, chosen, succ_id):
        """A claim main decided `hold-step`, `fix-full` or `fix-staged` (AWAITING_MAIN) may still be
        decided `fix-full` or `fix-staged` when the decision names a PASS successor that `successor_ok` accepts (the fix exists and is verified). Total."""
        s = self.claims.get(succ_id) if isinstance(succ_id, str) else None
        return (c.decided in ("hold-step", "fix-full", "fix-staged") and c.state == "AWAITING_MAIN" and chosen in FIX_DECISIONS and s is not None
                and s.state == "PASS" and self.successor_ok(c, succ_id, chosen))

    @staticmethod
    def never_audited(c):
        """No vote seat was ever launched for claim `c` in any round, no quorum was ever reached and no seat holds an answer (only the T2
        `NOSEAT` fill): no reviewer ever judged it."""
        return not any(c.votes.values()) and not c.quorate and all(v == "NOSEAT" for v in c.seats.values())

    @staticmethod
    def never_judged(c, current=False):
        """True when no real verdict (any seat value other than the T2 `NOSEAT` fill) ever existed for claim `c` (current revision only
        when `current=True`, ignoring `history`)."""
        if any(v != "NOSEAT" for v in c.seats.values()):
            return False
        if current:
            return True
        for h in c.history:
            if isinstance(h, dict):
                if any(v != "NOSEAT" for v in (h.get("verdicts") or ())):
                    return False
                for rnd in (h.get("rounds") or ()):
                    if isinstance(rnd, dict) and any(
                            s.get("verdict") != "NOSEAT" for s in (rnd.get("seats") or ()) if isinstance(s, dict)):
                        return False
        return True

    def link_len(self, pred):
        """Resulting `lineage_len` of a successor linking `pred` (0 extra when `pred` was never judged)."""
        return pred.lineage_len + (0 if self.never_judged(pred) else 1)

    def lineage_room(self, c):
        """True when `c` has room under `C5_lineage_cap` to be succeeded or superseded."""
        return self.link_len(c) <= _c("C5_lineage_cap")

    @staticmethod
    def holds(c):
        """True when claim `c`'s downstream target holds dispatches (`S.holds_dispatch`)."""
        return isinstance(c.downstream, str) and S.holds_dispatch(c.downstream)

    def blocks_target(self, c):
        """True while `c` is blocking, has a held downstream target, has reached neither C7 (`rev_exhausted`) nor C5 (`not lineage_room`),
        and its step hold has not ended (`dropped` or `released`)."""
        return (self.blocking(c) and Fold.holds(c) and not c.rev_exhausted
                and self.lineage_room(c)
                and self.step_effective(c, c.downstream) not in ("dropped", "released"))

    @classmethod
    def reaudit_open(cls, c, fold=None):
        """Does decision `re-audit` apply to claim `c` (RC-S2, BD-10)? A claim that rests (AWAITING_MAIN or ORPHANED; a ceiling orphan
        only once its owner has room under the round cap again, 2A) and was never audited; a decided fix-full or fix-staged counts too, because its fix has no executable path while a by-id
        dispatch is refused in AWAITING_MAIN (BD-10). The one predicate the fold, the main Stop and the notice share."""
        room = fold is not None and not fold.at_cap(c, {})
        return (c.state in ("AWAITING_MAIN", "ORPHANED") and (c.cause != "ceiling" or room) and cls.never_audited(c)
                and c.decided in ("", "fix-full", "fix-staged"))

    def decision_options(self, c):
        """The decision options `_decision` accepts for claim `c` now, in schema order (the main notice, the step-hold line and
        `claim_funnel.py status` print them): fix-full and fix-staged while a decision is open and `lineage_room` holds, contain
        and defer unless the claim blocks its downstream target and its C7 amend cap is not reached (`rev_exhausted`), refute
        while a decision is open on a judged current revision that does not block its target, hold-step for a claim with a
        held downstream type, re-audit by `reaudit_open`."""
        out = []
        if self.decision_open(c):
            if self.lineage_room(c):
                out += ["fix-full", "fix-staged"]
            targeted = self.blocks_target(c)
            if not targeted:
                out += ["contain", "defer"]
            if not self.never_judged(c, current=True) and not targeted:
                out.append("refute")
            if Fold.holds(c):
                out.append("hold-step")
        if self.reaudit_open(c, self):
            out.append("re-audit")
        order = S.schema()["enums"]["decision_option"]
        return sorted(out, key=lambda o: order.index(o) if o in order else len(order))

    @staticmethod
    def step_effective(c, typ):
        """The EFFECTIVE state of the dispatch-step HOLD of claim `c` for downstream type `typ` (S4, DR-S4-6): `none` (no HOLD was ever
        opened), `open`, `released` or `dropped`; a HOLD of a claim that is closed is `released` whatever its raw state (a closing
        claim ends STEP-DROPPED too, plan 4.1; the raw state of a dropped HOLD stays `dropped` after the close). Total."""
        h = c.step.get(typ) if isinstance(typ, str) else None
        if h is None:
            return "none"
        return "released" if c.state in CLOSED else h["state"]

    def step_hold(self, claim_id, typ):
        """A copy of the raw HOLD record `{opened, blocks, state, cause, at}` of (claim, type), or None. Total."""
        c = self.claims.get(claim_id) if isinstance(claim_id, str) else None
        h = c.step.get(typ) if c is not None and isinstance(typ, str) else None
        return dict(h) if h is not None else None

    def successor_ok(self, pred, succ_id, chosen):
        """May the decision `chosen` of claim `pred` name the claim `succ_id` as its fix (C round 2d: a fix registered before the decision)?
        `chosen` is `fix-full` or `fix-staged`; `succ_id` names another claim of this ledger, registered after `pred`, that succeeds no claim and
        corrects no PASS (no `supersedes` or `ext_ref`), with the same downstream agent as `pred`, and is either still in audit (REGISTERED or
        PENDING) and owned by main or by `pred`'s owner (`_may_supersede`), or already PASS and not superseded (the audit ended before the
        decision; the decision is main's, so no owner limit). One successor per claim: a claim that already succeeds one is no successor, and
        a closed `pred` is not decidable. The main Stop refuses any other (`successor_invalid`); the fold re-checks its own row. Evidence is
        compared only for a successor that already succeeds another claim (the DR-B overlap below): a fresh successor passes on downstream,
        order and state alone, so a fix claim need not repeat the failed claim's evidence (the
        first-predecessor overlap check was not added because it changes the fold, the reference model and `MODEL_REV` together). Total."""
        s = self.claims.get(succ_id) if isinstance(succ_id, str) else None
        if chosen not in FIX_DECISIONS or pred.state in CLOSED or not self.lineage_room(pred) or s is None or s is pred:
            return False
        order = list(self.claims)
        if order.index(s.claim_id) < order.index(pred.claim_id):
            return False
        if not (s.predecessor is None and not s.ext_ref and s.downstream == pred.downstream and pred.successor is None):
            return False
        if s.succeeds is not None:              # DR-B (issue 33 change 4b): one-to-many, each predecessor checked on its own
            if (pred.claim_id in s.preds or len(s.preds) >= PREDS_MAX
                    or not (_ev(s) & _ev(pred) or not (s.evidence or pred.evidence))):
                return False
        if s.state == "PASS":
            return s.pass_superseded_by is None
        return s.state in ("REGISTERED", "PENDING") and _may_supersede(s.owner, pred)

    def _succeed(self, pred, c):
        """Claim `c` is the fix of the decided claim `pred`: `c` keeps the blocking class of `pred`, `pred`'s open debt moves
        to `c.carried` (debt stays on `pred`'s key until `c`'s round 1 opens, or is released immediately when `c` is already
        PASS or PENDING), `c.audit_owner` inherits `<session>:main` if any predecessor's is main, and `pred` closes CORRECTED(superseded)."""
        if c.state != "PASS":                        # a closed PASS successor keeps its class: the dossier export reads it
            c.critical, c.irrev = c.critical or pred.critical, c.irrev or pred.irrev
            c.sev_floor = max(c.sev_floor, pred.sev_floor, pred.sev)
        c.lineage_len = max(c.lineage_len, self.link_len(pred))
        if c.succeeds is None:
            c.succeeds = pred.claim_id
        c.preds.append(pred.claim_id)
        pred.successor = c.claim_id
        if "covers_wp" in pred.decl:
            if "covers_wp" not in c.decl:
                c.decl["covers_wp"] = pred.decl["covers_wp"]
                c.covers_inherited = True
            elif c.covers_inherited:
                add = S.covers_tokens(pred.decl["covers_wp"])
                if add:
                    cur = S.covers_tokens(c.decl.get("covers_wp")) or []
                    c.decl["covers_wp"] = ",".join(dict.fromkeys(cur + add))

        k_pred = self._debt_key(pred)
        if pred.charged > 0:
            c.carried[k_pred] = c.carried.get(k_pred, 0) + pred.charged
            pred.charged = 0
            pred.charged_rev = 0
        for ck, amt in pred.carried.items():
            if amt > 0:
                c.carried[ck] = c.carried.get(ck, 0) + amt
        pred.carried.clear()

        if _is_main_owner(pred.audit_owner) and not _is_main_owner(c.audit_owner):
            new_ao = _main_owner(pred.audit_owner)
            old_k = self._debt_key(c)
            c.audit_owner = new_ao
            new_k = self._debt_key(c)
            if c.charged > 0 and old_k != new_k:
                self.debt[old_k] = max(0, self.debt.get(old_k, 0) - c.charged)
                self.debt[new_k] = self.debt.get(new_k, 0) + c.charged

        self._set(pred, "CORRECTED", "superseded")
        if c.state in ("PASS", "PENDING") or c.state in CLOSED:
            self._release_carried(c)

    def _release_carried(self, c):
        for ck, amt in list(c.carried.items()):
            if amt > 0:
                self.debt[ck] = max(0, self.debt.get(ck, 0) - amt)
        c.carried.clear()

    def _move_carried_to(self, c, target_ao):
        if not c.carried:
            return
        k_target = (target_ao, c.task or "")
        moved = 0
        for ck, amt in list(c.carried.items()):
            if amt > 0:
                if ck != k_target:
                    self.debt[ck] = max(0, self.debt.get(ck, 0) - amt)
                    self.debt[k_target] = self.debt.get(k_target, 0) + amt
                moved += amt
        c.carried = {k_target: moved} if moved > 0 else {}

    def _orphan_carried(self, c):
        self._move_carried_to(c, _main_owner(c.owner))

    def _handoff_claim(self, c):
        main_ao = _main_owner(c.audit_owner or c.owner)
        old_k = self._debt_key(c)
        if c.audit_owner != main_ao:
            c.audit_owner = main_ao
            new_k = self._debt_key(c)
            if c.charged > 0 and old_k != new_k:
                self.debt[old_k] = max(0, self.debt.get(old_k, 0) - c.charged)
                self.debt[new_k] = self.debt.get(new_k, 0) + c.charged
        self._move_carried_to(c, main_ao)

    def _release(self, c, cause):
        """Release open audit debt of `c` (clamped at 0). A never-audited hand-off releases only `charged_rev`;
        entering CLOSED releases all `charged` and `carried`."""
        k = self._debt_key(c)
        if cause == "never-audited" and c.state not in CLOSED:
            amt = min(c.charged, c.charged_rev)
            if amt > 0:
                self.debt[k] = max(0, self.debt.get(k, 0) - amt)
                c.charged -= amt
            c.charged_rev = 0
            return
        if c.charged > 0:
            self.debt[k] = max(0, self.debt.get(k, 0) - c.charged)
            c.charged = 0
            c.charged_rev = 0
        self._release_carried(c)

    def _set(self, c, state, cause="", ts=None):
        prev = c.state
        c.state, c.cause = state, cause
        c.last_ts = self.now if ts is None else ts
        if state in CLOSED:
            if prev not in CLOSED:
                self._release(c, cause)
            for h in c.step.values():
                if h["state"] == "open":
                    h.update(state="released", cause="closed", at=c.last_ts)       # a closing claim releases its step HOLDs (R38)
                elif h["state"] == "dropped" and h.get("closed_at") is None:
                    h["closed_at"] = c.last_ts        # a STEP-DROPPED HOLD ends with the close too (plan row C06): state and cause stay, the close is dated
        if state == "PASS":
            c.pass_rev, c.pass_at = c.revision, c.last_ts
            c.pass_confirmers = [{"seat": s, "reason": c.reasons.get((r, s), "")}
                                 for (r, s), v in sorted(c.seats.items()) if r == c.round and v == "CONFIRM"]

    # ---- lazy expiry --------------------------------------------------------
    def expire(self, ts):
        """Lazy transitions up to `ts`, in the ORDER OF THEIR DEADLINES (ties by claim creation order), not claim by claim:
        a T2 round-2 opening is charged to the owner's C4 ceiling, so which claim meets the ceiling must not depend on
        creation order or on an unrelated audit-only row that moved the clock (R21-B-4, replay determinism)."""
        ts = max(ts, self.now)
        while True:
            best = None
            for c in self.claims.values():
                if c.state in _NEVER_DUE:
                    continue                        # exact skip: `_due` is None for these states (the scan ran per row over every claim: quadratic under the ledger lock)
                due = self._due(c)
                if due is not None and due <= ts and (best is None or due < best[0]):
                    best = (due, c)
            if best is None:
                break
            self._expire_step(best[1], best[0])
        for c in self.claims.values():              # T3 of the dispatch-step HOLDs (after the claims' own moves, as the model)
            if c.state in CLOSED:
                continue                            # exact skip: the step test below needs `c.state not in CLOSED`
            for h in c.step.values():
                if h["state"] == "open" and h["opened"] + _c("T3_hold_step_s") <= ts and c.state not in CLOSED:
                    self._step_end(c, h, "t3", h["opened"] + _c("T3_hold_step_s"))
        self.now = ts

    @staticmethod
    def _step_end(c, h, cause, at):
        """A step HOLD ends by T3 or C3: an irreversible claim's step is STEP-DROPPED (a standing deny), another one is released."""
        h.update(state="dropped" if c.irrev else "released", cause=cause, at=at)

    def _due(self, c):
        """Deadline of the next lazy transition of a claim, or None: the T2 end of its open round (always before T1, which
        restarts at the round opening), else the T1 idle deadline of a claim that is neither closed nor resting (skipped for
        FAIL/UNRESOLVED while the owner's author hold is live)."""
        if c.state == "PENDING" and c.round in c.opened:
            return c.opened[c.round] + _c("T2_round_s")
        if c.state not in CLOSED and c.state != "ORPHANED":
            if c.state in ("FAIL", "UNRESOLVED") and self.owner_hold_live(c.owner):
                return None
            return c.last_ts + _c("T1_idle_s")
        return None

    def _expire_step(self, c, due):
        self.now = due                                 # back-dated: derived rows carry `at` = the deadline
        if c.state == "PENDING" and c.round in c.opened:
            for i in range(len(self._round_seats(c)), _c("seat_cap")):
                c.seats[(c.round, f"__noseat{i}")] = "NOSEAT"      # T2 passed: missing seats are no_seat
            self._eval(c)
        else:
            self._idle_exit(c, due)

    def _idle_exit(self, c, t):
        s = c.state
        if s == "REGISTERED":
            self._set(c, "ORPHANED", "never-dispatched", t)
            self._orphan_carried(c)
        elif s == "PENDING":
            # Unreachable while T2 < T1 (a PENDING claim leaves by T2 first; the schema test pins T2 < T1 and the model
            # asserts it); kept only so the fold stays total, and it lands in the same state as the idle claim it is.
            self._set(c, "ORPHANED", "no-decision", t)
            self._orphan_carried(c)
        elif s == "UNRESOLVED":
            if self.owner_hold_live(c.owner):
                return
            self._set(c, "AWAITING_MAIN", "handed-timer", t)
            self._handoff_claim(c)
        elif s == "FAIL":
            if self.owner_hold_live(c.owner):
                return
            if c.sev == 1 and not self.blocking(c):
                self._set(c, "DEFERRED", "hook-rule", t)
            else:
                self._set(c, "AWAITING_MAIN", "handed-timer", t)
                self._handoff_claim(c)
        elif s == "AWAITING_MAIN":
            self._set(c, "ORPHANED", "fix-unregistered" if c.decided else "no-decision", t)
            self._orphan_carried(c)
            if c.mhold is not None:
                c.t1_end = t
            c.mhold, c.mhold_done = None, True
            c.decided = ""                                 # a new decision is accepted again (the exit)
            c.rej, c.rec_seen = 0, set()                   # a new episode: the same record may be sent again

    # ---- rounds -------------------------------------------------------------
    def open_round(self, c, r, ts=None, charge=True):
        """Open round `r`. A fold-derived round 2 (`charge=False`) is charged to C4, and restarts T4, only when its first reviewer
        is launched (`_charge_round`): an empty round 2 that no dispatcher call follows costs the owner nothing (CAND-02).
        Refuses without orphaning when `charge` is True and `at_cap(c, {})` holds."""
        if r in c.opened:
            return True                         # idempotent on (claim, round)
        if charge and self.at_cap(c, {}):
            return False
        if charge:
            self._charge_round(c)
            if c.carried:
                self._release_carried(c)
        else:
            c.charge_due = True
        c.round = r
        c.opened_ever = True
        c.opened[r] = self.now if ts is None else ts
        self._set(c, "PENDING", "" if r == 1 else "round2")
        return True

    def _charge_round(self, c):
        k = self._debt_key(c)
        self.debt[k] = self.debt.get(k, 0) + 1
        c.charged += 1
        c.charged_rev += 1
        lk = self._lifetime_key(c)
        self.lifetime[lk] = self.lifetime.get(lk, 0) + 1
        h = self.holds.get(c.owner)
        if h is not None:
            h["opened"] = self.now              # T4 restarts at every round opening (round 2 included)

    def _round_seats(self, c):
        return {s: v for (r, s), v in c.seats.items() if r == c.round}

    def _quorum(self, c):
        seats = self._round_seats(c)
        conf = sum(1 for v in seats.values() if v == "CONFIRM")
        ref = sum(1 for v in seats.values() if v == "REFUTE")
        q = _c("quorum")
        return ("PASS" if conf >= q else "FAIL" if ref >= q else None), len(seats)

    def launch_cap(self, c):
        """How many vote seats may be launched for `c` in its open round right now. Policy `seat_policy` in the schema:
        `always3` launches `seat_cap` seats as before; `adaptive` (the default) launches `quorum` seats and the rest of `seat_cap` only when
        the claim is critical or irreversible (`blocking` floors included) or when the answered seats reached no quorum (a disagreement).
        Quorum, verdict rule and the round-complete rule (`_eval`) are unchanged: two agreeing seats close the round."""
        cap = _c("seat_cap")
        if S.schema().get("seat_policy", "adaptive") != "adaptive":
            return cap
        if c.critical or c.irrev or c.sev_floor == 3:
            return cap
        q = _c("quorum")
        answered = sum(1 for v in self._round_seats(c).values() if v != "NOSEAT")
        if answered >= q and self._quorum(c)[0] is None:
            return cap
        return min(q, cap)

    def _fail_severity(self, c):
        fs = [f for (r, s), f in c.findings.items() if r == c.round and c.seats.get((r, s)) != "CONFIRM"]
        return max(S.severity(fs, c.critical, c.irrev), c.sev_floor)

    def _eval(self, c):
        q, n = self._quorum(c)
        if q:
            c.quorate = True
        if q == "PASS":
            self._set(c, "PASS", "quorum")
        elif q == "FAIL":
            c.sev = self._fail_severity(c)
            self._set(c, "FAIL", "quorum")
        elif n >= _c("seat_cap"):
            if c.round == 1:
                self.open_round(c, 2, charge=False)
            else:
                self._set(c, "UNRESOLVED")

    def _recompute_late(self, c):
        if c.state in CLOSED:
            return
        q, _ = self._quorum(c)
        if q:
            c.quorate = True
        if q == "PASS":
            self._set(c, "PASS", "late-quorum")
        elif q == "FAIL":
            c.sev = self._fail_severity(c)
            self._set(c, "FAIL", "late-quorum")

    # ---- rows ---------------------------------------------------------------
    def apply(self, row):
        """Never raises: a malformed row is recorded in `problems` and skipped (fail open for that row)."""
        seq = row.get("seq", "?") if isinstance(row, dict) else "?"
        try:
            row, problem = usable(row)
            if row is None:
                self.problems.append(f"{problem}:seq{seq}")
                return
            self._apply(row)
        except Exception as e:                                   # fail open: the hooks must never crash on a ledger row
            self.problems.append(f"apply_error:seq{seq}:{e.__class__.__name__}")

    def _apply(self, row):
        self.expire(row["at"] if row.get("at") is not None else self.now)
        row.setdefault("seq", 0)
        kind, cid, d = row["kind"], row.get("claim_id"), row.get("data") or {}
        if kind == "declared":
            self._declared(row, cid, d)
        elif kind == "amended":
            self._amended(row, cid, d)
        elif kind == "dispatched":
            c = self.claims.get(cid)
            if c and c.state == "REGISTERED" and d.get("round", 1) == 1:
                if not self.open_round(c, 1, self.now):
                    self.audit.append((row["seq"], kind, cid))
            else:
                self.audit.append((row["seq"], kind, cid))      # round 2 is fold-derived: a stray row is evidence only
        elif kind == "ceiling":
            c = self.claims.get(cid)
            if c and c.state == "REGISTERED":
                self._set(c, "ORPHANED", "ceiling")
                self._orphan_carried(c)
            else:
                self.audit.append((row["seq"], kind, cid))
        elif kind == "reviewer_launched":
            c = self.claims.get(cid)
            if c and c.state == "PENDING" and d.get("revision") in (None, c.revision):
                rnd = d.get("round", c.round)
                if d.get("vote") is True and c.charge_due and rnd == c.round and self.at_cap(c, {}):
                    self.audit.append((row["seq"], kind, cid))
                    return
                launcher = d.get("launcher")                  # a forged row may carry a list or object here (R2-B-2): only a string is a name
                c.launchers.setdefault(rnd, []).append(launcher if isinstance(launcher, str) and launcher else "unknown")
                if d.get("vote") is True:        # a vote launch counts toward the seat cap (DR-R10-1b); others are audit-only
                    if c.charge_due and rnd == c.round:          # the first vote launch of a fold-opened round 2 pays its C4 charge
                        c.charge_due = False
                        self._charge_round(c)
                    c.votes[rnd] = c.votes.get(rnd, 0) + 1
                    c.launched.add(rnd)          # audit-only: never restarts T1
            self.audit.append((row["seq"], kind, cid))
        elif kind == "verdict":
            self._verdict(row, cid, d)
        elif kind == "withdrawn":
            self._withdrawn(row, cid, d)
        elif kind == "pass_pinned":
            c = self.claims.get(cid)
            if c is not None and c.state == "PASS" and not c.pinned:
                c.pinned = True
            else:
                self.audit.append((row["seq"], kind, cid))
        elif kind == "rev_exhausted":
            c = self.claims.get(cid)
            if c is not None and c.state not in CLOSED and not c.rev_exhausted:
                c.rev_exhausted = True                    # amend cap C7 reached (the amend itself was refused)
                if c.state == "PENDING":
                    c.round_void = True                   # the open round is voided: no late quorum can follow
                if c.state != "AWAITING_MAIN":
                    self._set(c, "AWAITING_MAIN", "revision-cap")
                self._handoff_claim(c)
            else:
                self.audit.append((row["seq"], kind, cid))
        elif kind in AUTHOR_ROWS:
            if not getattr(self, AUTHOR_ROWS[kind])(row, d):
                self.audit.append((row["seq"], kind, cid))
        elif kind in MAIN_ROWS:
            if not getattr(self, MAIN_ROWS[kind])(row, d):
                self.audit.append((row["seq"], kind, cid))
        else:
            self.audit.append((row["seq"], kind, cid))

    def _withdrawn(self, row, cid, d):
        """Author withdraws a REGISTERED or PENDING claim that was never judged and carries no predecessor debt."""
        c = self.claims.get(cid)
        if (c is None or c.state not in ("REGISTERED", "PENDING") or row.get("owner") != c.owner
                or not self.never_judged(c) or any(amt > 0 for amt in c.carried.values())):
            self.audit.append((row["seq"], "withdrawn", cid))
            return
        if c.state == "PENDING":
            c.round_void = True
            c.charge_due = False
        self._set(c, "CORRECTED", "withdrawn")

    # ---- author hold (S3) -------------------------------------------------------
    def _hold_of(self, row):
        """The LIVE hold of the owner a hold row names, else None (a row of an ended hold, or of an owner that has none, is
        evidence only)."""
        owner = row.get("owner")
        h = self.holds.get(owner) if isinstance(owner, str) else None
        return h if h is not None and h["live"] else None

    def _hold_opened(self, row, d):
        owner = row.get("owner")
        h = self.holds.get(owner) if isinstance(owner, str) else None
        if h is None and isinstance(owner, str) and owner and owner.rsplit(":", 1)[-1] != "main":
            # an author that stops with no claim at all (G14, G43; UD-1: a claim is mandatory): the hold opens with its opening row
            self.holds[owner] = {"opened": self.now, "stops": 0, "blocks": 0, "live": True, "row": True}
            return True
        if h is None or h["row"]:
            return False
        h["row"] = True
        return True

    def _hold_block(self, row, d):
        h = self._hold_of(row)
        if h is None:
            return False
        if d.get("kind") in (FREE_BLOCK, "author-background-live") and not d.get("idle"):
            return False                                  # a free block (an open round that has a seat) counts toward neither `blocks` nor `stops`: T4 bounds it
        h["stops"] += 1                                   # every other block counts toward the safety ceiling (`C8_author_hold_ceiling`)
        h["blocks"] += 1
        return True

    def _hold_release(self, row, owner):
        """The hand-off of `Model.author_stop`: the hold ends, REGISTERED claims of the owner are orphaned, a PENDING claim that never
        had a vote seat is ORPHANED(never-audited) and releases only `charged_rev`, UNRESOLVED, grade 2 or 3 (or blocking) FAIL
        and PENDING claims of a round with no vote seat go to AWAITING_MAIN; open debt of handed claims moves to `<session>:main`."""
        self.holds[owner]["live"] = False
        for c in list(self.claims.values()):
            if c.owner != owner or c.state in CLOSED:
                continue
            if c.state == "REGISTERED":
                self._set(c, "ORPHANED", "never-dispatched")
                self._handoff_claim(c)
            elif c.state == "PENDING" and self.never_audited(c):
                self._release(c, "never-audited")
                self._set(c, "ORPHANED", "never-audited")
                self._handoff_claim(c)
            elif (c.state == "UNRESOLVED" or (c.state == "FAIL" and (c.sev > 1 or self.blocking(c)))
                  or (c.state == "PENDING" and not c.votes.get(c.round))):       # DEF-R4-1: an idle round (no vote seat) has nobody to wait for
                self._set(c, "AWAITING_MAIN", "handed")
                self._handoff_claim(c)
            elif c.state == "PENDING":
                self._handoff_claim(c)

    def _handed(self, row, d):
        if d.get("cause") == "main-stop":
            return self._handed_main(row)
        if self._hold_of(row) is None or d.get("cause") not in HAND_CAUSES:
            return False                                  # `timer` is the evidence row of a T1 hand-off the fold derived itself
        if d.get("cause") == "needs-main":
            # R1-rework-1: the names main must register; a later hand-off of the same owner (a resumed author) replaces them with a fresh budget
            names = [n for n in S.as_list(d.get("names")) if isinstance(n, str) and n.strip()]
            self.needs_main[row["owner"]] = {"names": list(dict.fromkeys(names)), "blocks": 0}
        self._hold_release(row, row["owner"])
        return True

    # ---- main thread (S5) ---------------------------------------------------------
    def _claim_of(self, row):
        cid = row.get("claim_id")
        c = self.claims.get(cid) if isinstance(cid, str) else None
        return c if c is not None and c.state not in CLOSED else None

    def _any_claim(self, row):
        """The claim a row names, closed or not: the rejection records and budgets of a claim live on after its close (the model
        keeps `rec_seen` and `rej` of a closed claim, so a record sent again for it ends in the budget instead of looping)."""
        cid = row.get("claim_id")
        return self.claims.get(cid) if isinstance(cid, str) else None

    def _handed_main(self, row):
        """The main hand-off of `Model.main_stop`: FAIL of grade 2 or 3 (or blocking) and UNRESOLVED go to AWAITING_MAIN when the owner's
        author hold is not live (a main-owned claim never has one)."""
        c = self._claim_of(row)
        if c is None or self.owner_hold_live(c.owner):
            return False
        if (c.state == "FAIL" and (c.sev > 1 or self.blocking(c))) or c.state == "UNRESOLVED":
            self._set(c, "AWAITING_MAIN", "handed-main")
            self._handoff_claim(c)
            return True
        return False

    def _closed_hook_rule(self, row, d):
        c = self._claim_of(row)
        if c is None or self.owner_hold_live(c.owner) or c.state != "FAIL" or c.sev != 1 or self.blocking(c):
            return False
        self._set(c, "DEFERRED", "hook-rule")
        return True

    def _hold_opened_main(self, row, d):
        c = self._claim_of(row)
        if (c is None or c.mhold is not None or c.mhold_done or c.decided or c.state not in ("AWAITING_MAIN", "ORPHANED")
                or (c.state == "ORPHANED" and not self.blocking(c))):
            return False
        c.mhold = {"blocks": 0, "opened": self.now}
        c.t1_end = None
        return True

    def _main_block(self, row, d):
        """One counted S5 block. Target `main`: a block of the main-decision HOLD; target `reject`: a block spent on a rejection that
        met no hold (the claim's budget `rej`, or the session's `norec` for a row with no claim); any other target is a dispatch-step
        HOLD of that downstream type. It never moves `last_ts` (T1 is not restarted by a block)."""
        target = d.get("target")
        if row.get("claim_id") is None and target == "reject":
            self.norec += 1
            return True
        if target == "register":                         # R1-rework-1: a block of the `register` section, counted on the hand-off it names
            e = self.needs_main.get(d.get("of")) if isinstance(d.get("of"), str) else None
            if e is None:
                return False
            e["blocks"] += 1
            return True
        c = self._any_claim(row) if target == "reject" else self._claim_of(row)
        if c is None or not isinstance(target, str):
            return False
        if target == "main":
            if c.mhold is None:
                return False
            c.mhold["blocks"] += 1
        elif target == "reject":
            c.rej += 1
        else:
            h = c.step.get(target)
            if h is None or h["state"] != "open":
                return False
            h["blocks"] += 1
        return True

    # HOOK-CHANGE-TRIAGE 2026-11-29: _claim_fold.py the fold keeps the number of the turn that recorded a decision (`decided_seq`);
    # failure was "none (new coverage)"; verdict: ADDED; evidence: claim_audit/test_claim_main_stop_decided_notice.py (option and turn);
    # action: both (new attribute; mirrored in claim_reference_model.py, MODEL_REV 38; the replay entry stop-rejected-already-decided pins the new notice text).
    def _turn(self, row):
        """The 1-based number of the claim-decisions turn of an accepted decision row. The rows of one Stop share one time, so a turn is a
        distinct row time among the accepted decision rows (`dturns`); a row without a time uses the fold clock."""
        at = row["at"] if row.get("at") is not None else self.now
        if not self.dturns or self.dturns[-1] != at:
            self.dturns.append(at)
        return len(self.dturns)

    def _decision(self, row, d):
        """An accepted main decision (`Model.decision` and `_accept`): only a decidable claim that is not already decided; the options
        are the schema's; contain or defer are refused for a claim that blocks its target and, in the blocking class, without a
        containment and a revisit; hold-step needs the claim's own downstream type. The Stop validated the record; the fold keeps the
        model's refusals so a forged row is evidence only."""
        c = self._claim_of(row)
        chosen = d.get("chosen")
        if c is not None and chosen == "re-audit":
            # RC-S2, BD-10: a resting claim that was never audited goes back to REGISTERED, so a by-id dispatch is eligible again; the C4
            # cap applies at that dispatch. A new episode: the main hold may open again if the claim rests again.
            if not self.reaudit_open(c, self):
                return False
            self._turn(row)
            if isinstance(d.get("rec_hash"), str):
                c.rec_seen.add(d["rec_hash"])
            c.round, c.opened, c.seats, c.launched, c.launchers, c.votes = 0, {}, {}, set(), {}, {}      # the seatless rounds are void: round 1 opens again
            c.charge_due, c.findings, c.reasons, c.round_void = False, {}, {}, False
            c.mhold, c.mhold_done, c.decided, c.t1_end = None, False, "", None
            self._set(c, "REGISTERED", "re-audit")
            return True
        valid_opts = set(S.schema()["enums"]["decision_option"]) | {"refute"}
        if (c is None or not isinstance(chosen, str) or chosen not in valid_opts
                or not (self.decision_open(c) or self.hold_fix_open(c, chosen, d.get("successor")))):
            return False
        if chosen in FIX_DECISIONS and not self.lineage_room(c):
            return False
        blk = self.blocking(c)
        if chosen in ("contain", "defer", "refute") and blk:
            if self.blocks_target(c):
                return False
            if not (_text(d.get("containment")) and _text(d.get("revisit"))):
                return False
        if chosen == "refute":
            if self.never_judged(c, current=True) or self.blocks_target(c):
                return False
            refute_opt = next((o for o in S.as_list(d.get("options"))
                               if isinstance(o, dict) and o.get("option") == "refute"), None)
            if refute_opt is None or not _text(refute_opt.get("reason")):
                return False
        dtype = d.get("downstream_type")
        if chosen == "hold-step" and dtype is None:
            dtype = c.downstream                     # an absent type defaults to the claim's downstream agent (I-03)
        # HOOK-CHANGE-TRIAGE claim-fold-hold-step: an earlier edit also required Fold.holds(c) here; failure was "'FAIL' != 'AWAITING_MAIN' (case pre_change_fold)"; verdict: HOOK-WRONG; evidence: claim_audit/test_claim_hold_types.py:239 (a hold-step for a non-held type is refused at write and kept at fold so old ledgers replay unchanged; the fold-side acceptance is NOT-AN-ISSUE).
        if chosen == "hold-step" and (not isinstance(dtype, str) or not dtype or dtype != c.downstream):
            return False
        if isinstance(d.get("rec_hash"), str):
            c.rec_seen.add(d["rec_hash"])
        c.mhold, c.mhold_done = None, True
        c.decided = chosen
        c.decided_seq = self._turn(row)
        if chosen in ("contain", "defer"):
            self._set(c, "DEFERRED", chosen)
        elif chosen == "refute":
            if _text(d.get("containment")):
                c.contain = True
            c.refute_ref = row["seq"]
            self._set(c, "REFUTED", chosen)
        else:
            if chosen == "hold-step":
                c.dtype = dtype
            self._set(c, "AWAITING_MAIN", "decided")
        if "successor" in d:                                   # C round 2d: the Stop judged it; re-checked, so a forged row links nothing
            if self.successor_ok(c, d.get("successor"), chosen):
                self._succeed(c, self.claims[d["successor"]])
            else:
                self.problems.append(f"successor_invalid:seq{row['seq']}")
        return True

    def _ladder_rejected(self, row, d):
        c = self._any_claim(row)
        if c is None:
            return False
        if isinstance(d.get("rec_hash"), str):
            c.rec_seen.add(d["rec_hash"])
        return True

    def _discuss(self, row, d):
        """`c3`: the main hold used its C3 blocks and the next Stop ends it (ORPHANED(no-decision)); `t1` is the evidence row of the
        idle exit that the fold derived itself."""
        c = self._claim_of(row)
        if d.get("cause") != "c3" or c is None or c.mhold is None or c.mhold["blocks"] < _c("C3_main_blocks"):
            return False
        c.mhold, c.mhold_done = None, True
        self._set(c, "ORPHANED", "no-decision")
        return True

    def _hold_opened_step(self, row, d):
        c = self._claim_of(row)
        typ = d.get("type")
        if c is None or not isinstance(typ, str) or not typ:
            return False
        if d.get("source") == "decision":
            if c.decided != "hold-step" or c.dtype != typ:
                return False
            c.step[typ] = {"opened": self.now, "blocks": 0, "state": "open", "cause": "", "at": None}      # a fresh budget (F08)
            return True
        if d.get("source") == "deny" and typ not in c.step:
            c.step[typ] = {"opened": self.now, "blocks": 0, "state": "open", "cause": "", "at": None}
            return True
        return False

    def _hold_expired(self, row, d):
        """C3 end of a dispatch-step HOLD (the Stop wrote it after the third counted block): STEP-DROPPED for an irreversible claim,
        else released. A T3 end is derived by `expire`, so its row is evidence."""
        c = self._claim_of(row)
        h = c.step.get(d.get("type")) if c is not None and isinstance(d.get("type"), str) else None
        if h is not None and h["state"] == "open" and d.get("cause") == "mode_off":
            h.update(state="released", cause="mode_off", at=self.now)     # the user switched claim audit off: released, never dropped
            return True
        if h is None or h["state"] != "open" or d.get("cause") != "c3" or h["blocks"] < _c("C3_main_blocks"):
            return False
        self._step_end(c, h, "c3", self.now)
        return True

    def _closed_disposition(self, row, d):
        if self._hold_of(row) is None:
            return False
        owner = row["owner"]
        for disp in S.as_list(d.get("dispositions")):
            c = self.claims.get(disp.get("claim_id")) if isinstance(disp, dict) and isinstance(disp.get("claim_id"), str) else None
            if c is None or c.owner != owner or c.state != "FAIL" or self.blocking(c):
                continue
            if disp.get("action") == "corrected" and c.sev == 2:
                c.closed_from_ts = c.last_ts                  # the time the claim stood at before the close (a restated ref is checked against it)
                self._set(c, "CORRECTED", "corrected")
            elif disp.get("action") == "acknowledged" and c.sev == 1:
                self._set(c, "DEFERRED", "acknowledged")
            elif disp.get("action") == "refuted" and c.sev in (1, 2) and not self.never_judged(c, current=True):
                c.refute_ref = row["seq"]
                self._set(c, "REFUTED", "refuted")
        if d.get("state") != "waiting":
            self.holds[owner]["live"] = False             # done, blocked and the H-02 stop of an author with nothing outstanding
        return True

    def hold_state(self, owner):
        """`{live, stops, blocks, opened, row}` of the author hold of `owner` (a copy), None when the owner never declared a claim
        and never had a `hold_opened_author` row (or is main): `stops` counts every `hold_block` row of the live hold (the safety
        ceiling `C8_author_hold_ceiling` reads it), `blocks` the `hold_block` rows the old C1 rule counted, `opened` is the time of its latest round opening (the
        T4 anchor, first its first `declared`), `row` whether a `hold_opened_author` row exists."""
        h = self.holds.get(owner) if isinstance(owner, str) else None
        return dict(h) if h is not None else None

    def registered_by_main(self, owner, name, since=None):
        """Did the main thread of the session of `owner` register a claim that `name` names (G14 + DR-F15)? A name matches a claim of main by
        its id, its label or its text (whitespace and case folded); the author cannot know the id main will get, so the text is the usual key.
        The session is the owner without its last `:` part (R1-ca3-4). With `since` (the author hold's opening, the release of the author's
        stop) only a claim main declared at or after `since` that the audit has not decided counts (a final state: closed, failed, unresolved or
        handed to main is work registered for something else, R1-ca3-3). With `since` None (the `register` section of the main Stop,
        R1-rework-1) any claim of main counts: main registered it, so there is nothing left to ask."""
        if not isinstance(owner, str) or not isinstance(name, str):
            return False
        session = owner.rsplit(":", 1)[0]
        want = _fold_norm(name)
        head = _fold_norm(name.split(":", 1)[0]) if ":" in name else ""      # a name `<label>: <text>` names the claim of its label
        final = CLOSED | BLOCK_STATES_S3
        for c in self.claims.values():
            if not isinstance(c.owner, str) or c.owner != f"{session}:main":
                continue
            if since is not None and (c.declared_at < since or c.state in final):
                continue
            lab = _fold_norm(c.label)
            if want and (name == c.claim_id or want == lab or want == _fold_norm(c.text) or (head and head == lab)):
                return True
        return False

    def owner_hold_live(self, owner):
        """Is the author hold of `owner` live (cross-slice note X-3)? Main-owned claims never have one."""
        h = self.holds.get(owner) if isinstance(owner, str) else None
        return bool(h is not None and h["live"])

    def _declared(self, row, cid, d):
        if not isinstance(cid, str) or not cid or cid in self.claims:      # a non-string id is a forged row (R1-T1)
            self.problems.append(f"declared_invalid:seq{row['seq']}")
            return
        ds = _ds(d.get("downstream"))
        crit = S.is_critical(d.get("critical"), d.get("claim_kind"), ds)
        raw_owner = row.get("owner")
        owner = raw_owner if isinstance(raw_owner, str) else ""
        task = d["task"] if "task" in d and isinstance(d["task"], str) else None
        c = Claim(cid, owner, crit, bool(d.get("irrev")), ds,
                  last_ts=self.now, declared_at=self.now, label=d.get("label"), text=d.get("text") or "",
                  evidence=list(S.as_list(d.get("evidence"))), ext_ref=d.get("ext_ref"),
                  claim_kind=d.get("claim_kind") or "other", declared_crit=bool(d.get("critical")),
                  evidence_hash=dict(S.as_dict(d.get("evidence_hash"))),
                  task=task, audit_owner=owner)
        c.decl = {"claim_kind": c.claim_kind, "critical": c.declared_crit, "irrev": bool(d.get("irrev")),
                  "downstream": ds}
        if "covers_wp" in d:
            c.decl["covers_wp"] = d["covers_wp"] if S.covers_tokens(d["covers_wp"]) is not None else ""
        ext, ext_ref = d.get("ext_inherit"), d.get("ext_ref")
        if "ext_ref" in d and not (isinstance(ext_ref, str) and ext_ref.strip()):
            self.problems.append(f"ext_ref_invalid:seq{row['seq']}")         # a PRESENT value that is no non-blank string
            c.ext_ref = None                                                 # (like `supersedes`): declared, nothing inherited
        elif ext_ref and isinstance(ext, dict) and d.get("reason"):
            session = str(row.get("owner") or "").rsplit(":", 1)[0]       # `<session>:<agent>`: the session is all before the last colon (R1-ca3-4)
            try:
                ll = int(ext.get("lineage_len") or 0)
                floor = int(ext.get("floor") or 1)
            except (TypeError, ValueError, OverflowError):
                ll, floor = _c("C5_lineage_cap"), 1                     # an unreadable number: refused like a repeat
            if (str(ext_ref).split(":", 1)[0] == session or ext_ref in self.ext_seen
                    or ll >= _c("C5_lineage_cap")):
                self.problems.append(f"ext_ref_invalid:seq{row['seq']}")     # forged or repeated: no inheritance
            else:
                self.ext_seen.add(ext_ref)
                c.critical, c.irrev = c.critical or bool(ext.get("critical")), c.irrev or bool(ext.get("irrev"))
                c.downstream = _ds(ext.get("downstream")) or c.downstream
                c.sev_floor = max(c.sev_floor, floor)
                c.lineage_len = ll + 1
                c.reason = d["reason"]
        sup, old = d.get("supersedes"), None
        if "supersedes" in d:                                 # PRESENT, so a falsy or non-string value is refused, not skipped
            old = self.claims.get(sup) if isinstance(sup, str) else None
            if not (isinstance(sup, str) and sup.strip()):
                self.problems.append(f"supersedes_invalid:seq{row['seq']}")     # a value the guard refuses: links nothing
            elif old is None:
                self.problems.append(f"supersedes_unknown:seq{row['seq']}")
            elif (old.state != "PASS" or old.pass_superseded_by is not None or not _may_supersede(row.get("owner"), old)
                  or not self.lineage_room(old) or not d.get("reason")):
                self.problems.append(f"supersedes_invalid:seq{row['seq']}")
                old = None
            else:
                c.critical, c.irrev = c.critical or old.critical, c.irrev or old.irrev
                c.downstream = old.downstream or c.downstream
                c.sev_floor = max(c.sev_floor, old.sev_floor, old.sev)
                c.lineage_len = self.link_len(old)
                c.predecessor = old.claim_id
                c.reason = d["reason"]
        suc, pred = d.get("succeeds"), None
        if "succeeds" in d:                                   # R1-rework-12: the gate writes it; re-checked, so a forged or stale row links nothing
            pred = self.claims.get(suc) if isinstance(suc, str) else None
            if (pred is None or pred.state in CLOSED or pred.decided not in FIX_DECISIONS
                    or not _may_supersede(row.get("owner"), pred) or not self.lineage_room(pred)
                    or "supersedes" in d or "ext_ref" in d):
                self.problems.append(f"succeeds_invalid:seq{row['seq']}")
                pred = None
        self.claims[cid] = c
        if c.owner and c.owner.rsplit(":", 1)[-1] != "main" and not (self.holds.get(c.owner) or {}).get("live"):
            # live from the first `declared`, and again from a `declared` of an owner whose hold ended (a resumed author, R4-C-2): a fresh
            # hold with its own block budget, its own opening row and its own T4 anchor
            self.holds[c.owner] = {"opened": self.now, "stops": 0, "blocks": 0, "live": True, "row": False}
        if old is not None:
            old.pass_superseded_by = cid                  # its standing for the downstream gate ends at declaration; the PASS record is untouched
        if pred is not None:
            self._succeed(pred, c)                        # closed by its fix; the fix keeps the blocking class of the claim it closes

    def _outcome(self, c, current):
        if c.state == "PASS":
            return "PASS"
        if c.quorate:
            return "FAIL"
        if c.round_void or c.state == "PENDING" and not current:
            return "VOIDED"
        if c.state == "UNRESOLVED" or (c.round == 2 and len(self._round_seats(c)) >= _c("seat_cap")):
            return "UNRESOLVED"
        return "OPEN" if current else "VOIDED"

    def _finding_map(self, c):
        """(round, seat) -> finding with its id `f<revision>.<round>.<k>` for the current revision of `c`: `k` is the arrival
        order of the seats of a round."""
        order, fid = {}, {}
        for (r, sd) in c.seats:
            if c.seats[(r, sd)] != "NOSEAT":
                order[(r, sd)] = sum(1 for (r2, _s2) in order if r2 == r) + 1
        for k, f in c.findings.items():
            fid[k] = {**f, "id": f"f{c.revision}.{k[0]}.{order.get(k, 0)}"}
        return fid

    def finding_ids(self, cid):
        """`(all, open)`: the finding ids of the current revision of claim `cid`, and those of its current round (the
        findings a failed claim's disposition has to name); two empty lists for an unknown claim."""
        c = self.claims.get(cid) if isinstance(cid, str) else None
        if c is None:
            return [], []
        fid = self._finding_map(c)
        keys = sorted(fid, key=str)
        return [fid[k]["id"] for k in keys], [fid[k]["id"] for k in keys if k[0] == c.round]

    def _entry(self, c, current):
        """Entry of the claim's current revision as a dict (frozen into `history` at amendment)."""
        rounds, fid = [], self._finding_map(c)
        for r in sorted({r for (r, _s) in c.seats} | set(c.opened)):
            seats = [{"seat": s, "verdict": v, "reason": c.reasons.get((r2, s), ""),
                      "launcher": (c.launchers.get(r) or [None])[0] if len(set(c.launchers.get(r) or [])) == 1 else None}
                     for (r2, s), v in sorted(c.seats.items(), key=lambda kv: str(kv[0])) if r2 == r]
            rounds.append({"round": r, "seats": seats, "launchers": list(c.launchers.get(r, [])),
                           "findings": [fid[k] for k in sorted(fid, key=str) if k[0] == r]})
        return {"rev": c.revision, "text": c.text, "evidence": list(c.evidence), "evidence_hash": dict(c.evidence_hash),
                "metadata": {"claim_kind": c.claim_kind, "critical": c.critical, "irrev": c.irrev,
                             "downstream": c.downstream},
                "amendment": dict(c.amend_info) if c.amend_info else None,
                "reason": (c.amend_info or {}).get("reason", c.reason if c.revision == 1 else ""),
                "outcome": self._outcome(c, current), "rounds": rounds,
                "verdicts": sorted(str(v) for v in c.seats.values()),
                "findings": [fid[k] for k in sorted(fid, key=str)]}

    def _amended(self, row, cid, d):
        """Same claim id, new entry value (plan section 2 step 2a). The hook validated the entry; the fold keeps
        the rules that change state so a bad row is recorded and not applied. A key present in the data is a value
        (`downstream: "none"` clears it); an absent key is unchanged."""
        c = self.claims.get(cid)
        bad = f"amended_invalid:seq{row['seq']}"
        if (c is None or c.state in CLOSED
                or not (isinstance(d.get("reason"), str) and d["reason"].strip())):     # a reason is a non-blank string
            self.problems.append(bad)
            return
        if (("critical" in d and d["critical"] is False and c.declared_crit)
                or ("irrev" in d and d["irrev"] is False and c.decl.get("irrev"))):
            self.problems.append(bad)
            return
        if c.opened_ever and (("downstream" in d and _ds(d["downstream"]) != c.decl.get("downstream"))
                              or ("claim_kind" in d and d["claim_kind"] != c.decl.get("claim_kind"))):
            self.problems.append(bad)
            return
        if c.amends >= _c("C7_amend_cap"):
            self.problems.append(bad)
            return
        before = {"text": c.text, "evidence": list(c.evidence), "claim_kind": c.claim_kind,
                  "critical": c.critical, "irrev": c.irrev, "downstream": c.downstream}
        c.history.append(self._entry(c, False))
        c.revision += 1
        c.amends += 1
        if "text" in d:
            c.text = d["text"]
        if "evidence" in d:
            c.evidence = list(S.as_list(d["evidence"]))
        if "evidence" in d or "evidence_hash" in d:             # the hashes belong to the evidence: replaced whole
            c.evidence_hash = dict(S.as_dict(d.get("evidence_hash")))
        c.reason = d["reason"]
        if not c.opened_ever:
            if "downstream" in d and not ((c.predecessor or c.ext_ref) and c.downstream is not None):
                c.downstream = _ds(d["downstream"])              # an inherited downstream is never replaced (R25)
            if "claim_kind" in d:
                c.claim_kind = d["claim_kind"]
        if "downstream" in d:
            c.decl["downstream"] = _ds(d["downstream"])
        if "claim_kind" in d:
            c.decl["claim_kind"] = d["claim_kind"]
        c.declared_crit = c.declared_crit or bool(d.get("critical"))
        c.decl["critical"] = c.declared_crit
        c.decl["irrev"] = bool(c.decl.get("irrev")) or bool(d.get("irrev"))
        c.irrev = c.irrev or bool(d.get("irrev"))
        c.critical = c.critical or S.is_critical(c.declared_crit, c.claim_kind, c.downstream)     # sticky, recomputed
        after = {"text": c.text, "evidence": list(c.evidence), "claim_kind": c.claim_kind,
                 "critical": c.critical, "irrev": c.irrev, "downstream": c.downstream}
        c.amend_info = {"reason": d["reason"], "addresses": list(S.as_list(d.get("addresses"))),
                        "changed_fields": [k for k in before if before[k] != after[k]]}
        c.sev_floor = max(c.sev_floor, c.sev)
        c.sev = 1
        c.round, c.opened, c.seats, c.launched, c.launchers, c.votes = 0, {}, {}, set(), {}, {}
        c.charge_due = False
        c.charged_rev = 0
        c.findings, c.reasons = {}, {}
        c.quorate, c.round_void = False, False
        c.decided, c.mhold, c.mhold_done, c.rej, c.rec_seen, c.t1_end = "", None, False, 0, set(), None     # a new episode (S5)
        h = self.holds.get(c.owner)
        if h is not None and h["live"]:
            # An accepted amendment is progress and reopens a REGISTERED claim whose round opens lazily at the dispatcher's first
            # launch; the stops counted before it must not release the owner (ORPHANED never-dispatched) while that dispatcher is starting
            h["stops"] = 0
            h["blocks"] = 0
        self._set(c, "REGISTERED", "amended")

    def _verdict(self, row, cid, d):
        c = self.claims.get(cid)
        if c is None:
            self.audit.append((row["seq"], "verdict_unknown_claim", cid))
            return
        rnd, seat, v = d.get("round"), d.get("seat"), d.get("verdict")
        key = (rnd, seat)
        if d.get("revision") != c.revision:
            self.audit.append((row["seq"], "late_verdict", cid))      # another revision, or no revision: never counted
            return
        if not isinstance(seat, str) or not seat.strip() or seat.startswith("__noseat"):
            self.audit.append((row["seq"], "seat_invalid", cid))      # the seat is the reviewer's agent_id: no id, no join
            return
        if d.get("prompt_ok") is not True:
            self.audit.append((row["seq"], "unmatched_prompt", cid))  # the reviewer's own prompt was not the hook-built one
            return
        if rnd != c.round or c.decided or c.state in CLOSED or c.state == "FAIL" or c.quorate or c.round_void:
            self.audit.append((row["seq"], "late_verdict", cid))
            return
        if c.state == "PENDING":
            if key not in c.seats:
                c.seats[key] = v
                if _finding_ok(d.get("finding")):     # a forged non-object finding, or one with a field outside the enums, is dropped (R1-B-4, R4-G-2)
                    c.findings[key] = d["finding"]
                if d.get("reason") and isinstance(d["reason"], str):
                    c.reasons[key] = d["reason"]
            c.last_ts = self.now
            self._eval(c)
        elif c.state in ("ORPHANED", "UNRESOLVED", "AWAITING_MAIN"):
            if c.seats.get(key) in (None, "NOSEAT") and v != "NOSEAT":
                # a round holds at most 3 counted seats (W18): a late answer takes the place of a never-answered seat
                # (a `__noseat` slot T2 wrote); with no such slot left it is a 4th seat and audit-only, whatever the state
                slot = next((k for k in sorted(c.seats) if k[0] == c.round and c.seats[k] == "NOSEAT"), None)
                if key not in c.seats and slot is None:
                    self.audit.append((row["seq"], "late_verdict", cid))
                    return
                if key not in c.seats:
                    del c.seats[slot]
                c.seats[key] = v
                if _finding_ok(d.get("finding")):     # a forged non-object finding, or one with a field outside the enums, is dropped (R1-B-4, R4-G-2)
                    c.findings[key] = d["finding"]
                if d.get("reason") and isinstance(d["reason"], str):
                    c.reasons[key] = d["reason"]
                self._recompute_late(c)


    # ---- dossier (plan section 6.1) ------------------------------------------
    def has_standing(self, typ, listed):
        """Positive downstream gate predicate (S7): a listed claim that is PASS, not superseded, for this type (the standing of a PASS,
        never the `credit` of a verdict, which is `prompt_ok` only)."""
        for cid in S.as_list(listed):
            c = self.claims.get(str(cid))
            if c and c.state == "PASS" and c.pass_superseded_by is None and c.downstream == typ:
                return True
        return False

    def ext_inherit(self, cid):
        """The `ext_inherit` object of a successor's `declared` row, the ONE mapping from a folded claim (the target of an
        `ext_ref`, in the OTHER session's ledger) to the fold's input of the successor (R20-A-2): keys exactly the schema's
        `ext_inherit_fields`; `floor` is the claim's `sev_floor`, `downstream` its `downstream_agent`. The dossier carries
        no `lineage_len`, so the dossier is not the source (changing its shape is a `dossier_version` boundary). A successor
        folds with `lineage_len + 1` and a target already at C5 is refused (`ext_ref_invalid`)."""
        c = self.claims[cid]
        return {"critical": c.critical, "irrev": c.irrev, "floor": c.sev_floor, "downstream": c.downstream,
                "lineage_len": c.lineage_len}

    def dossier(self, cid, revision=None):
        """Pure fold of one claim: the latest entry last, every earlier revision before it (frozen). With `revision` n
        below the current one, the dossier AS OF revision n (entries 1..n, `revision_current` n): the frozen entries
        never change after their amendment, so the reviewer block of (claim, n) is the same after a later amendment
        (the credit check of a verdict compares the block of the revision the reviewer was shown)."""
        if revision is not None and 1 <= revision < self.claims[cid].revision:
            full = self.dossier(cid)
            return {**full, "revision_current": revision, "revisions": full["revisions"][:revision]}
        c = self.claims[cid]
        cur = self._entry(c, True)
        conf = sum(1 for (r, _s), v in c.seats.items() if r == c.round and v == "CONFIRM")
        decl = {"claim_kind": c.decl["claim_kind"], "critical": c.declared_crit,
                "irrev": bool(c.decl["irrev"]), "downstream": c.decl["downstream"]}
        if "covers_wp" in c.decl:
            decl["covers_wp"] = c.decl["covers_wp"]
        return {"dossier_version": S.schema()["versions"]["dossier_version"], "claim_id": c.claim_id,
                "owner": c.owner, "label": c.label, "state": c.state, "cause": c.cause,
                "revision_current": c.revision, "critical": c.critical, "irreversible_downstream": c.irrev,
                "declared": decl,
                "opened_ever": c.opened_ever,
                "sev_floor": c.sev_floor, "downstream_agent": c.downstream, "quorate": c.quorate,
                "rev_exhausted": c.rev_exhausted,
                "pass": ({"revision": c.pass_rev, "round": c.round, "at": c.pass_at,
                          "quorum": {"confirm": conf, "seats": len(self._round_seats(c))},
                          "confirmers": list(c.pass_confirmers)} if c.state == "PASS" else None),
                "pass_superseded_by": c.pass_superseded_by,
                "lineage": {"supersedes": c.predecessor, "ext_ref": c.ext_ref},
                "revisions": [dict(e) for e in c.history] + [cur]}


def _text(x):
    """A non-blank string (containment, revisit): any other value, a blank string included, is no text."""
    return isinstance(x, str) and bool(x.strip())


def _ev(c):
    """The evidence items of claim `c` that can be compared (strings): a forged row may carry an object there, which shares nothing."""
    return {e for e in (c.evidence or ()) if isinstance(e, str)}


def _is_main_owner(owner):
    return isinstance(owner, str) and owner.rsplit(":", 1)[-1] == "main"


def _main_owner(owner):
    if not isinstance(owner, str) or not owner:
        return "main"
    if _is_main_owner(owner):
        return owner
    if ":" in owner:
        return owner.rsplit(":", 1)[0] + ":main"
    return "main"


def _may_supersede(owner, old):
    """Only the owner of a PASS, or main, supersedes it (the model's `declare`: caller in (old.owner, main))."""
    return owner == old.owner or str(owner).rsplit(":", 1)[-1] == "main"


C2_COUNTED = ("reg_denied", "lineage_cap", "launch_denied")     # refusal rows: each is one counted refusal
C2_RESET = ("dispatched", "ceiling")                            # plus `reviewer_launched` with vote true


def c2_state(rows, owner=None):
    """C2 retry counter per `owner` (or session-wide when `owner` is None), derived from the ledger rows.
    run = counted refusals since the last reset row (rows that name the same `call` are one refusal; a row without a
    call id is one; `launch_denied` rows of kind `round` are not counted); spent = run reached the cap; `bypass_written` = the one
    `bypass` row of the spent episode exists (a `flag-invalid` bypass is not one). A reset row is `dispatched`,
    `ceiling` or `reviewer_launched` with `vote: true`; every other row (declarations, amendments, audit rows,
    allowed calls that only write audit rows) neither counts nor resets. A reset row counts only when the fold accepts it
    (`dispatched` and `ceiling` for a claim that is REGISTERED at that row, round 1): a row the fold ignores (an ORPHANED
    or unknown claim, a stray round-2 row) clears nothing, so a forged or stale row cannot end a spent episode."""
    run, written, calls = 0, False, set()
    f = Fold()
    for r in usable_rows(rows):
        k, d = r.get("kind"), r.get("data") or {}
        real = True
        if k in C2_RESET:
            f.expire(r["at"] if r.get("at") is not None else f.now)       # lazy T1 first, exactly as `_apply` does
            cid = r.get("claim_id")
            c = f.claims.get(cid) if isinstance(cid, str) else None      # a forged non-string id names no claim
            real = bool(c and c.state == "REGISTERED" and (k == "ceiling" or d.get("round", 1) == 1))
        f.apply(r)
        if owner is not None and r.get("owner") != owner:
            continue
        if k in C2_COUNTED:
            if k == "launch_denied" and d.get("kind") == "round":
                continue
            call = d.get("call")
            if isinstance(call, str) and call:          # one refused call is one refusal, whatever rows it wrote
                if call in calls:
                    continue
                calls.add(call)
            run += 1
        elif (k in C2_RESET and real) or (k == "reviewer_launched" and d.get("vote") is True):
            run, written, calls = 0, False, set()
        elif k == "bypass" and d.get("kind") != "flag-invalid":
            written = True
    cap = _c("C2_validation_denies")
    return {"run": run, "spent": run >= cap, "bypass_written": written}


def c2_bypass_calls(rows):
    """The call ids that already have their own `bypass` row (a `flag-invalid` bypass is none): a call is bypassed once (DEF-R3A-9)."""
    return {d["call"] for r in usable_rows(rows) if r.get("kind") == "bypass"
            for d in [r.get("data") or {}] if d.get("kind") != "flag-invalid" and isinstance(d.get("call"), str) and d["call"]}


def fold(rows, now=None):
    """Fold ordered ledger rows; `now` (epoch seconds) drives lazy expiry; default: the last row's `at`."""
    f = Fold()
    for row in rows:
        f.apply(row)
    return fold_finish(f, now)


def fold_finish(f, now=None):
    """The end of `fold`: the lazy expiry up to `now` on a fold that has applied every row (`transact` applies the rows read before the
    lock, then the few appended since, then calls this under the lock; the result equals `fold(all rows, now)`)."""
    if now is not None:
        try:
            f.expire(now)
        except Exception as e:                                   # the lazy expiry is guarded like a row: fail open, record it (R4-G-2)
            f.problems.append(f"apply_error:expire:{e.__class__.__name__}")
    return f
