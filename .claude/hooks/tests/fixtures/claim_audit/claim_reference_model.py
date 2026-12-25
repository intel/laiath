"""Executable reference model of the claim-audit state machine.

Pure Python, no I/O. Time is explicit (seconds); expiry is lazy: every event first calls
expire(ts). The model is the self-check that must pass before any reviewer round
. It is NOT production code; S0/S2/S5 implement these rules.
MODEL REV 38. Bump this counter on every change to keep header and constant aligned:
revs 14-24 cover core gate/fold/step/stop lifecycle; rev 25 dispatches only in proved combinations; rev 26 duplicates & owner re-send; rev 27 needs-main hand-off; rev 28 decided-fix successor link; rev 29 downstream `none`; rev 30 pre-registered successor; rev 31 shared `cited` header/brief reader; rev 32 label matching on needs-main; rev 33 chronological deadline expiry & unjudged refund; rev 34 C4 open audit debt, C9 lifetime cap, withdraw, REFUTED, shared materiality, edit window, `pass_pinned`; rev 35 fold `c2_state` skips `launch_denied` kind `round`; rev 36 C9/refute/withdraw/materiality/transfer/lineage parity (`dispatch_batch` C9 `lt_taken`, `register` materiality after `succeeds`, `_mat_entry` empty `evidence_hash`, `amend` `round_void` reset); rev 37 free `author-round-open` blocks & amend reset; rev 38 `decided_seq` and `dturns` (the number of the claim-decisions turn that recorded a decision).
v23 change (MODEL REV 38): an accepted decision records `decided_seq`, the 1-based number of its claim-decisions turn (a turn is one distinct decision time, `dturns`); read only while `decided` is set (fold `_turn`).
v22b change (MODEL REV stays 37): `amend` resets the live owner hold `stops` and `blocks` (fold `_amended`).
v22 changes (MODEL REV 37): a free `author-round-open` block (round with a vote seat) counts toward neither `stops` nor `blocks`; idle and defect blocks still count.
v21 changes (MODEL REV 36): parity alignment across `dispatch_batch` C9 `lt_taken`, `register` peers materiality after `succeeds`, `_mat_entry` explicit `evidence_hash`, and `amend` `round_void = False`; parity rows P-C9, P-REF, P-WD, P-LATE, P-MAT, P-XFER-KEY, P-LIN in `test_claim_fold_lifecycle_parity.py`.
v20 changes ( MODEL REV 34): C4 open audit debt `debt[(audit_owner, task)]` replaces `rounds_by_owner` (kept as read-only sum),
clamped release on entering `CLOSED` or `never-audited` hand-off (`charged_rev` only); transfer by carried charge at `_succeed` with
inherited `audit_owner` and release at link (PASS/PENDING) or round-1 open (REGISTERED); C9 lifetime cap (24, agent keys only, never
refunded); `withdraw` for never-judged REGISTERED/PENDING without carried debt; `REFUTED` in `CLOSED` (author `refuted` / main `refute`);
edit window (`amend_pending`, `amend_decided`, `closed`); `_claim_schema.is_material` on amend/successor/new against judged peers;
`pass_pinned` for post-pin drift standing; no live `ceiling` orphans (`round_cap` refusal only).
v19 changes (R6 fix C, MODEL REV 31, ): the citation of a dispatch (`cited`) is a first-line header, which decides alone, else the
ids of the `## Claims` sections of the briefs whose status is `positive`; more than `CITE_CAP` ids is malformed and an id elsewhere in the prompt
cites nothing. The step gate's null check (`null_check_cited`) needs a standing id of a header, or every id of a brief citation standing (F-2);
the pass gate (`pass_check_cited`) needs one standing id of the citation. Both read the same citation.
v18 changes (C round 2d, MODEL REV 30, F-1 of the C round 2a3 build): a `fix-full` or `fix-staged` decision (a carrier record of
`main_stop`, or `decision(successor=...)`) may name as `successor` a claim registered before it (`successor_ok`: another claim still in
audit, REGISTERED or PENDING, that succeeds no claim and corrects no PASS, with the same downstream agent, owned by main or by the decided
claim's owner); the link and the inheritance are those of v17 (`_succeed`) and the decided claim goes to CORRECTED, cause `superseded`. Any
other successor refuses the record (`successor_invalid`, judged after `reaudit_refused`); records are judged in order, so a claim is
succeeded once and a successor succeeds one claim. A record names a claim by its ledger id `c<n>` (`_ref`).
v17 changes (C round 2a3, MODEL REV 28, ): a new claim registered (`register`, no `supersedes` or `ext_ref`, no claim it
re-sends) by main or by the owner of a claim that main decided `fix-full` or `fix-staged` and that is not closed, with the same evidence set
(whitespace folded, order ignored) and the same downstream agent, is that claim's fix: `declare(succeeds=...)` links the two (`succeeds`,
`successor`), the new claim keeps the blocking class of the old one (critical, irrev, severity floor) and the old claim goes to CORRECTED
with cause `superseded` (no new state). The oldest such claim is taken; a claim is succeeded once (a closed claim is no predecessor).
v16 changes (C round 2a2, MODEL REV 27, ): an author that owns no claim and names claims for main (`author_stop(names=...)`: an unintercepted
dispatcher launch or historic `needs-main` return) is released (`registered-by-main`) when main has declared, since the hold opened, an undecided claim under every
name (id, label or text, whitespace and case folded), and else is handed to main at once (`needs-main`: `release_hold`, no counted block; main is not
running while the stop is held, so a hold could only run to the ceiling) with the names not yet registered in `needs_main[owner]`; `main_stop` then
blocks (one counted block per hand-off per Stop, at most HOLD_BLOCKS, `stop_info["register"]`) while any of those names has no claim of main in any state.
v15 changes (telemetry-gap S pass, MODEL REV 25; one bump for the whole pass, taken from the header rule above because S-impl-1 and S-impl-2 edited this file): (S-impl-1) a
batch dispatched in an unproved combination (`dispatch_batch(proved=False)`) returns `unproved` and changes no state, a REGISTERED claim opens round 1 at the
dispatcher's first conforming launch (or goes ORPHANED at the C4 cap), and an author Stop with a running child makes a seatless round a `wait`; (S-impl-2) a PENDING claim
with only no-seat seats is released to ORPHANED cause `never-audited`, and the decision `re-audit` returns an ORPHANED never-audited claim (or a decided never-audited
`fix-full` / `fix-staged` claim) to REGISTERED and is refused (`reaudit_refused`) otherwise. S-impl-3 (the write observer pairs a launch row with the deny row of the same
tool-use id, and stores a command hash instead of its text) is a hook-side evidence change: the model has no such rows, so it adds no rule here. (S-fix-claim, the
review-fix round of the same pass, so no second bump) `author_stop(handback=True)`: after a delivered SubagentHandback and with no running child, an open round with
no vote seat, and else a REGISTERED claim (the dispatcher launched no reviewer), is handed to main at once with `idle-after-report` (`release_hold`, no counted block).
v14 changes (W7, MODEL REV 24; design 34-w7-fix-design, decisions and *): six rules, stated here and pinned by
`test_claim_main_stop_model.py` and `test_claim_step_differential.py` (the hooks are compared against these statements, not the reverse).
(F-6) A dispatch-step HOLD whose claim takes no main decision (a decision is open only in a decidable state and not for a decided claim
that waits for its fix) is NOT a block: the Stop notes it once per (claim, type) (`info["step_notes"]`), the HOLD stays open, its block
count does not move and the step gate keeps denying; a HOLD whose claim can take a decision still blocks and counts.
(F-16a) An accepted decision's exec instruction is a message, never a block of its own: `info["exec"]` still counts it, the Stop does not
block for it; beside a counted block the instruction rides in that block's text.
(F-16b) An `already_decided` refusal is judged and recorded (`info["rejected"]`) but is no block and spends no budget (`rej`).
(F-3) `null_check`: only a dispatch to a type of `NULL_CHECK_TYPES` needs a claim of its own (a listed standing PASS of that type); a
dispatch to any other type with no blocker is allowed.
(F-4) `gate(task_claims=...)`: a blocker holds a dispatch only when its text is one of the claim texts of the task's claim files: `task_claims` = texts of the ownership set `claims/*.yaml` (gate) and the null set `claims/plan-*.yaml` (null check);
`task_claims` None (no claim file, or none with a claim) keeps every blocker.
(F-18, texts) The step-hold and step-wait texts are not modelled (the model has no text); the replay corpus pins them.
v12 changes (round-20 fix pass G14, plan v12 rev 26; ): no rule changed; two tests pin what the child now matches:
`dispatch_batch` at the ceiling goes sequentially on updated state (ok, ceiling, ceiling: `_claim_ledger.plan_open_batch`), and
the `ext_ref` lineage count carries over sessions up to C5 (`_claim_ledger.ext_inherit` maps the target to `ext`).
v12 changes (round-19 fix pass G13, plan v12 rev 25; ): `dispatch_batch` refuses a partly eligible id batch whole
(`refused-no-eligible` when ANY id is not REGISTERED; nothing is dispatched, so the dispatcher's one prompt never names an
id without an open round), mirroring `_claim_schema.dispatch_problems`; an entry with `claim_id` needs no label (already so
in `register`; the guard now agrees).
v12 changes (round-18 fix pass G12, plan v12 rev 24; ): `reply_kind` is the one precedence of a registration batch
(an identical entry is `same` first in every state and never refuses its siblings; `same_stuck` only when the claim is not
REGISTERED, and a batch of only `same_stuck` entries is `not_registered`, the counted refusal), mirroring
`_claim_schema.registration_reply`; `register` strips a padded `supersedes` or `ext_ref` target (R18-B-3).
v12 changes (round-17 fix pass G11, plan v12 rev 23; ): `register_batch` refuses a repeated `ext_ref` (kind
`ext_ref`) or a repeated `supersedes` target (kind `supersedes`) inside one batch, as `_claim_schema.batch_problems` does,
and `dispatch_batch` refuses a repeated claim_id (`refused-label`, the guard's `label`); an identical entry inside a batch
is a no-op that returns its claim while the siblings are minted (the retry of a partly written batch).
v11 changes (passes G4 to round 16, plan v12 rev 15 to 22; ): a blocking class needs
non-blank containment text and a revisit and every `select` option field is validated by value (G4); a seat-cap launch and
a launch with no open round are denied where delivery is proved, else allowed as a non-vote (round 14); registration and
amendment compare the DECLARED irrev and downstream, a label is unique session-wide and a second successor of one
`ext_ref` is refused (round 15); a `claim_id` with `supersedes` or `ext_ref` is refused, and a round holds at most 3 counted
seats, a late answer taking the place of a never-answered seat only (round 16).
v10 changes (round-11 fix pass G2, plan v12 rev 14;..5): the `duplicate` check applies to EVERY new claim, a
supersede or `ext_ref` successor included (it used to skip it), and a batch is validated as a whole (`register_batch`:
a repeated label or claim_id is `label`, the same text and evidence under another label is `duplicate`, nothing is
registered when any entry is refused); an id batch is validated as a whole for identity (`dispatch_batch`: an unknown id
or an id the caller does not own, main excepted, refuses the whole call and dispatches nothing), then per claim for
state (only a REGISTERED claim is eligible, none eligible is refused); render_version 2.
v9 changes (round-11 fix pass G1, plan v12 rev 13;..3): C2 is ONE counter per session (no caller or hook key);
resets are the rows `dispatched`, `ceiling` and a vote launch, refusals are the only counted rows, and the one
`bypass` row is written once per spent episode (`s1_validation(ts, kind)`); a verdict counts only when `prompt_ok`
(the reviewer's own first prompt equals the hook-built prompt for its (claim, revision, round); replaces the `indep`
oracle); round 2 has no `dispatched` row, the model derives it as the fold does.
v8 changes (round-10 fix pass, plan v12; file 66): registration compares the DECLARED criticality flag (raise-only
`declared_crit`), not the derived sticky `critical`, so an identical resubmission of a root-cause claim is idempotent;
a repeated amend-cap refusal (`rev_exhausted` already set) moves nothing (`cap-repeat`); `ext_ref` is refused for the
current session and for a target that already has a successor in this ledger; `duplicate` is checked over the whole
session, not one owner; a reviewer launch that fails the launch check is denied where deny delivery is proved and
downgraded to `unmatched` (never a vote) where it is not.
v7 changes (round-9 fix pass, plan v11; file 57): a verdict without a revision (rev=None) or for another revision is
audit-only (the default `rev=CURRENT` is test shorthand for the current revision); the amend-cap refusal from PENDING
voids the open round (no late quorum); `quorate` is per revision; registration compares text, evidence and metadata
(identical returns the id, any difference needs a reason), addresses by claim_id, refuses a duplicate under a fresh
label and a supersede successor whose label is in use; `ext_ref` takes the read-only target state `ext` and inherits
like supersedes; `critical` is derived (claim_kind root_cause or a guarded downstream) and sticky; a refused
supersede or ext_ref leaves no owner hold; only a launch by the dispatcher is a vote seat and the seat cap counts votes.
v6 changes: one claim id for the whole life of a non-PASS claim (amend in place, revisions,
revision-bound rounds, floors only rise, labels fixed after the first dispatch, amend cap); PASS is terminal and
immutable; a false PASS is corrected by a NEW claim that supersedes the PASS (pass_superseded flag, no reopen, REVISED
state removed); positive downstream gate for guarded types (a listed current PASS is required); dossier fold and the
audience split of its rendering. Registration identity is (owner, label), never text.
v4 changes (round-8 fix pass, plan v9): lazy transitions are back-dated to their deadline (not the op time); open_round idempotent; T4 is a backstop that releases the author hold
(hand-off rows apply); revision-cap exhaustion lifts the contain/defer exclusion (explicit exit for a blocking claim
whose downstream step is dropped); variant path removed from the S4 gate.
v3 changes: C3 counts S5 own blocks (not prompt_id turns), owner hold live from first
declare and main-owned claims have none, quorate flag (late verdicts never regress), lineage-linked supersedes
(blocking target closes only when the successor PASSes; downstream inherited), independent-seat flag, validated
decisions (a refused decision never clears a hold; contain is excluded like defer for blocking-with-downstream),
step hold releases on claim close, ownership check on dispatch, S1 validation counter C2 (per session since v9).
v2 changes: totality checked by a state x event test matrix (test_r26), downstream types, round and
seat keys, turn-based main budget, single open_round entry, closure authority, late quorum
recompute, validated supersedes, ladder selection function, author hold that waits on open rounds.
Not modelled (stated): registration/fingerprints, header formats, severity function, variant checks.
v13 changes (S5 build, to D4): a main Stop takes the records of the decision carrier (`main_stop(records=...)`):
each record is judged in order by `record_outcome` (the validation order of plan section 8: shape, claim, decidability,
option set, values, `chosen` membership, selection, hold-step type, MED containment, blocking containment); a refused
record clears nothing and is a counted block of the hold it addresses (one block per hold per Stop, whatever the number of
rejections), else of the per-claim rejection budget `rej` (C3 blocks, then audit-only), and a rejection that names no claim
spends the per-session budget `norec` when no main hold was charged; a record whose canonical text was judged before is
skipped silently (`rec_seen`, cleared at an amendment and at `fix-unregistered`); an accepted decision of a not-headless
Stop carries an exec message (W7 F-16a: never a block of its own); a hold-step decision opens a step HOLD that the same Stop does not count.
"""
MODEL_REV = 38  # C9, refute, withdraw, materiality, transfer and C5 succeeds lineage parity; rev 38 `decided_seq` (the turn that recorded the decision)

import json
import os
import sys
from dataclasses import dataclass, field

try:
    from _claim_schema import _is_no_claim_exempt, is_material
except ImportError:
    _tests_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if _tests_dir not in sys.path:
        sys.path.insert(0, _tests_dir)
    from _hookharness import HOOKS_DIR as _HOOKS_DIR
    if _HOOKS_DIR not in sys.path:
        sys.path.insert(0, _HOOKS_DIR)
    from _claim_schema import _is_no_claim_exempt, is_material

T_IDLE = 1800        # T1 claim idle timer (any ledger event for the claim restarts it)
T_ROUND = 600        # T2 round timeout, anchored at the round's opening (dispatch)
T_HOLD_STEP = 1800   # T3 dispatch-step HOLD wall clock
HOLD_BLOCKS = 3      # C3 S5 own blocks per target (the notice is block 1), main-decision and dispatch-step
AUTHOR_BLOCKS = 3    # C1 (retired as a limit by CA-3: old ledgers only, and the `blocks` count of a hold); see AUTHOR_CEILING
AUTHOR_CEILING = 5   # C8 safety ceiling (G20, ): after this many counted blocks of a hold (a free seated-round block is not counted, ) the next stop is released
AUTHOR_WAIT_MAX = 2 * T_ROUND + 120   # T4 author hold lifetime while waiting on open rounds
C2_CAP = 3           # C2 counted refusals per session since the last reset row, then allow + one bypass row per episode
MAX_ROUNDS = 8       # C4 open audit debt cap per (audit_owner, task)
C9_LIFETIME = 24     # C9 lifetime charged rounds per (owner, task) for agent keys (never refunded)
REV_CAP = 2          # C5 supersedes / succeeds per lineage
AMEND_CAP = 3        # C7 amendments of one claim (at most 1 + AMEND_CAP revisions)
GUARDED = {"kernel-design-impl", "kernel-implement"}   # downstream types that need a listed current PASS (A4)
NULL_CHECK_TYPES = frozenset({"implement", "kernel-design-impl", "kernel-implement"})   # F-3: the types a dispatch needs a claim of its own for
CITE_CAP = 6         # `cite_cap`: the most claim ids one dispatch cites, in either form
SCHEMA_VERSION, DOSSIER_VERSION, RENDER_VERSION = 1, 1, 3
SEAT_CAP = 3         # vote seats per (claim, revision, round)
CURRENT = object()   # verdict(rev=CURRENT): the verdict judged the current revision (test shorthand; None is audit-only)


class DuplicateClaim(ValueError):
    """A fresh label with the text and evidence of a non-closed claim of the same owner: refused with that id."""

    def __init__(self, cid):
        super().__init__(f"duplicate of claim {cid}")
        self.cid = cid


def _norm(text):
    return " ".join((text or "").split())


def _evs(c):
    """The string evidence items of claim `c` (the fold's `_ev`): a non-string item is no overlap and never raises (gate review LOW)."""
    return {e for e in (c.evidence or ()) if isinstance(e, str)}


def _ds(x):
    """A downstream value: the string `none` and None both mean no downstream agent (as the fold's `_ds`)."""
    return None if x in (None, "none") else x


def _text(x):
    """A non-blank string (containment text, revisit): any other value, a blank string included, is no text."""
    return isinstance(x, str) and bool(x.strip())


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


CLOSED = {"PASS", "REFUTED", "DEFERRED", "CORRECTED"}
STATES = ["REGISTERED", "PENDING", "PASS", "FAIL", "UNRESOLVED", "AWAITING_MAIN",
          "REFUTED", "DEFERRED", "CORRECTED", "ORPHANED"]
BLOCK_STATES_S3 = {"FAIL", "UNRESOLVED", "AWAITING_MAIN", "ORPHANED"}
DECIDABLE = {"FAIL", "UNRESOLVED", "AWAITING_MAIN", "ORPHANED"}
OPTIONS = {"fix-full", "fix-staged", "contain", "defer", "hold-step", "re-audit", "refute"}
PREDS_MAX = 4                                    # the most claims one successor closes
FIX_DECISIONS = ("fix-full", "fix-staged")   # a decided claim of these is succeeded by its fix


def cited(header, briefs, cap=CITE_CAP):
    """`(ids, problem)` of a dispatch citation. `header` None is a prompt whose first line is no header, "bad" a malformed header,
 else its id list (it decides alone); `briefs` is `[(status, ids)]`, and the ids of the `positive` ones, in order without repeats, cite
 when there is no header. No id: `no_header`; more than `cap` ids: `bad_header`."""
    if header is not None:
        if header == "bad" or len(header) > cap:
            return [], "bad_header"
        return list(header), None
    found = []
    for status, ids in briefs:
        if status == "positive":
            found += [i for i in ids if i not in found]
    if not found:
        return [], "no_header"
    if len(found) > cap:
        return [], "bad_header"
    return found, None


@dataclass
class Claim:
    cid: int
    owner: str
    critical: bool
    irrev: bool
    downstream: str | None = None   # downstream agent type this claim gates, None = gates nothing
    sev_in: int = 1                 # severity a FAIL verdict yields (test input)
    sev_floor: int = 1              # inherited floor, raise-only
    sev: int = 1
    state: str = "REGISTERED"
    cause: str = ""
    round: int = 0
    seats: dict = field(default_factory=dict)       # (round, seat) -> verdict
    opened: dict = field(default_factory=dict)      # round -> ts of opening (dispatch)
    launched: set = field(default_factory=set)      # rounds with a launch
    last_ts: int = 0
    decided: str = ""
    decided_seq: int = 0            # rev 38: the 1-based claim-decisions turn that recorded `decided`; read only while `decided` is set
    dtype: str | None = None
    lineage_len: int = 0
    mhold: dict | None = None       # {blocks}
    quorate: bool = False           # a quorum was ever reached: late verdicts are audit-only
    predecessor: int | None = None  # lineage link set by supersedes (a false PASS this claim corrects)
    succeeds: int | None = None     # the decided fix-full or fix-staged claim this claim is the fix of
    successor: int | None = None    # the claim that succeeded this one (this one is then CORRECTED, cause `superseded`)
    preds: list = field(default_factory=list)   # every claim this one closed; `succeeds` is the first
    label: str | None = None        # author-local label: registration handle only, never identity
    text: str = ""
    revision: int = 1
    amends: int = 0
    charge_due: bool = False        # fold-opened round 2: C4 charge and T4 restart wait for the first vote launch
    charged: int = 0                # C4 rounds this claim charged to its audit_owner
    charged_rev: int = 0            # C4 rounds charged in the current revision (reset on amend)
    unjudged_refunded: bool = False  # legacy field kept for compatibility
    task: str = ""                  # declared task name ("" if taskless)
    audit_owner: str = ""           # C4 debt key owner (owner, or <session>:main on handoff/inherit)
    carried: dict = field(default_factory=dict)     # (audit_owner, task) -> carried count from predecessor(s)
    evidence_hash: dict = field(default_factory=dict)
    pinned: bool = False            # stale-evidence pin (pass_pinned)
    contain: bool = False           # containment marker on blocking REFUTED claims
    refute_ref: int | str | None = None
    opened_ever: bool = False       # a round was ever opened: labels are fixed from then on
    history: list = field(default_factory=list)     # frozen entries of earlier revisions (tuples, never edited)
    findings: list = field(default_factory=list)    # findings of the current revision
    reason: str = ""                # amendment reason of the current revision (empty for revision 1)
    pass_rev: int | None = None
    pass_superseded_by: int | None = None
    ext_ref: str | None = None      # read-only cross-session reference "session:claim_id"
    evidence: tuple = ()
    claim_kind: str | None = None
    declared_crit: bool = False     # the author's own flag, raise-only; `critical` is the derived sticky value
    declared_irrev: bool = False    # the author's own irrev flag, raise-only (the fold's decl.irrev); `irrev` is the inherited value
    declared_downstream: str | None = None   # what the author last submitted (the fold's decl.downstream, "none" is None)
    round_void: bool = False        # the open round was voided by the amend-cap refusal: its verdicts are audit-only
    votes: dict = field(default_factory=dict)       # round -> vote seats launched by the dispatcher
    mhold_done: bool = False
    rev_exhausted: bool = False     # third supersede was refused: exit for blocking-with-downstream claims
    step: dict = field(default_factory=dict)        # type -> {opened, blocks, state}
    rej: int = 0                    # rejection budget spent (counted blocks of a rejection with no main hold)
    rec_seen: set = field(default_factory=set)      # canonical texts of the records already judged for this claim
    declared_at: int = 0            # the time of the declaration (a needs-main release counts only a claim of main declared since the hold opened)


class _Ext:
    """Read-only target of an `ext_ref` (the other session's folded PASS): only the inherited fields."""

    def __init__(self, ext):
        self.critical, self.irrev = bool(ext.get("critical")), bool(ext.get("irrev"))
        self.downstream, self.sev_floor = ext.get("downstream"), int(ext.get("floor", 1))
        self.sev, self.lineage_len = 1, int(ext.get("lineage_len", 0))


class Model:
    def __init__(self):
        self.claims: dict[int, Claim] = {}
        self.debt: dict[tuple[str, str], int] = {}
        self.lifetime: dict[tuple[str, str], int] = {}
        self.dturns: list = []        # rev 38: the distinct times of the accepted decisions, in order; a turn is one time
        self.owner_hold: dict[str, dict] = {}
        self.c2_run = 0               # C2: counted refusals since the last reset row (one counter per session)
        self.c2_bypass = False        # the spent episode already has its one bypass row
        self.now = 0
        self.session = "s0"          # this ledger's session id: an ext_ref must name another one
        self.ext_seen: set = set()    # ext_ref targets that already have a successor in this ledger
        self.log: list[tuple] = []   # (ts, kind, cid, detail)
        self.norec = 0                # rejections that name no claim and met no main hold: counted blocks spent (per session)
        self.stop_info: dict = {}     # what the last main_stop did (accepted, rejected, exec, exec_skipped, skipped, register)
        self.needs_main: dict = {}    # author owner -> {names, blocks}: the claims a needs-main hand-off asks main to register

    @property
    def rounds_by_owner(self):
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
        k = self._debt_key(c)
        d = 0 if delta is None else delta.get(k, 0)
        return self.debt.get(k, 0) + d - c.carried.get(k, 0) >= MAX_ROUNDS

    # ---- helpers -------------------------------------------------
    def _ev(self, kind, cid, detail=""):
        self.log.append((self.now, kind, cid, detail))

    def blocking(self, c):
        if c.state in CLOSED:
            return False
        return (c.critical or c.irrev or c.sev_floor == 3
                or (c.sev == 3 and c.state in BLOCK_STATES_S3))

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
        self._ev("state", c.cid, f"{state}:{cause}|blk={int(self.blocking(c))}|from={c.state}")
        c.state, c.cause = state, cause
        c.last_ts = self.now if ts is None else ts
        if state in CLOSED:
            if prev not in CLOSED:
                self._release(c, cause)
            for typ, h in c.step.items():
                if h["state"] == "open":
                    h["state"] = "released"
                    self._ev("step_released", c.cid, typ + ":closed")
        if state == "PASS":
            c.pass_rev = c.revision

    def _live(self, owner):
        h = self.owner_hold.get(owner)
        return bool(h and h["live"])

    # ---- lazy expiry ---------------------------------------------
    def _due(self, c):
        if c.state == "PENDING" and c.round in c.opened:
            if sum(1 for (r, s) in c.seats if r == c.round) < 3 or self._noquorum_open(c):
                return c.opened[c.round] + T_ROUND
        if c.state not in CLOSED and c.state != "ORPHANED":
            if c.state in ("FAIL", "UNRESOLVED") and self._live(c.owner):
                return None
            return c.last_ts + T_IDLE
        return None

    def expire(self, ts):
        assert ts >= self.now, "time must not go backwards"
        while True:
            best = None
            for c in self.claims.values():
                due = self._due(c)
                if due is not None and due <= ts and (best is None or due < best[0]):
                    best = (due, c)
            if best is None:
                break
            due, c = best
            self.now = due                       # back-dated to the deadline (lazy events carry `at` = deadline)
            if (c.state == "PENDING" and c.round in c.opened
                    and (sum(1 for (r, s) in c.seats if r == c.round) < 3 or self._noquorum_open(c))
                    and c.opened[c.round] + T_ROUND == due):
                for i in range(3):
                    c.seats.setdefault((c.round, i), "NOSEAT")
                self._eval(c)
            else:
                self._idle_exit(c, due)
        for c in self.claims.values():
            for typ, h in c.step.items():
                if h["state"] == "open" and h["opened"] + T_HOLD_STEP <= ts and c.state not in CLOSED:
                    self.now = h["opened"] + T_HOLD_STEP
                    self._step_expire(c, typ)
        self.now = ts

    def _noquorum_open(self, c):
        return False

    def _idle_exit(self, c, t):
        s = c.state
        if s == "REGISTERED":
            self._set(c, "ORPHANED", "never-dispatched", t)
            self._orphan_carried(c)
        elif s == "PENDING":
            raise AssertionError("PENDING is left by T2 first (T2 < T1): a PENDING claim never reaches T1")
        elif s == "UNRESOLVED":
            if self._live(c.owner):
                return
            self._set(c, "AWAITING_MAIN", "handed-timer", t)
            self._handoff_claim(c)
        elif s == "FAIL":
            if self._live(c.owner):
                return
            if c.sev == 1 and not self.blocking(c):
                self._set(c, "DEFERRED", "hook-rule", t)
            else:
                self._set(c, "AWAITING_MAIN", "handed-timer", t)
                self._handoff_claim(c)
        elif s == "AWAITING_MAIN":
            self._set(c, "ORPHANED", "fix-unregistered" if c.decided else "no-decision", t)
            self._orphan_carried(c)
            c.mhold, c.mhold_done = None, True
            c.decided = ""                    # a new decision is accepted again (the exit)
            c.rej, c.rec_seen = 0, set()      # a new episode: the same record may be sent again

    def _step_expire(self, c, typ):
        h = c.step[typ]
        h["state"] = "dropped" if c.irrev else "released"
        self._ev("step_" + h["state"], c.cid, typ)

    # ---- rounds ---------------------------------------------------
    def _charge(self, c, n=None):
        k = self._debt_key(c)
        self.debt[k] = self.debt.get(k, 0) + 1
        c.charged += 1
        c.charged_rev += 1
        lk = self._lifetime_key(c)
        self.lifetime[lk] = self.lifetime.get(lk, 0) + 1
        if c.owner in self.owner_hold:
            self.owner_hold[c.owner]["opened"] = self.now     # T4 restarts at every round opening

    def open_round(self, c, r, ts=None, charge=True):
        """The single entry for round opening (dispatch and round 2): C4 open debt checked here via `at_cap`. A round 2 opened by the fold
 (`charge=False`) is charged, and restarts T4, at its first vote launch (CAND-02)."""
        if r in c.opened:
            return True                                       # idempotent on (claim, round): counted once
        if charge and self.at_cap(c, {}):
            return False
        if charge:
            self._charge(c)
            if c.carried:
                self._release_carried(c)
        else:
            c.charge_due = True
        c.round = r
        c.opened_ever = True
        c.opened[r] = self.now if ts is None else ts
        self._ev("round_opened", c.cid, f"{c.owner}:{r}")
        self._set(c, "PENDING", "" if r == 1 else "round2")
        return True

    @staticmethod
    def _derived_critical(c):
        return c.claim_kind == "root_cause" or c.downstream in GUARDED

    def declare(self, ts, owner, critical=False, irrev=False, sev=1, downstream=None,
                supersedes=None, caller=None, label=None, text="", reason="", ext_ref=None, ext=None,
                evidence=(), claim_kind=None, succeeds=None, task="", evidence_hash=None):
        """A new claim id. `supersedes` is only for a PASS found false (no reopen): the old PASS record is never
 touched, it is flagged `pass_superseded_by`. `ext_ref` names a PASS of an earlier session; `ext` is that
 target's folded state {critical, irrev, floor, downstream, lineage_len} (None: unreadable or not PASS, refused).
 Corrections of a non-PASS claim go through amend. Every refusal happens before any state is created."""
        self.expire(ts)
        if supersedes and ext_ref:
            raise ValueError("supersedes and ext_ref are exclusive")
        old = None
        if supersedes:
            old = self.claims[supersedes]
            if old.state != "PASS":
                raise ValueError("only a PASS is superseded; amend a claim that is not PASS")
            if (caller or owner) != old.owner and not _is_main_owner(caller or owner):
                raise ValueError("supersedes target not owned by caller")
            if old.pass_superseded_by is not None:
                raise ValueError("PASS already superseded")
            if not reason:
                raise ValueError("a false-PASS correction needs the reason the PASS was wrong")
            if not self.lineage_room(old):
                self._ev("lineage_cap", old.cid)
                return None
        if ext_ref:
            if not reason:
                raise ValueError("a reference to an earlier claim needs the reason it was wrong")
            if ext is None:
                raise ValueError("ext_ref target unreadable or not PASS")
            if ext_ref.split(":", 1)[0] == self.session:
                raise ValueError("ext_ref names the current session: use supersedes")
            if ext_ref in self.ext_seen:        # refused, never declared without inheritance (R15-A-1: floor laundering)
                raise ValueError("ext_ref target already has a successor")
            if ext.get("lineage_len", 0) >= REV_CAP:
                self._ev("lineage_cap", 0)
                return None
        pred = None
        if succeeds is not None:                     # the fix of a decided claim
            pred = self.claims[succeeds]
            if (supersedes or ext_ref or pred.state in CLOSED or pred.decided not in FIX_DECISIONS
                    or not self.lineage_room(pred)
                    or ((caller or owner) != pred.owner and not _is_main_owner(caller or owner))):
                raise ValueError("succeeds: not a decided fix claim the caller may succeed")
        if (supersedes or ext_ref) and label is not None and any(
                x.label == label and x.state not in CLOSED for x in self.claims.values()):   # session-wide (any owner)
            raise ValueError("label_in_use")
        cid = len(self.claims) + 1
        c = Claim(cid, owner, critical, irrev, _ds(downstream), sev_in=sev, last_ts=ts, declared_at=ts, label=label, text=text,
                  task=task or "", audit_owner=owner, evidence_hash=dict(evidence_hash or {}),
                  evidence=tuple(evidence), claim_kind=claim_kind, declared_crit=bool(critical),
                  declared_irrev=bool(irrev), declared_downstream=_ds(downstream))
        c.critical = c.critical or self._derived_critical(c)
        if not _is_main_owner(owner) and not (self.owner_hold.get(owner) or {}).get("live"):      # a first claim, or a resumed author whose hold ended
            self.owner_hold[owner] = {"opened": ts, "blocks": 0, "stops": 0, "live": True}
        src = old if old is not None else (_Ext(ext) if ext_ref else None)
        if ext_ref:
            c.ext_ref = ext_ref
            self.ext_seen.add(ext_ref)
        if src is not None:
            c.critical, c.irrev = c.critical or src.critical, c.irrev or src.irrev
            c.downstream = src.downstream or c.downstream     # inherited, never replaced
            c.sev_floor = max(c.sev_floor, src.sev_floor, src.sev)
            c.sev_in = max(c.sev_in, c.sev_floor)
            c.lineage_len = self.link_len(old) if old is not None else src.lineage_len + 1
            c.reason = reason
            if old is not None:
                c.predecessor = old.cid
        self.claims[cid] = c
        if old is not None:
            old.pass_superseded_by = cid          # the downstream standing ends here, before the successor is decided
            self._ev("pass_superseded", old.cid, str(cid))
        self._ev("declared", cid)
        if pred is not None:
            self._succeed(pred, c)
        return c

    def _succeed(self, pred, c):
        """`c` is the fix of the decided claim `pred`: `c` keeps the blocking class of `pred`, `pred`'s open debt moves
 to `c.carried` (released immediately if `c` is PASS or PENDING), `c.audit_owner` inherits main if `pred`'s was
 main, and `pred` goes to CORRECTED, cause `superseded`."""
        if c.state != "PASS":                                  # a closed PASS successor keeps its class
            c.critical, c.irrev = c.critical or pred.critical, c.irrev or pred.irrev
            c.sev_floor = max(c.sev_floor, pred.sev_floor, pred.sev)
            c.sev_in = max(c.sev_in, c.sev_floor)
        c.lineage_len = max(c.lineage_len, self.link_len(pred))
        if c.succeeds is None:
            c.succeeds = pred.cid
        c.preds.append(pred.cid)
        pred.successor = c.cid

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

    @staticmethod
    def never_judged(c, current=False):
        """True when no real verdict (other than T2 NOSEAT) ever existed for `c` (current revision only when `current=True`)."""
        if any(v != "NOSEAT" for v in c.seats.values()):
            return False
        if current:
            return True
        for h in c.history:
            d = dict(h)
            if any(v != "NOSEAT" for v in (d.get("verdicts") or ())):
                return False
        return True

    def link_len(self, pred):
        return pred.lineage_len + (0 if self.never_judged(pred) else 1)

    def lineage_room(self, c):
        return self.link_len(c) <= REV_CAP

    @staticmethod
    def step_effective(c, typ):
        h = c.step.get(typ) if isinstance(typ, str) else None
        if h is None:
            return "none"
        return "released" if c.state in CLOSED else h["state"]

    def blocks_target(self, c):
        return (self.blocking(c) and c.downstream is not None and not c.rev_exhausted
                and self.lineage_room(c)
                and self.step_effective(c, c.downstream) not in ("dropped", "released"))

    @staticmethod
    def decision_open(c):
        return c.state in DECIDABLE and not (c.decided and c.state == "AWAITING_MAIN")

    def decision_options(self, c):
        out = []
        if self.decision_open(c):
            if self.lineage_room(c):
                out += ["fix-full", "fix-staged"]
            targeted = self.blocks_target(c)
            if not targeted:
                out += ["contain", "defer"]
            if not self.never_judged(c, current=True) and not targeted:
                out.append("refute")
            if c.downstream is not None:
                out.append("hold-step")
        if self.reaudit_open(c, self):
            out.append("re-audit")
        order = ["fix-full", "fix-staged", "contain", "defer", "refute", "hold-step", "re-audit"]
        return sorted(out, key=lambda o: order.index(o) if o in order else len(order))

    @staticmethod
    def _ref(x):
        """The model id of a ledger id `c<n>` in a record, else None (any other value names no claim)."""
        return int(x[1:]) if isinstance(x, str) and x[:1] == "c" and x[1:].isdigit() else None

    def successor_ok(self, pred, sid, chosen):
        """v18: may decision `chosen` of claim `pred` name claim `sid` (a model id) as its fix?"""
        s = self.claims.get(sid)
        if chosen not in FIX_DECISIONS or pred.state in CLOSED or not self.lineage_room(pred) or s is None or s is pred or s.cid < pred.cid:
            return False
        if not (s.predecessor is None and not s.ext_ref and s.downstream == pred.downstream and pred.successor is None):
            return False
        if s.succeeds is not None:              # one-to-many, each predecessor checked on its own
            if (pred.cid in s.preds or len(s.preds) >= PREDS_MAX
                    or not (_evs(s) & _evs(pred) or not (s.evidence or pred.evidence))):
                return False
        if s.state == "PASS":                                  # issue 6: the audit ended before the decision; no owner limit
            return s.pass_superseded_by is None
        return s.state in ("REGISTERED", "PENDING") and (s.owner == pred.owner or _is_main_owner(s.owner))

    @staticmethod
    def _mat_entry(text, evidence, claim_kind=None, evidence_hash=None):
        d = {"claim": text, "evidence": list(evidence or ()), "claim_kind": claim_kind}
        if evidence_hash is not None:
            d["evidence_hash"] = dict(evidence_hash)
        return d

    @staticmethod
    def _mat_claim(c):
        d = {"text": c.text, "evidence": list(c.evidence or ()), "claim_kind": c.claim_kind}
        if c.evidence_hash:
            d["evidence_hash"] = dict(c.evidence_hash)
        return d

    def register(self, ts, owner, label=None, text="", reason="", claim_id=None, caller=None, evidence=None,
                 critical=None, irrev=None, downstream=None, claim_kind=None, task="", evidence_hash=None,
                 withdraw=None, **kw):
        for k in ("supersedes", "ext_ref"):                    # a padded target is the stripped one (R18-B-3)
            if isinstance(kw.get(k), str):
                kw[k] = kw[k].strip()
        """Registration exchange. Identity is the id; (owner, label) among non-closed claims is only the key that finds
        it (or `claim_id`, for main to amend another owner's claim). Identical text, evidence and metadata return the
        claim; any difference is an amendment and needs a reason. A fresh label with the text and evidence of a
        non-closed claim of the owner is a duplicate (refused with that id)."""
        self.expire(ts)
        if withdraw is not None:
            if claim_id is None or claim_id not in self.claims:
                raise ValueError("withdraw_refused")
            target = self.claims[claim_id]
            if (caller or owner) != target.owner:
                raise ValueError("withdraw_refused")
            if label is not None and label != target.label:
                raise ValueError("withdraw_refused")
            wreason = withdraw.get("reason", "") if isinstance(withdraw, dict) else str(withdraw)
            if self.withdraw(ts, target.cid, caller=caller or owner, reason=wreason) != "ok":
                raise ValueError("withdraw_refused")
            return target
        target = None
        if claim_id is not None and (kw.get("supersedes") or kw.get("ext_ref")):
            raise ValueError("claim_id and supersedes or ext_ref are exclusive")   # a declaration mints a claim, an id names one
        if claim_id is not None:
            target = self.claims[claim_id]
            if label is not None and label != target.label:
                raise ValueError("label disagrees with claim_id")
            if target.state in CLOSED:
                raise ValueError("closed")
        elif not label:
            raise ValueError("label required")
        elif not (kw.get("supersedes") or kw.get("ext_ref")):
            for c in self.claims.values():
                if c.owner == owner and c.label == label and c.state not in CLOSED:
                    target = c
                    break
        if target is not None:
            if target.state in CLOSED:
                raise ValueError("closed")
            ev = tuple(evidence) if evidence is not None else target.evidence
            diff = (_norm(text) != _norm(target.text) or ev != target.evidence
                    or (critical is not None and bool(critical) != target.declared_crit)
                    or (irrev is not None and bool(irrev) != target.declared_irrev)       # DECLARED values, as the fold
                    or (downstream is not None and _ds(downstream) != target.declared_downstream)
                    or (claim_kind is not None and claim_kind != target.claim_kind))
            if not diff:
                return target
            if target.state == "PENDING":
                raise ValueError("amend_pending")
            if target.state == "AWAITING_MAIN" and target.decided and target.decided not in FIX_DECISIONS:
                raise ValueError("amend_decided")
            ck = claim_kind if claim_kind is not None else target.claim_kind
            e_mat = self._mat_entry(text, ev, ck, evidence_hash)
            if not _is_no_claim_exempt(e_mat):
                if not self.never_judged(target) and not is_material(self._mat_claim(target), e_mat):
                    raise ValueError("not_material")
                e_ds = _ds(downstream) if downstream is not None else target.downstream
                for p in self.claims.values():
                    if (p.cid != target.cid and not self.never_judged(p)
                            and (p.task or "") == (task or "") and p.owner == owner
                            and p.downstream == e_ds and not is_material(self._mat_claim(p), e_mat)):
                        raise ValueError("not_material")
            if not reason:
                raise ValueError("a corrected entry under the same id needs a reason")
            out = self.amend(ts, target.cid, caller=caller or owner, text=text, reason=reason, evidence=ev,
                             critical=critical, irrev=irrev, downstream=downstream, claim_kind=claim_kind)
            if out != "ok":
                raise ValueError(out)
            if evidence_hash is not None:
                target.evidence_hash = dict(evidence_hash)
            return target
        for c in self.claims.values():                    # every new claim, a successor included
            if (c.state not in CLOSED and _norm(c.text) == _norm(text)
                    and c.evidence == tuple(evidence or ()) and c.downstream == _ds(downstream)):     # downstream in the key
                if not (kw.get("supersedes") or kw.get("ext_ref")) and (c.owner == owner or _is_main_owner(caller or owner)):
                    return c                                  # the owner or main re-sending it gets the claim back
                raise DuplicateClaim(c.cid)
        e_mat = self._mat_entry(text, evidence or (), claim_kind, evidence_hash)
        exempt = _is_no_claim_exempt(e_mat)
        sup = kw.get("supersedes")
        if sup and not exempt:
            old = self.claims.get(sup)
            if old is not None and old.state == "PASS" and not self.never_judged(old) and not is_material(self._mat_claim(old), e_mat):
                raise ValueError("not_material")
        succ = None
        if not (sup or kw.get("ext_ref")):   # the oldest decided fix claim with this evidence set and downstream
            want = {_norm(x) for x in (evidence or ())}
            succ = next((c.cid for c in self.claims.values() if c.state not in CLOSED and c.decided in FIX_DECISIONS
                         and c.cid not in getattr(self, "_succ_named", ())
                         and self.lineage_room(c)
                         and ((caller or owner) == c.owner or _is_main_owner(caller or owner))
                         and {_norm(x) for x in c.evidence} == want
                         and c.downstream == _ds(downstream)), None)
            if succ is not None and not exempt:
                pred = self.claims[succ]
                if not self.never_judged(pred) and not is_material(self._mat_claim(pred), e_mat):
                    raise ValueError("not_material")
            if not exempt:
                e_ds = _ds(downstream)
                for p in self.claims.values():
                    if (not self.never_judged(p) and (p.task or "") == (task or "") and p.owner == owner
                            and p.downstream == e_ds and not is_material(self._mat_claim(p), e_mat)):
                        raise ValueError("not_material")
        return self.declare(ts, owner, critical=bool(critical), irrev=bool(irrev), downstream=downstream,
                            label=label, text=text, reason=reason, evidence=evidence or (), claim_kind=claim_kind,
                            caller=caller, succeeds=succ, task=task, evidence_hash=evidence_hash, **kw)

    def register_batch(self, ts, owner, entries, caller=None):
        """A batch of registration entries (dicts of `register` keywords) validated as a whole and applied in order: a repeated label or claim_id within the batch is refused `label`, a repeated `ext_ref`
 `ext_ref`, a repeated `supersedes` target `supersedes`, the same text and evidence under another label
 `duplicate`, an entry identical to a registered claim of its label is a no-op that returns that claim (its
 siblings are minted: the retry of a partly written batch), and when ANY entry is refused nothing at all is registered (the
 model is unchanged). Returns the claims, in entry order."""
        import copy
        seen_label, seen_id, seen_target, seen_content = set(), set(), {"supersedes": set(), "ext_ref": set()}, set()
        for e in entries:
            lb, ci = e.get("label"), e.get("claim_id")
            if (lb is not None and lb in seen_label) or (ci is not None and ci in seen_id):
                raise ValueError("label")
            key = (_norm(e.get("text", "")), tuple(_norm(x) for x in (e.get("evidence") or ())), _ds(e.get("downstream")))
            if _norm(e.get("text", "")) and key in seen_content:      # two entries of one batch with one key: `duplicate` (the owner idempotence of
                raise DuplicateClaim(None)                              # `register` is for a claim that existed before the call, )
            seen_content.add(key)
            seen_label.add(lb) if lb is not None else None
            seen_id.add(ci) if ci is not None else None
            for field, seen in seen_target.items():      # one successor per PASS, also inside one batch (R17-A-1)
                v = e.get(field)
                if v:
                    if v in seen:
                        raise ValueError(field)
                    seen.add(v)
        self.expire(ts)
        named = set()          # a decided claim that an entry of the batch re-sends or amends under its own id (its
        for e in entries:      # claim_id, its label, or the re-sent text, evidence and downstream) gets no successor in that batch
            if e.get("supersedes") or e.get("ext_ref"):
                continue
            if e.get("claim_id") is not None:
                named.add(e["claim_id"])
                continue
            t = next((c for c in self.claims.values() if c.owner == owner and c.label == e.get("label") and c.state not in CLOSED), None)
            t = t or next((c for c in self.claims.values() if c.state not in CLOSED and _norm(c.text) == _norm(e.get("text", ""))
                           and c.evidence == tuple(e.get("evidence") or ()) and c.downstream == _ds(e.get("downstream"))
                           and (c.owner == owner or _is_main_owner(caller))), None)
            if t is not None:
                named.add(t.cid)
        self._succ_named = named
        try:
            trial = copy.deepcopy(self)
            for e in entries:
                trial.register(ts, owner, caller=caller, **e)           # raises on the first refused entry
            return [self.register(ts, owner, caller=caller, **e) for e in entries]
        finally:
            self._succ_named = ()

    def reply_kind(self, ts, owner, entries, caller=None):
        """Message kind of a registration batch that no guard refuses, read BEFORE it is applied: per entry, a fresh label, a supersede or an `ext_ref` is a write; an
 entry identical to the non-closed claim of its label is `same` first in every state (a REGISTERED claim) or
 `same_stuck` (any other state); a changed one is an amendment. A batch that writes something is `superseded`,
 else `amended`, else `registered`; one that writes nothing is `unchanged` when some entry is `same` and
 `not_registered` when every entry is `same_stuck`."""
        self.expire(ts)
        got = set()
        for e in entries:
            target = None
            if not (e.get("supersedes") or e.get("ext_ref")):
                for c in self.claims.values():
                    if c.owner == owner and c.label == e.get("label") and c.state not in CLOSED:
                        target = c
                        break
            if target is None and not (e.get("supersedes") or e.get("ext_ref")):
                for c in self.claims.values():              # the duplicate the owner or main re-sends is `same`
                    if (c.state not in CLOSED and _norm(c.text) == _norm(e.get("text", "")) and c.evidence == tuple(e.get("evidence") or ())
                            and c.downstream == _ds(e.get("downstream")) and (c.owner == owner or _is_main_owner(caller))):
                        got.add("same" if c.state == "REGISTERED" else "same_stuck")
                        target = c
                        break
                if target is not None:
                    continue
            if target is None:
                got.add("supersede" if (e.get("supersedes") or e.get("ext_ref")) else "new")
                continue
            ev = tuple(e["evidence"]) if e.get("evidence") is not None else target.evidence
            diff = (_norm(e.get("text", "")) != _norm(target.text) or ev != target.evidence
                    or (e.get("critical") is not None and bool(e["critical"]) != target.declared_crit)
                    or (e.get("irrev") is not None and bool(e["irrev"]) != target.declared_irrev)
                    or (e.get("downstream") is not None and _ds(e["downstream"]) != target.declared_downstream)
                    or (e.get("claim_kind") is not None and e["claim_kind"] != target.claim_kind))
            got.add("amend" if diff else ("same" if target.state == "REGISTERED" else "same_stuck"))
        for out, kind in (("supersede", "superseded"), ("amend", "amended"), ("new", "registered")):
            if out in got:
                return kind
        if "same" in got:
            return "unchanged"
        return "not_registered" if "same_stuck" in got else None

    def amend(self, ts, cid, caller=None, text=None, reason="", critical=None, irrev=None, downstream=None,
              evidence=None, claim_kind=None):
        """Fold-level application of an `amended` row (`Model.register` refuses live `PENDING` amends as `amend_pending` and decided non-`fix-*`
        `AWAITING_MAIN` amends as `amend_decided`; `PASS` is frozen, and historic `PENDING` replay rows still void the open round)."""
        self.expire(ts)
        c = self.claims[cid]
        eff_caller = caller or c.owner
        if eff_caller != c.owner and not _is_main_owner(eff_caller):
            return "refused-owner"
        if c.state in CLOSED:
            return "frozen" if c.state == "PASS" else "closed"
        if not reason or not reason.strip():
            return "refused-reason"
        if (critical is False and c.declared_crit) or (irrev is False and c.declared_irrev):
            return "refused-floor"                            # floors compare the DECLARED flags
        if c.opened_ever and ((downstream is not None and _ds(downstream) != c.declared_downstream)
                              or (claim_kind is not None and claim_kind != c.claim_kind)):
            return "refused-label"
        if c.amends >= AMEND_CAP:
            if c.rev_exhausted:
                return "cap-repeat"                       # already exhausted: refused, nothing moves (R47)
            c.rev_exhausted = True
            if c.state == "PENDING":
                c.round_void = True                       # the open round is voided: no late quorum (R47)
            if c.state != "AWAITING_MAIN":
                self._set(c, "AWAITING_MAIN", "revision-cap")
                self._handoff_claim(c)
            return "cap"
        outcome = "VOIDED" if c.state == "PENDING" else c.state
        c.history.append(self._entry(c, outcome))
        c.revision += 1
        c.amends += 1
        if text is not None:
            c.text = text
        c.reason = reason
        if evidence is not None:
            c.evidence = tuple(evidence)
        c.declared_crit = c.declared_crit or bool(critical)
        c.critical = c.critical or bool(critical)
        c.irrev = c.irrev or bool(irrev)
        c.declared_irrev = c.declared_irrev or bool(irrev)
        if downstream is not None:
            c.declared_downstream = _ds(downstream)
        if not c.opened_ever:
            if downstream is not None and not ((c.predecessor or c.ext_ref) and c.downstream is not None):
                c.downstream = _ds(downstream)                   # an inherited downstream is never replaced (R25); `none` is no agent (F-2)
            if claim_kind is not None:
                c.claim_kind = claim_kind
        c.critical = c.critical or self._derived_critical(c)    # recomputed at every revision, sticky
        c.sev_floor = max(c.sev_floor, c.sev)              # a FAIL severity becomes a floor: only rises
        c.sev = 1
        c.round, c.opened, c.seats, c.launched, c.votes = 0, {}, {}, set(), {}
        c.charge_due = False
        c.charged_rev = 0
        c.quorate, c.round_void, c.decided, c.mhold, c.mhold_done = False, False, "", None, False
        c.rej, c.rec_seen = 0, set()
        c.findings = []
        self._ev("amend", cid, f"rev={c.revision}|crit={int(c.critical)}|irrev={int(c.irrev)}|floor={c.sev_floor}")
        h = self.owner_hold.get(c.owner)
        if h is not None and h["live"]:
            h["stops"] = 0                                # an accepted amendment restarts the hold's ceiling count (fold `_amended`)
            h["blocks"] = 0
        self._set(c, "REGISTERED", "amended")
        return "ok"

    def dispatch(self, ts, cid, caller=None):
        self.expire(ts)
        c = self.claims[cid]
        if caller is not None and caller != c.owner and not _is_main_owner(caller):
            return "refused"
        if c.state != "REGISTERED":
            return "ignored"        # open round, or not re-dispatchable: declare a new claim
        is_agent_ao = bool(c.audit_owner) and not _is_main_owner(c.audit_owner)
        if is_agent_ao and self.lifetime.get(self._lifetime_key(c), 0) >= C9_LIFETIME:
            return "lifetime_cap"
        return "ok" if self.open_round(c, 1) else "round_cap"

    def dispatch_batch(self, ts, cids, caller=None, proved=False):
        """Second dispatch of an id batch: identity and state validated whole-batch; C9 lifetime
 cap (`refused-lifetime-cap`) and C4 open-debt cap (`refused-round-cap`) refuse whole without orphaning claims."""
        self.expire(ts)
        if len(set(cids)) != len(cids):
            return "refused-label"                    # a repeated claim_id within one batch is `label` (R17-A-1, as the guard)
        for cid in cids:
            if cid not in self.claims:
                return "refused-unknown"
        if caller is not None and not _is_main_owner(caller) and any(self.claims[cid].owner != caller for cid in cids):
            return "refused-owner"
        if any(self.claims[cid].state != "REGISTERED" for cid in cids):
            return "refused-no-eligible"
        if not proved:
            return "unproved"                         # BD-2: no round opens at the call; the first vote launch opens it
        lt_taken = {}
        for cid in cids:
            c = self.claims[cid]
            lk = self._lifetime_key(c)
            is_agent_ao = bool(c.audit_owner) and not _is_main_owner(c.audit_owner)
            if is_agent_ao and self.lifetime.get(lk, 0) + lt_taken.get(lk, 0) >= C9_LIFETIME:
                return "refused-lifetime-cap"
            lt_taken[lk] = lt_taken.get(lk, 0) + 1
        taken = {}
        for cid in cids:
            c = self.claims[cid]
            if self.at_cap(c, taken):
                return "refused-round-cap"
            k = self._debt_key(c)
            taken[k] = taken.get(k, 0) + 1
            for kc, amt in c.carried.items():
                taken[kc] = taken.get(kc, 0) - amt
        return [self.dispatch(ts, cid, caller) for cid in cids]

    def launch(self, ts, cid, launcher="dispatcher", conforming=True, proved=True):
        """Reviewer launch. Only a launch by the dispatcher into an open round is a vote seat; any other launcher is
 recorded `unmatched` (never a seat). The seat cap counts vote seats of (claim, revision, round) only."""
        self.expire(ts)
        c = self.claims[cid]
        if launcher != "dispatcher":                  # the launcher check skips the header checks, whatever the round state
            self._ev("unmatched", cid, "launcher:" + str(launcher))
            return "unmatched"
        if c.state == "REGISTERED" and conforming:     # lazy round open ( (c)): round 1 opens at the first conforming launch
            if not self.open_round(c, 1, ts):
                return "denied-round" if proved else "unmatched"
        if c.state != "PENDING":                     # launch kind `round`: no open round at the header's (claim, revision, round)
            if proved:
                return "denied-round"                 # launch_denied(round) where deny delivery is proved
            self._ev("unmatched", cid, "round")
            return "unmatched"                        # unproved: allowed as a non-vote, unmatched(launch_round)
        if not conforming:                    # prompt differs from the hook-built prompt: never a vote
            if proved:
                return "denied-mismatch"      # deny delivery proved for this combination: the author sees the deny
            self._ev("unmatched", cid, "prompt_mismatch")
            return "unmatched"                # unproved: downgraded, recorded, not a seat
        if c.votes.get(c.round, 0) >= SEAT_CAP:
            if proved:
                return "denied-seat-cap"      # a non-conforming kind like the others: denied where delivery is proved
            self._ev("unmatched", cid, "seat_cap")
            return "unmatched"                # unproved: allowed as a non-vote, recorded `unmatched(launch_seat_cap)`
        if c.charge_due:                      # the first vote launch of a fold-opened round 2 pays its C4 charge
            if self.at_cap(c, {}):
                return "denied-round" if proved else "unmatched"
            c.charge_due = False
            self._charge(c)
        c.votes[c.round] = c.votes.get(c.round, 0) + 1
        c.launched.add(c.round)              # audit-only: never restarts T1
        return "vote"

    def _round_seats(self, c):
        return {s: v for (r, s), v in c.seats.items() if r == c.round}

    def verdict(self, ts, cid, rnd, seat, v, prompt_ok=True, rev=CURRENT, finding=None):
        """`prompt_ok` is the recorder's fact (the reviewer's own first prompt equals the hook-built prompt for the
 (claim, revision, round)); False (an author-built or altered prompt) is recorded `unmatched`, never counted.
 A verdict binds to the revision it judged: one for an earlier revision is audit-only."""
        self.expire(ts)
        c = self.claims[cid]
        key = (rnd, seat)
        if rev is CURRENT:
            rev = c.revision
        if rev is None or rev != c.revision:          # no revision, or another one: audit-only (K1)
            self._ev("late_verdict", cid, v + ":rev" + str(rev))
            return
        if not prompt_ok:
            self._ev("unmatched", cid, v)
            return
        if (rnd != c.round or c.decided or c.state in CLOSED or c.state == "FAIL" or c.quorate
                or c.round_void):
            self._ev("late_verdict", cid, v)           # audit-only
            return
        if c.state == "PENDING":
            if key not in c.seats:                 # the finding of an accepted verdict only: an audit-only verdict (late,
                c.seats[key] = v                   # another revision, an unproved prompt) stores none, as the fold does
                if finding:
                    c.findings.append(finding)
            c.last_ts = ts
            self._eval(c)
        elif c.state in ("ORPHANED", "UNRESOLVED", "AWAITING_MAIN"):
            if c.seats.get(key) in (None, "NOSEAT") and v != "NOSEAT":
                # a round holds at most 3 counted seats (W18): a late answer takes the place of a never-answered seat
                # (a NOSEAT slot T2 wrote); with no such slot left it is a 4th seat and audit-only, whatever the state
                slot = next((k for k in sorted(c.seats) if k[0] == c.round and c.seats[k] == "NOSEAT"), None)
                if key not in c.seats and slot is None:
                    self._ev("late_verdict", cid, v)
                    return
                if key not in c.seats:
                    del c.seats[slot]
                c.seats[key] = v
                if finding:
                    c.findings.append(finding)
                self._recompute_late(c)

    def _quorum(self, c):
        seats = self._round_seats(c)
        conf = sum(1 for v in seats.values() if v == "CONFIRM")
        ref = sum(1 for v in seats.values() if v == "REFUTE")
        return ("PASS" if conf >= 2 else "FAIL" if ref >= 2 else None), len(seats)

    def _eval(self, c):
        q, n = self._quorum(c)
        if q:
            c.quorate = True
        if q == "PASS":
            self._set(c, "PASS", "quorum")
        elif q == "FAIL":
            c.sev = max(c.sev_in, c.sev_floor)
            self._set(c, "FAIL", "quorum")
        elif n >= 3:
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
            c.sev = max(c.sev_in, c.sev_floor)
            self._set(c, "FAIL", "late-quorum")

    # ---- author ---------------------------------------------------
    def corrected(self, ts, cid):
        """Closes only a non-blocking FAIL S2 (J5)."""
        self.expire(ts)
        c = self.claims[cid]
        if c.state != "FAIL" or c.sev != 2:
            return "refused"
        if self.blocking(c):
            return "needs-amend"
        self._set(c, "CORRECTED", "corrected")
        return "closed"

    def acknowledged(self, ts, cid):
        self.expire(ts)
        c = self.claims[cid]
        if c.state == "FAIL" and c.sev == 1 and not self.blocking(c):
            self._set(c, "DEFERRED", "acknowledged")
            return "closed"
        return "refused"

    def refuted(self, ts, cid, ref="disposition"):
        """Author closes non-blocking judged S1/S2 FAIL claim as REFUTED."""
        self.expire(ts)
        c = self.claims[cid]
        if c.state != "FAIL" or c.sev not in (1, 2) or self.blocking(c) or self.never_judged(c, current=True):
            return "refused"
        c.refute_ref = ref
        self._set(c, "REFUTED", "refuted")
        return "closed"

    def withdraw(self, ts, cid, caller=None, reason=""):
        """Author withdraws a REGISTERED or PENDING claim that was never judged and carries no predecessor debt."""
        self.expire(ts)
        c = self.claims[cid]
        if (caller or c.owner) != c.owner:
            return "refused"
        if c.state not in ("REGISTERED", "PENDING"):
            return "refused"
        if not self.never_judged(c) or any(amt > 0 for amt in c.carried.values()):
            return "refused"
        if not _text(reason):
            return "refused"
        if c.state == "PENDING":
            c.round_void = True
            c.charge_due = False
        self._set(c, "CORRECTED", "withdrawn")
        return "ok"

    def release_hold(self, owner):
        """The hand-off: the hold ends, REGISTERED claims are orphaned, a PENDING claim that never had a vote seat is
 ORPHANED(never-audited) releasing only `charged_rev`, UNRESOLVED, grade 2 or 3 (or blocking) FAIL and the other
 no-vote PENDING claims go to AWAITING_MAIN; open debt moves to `<session>:main`."""
        self.owner_hold[owner]["live"] = False
        for c in self.claims.values():
            if c.owner != owner or c.state in CLOSED:
                continue
            if c.state == "REGISTERED":
                self._set(c, "ORPHANED", "never-dispatched")
                self._handoff_claim(c)
            elif c.state == "PENDING" and self.never_audited(c):
                self._release(c, "never-audited")
                self._set(c, "ORPHANED", "never-audited")       # no reviewer ever judged it; main may take re-audit
                self._handoff_claim(c)
            elif (c.state == "UNRESOLVED" or (c.state == "FAIL" and (c.sev >= 2 or self.blocking(c)))
                  or (c.state == "PENDING" and not c.votes.get(c.round))):       # DEF- an idle round has nobody to wait for
                self._set(c, "AWAITING_MAIN", "handed")
                self._handoff_claim(c)
            elif c.state == "PENDING":
                self._handoff_claim(c)
        self.expire(self.now)

    def count_block(self, owner, free=False):
        """One block of the hold: `block`, or `ceiling` (the stop is released unverified) when the hold has already blocked AUTHOR_CEILING
 times. Every block counts toward the ceiling (`stops`) except a free block (an open round that has a vote seat): it counts toward neither
 `stops` nor the C1 `blocks` (T4 bounds it)."""
        h = self.owner_hold[owner]
        if h["stops"] >= AUTHOR_CEILING:
            self.release_hold(owner)
            return "ceiling"
        if not free:                                   # a free block (a round with a vote seat) counts toward neither `blocks` nor `stops`
            h["stops"] += 1
            h["blocks"] += 1
        return "block"

    def wait_end(self, owner, handback=False):
        """The end of the in-hook wait for an open round that has a vote seat: a free block, or the ceiling release. With `handback` (the
 author already delivered its one-shot SubagentHandback, no running child) the claim goes to main instead: `idle-after-report`
 (RCA fix 2), no counted block."""
        if handback:
            self.release_hold(owner)
            return "idle-after-report"
        return "freeblock" if self.count_block(owner, free=True) == "block" else "ceiling"

    def registered_by_main(self, name, since=None):
        """Has main a claim that `name` names (id `c<n>`, label or text, whitespace and case folded)? With `since` only a claim declared at
 or after `since` that is not decided (closed or in a block state) counts; with `since` None any claim of main counts."""
        want = _norm(name).casefold()
        head = _norm(name.split(":", 1)[0]).casefold() if ":" in name else ""     # MODEL REV 32: `<label>: <text>` names its label
        for c in self.claims.values():
            if not _is_main_owner(c.owner):
                continue
            if since is not None and (c.declared_at < since or c.state in CLOSED | BLOCK_STATES_S3):
                continue
            lab = _norm(c.label).casefold()
            if want and (name == f"c{c.cid}" or want == lab or want == _norm(c.text).casefold() or (head and head == lab)):
                return True
        return False

    def author_stop(self, ts, owner, defect=False, background=False, handback=False, names=None, live=False, dispatcher=False):
        """The answer of a stop whose return the model does not read (an admissible one), `defect`: the return has a defect of its own (G18:
 the return is judged whether or not a claim is outstanding). `wait` (open round with a seat; `wait_end` is its end), `idle` (open
 round, no seat: a counted block), `block` (a defect, counted), `noclaim` (G14: the author owns no claim, counted), `ceiling` (the
 safety ceiling), `t4` (T4 backstop) or `release` (nothing outstanding, or a hold that already ended). Main has no hold.
 `background`: a child of the author still runs (BD-4), so an open round with no seat is a `wait` too, not an idle block.
 `handback`: the author already delivered its one-shot SubagentHandback (NF-03): with no running child, an open round with no seat,
 and else a REGISTERED claim (no round: the dispatcher launched no reviewer) or an UNRESOLVED one, is handed to main at once, `idle-after-report` (the
 hand-off of `release_hold`, no counted block).
 `names`: an author that owns no claim and cannot register names these claims for main (v16, ): `registered-by-main` when
 main has registered every one since the hold opened, else `needs-main` (the hand-off, no counted block); an empty or absent list is
 the `noclaim` block.
 `live` (D8-2): a non-audit child of the author runs and the wall bound `T5_bg_hold_s` is not spent: an author that owns a claim is held
 with a free `bg-live` block, counted nowhere and never released by the C8 ceiling, also when its hold had ended; T4 (a PENDING claim past
 `AUTHOR_WAIT_MAX` on a live hold) still hands to main first. An author that owns no claim and has a live child returns `bg-live` (after
 its hold is created; check LOW of C2b), never `noclaim`.
 `dispatcher` (C2b D8-2): the dispatcher the author launched is live: the three `idle-after-report` routes do not fire; an idle
 round and a delivered-handback REGISTERED/UNRESOLVED claim answer `wait` (the decider waits once, then a free `author-round-open`
 block, never a count; the dispatcher's own wall bounds end it)."""
        self.expire(ts)
        if _is_main_owner(owner):
            return "release"
        h = self.owner_hold.get(owner)
        if h is not None and not h["live"] and not live:
            return "release"
        mine = [c for c in self.claims.values() if c.owner == owner]
        if h is None or not mine:
            if h is None:
                h = self.owner_hold[owner] = {"opened": ts, "blocks": 0, "stops": 0, "live": True}
            if live:
                return "bg-live"
            if names:
                left = [n for n in dict.fromkeys(names) if not self.registered_by_main(n, since=h["opened"])]
                if left:
                    self.needs_main[owner] = {"names": left[:50], "blocks": 0}
                    self.release_hold(owner)
                    return "needs-main"
                h["live"] = False
                return "registered-by-main"
            return "noclaim" if self.count_block(owner) == "block" else "ceiling"
        pending = any(c.state == "PENDING" for c in mine)
        if pending and h["live"] and ts - h["opened"] >= AUTHOR_WAIT_MAX:       # T4 backstop passed: hold is released
            self.release_hold(owner)
            return "t4"
        if live:
            return "bg-live"
        if pending:
            if background or dispatcher or not all(not c.votes.get(c.round) for c in mine if c.state == "PENDING"):
                return "wait"
            if handback:
                self.release_hold(owner)
                return "idle-after-report"
            return "idle" if self.count_block(owner) == "block" else "ceiling"
        if dispatcher and handback and not background and any(c.state in ("REGISTERED", "UNRESOLVED") for c in mine):
            return "wait"                                                       # C2b: a live dispatcher is not idle
        if handback and not background and any(c.state in ("REGISTERED", "UNRESOLVED") for c in mine):   # UNRESOLVED too
            self.release_hold(owner)
            return "idle-after-report"
        defects = [c for c in mine if c.state in ("REGISTERED", "UNRESOLVED", "FAIL")]
        if defects or defect:
            return "block" if self.count_block(owner) == "block" else "ceiling"
        h["live"] = False
        return "release"

    # ---- main -----------------------------------------------------
    def main_stop(self, ts, turn=None, records=(), headless=False):
        """One call per main Stop invocation (`turn` is ignored: prompt_id does not separate Stop retries).
 Returns True when S5 blocks. C3 counts S5's own blocks per target; a Stop S5 does not block counts nothing (an exec message,
 a step note and an `already_decided` refusal are no block).
 `records` are the (claim id or None, record dict) pairs of the decision carrier, judged first, in order; a hold
 that accepted a decision is not charged; a rejection is charged to the hold it addresses (one block per hold per
 Stop), else (also past the budget, G29) counted on the `rej` of its claim or, naming no claim, to the session budget `norec`."""
        self.expire(ts)
        blocked = False
        info = {"accepted": [], "rejected": [], "exec": 0, "exec_skipped": 0, "skipped": 0, "step_notes": []}
        fresh = set()                                   # step HOLDs opened by a decision of this Stop: not counted yet (F08)
        rej_claims, noclaim = [], 0
        for cid, rec in records:
            out = self.record_outcome(ts, cid, rec, fresh)
            if out[0] == "skip":
                info["skipped"] += 1
            elif out[0] == "accept":
                info["accepted"].append((cid, out[1]))
                if headless:
                    info["exec_skipped"] += 1
                else:
                    info["exec"] += 1
            else:
                info["rejected"].append((cid, out[1]))
                if cid in self.claims:
                    if out[1] != "already_decided":         # F-16b: written, but no block and no budget spent
                        rej_claims.append(cid)
                else:
                    noclaim += 1
        covered = set()
        hold_counted = set()                            # claims whose main-hold block of this Stop carries their refusal text (G29)
        for c in self.claims.values():
            if c.state in CLOSED:
                continue
            for typ, h in c.step.items():
                if h["state"] == "open" and (c.cid, typ) not in fresh:
                    if h["blocks"] < HOLD_BLOCKS:
                        if c.state in DECIDABLE and not (c.decided and c.state == "AWAITING_MAIN"):
                            h["blocks"] += 1
                            blocked = True
                        elif not h.get("noted"):            # F-6: nothing to decide: one note per (claim, type), no block, no count
                            h["noted"] = True
                            info["step_notes"].append((c.cid, typ))
                    else:
                        self._step_expire(c, typ)
            if self._live(c.owner):
                continue                       # an author hold is live: not main's yet
            if c.state == "FAIL" and c.sev == 1 and not self.blocking(c):
                self._set(c, "DEFERRED", "hook-rule")
                continue
            if c.state == "FAIL" and (c.sev >= 2 or self.blocking(c)):
                self._set(c, "AWAITING_MAIN", "handed-main")
                self._handoff_claim(c)
            if c.state == "UNRESOLVED":
                self._set(c, "AWAITING_MAIN", "handed-main")
                self._handoff_claim(c)
            if (c.state in ("AWAITING_MAIN", "ORPHANED") and not c.mhold_done and not c.decided
                    and (c.state == "AWAITING_MAIN" or self.blocking(c))):
                covered.add(c.cid)
                h = c.mhold if c.mhold is not None else {"blocks": 0}
                c.mhold = h
                if h["blocks"] < HOLD_BLOCKS:
                    h["blocks"] += 1
                    hold_counted.add(c.cid)
                    blocked = True
                else:
                    c.mhold, c.mhold_done = None, True
                    self._set(c, "ORPHANED", "no-decision")
        for cid in dict.fromkeys(rej_claims):
            c = self.claims[cid]
            if cid not in hold_counted:                 # G29: past the budget a refusal is still one counted, delivered block
                c.rej += 1
                blocked = True
        if noclaim and not covered and self.norec < HOLD_BLOCKS:
            self.norec += 1
            blocked = True
        info["register"] = []                         # v16: a needs-main hand-off blocks main until it has registered every name
        for owner, e in self.needs_main.items():
            left = [n for n in e["names"] if not self.registered_by_main(n)]
            if left and e["blocks"] < HOLD_BLOCKS:
                e["blocks"] += 1
                info["register"].append((owner, e["blocks"], left))
                blocked = True
        self.stop_info = info                           # F-16a: `info["exec"]` is told in the message and never blocks
        return blocked

    @staticmethod
    def _rec_key(rec):
        return json.dumps(rec, sort_keys=True, default=str)

    def record_outcome(self, ts, cid, rec, fresh=None):
        """One record of the carrier: ('skip',), ('accept', chosen) or ('reject', why). `cid` None is a record that names no
 claim (unparseable carrier or record). A refusal clears nothing (R13)."""
        if cid is None or not isinstance(rec, dict):
            return ("reject", "record_shape")
        c = self.claims.get(cid)
        if c is None:
            return ("reject", "unknown_claim")
        key = self._rec_key(rec)
        if key in c.rec_seen:
            return ("skip",)
        c.rec_seen.add(key)
        reaudit = rec.get("chosen") == "re-audit" and self.reaudit_open(c, self)
        holdfix = "successor" in rec and self.hold_fix_open(c, rec.get("chosen"), self._ref(rec["successor"]))
        why, chosen, extra = self._judge(c, rec, ignore_decided=reaudit or holdfix)
        if why is None and chosen == "re-audit" and not self.reaudit_open(c, self):
            why = "reaudit_refused"                 # RC-S2: the ladder judges names only; the re-audit guard is the fold's
        if why is None and "successor" in rec:
            if not self.successor_ok(c, self._ref(rec["successor"]), chosen):
                why = "successor_invalid"           # v18
            else:
                extra = {**extra, "successor": self._ref(rec["successor"])}
        if why:
            return ("reject", why)
        self._accept(c, ts, chosen, extra, fresh)
        return ("accept", chosen)

    @staticmethod
    def never_audited(c):
        """No vote seat in any round, never quorate, no seat with an answer (only the T2 NOSEAT fill)."""
        return not any(c.votes.values()) and not c.quorate and all(v == "NOSEAT" for v in c.seats.values())

    @classmethod
    def reaudit_open(cls, c, model=None):
        """RC-S2, BD-10, 2A: re-audit applies to a resting claim (AWAITING_MAIN or ORPHANED; a ceiling orphan once its owner has
 room under MAX_ROUNDS) that was never audited, undecided or decided fix-full or fix-staged (a decided fix with no executable path)."""
        room = model is not None and not model.at_cap(c, {})
        return (c.state in ("AWAITING_MAIN", "ORPHANED") and (c.cause != "ceiling" or room) and cls.never_audited(c)
                and c.decided in ("", "fix-full", "fix-staged"))

    def _reaudit(self, c):
        """The claim is REGISTERED again with its seatless rounds void; a new main-decision episode."""
        c.round, c.opened, c.seats, c.launched, c.votes = 0, {}, {}, set(), {}
        c.charge_due, c.round_void = False, False
        c.mhold, c.mhold_done, c.decided = None, False, ""
        self._set(c, "REGISTERED", "re-audit")

    def hold_fix_open(self, c, chosen, sid):
        """Issue 33 change 4a + stall-review Item 3.2: a hold-step, fix-full or fix-staged decided claim may be decided fix-full or fix-staged naming a PASS successor `successor_ok` accepts."""
        s = self.claims.get(sid)
        return (c.decided in ("hold-step", "fix-full", "fix-staged") and c.state == "AWAITING_MAIN" and chosen in FIX_DECISIONS and s is not None
                and s.state == "PASS" and self.successor_ok(c, sid, chosen))

    def _judge(self, c, rec, ignore_decided=False):
        """The validation order of plan section 8: the first failure decides `why`. `ignore_decided`: a re-audit record of a claim that
 `reaudit_open` admits is judged as undecided (BD-10)."""
        if c.state in ("DEFERRED", "CORRECTED", "REFUTED") and not ignore_decided:
            return ("already_decided", None, None)
        if c.state not in DECIDABLE:
            return ("not_decidable", None, None)
        if c.decided and c.state == "AWAITING_MAIN" and not ignore_decided:
            return ("already_decided", None, None)
        options = rec.get("options")
        if not isinstance(options, list) or any(not isinstance(o, dict) for o in options):
            return ("record_shape", None, None)
        blk = self.blocking(c)
        blocks_target = self.blocks_target(c)
        refutable = not self.never_judged(c, current=True)
        lineage_room = self.lineage_room(c)
        kind, detail = select([{**o, "option": o.get("option")} for o in options], c.irrev, blocks_target,
                              c.downstream is not None, refutable=refutable, lineage_room=lineage_room)
        if kind == "malformed":
            why = {"empty": "empty_options", "option": "option_name", "duplicate": "duplicate_option", "enum": "enum_value",
                   "reversible": "reversible_type", "no_eligible": "no_eligible"}[detail]
            return (why, None, None)
        chosen = rec.get("chosen")
        names = [o["option"] for o in options]
        winner = detail if kind == "winner" else "hold-step"
        if not (kind == "hold-step" and chosen == "hold-step") and chosen not in names:
            return ("chosen_missing", None, None)
        if chosen != winner:
            return ("winner_mismatch", None, None)
        dtype = rec.get("downstream_type")
        if chosen == "hold-step" and dtype is None:
            dtype = c.downstream                       # an absent type defaults to the claim's downstream agent (I-03)
        if chosen == "hold-step" and (not isinstance(dtype, str) or not dtype or dtype != c.downstream):
            return ("hold_step_type", None, None)
        if chosen == "refute":
            if "contain" in rec or "ref" in rec:
                return ("record_shape", None, None)
            refute_opt = next((o for o in options if o.get("option") == "refute"), None)
            if refute_opt is None or not _text(refute_opt.get("reason")):
                return ("record_shape", None, None)
            if "successor" in rec:
                return ("successor_invalid", None, None)
        containment, revisit = rec.get("containment"), rec.get("revisit")
        risk = None
        if kind == "winner":
            win = next(o for o in options if o["option"] == winner)
            risk = win["risk"]
            if risk == "MED" and not _text(containment):
                return ("med_no_containment", None, None)
        if chosen in ("contain", "defer", "refute") and blk and not (_text(containment) and _text(revisit)):
            return ("containment_required", None, None)
        return (None, chosen, {"dtype": dtype if chosen == "hold-step" else None, "accepted_risk": risk == "MED",
                               "forced": kind == "hold-step", "containment": containment if isinstance(containment, str) else ""})

    def _accept(self, c, ts, chosen, extra, fresh):
        if chosen == "re-audit":
            self._reaudit(c)
            return
        c.mhold, c.mhold_done = None, True
        if chosen in ("fix-full", "fix-staged"):
            c.decided = chosen
            self._set(c, "AWAITING_MAIN", "decided")
            if extra.get("successor") is not None:             # v18: the fix registered before the decision closes the claim
                self._succeed(c, self.claims[extra["successor"]])
        elif chosen in ("contain", "defer"):
            c.decided = chosen
            self._set(c, "DEFERRED", chosen)
        elif chosen == "refute":
            c.decided = chosen
            if _text(extra.get("containment")):
                c.contain = True
            c.refute_ref = extra.get("refute_ref", f"decision:{c.cid}")
            self._set(c, "REFUTED", chosen)
        else:
            c.decided, c.dtype = chosen, extra["dtype"]
            self._set(c, "AWAITING_MAIN", "decided")
            c.step[extra["dtype"]] = {"opened": ts, "blocks": 0, "state": "open"}
            if fresh is not None:
                fresh.add((c.cid, extra["dtype"]))

    def _turn(self, ts):
        """Rev 38: the 1-based number of the claim-decisions turn of an accepted decision (a turn is one distinct time)."""
        if not self.dturns or self.dturns[-1] != ts:
            self.dturns.append(ts)
        return len(self.dturns)

    def decision(self, ts, cid, option, dtype=None, containment=None, revisit=None, successor=None, reason=None):
        """Validation first: a refused or malformed decision never clears a hold. `successor` (a model id): v18."""
        self.expire(ts)
        c = self.claims[cid]
        if option not in OPTIONS:
            return "malformed"
        if option == "re-audit":
            if not self.reaudit_open(c, self):
                return "refused"
            self._turn(ts)
            self._reaudit(c)
            return "ok"
        if c.state not in DECIDABLE or (c.decided and c.state == "AWAITING_MAIN" and not self.hold_fix_open(c, option, successor)):
            return "refused"
        if option in FIX_DECISIONS and not self.lineage_room(c):
            return "refused"
        blk = self.blocking(c)
        if option in ("contain", "defer", "refute"):
            if self.blocks_target(c):
                return "refused"               # blocks_target: contain/defer/refute excluded
            if blk and not (_text(containment) and _text(revisit)):
                return "refused"               # blocking class needs non-blank containment text and a revisit
        if option == "refute":
            if self.never_judged(c, current=True) or not _text(reason) or successor is not None:
                return "refused"
        if option == "hold-step" and dtype is None:
            dtype = c.downstream                       # I-03 default
        if option == "hold-step" and (not dtype or dtype != c.downstream):
            return "refused"
        if successor is not None and not self.successor_ok(c, successor, option):
            return "refused"
        c.mhold, c.mhold_done = None, True
        c.decided_seq = self._turn(ts)
        if option in ("fix-full", "fix-staged"):
            c.decided = option
            self._set(c, "AWAITING_MAIN", "decided")
            if successor is not None:
                self._succeed(c, self.claims[successor])
        elif option in ("contain", "defer"):
            c.decided = option
            self._set(c, "DEFERRED", option)
        elif option == "refute":
            c.decided = option
            if _text(containment):
                c.contain = True
            c.refute_ref = f"decision:{c.cid}"
            self._set(c, "REFUTED", option)
        else:
            c.decided, c.dtype = option, dtype
            self._set(c, "AWAITING_MAIN", "decided")
            c.step[dtype] = {"opened": ts, "blocks": 0, "state": "open"}
        return "ok"

    # ---- S1 input validation counter (C2) ----------------------------
    def s1_validation(self, ts, kind):
        """C2, one counter per session. `kind`: 'refusal' (a counted refusal row), 'reset' (a row that
 resets: dispatched, ceiling, vote launch) or 'other' (any other call: neither counts nor resets). Past the
 cap a would-be refusal is allowed; the FIRST one of the spent episode writes the one `bypass` row, later ones
 nothing; the spent state ends at the next reset row."""
        self.expire(ts)
        if kind == "reset":
            self.c2_run, self.c2_bypass = 0, False
            return "allow"
        if kind == "other":
            return "allow"
        if self.c2_run >= C2_CAP:
            if self.c2_bypass:
                return "allow-spent"
            self.c2_bypass = True
            self._ev("bypass", 0, "c2")
            return "allow-bypass"
        self.c2_run += 1
        return "deny"

    def c2_for_launch(self, ts, outcome):
        """Map a `launch` outcome to S1 C2: `denied-round` (`launch_denied` kind `round`) never spends C2."""
        if outcome in ("denied-mismatch", "denied-seat-cap"):
            return self.s1_validation(ts, "refusal")
        if outcome == "vote":
            return self.s1_validation(ts, "reset")
        return self.s1_validation(ts, "other")

    def replay_ceiling(self, ts, cid):
        """Explicit-row replay arm for historic `ceiling` ledger rows on a REGISTERED claim: ORPHANED(ceiling), carried moved once."""
        self.expire(ts)
        c = self.claims.get(cid)
        if c is None or c.state != "REGISTERED":
            return False
        self._set(c, "ORPHANED", "ceiling", ts)
        self._orphan_carried(c)
        return True

    # ---- S4 decision table ----------------------------------------
    def gate(self, ts, typ, listed=None, caller="x", task_claims=None):
        """Dispatch to downstream type `typ`. `listed` None = no claim_ids header (same path as a wrong list).
 v9 blocking-class rules first; then, for a guarded type, a listed current PASS of that type is required.
 F-4: `task_claims` is the set of normalised claim texts of the current task's ownership claim files `claims/*.yaml`
 (None: there is none, or none holds a claim, or none can be read: the hook fails closed); with a set, a claim none
 of whose texts is in it is another task's claim and holds nothing ( a claim's texts are its current text
 and the text of every earlier revision, so an amended claim still matches the file)."""
        self.expire(ts)
        blockers = [c for c in self.claims.values() if self.blocking(c) and c.downstream == typ
                    and (task_claims is None or any(t in task_claims for t in self.claim_texts(c)))]
        out = "allow"
        for c in blockers:
            h = c.step.get(typ)
            if h is None:
                c.step[typ] = {"opened": ts, "blocks": 0, "state": "open"}
                out = "deny"
            elif h["state"] == "open":
                out = "deny"
            elif h["state"] == "dropped":
                out = "deny-step-dropped"       # message carries the ladder path (exit exists)
        if out == "allow" and typ in GUARDED and not self.has_standing(typ, listed):
            out = "deny-no-pass"                # no hold, no ladder: the exit is a reviewed PASS
        return out

    def pin(self, ts, cid):
        """First-allow pass-gate pin (`pass_pinned`): freezes pre-pin evidence drift checks for a PASS claim."""
        self.expire(ts)
        c = self.claims[cid]
        if c.state == "PASS" and not c.pinned:
            c.pinned = True
            self._ev("pass_pinned", cid)

    def claim_texts(self, c):
        """the normalised texts a claim has had, current first, then each earlier revision's. then the same for its predecessor chain
 (`predecessor`, the superseded PASS it corrects), at most REV_CAP steps and never a claim twice (a cycle ends the walk)."""
        out = [_norm(c.text)] + [_norm(dict(e).get("text")) for e in c.history]
        seen, cur = {c.cid}, c
        for _ in range(REV_CAP):
            nxt = self.claims.get(cur.predecessor)
            if nxt is None or nxt.cid in seen:
                break
            seen.add(nxt.cid)
            out += [_norm(nxt.text)] + [_norm(dict(e).get("text")) for e in nxt.history]
            cur = nxt
        return out

    def null_check(self, typ, listed=None, task_claims=None):
        """F-3 (W7): the rule of a dispatch that no blocker holds. Only a type of `NULL_CHECK_TYPES` needs a claim of its own, a listed
 standing PASS of that type (with a null-set file `claims/plan-*.yaml`, one of that task's claims, `task_claims`); any other type is allowed."""
        if typ not in NULL_CHECK_TYPES:
            return "allow"
        return "allow" if self.has_standing(typ, listed, task_claims) else "deny-null"

    def null_check_cited(self, typ, header, briefs, task_claims=None):
        """the null check on the citation `cited(header, briefs)`: a header needs one standing id, a brief citation needs every id
 standing (F-2); no citation, or a malformed one, denies."""
        if typ not in NULL_CHECK_TYPES:
            return "allow"
        ids, problem = cited(header, briefs)
        if problem is not None or not ids:
            return "deny-null"
        if header is None:
            return "allow" if all(self.has_standing(typ, [i], task_claims) for i in ids) else "deny-null"
        return "allow" if self.has_standing(typ, ids, task_claims) else "deny-null"

    def pass_check_cited(self, typ, header, briefs, current_hashes=None):
        """the pass gate on the same citation: a guarded type needs one standing id of it."""
        if typ not in GUARDED:
            return "allow"
        ids, problem = cited(header, briefs)
        return "allow" if problem is None and self.has_standing(typ, ids, current_hashes=current_hashes) else "deny-no-pass"

    def has_standing(self, typ, listed, task_claims=None, current_hashes=None):
        for x in listed or []:
            c = self.claims.get(int(x))
            if not (c and c.state == "PASS" and c.pass_superseded_by is None and c.downstream == typ
                    and (task_claims is None or _norm(c.text) in task_claims)):
                continue
            if current_hashes is not None and not c.pinned and c.evidence_hash:
                if c.cid in current_hashes:
                    ch = current_hashes[c.cid]
                elif f"c{c.cid}" in current_hashes:
                    ch = current_hashes[f"c{c.cid}"]
                else:
                    ch = current_hashes
                if isinstance(ch, dict) and ch != c.evidence_hash:
                    continue
            return True
        return False

    # ---- dossier and its renderings (files 49, 50) ---------------------
    def _entry(self, c, outcome):
        return (("rev", c.revision), ("text", c.text), ("evidence", c.evidence), ("reason", c.reason), ("outcome", outcome),
                ("verdicts", tuple(sorted(str(v) for v in c.seats.values()))), ("findings", tuple(c.findings)))

    def dossier(self, cid):
        """Pure fold of one claim: latest entry last, every earlier revision before it, frozen."""
        c = self.claims[cid]
        cur = self._entry(c, "PASS" if c.state == "PASS" else "OPEN")
        return {"dossier_version": DOSSIER_VERSION, "claim_id": c.cid, "state": c.state,
                "revision_current": c.revision, "pass_revision": c.pass_rev,
                "pass_superseded_by": c.pass_superseded_by, "supersedes": c.predecessor, "ext_ref": c.ext_ref,
                "revisions": [dict(e) for e in c.history] + [dict(cur)]}

    def render(self, cid, audience):
        """Audience split: a downstream agent sees every revision with verdicts and findings; a reviewer of a later
 revision sees earlier texts and findings, never verdict labels, outcomes or PASS data."""
        d = self.dossier(cid)
        if audience == "downstream":
            return {"render_version": RENDER_VERSION, **d}
        out = {"render_version": RENDER_VERSION, "claim_id": d["claim_id"], "revision_current": d["revision_current"],
               "revisions": [{k: v for k, v in r.items() if k in ("rev", "text", "evidence", "reason", "findings")}
                             for r in d["revisions"]]}
        return out


# ---- ladder selection (pure) ----------------------------------------
INCOME = {"FULL": 0, "PARTIAL": 1, "NONE": 2}
RISK = {"LOW": 0, "MED": 1, "HIGH": 2}
COST = {"S": 0, "M": 1, "L": 2}


def select(options, irrev, blocks_target, has_downstream=True, refutable=True, lineage_room=True):
    """Returns ('malformed', why) | ('winner', name) | ('hold-step', None). Order-independent. Every field is validated
 by value, not by presence: an option name outside OPTIONS, a repeated name, a risk, income or
 cost outside its enum and a `reversible` that is not a bool are malformed. With no eligible option the answer is
 hold-step only for a claim that has a `downstream_agent` (hold-step needs the matching type, so for any other claim
 it would be refused as a dead end): there it is ('malformed', 'no_eligible') and the author adds an option that is
 not HIGH."""
    if not options:
        return ("malformed", "empty")
    names = [o.get("option") for o in options]
    if any(n not in OPTIONS for n in names):
        return ("malformed", "option")
    if len(set(names)) != len(names):
        return ("malformed", "duplicate")
    for o in options:
        if o.get("risk") not in RISK or o.get("income") not in INCOME or o.get("cost") not in COST:
            return ("malformed", "enum")
        if not isinstance(o.get("reversible"), bool):
            return ("malformed", "reversible")
    rows = []
    for o in options:
        risk = "HIGH" if (irrev and not o["reversible"]) else o["risk"]
        rows.append((risk, o))
    eligible = [(r, o) for r, o in rows
                if r != "HIGH"
                and not (blocks_target and o["option"] in ("defer", "contain", "refute"))
                and not (not refutable and o["option"] == "refute")
                and not (not lineage_room and o["option"] in ("fix-full", "fix-staged"))]
    if not eligible:
        return ("hold-step", None) if has_downstream else ("malformed", "no_eligible")
    eligible.sort(key=lambda ro: (INCOME[ro[1]["income"]], RISK[ro[0]], COST[ro[1]["cost"]], ro[1]["option"]))
    return ("winner", eligible[0][1]["option"])
