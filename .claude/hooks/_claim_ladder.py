# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The decision ladder of the main thread (claim-audit plan section 8, slice S5): carrier parse, record validation, selection.

Pure and total: no I/O, no clock, no raise for any input (any text, any JSON, forged field types, bool where an int is
expected, huge numbers, deep nesting). `_claim_stop.stop_decision` is the only caller.

THE CARRIER. The decision reaches the hook in the last assistant message of the main thread: the FIRST closed fenced block
whose info string is `claim-decisions` holds one JSON object `{"claim_followups": [record, ...]}` (DR-S5-4). Every fence of the
text is tracked, so a `claim-decisions` line inside another fenced block is no block, an inline span is no fence, and a fence
that never closes ends nothing (window parity: an earlier fence can never flip the reading of a later one).

THE RECORD (`validate_record`), `{claim_id, options: [{option, risk, income, cost, reversible, reason?}], chosen, containment?,
revisit?, downstream_type?}`. The validation order is the reference model's (`claim_reference_model.Model._judge`, the oracle):
the claim decidable, the options (shape, names, values), `chosen` listed, `chosen` equal to the computed winner (income, risk,
cost, option name; an irreversible option of an irreversible claim counts as HIGH; HIGH is never eligible; contain, defer and
refute are not eligible while `blocks_target`; refute is not eligible while not `refutable`; fix-full and fix-staged are not
eligible while not `lineage_room`), the hold-step type, refute shape (`contain`/`ref` keys or blank option `reason` ->
`record_shape`, `successor` on refute -> `successor_invalid`), MED containment, blocking containment and revisit (contain,
defer, refute). The first failure is the `why` (schema `ladder_rejected_kinds`). A fix record's `successor` is judged by
`_claim_stop` after this function with `_claim_fold.Fold.successor_ok` (`successor_invalid`). Stdlib only.
"""
import hashlib
import json
import re

from _claim_fold import DECIDABLE
import _claim_schema as S

SLICE = "S5"
BLOCK_NAME = "claim-decisions"
CARRIER_KEY = "claim_followups"
SCAN_MAX_CHARS = 8_000_000          # a carrier text over this has no block (it is read whole: the scan jumps from fence line to fence line)
BLOCK_MAX_CHARS = 262_144           # a block over this is a shape problem
OPTIONS_MAX = 200                   # an option list over this is a shape problem (the option names cannot repeat that often anyway)
FENCE_CHARS = ("`", "~")
OPTION_KEYS = ("option", "risk", "income", "cost", "reversible")

ABSENT = "absent"                   # no claim-decisions block in the text
SHAPE = "shape"                     # a block that is not one object holding a list under `claim_followups`


def _enum(name):
    return tuple(S.schema()["enums"][name])


def options_enum():
    opts = _enum("decision_option")
    return opts if "refute" in opts else opts + ("refute",)


# ---- the carrier --------------------------------------------------------------------------------------------------------
def _fence_line(line):
    """`(char, count, info)` of a line that opens or closes a fence (at most three spaces of indent, three or more backticks or
    three or more tildes), else None. A backtick opening fence must hold no backtick in its info string (a line such as three
    backticks, text, three backticks is an inline span); a tilde fence takes any info string."""
    n = len(line) - len(line.lstrip(" "))
    if n > 3:
        return None
    s = line.strip()
    if not s or s[0] not in FENCE_CHARS:
        return None
    count = len(s) - len(s.lstrip(s[0]))
    if count < 3:
        return None
    return s[0], count, s[count:].strip()


_FENCE_CANDIDATE = re.compile(r"^[^\S\n]*[`~]{3}", re.M)      # a line that may be a fence line (`_fence_line` decides): the scan visits only these


def _next_fence(text, pos):
    """`(start, end, fence)` of the first fence line at or after offset `pos` (`end` is the offset of its newline or the text length),
    `None` when there is none: the lines between two fence lines are never split out."""
    n = len(text)
    while pos <= n:
        m = _FENCE_CANDIDATE.search(text, pos)
        if m is None:
            return None
        start = m.start()
        end = text.find("\n", start)
        end = n if end < 0 else end
        f = _fence_line(text[start:end].rstrip("\r"))
        if f is not None:
            return start, end, f
        pos = end + 1
    return None


def _first_block(text):
    """`(body, closed)` of the first fenced block with the info string `claim-decisions`, `(None, False)` when there is none.
    A block that never closes is returned with `closed` False (the caller calls it a shape problem). Backtick and tilde fences are
    both tracked: a closing fence has the opening's character, at least its count and no info string. The scan jumps from fence
    line to fence line (no list of all the lines of a text of up to `SCAN_MAX_CHARS` characters is built under the session lock)."""
    if not isinstance(text, str) or len(text) > SCAN_MAX_CHARS:
        return None, False
    n, pos = len(text), 0
    while True:
        found = _next_fence(text, pos)
        if found is None:
            return None, False
        start, end, (char, ticks, info) = found
        if char == "`" and "`" in info:
            pos = end + 1
            continue
        wanted = info.split(None, 1)[0] == BLOCK_NAME if info else False
        close, scan = None, end + 1
        while True:
            nxt = _next_fence(text, scan)
            if nxt is None:
                break
            g = nxt[2]
            if g[0] == char and g[1] >= ticks and g[2] == "":
                close = nxt
                break
            scan = nxt[1] + 1
        if wanted:
            if close is None:
                body = text[end + 1:]
            else:
                body = text[end + 1:close[0] - 1]                 # empty when the closing fence follows the opening line at once
            return re.sub(r"\r+(?=\n|\Z)", "", body), close is not None
        if close is None:
            return None, False
        pos = close[1] + 1


def parse_carrier(text):
    """`(records, problem)`. `problem` is None (a block with a list under `claim_followups`; `records` is that list, each item
    any JSON value), `ABSENT` (no block) or `SHAPE` (a block that is over the size cap, not JSON, not an object, or whose
    `claim_followups` is not a list). Never raises."""
    body, closed = _first_block(text)
    if body is None:
        return [], ABSENT
    if not closed or len(body) > BLOCK_MAX_CHARS:
        return [], SHAPE
    try:
        obj = json.loads(body)
    except (ValueError, RecursionError):
        return [], SHAPE
    if not isinstance(obj, dict) or not isinstance(obj.get(CARRIER_KEY), list):
        return [], SHAPE
    return obj[CARRIER_KEY], None


# ---- selection ------------------------------------------------------------------------------------------------------------
def _in(value, names):
    return isinstance(value, str) and value in names


def select(options, irrev, blocks_target, has_downstream=True, refutable=True, lineage_room=True):
    """`("malformed", why) | ("winner", name) | ("hold-step", None)`; the reference model's `select`, order independent.
    `why` is one of `empty`, `option`, `duplicate`, `enum`, `reversible`, `no_eligible`. Every field is checked by value; a
    non-dict item or a non-string name is an `option` problem."""
    if not isinstance(options, list) or not options:
        return ("malformed", "empty")
    names = [o.get("option") if isinstance(o, dict) else None for o in options]
    legal = options_enum()
    if any(not _in(n, legal) for n in names):
        return ("malformed", "option")
    if len(set(names)) != len(names):
        return ("malformed", "duplicate")
    risks, incomes, costs = _enum("decision_risk"), _enum("decision_income"), _enum("decision_cost")
    for o in options:
        if not _in(o.get("risk"), risks) or not _in(o.get("income"), incomes) or not _in(o.get("cost"), costs):
            return ("malformed", "enum")
        if not isinstance(o.get("reversible"), bool):
            return ("malformed", "reversible")
    eligible = []
    for o in options:
        opt = o["option"]
        risk = "HIGH" if (irrev and not o["reversible"]) else o["risk"]
        if risk == "HIGH":
            continue
        if blocks_target and opt in ("defer", "contain", "refute"):
            continue
        if not refutable and opt == "refute":
            continue
        if not lineage_room and opt in ("fix-full", "fix-staged"):
            continue
        eligible.append((incomes.index(o["income"]), risks.index(risk), costs.index(o["cost"]), opt, risk))
    if not eligible:
        return ("hold-step", None) if has_downstream else ("malformed", "no_eligible")
    eligible.sort(key=lambda e: e[:4])
    return ("winner", eligible[0][3])


def _text(x):
    """A non-blank string (containment, revisit, refute reason): any other value, a blank string included, is no text."""
    return isinstance(x, str) and bool(x.strip())


def _clip(x):
    return x.strip()[:S.const("supplement_item_max_chars")] if isinstance(x, str) else ""


_WHY = {"empty": "empty_options", "option": "option_name", "duplicate": "duplicate_option", "enum": "enum_value",
        "reversible": "reversible_type", "no_eligible": "no_eligible"}


def validate_record(record, view):
    """`{why, winner, chosen, accepted_risk, forced, dtype, containment, revisit, options}`; `why` None means accepted.
    `record` is one item of the carrier list (any JSON value), `view` the facts of its claim: `state`, `decided` (the claim
    is AWAITING_MAIN with a decision), `blocking`, `downstream` (agent type or None), `irrev`, `rev_exhausted`, plus the
    fold predicates `blocks_target`, `judged_current`, `lineage_room`. The claim lookup is the caller's: this function judges
    a record against a claim it was given."""
    out = {"why": None, "winner": None, "chosen": None, "accepted_risk": False, "forced": False, "dtype": None,
           "containment": "", "revisit": "", "options": []}

    def fail(why):
        out["why"] = why
        return out

    if not isinstance(record, dict):
        return fail("record_shape")
    if view["state"] in ("DEFERRED", "CORRECTED", "REFUTED") and not view.get("ignore_decided", False):
        return fail("already_decided")
    if view["state"] not in DECIDABLE:
        return fail("not_decidable")
    if view["decided"]:
        return fail("already_decided")
    options = record.get("options")
    if not isinstance(options, list) or len(options) > OPTIONS_MAX or any(not isinstance(o, dict) for o in options):
        return fail("record_shape")
    if "blocks_target" in view:
        blocks_target = bool(view["blocks_target"])
    else:
        blocks_target = bool(view["blocking"] and view["downstream"] is not None and not view["rev_exhausted"])
    refutable = bool(view.get("judged_current", True))
    lineage_room = bool(view.get("lineage_room", True))
    kind, detail = select(options, bool(view["irrev"]), blocks_target, view["downstream"] is not None,
                          refutable=refutable, lineage_room=lineage_room)
    if kind == "malformed":
        return fail(_WHY[detail])
    chosen = record.get("chosen")
    winner = detail if kind == "winner" else "hold-step"
    out["winner"] = winner
    names = [o["option"] for o in options]
    if not (kind == "hold-step" and chosen == "hold-step") and not (isinstance(chosen, str) and chosen in names):
        return fail("chosen_missing")
    if chosen != winner:
        return fail("winner_mismatch")
    dtype = record.get("downstream_type")
    if chosen == "hold-step" and dtype is None:
        dtype = view["downstream"]                       # an absent type defaults to the claim's downstream agent (I-03)
    if chosen == "hold-step" and (not isinstance(dtype, str) or not dtype or dtype != view["downstream"]):
        return fail("hold_step_type")
    if chosen == "refute":
        if "contain" in record or "ref" in record:
            return fail("record_shape")
        refute_opt = next((o for o in options if o.get("option") == "refute"), None)
        if refute_opt is None or not _text(refute_opt.get("reason")):
            return fail("record_shape")
        if "successor" in record:
            return fail("successor_invalid")
    containment, revisit = record.get("containment"), record.get("revisit")
    risk = None
    if kind == "winner":
        risk = next(o["risk"] for o in options if o["option"] == winner)
        if risk == "MED" and not _text(containment):
            return fail("med_no_containment")
    if chosen in ("contain", "defer", "refute") and view["blocking"] and not (_text(containment) and _text(revisit)):
        return fail("containment_required")
    out.update(chosen=chosen, accepted_risk=risk == "MED", forced=kind == "hold-step",
               dtype=dtype if chosen == "hold-step" else None, containment=_clip(containment), revisit=_clip(revisit),
               options=[{k: o[k] for k in OPTION_KEYS} for o in options])
    return out


def rec_hash(record):
    """The first 16 hex digits of the sha256 of the canonical JSON of the record as parsed (sorted keys): the key of the
    idempotent re-read (DR-S5-1). Total: a value that cannot be dumped hashes by its type name."""
    try:
        blob = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    except (ValueError, TypeError, RecursionError):
        blob = "unhashable:" + type(record).__name__
    return hashlib.sha256(blob.encode("ascii", "replace")).hexdigest()[:16]


def claim_ref(record):
    """The claim id a record names: the stripped string `claim_id`, else None (a record that names no claim)."""
    if isinstance(record, dict):
        cid = record.get("claim_id")
        if isinstance(cid, str) and cid.strip() and len(cid) <= 128 and "\x00" not in cid:
            return cid.strip()
    return None
