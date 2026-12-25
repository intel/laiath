# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Independent executable model of the option-pipeline v2 decision rules (self-check model vs hooks).

Written from the TEXT of docs/harness/option-pipeline-v2.md and docs/harness/modules/option-pipeline-v2-state-and-decisions.md
(sections 3, 5, 6, 7, 8, 9); it imports nothing from the
library or the hooks, so a disagreement between model and hook is a finding on one of the two. Pure python, stdlib only.

The model works on ABSTRACT inputs (question classes, transcript entries as small dicts, decision blocks as specs) that
`selfcheck_world.py` renders into real hook payloads, transcripts and records. The 14 points the first version of the design
left open (`AMBIGUITIES`) are decided (K35 to K40, session findings 06-ambiguity-decisions.md); the model implements the decided
readings and emits no `unspecified` tag, so every divergence is a defect on the model or the hook.

Public surface: `Model` (`auq`, `stop`, `conduct`, state helpers), `classify`, `tier_hint`, `PROSE_PHRASES`,
`RET_DECISION_WORDS`, constants (design section 6).
"""
from __future__ import annotations

import re

# ---- constants, design section 6 (own copies; never imported from the library) -----------------
LINEAGE_CAP = 3
SESSION_CAP = 5
PIPELINE_REL_LINEAGE = 3
PIPELINE_REL_SESSION = 5
STOP_KEY_CAP = 1
STOP_SESSION_CAP = 3
TOOL_MIN = 5
SUBRET_MIN = 2
SUBRET_MIN_DECISION = 1
PROSE_MIN = 2
DECISIONS_MAX = 200          # section 7.2
LESSON_N = 10                # section 2
TRIGGER_N = 10
LESSONS_MAX_CHARS = 3000

# AskUserQuestion deny system messages: own copies of the texts the two callers read
AUQ_SYSTEM_DENY = "Option pipeline: a question was stopped because nobody can answer it; decide it yourself."
AUQ_SYSTEM_DENY_SCOPE = ("Option pipeline: a question was stopped: it is not in the allowed scope; decide it yourself and "
                         "record it.")

# section 5.4: decision prose phrases and decision words of a returned text (W7 F-7: `trade-off` is a decision word only)
# W7 F-7, every first-person choice form the hook counts, the 11 straight forms first (the seeded
# generator draws only from them), then the curly-apostrophe branch of each form that has an apostrophe. `I went with` is not a form.
PROSE_PHRASES = ("I'll go with", "I will go with", "I chose", "I choose", "I picked", "I opted for", "we chose", "I'm choosing",
                 "I'm going with", "we're going with", "I am going with",
                 "I\u2019ll go with", "I\u2019m choosing", "I\u2019m going with", "we\u2019re going with")
# narration the hook must not count: the same verbs with a next word that shows no choice
NARRATION = ("I picked up the log", "I picked through the logs", "I went with the agent to the repo", "I'll go with you on that",
             "I'll go with the flow", "I choose carefully", "I choose to read", "I chose to read", "I'm going with you")
S3B_ONCE_TEXT = "S3b holds at most once per session."                   # the last sentence of an S3b block reason
RET_DECISION_WORDS = ("decision", "trade-off", "alternative", "to confirm", "confirmation")
CHOICE_HEADINGS = {"choices": False, "decisions": True, "alternatives": True}   # heading word -> is itself a decision word

# design points the text left open, now decided (decision records.. design decisions K35..K41). The model implements
# the decided reading everywhere: no expectation carries an `unspecified` tag any more (a test pins that the set stays empty).
AMBIGUITIES = {
    "A01": "block_n of a lineage-less deny is the session block count; the deny text says so (DR-A01, K35)",
    "A02": "block_n of a Stop cap or chain release is the key's current count; AUQ non-deny rows and key-less events carry 0 (DR-A02, K35)",
    "A03": "a returned text that reaches the main transcript and its own handback counts once, the larger side, in the S3b prose trigger too (DR-A03, K36)",
    "A04": "S4 fires for every new or changed valid block that carries superseded_by or lesson, also when the earlier version carried it (DR-A04, K35)",
    "A05": "interactive V3 and V4 in one reply are two S3 events, one per violation, and one systemMessage (DR-A05, K35)",
    "A06": "a structured edit outside the project is never a file or directory of the task, like the shell-write parser (DR-A06, K37)",
    "A07": "the conduct hook injects nothing under the kill switch or the bypass env (DR-A07, K38)",
    "A08": "an open revisit trigger is dropped only when its superseded_by names a successor that stands in the ledger (DR-A08, K39)",
    "A09": "consent label words match as whole words: `Okay` and `Yesterday` are not `ok` and `yes` (DR-A09, K40)",
    "A10": "a Stop payload with agent_id follows the env alone; agent_id only sets the event flag subagent (DR-A10, K38)",
    "A11": "returned-text decision words are whole words: `alternatively` is not `alternative` (DR-A11, K36)",
    "A12": "mv and git mv: source and destination both count as written files (DR-A12, K37)",
    "A13": "a subagent payload with a missing or invalid session_id falls back to a-<agent_id> (DR-A13, K38)",
    "A14": "AUQ events decided before classification (bypass, error) carry a null tier (DR-A14, K35)",
}

_RANK = {"R0": 0, "R1": 1, "R2": 2}


# ---- section 5.1 classes, section 3 hint ---------------------------------------------------------
def _first_word(label, words):
    """The member of `words` the label starts with as a whole word (A09: nothing word-like may follow it), or ''."""
    t = str(label).strip().lower()
    for w in words:
        if t.startswith(w) and not (len(t) > len(w) and (t[len(w)].isalnum() or t[len(w)] == "_")):
            return w
    return ""


def _is_provide(label):
    t = str(label).strip().lower()
    return bool(re.match(r"(enter|provide|paste|supply|type)\b", t) or re.match(r"i(?:'ll| will) (paste|provide|enter)\b", t))


def _is_freeonly(label):
    return bool(_first_word(label, ("skip", "other", "none", "cancel")))


def question_class(q):
    labels = [str(o.get("label", "")) for o in q.get("options", []) if isinstance(o, dict)]
    if len(labels) == 2 and _first_word(labels[0], ("yes", "approve", "confirm", "ok")) \
            and _first_word(labels[1], ("no", "stop", "hold", "cancel", "reject")):
        return "C"
    text = (str(q.get("header") or "") + " " + str(q.get("question") or "")).lower()
    cred = re.search(r"\b(password|passphrase|api key|private key|credential|secret)s?\b", text)
    if cred and labels and all(_is_provide(x) or _is_freeonly(x) for x in labels) and any(_is_provide(x) for x in labels):
        return "U"
    return "D"


def classify(tool_input):
    """Call class: the strictest question class, D over C over U."""
    classes = [question_class(q) for q in tool_input.get("questions", []) if isinstance(q, dict)]
    for c in ("D", "C", "U"):
        if c in classes:
            return c
    return "D"


def tier_hint(tool_input):
    """T2 when a header or option label holds an R2 or B3 term, else T1 (never T0)."""
    parts = []
    for q in tool_input.get("questions", []):
        parts.append(str(q.get("header") or ""))
        parts.extend(str(o.get("label", "")) for o in q.get("options", []) if isinstance(o, dict))
    blob = " ".join(parts).lower()
    r2 = re.search(r"\b(push\w*|force-push\w*|delete\w*|deleting|drop\w*|publish\w*|sudo|credentials?|secrets?|spend\w*)\b", blob)
    b3 = re.search(r"settings\.json|\bproduction\b", blob)
    return "T2" if (r2 or b3) else "T1"


# ---- files touched --------------------------------------------------------------
def counted_file(path, bash):
    """Normalised repo-relative path, or None when the design says it never counts."""
    p = path.replace("\\", "/")
    if p.startswith("/dev/"):
        return None
    if p.startswith("/") or p == ".." or p.startswith("../"):   # outside the project (A06; the generator keeps project files relative)
        return None
    parts = p.split("/")
    if p.startswith(".laiath/.") or "__pycache__" in parts:
        return None
    if bash and (".git" in parts or ".venv" in parts or "node_modules" in parts
                 or ".pytest_cache" in parts or ".mypy_cache" in parts or ".ruff_cache" in parts):
        return None
    return p


def _dirs(files):
    return {f.split("/", 1)[0] for f in files if "/" in f}


def block_defects(b, owner_ok=True):
    """V3 reasons of a block spec (abstract), section 5.3: schema, semantic rules (the V4 floor is separate)."""
    if b.get("defect"):
        return [b["defect"]]
    out = []
    lvl = b["tier"][0]
    if lvl in ("T1", "T2") and not b.get("ref"):
        out.append("no-pipeline-ref")
    chosen_r = b["alts"][b["chosen"]][1]
    if _RANK[b["tier"][1]] < _RANK[chosen_r]:
        out.append("tier-rev-below-chosen")
    if b.get("ref") in ("missing", "other", "invalid") or (b.get("ref") == "ok" and not owner_ok):
        out.append("ref-unresolved")
    return out


def block_v4(b):
    lvl, r, bl = b["tier"]
    if lvl == "T0" and (r != "R0" or bl != "B1"):
        return True
    if (r == "R2" or bl == "B3") and lvl != "T2":
        return True
    return False


def empty_state():
    return {"session": {"blocks": 0, "stop_blocks": 0, "s8_stop_blocks": 0, "pipeline_releases": 0, "family_blocks": {}},
            "lineage_blocks": {}, "lineage_releases": {}, "stop_keys": {},
            "chain_blocked": False, "s8_chain_blocked": False, "s3b_blocked": False,
            "decision_records": 0, "decisions": {}, "denied": {},
            "scope": {"tool_use_total": 0, "subagent_returns_total": 0, "ret_decision": False, "prose_total": 0,
                      "choice_total": 0}}


def _ret_prose(r):
    return r.get("prose", 0)


def _ret_decision(r):
    return bool(r.get("dw")) or (r.get("choices", 0) > 0 and CHOICE_HEADINGS.get(r.get("head"), False))


class Expect:
    """What the model predicts for one hook call."""

    def __init__(self, **kw):
        self.block = False          # deny (AUQ) or block (Stop)
        self.code = None            # Stop violation code that blocked, or AUQ rule
        self.events = None          # list of tuples, or None = unchecked, or "error"
        self.context = None         # AUQ additionalContext kind
        self.system_message = False
        self.error = False
        self.block_n = None
        self.unspecified = []       # ambiguity ids that touch this expectation
        self.alt = []               # alternative acceptable (block, code, released_by) outcomes under an ambiguity
        self.released_by = None
        self.tier_records = None    # S6 feature `tier_records:<n>`: min(state decision_records, stored); None = no S6 event predicted
        self.claim_n = None         # S6 feature `claim_decisions:<n>` when the claim ledger suppressed S3b, else None
        self.__dict__.update(kw)


class Model:
    """Protocol state of one session directory: gate state per effective session id, ledger, records world."""

    def __init__(self):
        self.states = {}
        self.bad = set()                    # sids whose state file is untrustworthy (corrupt)
        self.pends = {}                     # sid -> transcript entries (one cumulative file per run) that sid has not consumed yet
        self.hist = []                      # every entry ever written to the run's files (a state reset re-reads them all)
        self.ref_owner = {}                 # block id -> session id owning the latest written "ok" pipeline record of that id
        self.ledger = []                    # appended rows (dicts), oldest first
        self.conduct_keys = set()           # SubagentStart keys with a conduct event (a later start is a resume)
        self.records = {}                   # (label, sid) -> True for a valid pipeline record of that lineage and session
        self.ref_ok = set()                 # (ref, sid): pipeline refs that resolve
        self.lock = set()                   # sids with a fresh lock file present (held: never broken, K42)
        self.crashed = set()                # sids with a stale lock file (left by a crash): the hook breaks it and writes an event
        self._broke = False
        self._broke_stage = "S2"
        self.last_key = None                # state key the last AUQ prediction used (a headless subagent has its own)
        self.claims = {}                    # sid -> decision rows of that session's claim ledger (it never shrinks; )

    # ---- state helpers ---------------------------------------------------------------------------
    def st(self, sid):
        return self.states.setdefault(sid, empty_state())

    def reset_state(self, sid):
        """State file deleted or rewritten empty: scope marker and subagent offsets are gone, so the next Stop re-reads
 the whole transcript tail and every subagent file."""
        self.states[sid] = empty_state()
        self.bad.discard(sid)
        self.pends[sid] = list(self.hist)

    # ---- AskUserQuestion, section 5.2 and 6 ---------------------------------------------------------
    def auq(self, *a, **k):
        self._broke = False
        self.last_key = None
        e = self._auq_core(*a, **k)
        if self._broke and isinstance(e.events, list):
            e.events = list(e.events) + [(self._broke_stage, "allow", "error", "error:lock-broken")]
        return e

    @staticmethod
    def sub_key(sid, agent_id="ag-7"):
        """State key of a headless subagent: its own counters, never the parent's."""
        return sid + "__a-" + agent_id

    def _auq_core(self, sid, tool_input, label, headless_env, agent, kill=False, bypass=False, fault=False, sid_valid=True,
                  garbage=False):
        """Predict the PreToolUse hook under the scope-first gate. Every question of the abstract pool cites
 no escalation record, so the gate denies it as out-of-scope; there is no shape release (R3, R4) and no cap release
 (R6, R7). `sid` is the effective session id or None (R2b), `label` the abstract lineage label or None, `agent` true
 for a payload with agent_id."""
        if kill:
            return Expect(events=[], error=False)
        if garbage or fault:
            return Expect(events="error", error=True)
        h = headless_env or agent
        stage = "S2" if h else "S1"
        cls = classify(tool_input)
        outcome = {"C": "shape-c", "D": "shape-d", "U": "shape-u"}[cls]          # the shape class names
        if bypass:
            return Expect(events=[(stage, "allow", "bypass", "bypass")] if sid else [], context=None)
        if sid is None:                                    # R2b
            return Expect(events=[], error=True)
        if sid in self.bad:                                # the state read before the gate: untrusted, allow, nothing written
            return Expect(events="error", error=True)
        deny_ev = [(stage, "deny", "none", "scope-deny:out-of-scope")]
        # an interactive deny writes one event per question of the call; the headless R8 deny stays one call event
        nq = len([q for q in tool_input.get("questions", []) if isinstance(q, dict)])
        q_deny_ev = deny_ev * max(1, nq)
        if agent and not headless_env:                     # interactive subagent: no state is read or written, n is 1
            return Expect(block=True, code="SCOPE", events=q_deny_ev, released_by="none", block_n=1, deny="scope", prior=False)
        key = self.sub_key(sid) if (headless_env and agent) else sid
        # the gate is decided and recorded under the lock of the session id, also for a headless subagent (whose
        # own-counter ladder then takes a second lock on its own key, which the abstract world never holds or crashes)
        if sid in self.lock:                               # the lock of the session is not taken: allow, error, nothing written
            return Expect(events="error", error=True)
        if sid in self.crashed:                            # K42: a stale lock is broken, the call is decided normally
            self.crashed.discard(sid)
            self._broke = True
            self._broke_stage = stage
        self.last_key = key
        s = self.st(key)
        ss = s["session"]
        denied = s["denied"]
        if not headless_env:                               # interactive main: denied count of the lineage, no session counters
            n, prior = 1, False
            if label is not None:
                prev = denied.get(label, 0)
                n, prior = prev + 1, prev >= 1
                denied[label] = n
            return Expect(block=True, code="SCOPE", events=q_deny_ev, released_by="none", block_n=n, deny="scope", prior=prior)
        if label is not None:                              # headless: note_question runs before the R8 deny
            denied[label] = denied.get(label, 0) + 1
        ss["blocks"] = min(ss["blocks"] + 1, 1000)         # R8
        e = Expect(block=True, code="R8", events=deny_ev, released_by="none", deny="ladder", prior=False)
        if label is not None:
            s["lineage_blocks"][label] = s["lineage_blocks"].get(label, 0) + 1
            e.block_n = s["lineage_blocks"][label]
        else:
            e.block_n = ss["blocks"]                       # A01: no lineage, the session count
        return e

    # ---- Stop, section 5.3 to 5.6 and 6 ------------------------------------------------------------------
    def stop(self, *a, **k):
        self._broke = False
        add = k.pop("claim_add", 0)
        if add and a[0]:
            self.claims[a[0]] = self.claims.get(a[0], 0) + add     # the world wrote them before the hook ran, whatever the hook does
        e = self._stop_core(*a, **k)
        if self._broke and isinstance(e.events, list):
            e.events = list(e.events) + [("S3", "allow", "error", "error:lock-broken")]
            e.system_message = False                       # the break is an event and a record_note (HOOK-CHANGE-TRIAGE hook-message-contract: stdout notice removed, SID-009 M3)
        return e

    def _stop_core(self, sid, headless, turn, active, bg, kill=False, bypass=False, fault=False, garbage=False, lock_fail=False,
                   rec_sid=None):
        """Predict the Stop hook. `turn`: {"entries": [...], "final": {...}, "transcript": "ok"|"missing"}."""
        # the transcript file is cumulative: new entries exist on disk whatever the hook does with them
        final = turn.get("final") or {"lines": [], "blocks": [], "prose": 0}
        for blk in [b for e in turn.get("entries", []) if e["k"] == "blockmsg" for b in e["blocks"]] + list(final["blocks"]):
            if blk.get("ref") == "ok" and blk.get("defect") != "not_json":
                self.ref_owner[blk["id"]] = rec_sid or sid
        new_entries = list(turn.get("entries", []))
        in_tr = bool(turn.get("final_in_tr"))
        if in_tr:                       # the final message is also the last assistant entry of the transcript
            new_entries.append({"k": "blockmsg", "blocks": final["blocks"], "prose": final.get("prose", 0)} if final.get("blocks")
                               else {"k": "text", "prose": final.get("prose", 0)})
        for pl in self.pends.values():
            pl.extend(new_entries)
        self.hist.extend(new_entries)
        cut = max([i for i, e in enumerate(self.hist) if e["k"] == "pad"], default=-1)
        if cut >= 0:                    # the main file lost everything before the pad; subagent files are separate files
            self.hist = [e for e in self.hist[:cut + 1] if e["k"] == "sub"] + self.hist[cut + 1:]
        if kill:
            return Expect(events=[])
        if garbage or fault:
            return Expect(events="error", error=True)
        if bypass:
            return Expect(events=[("S3", "allow", "bypass", "bypass")] if sid else [])
        if sid is None:
            return Expect(events=[], error=True)
        if sid in self.bad:
            self.reset_state(sid)                          # the Stop hook renames the invalid file to <name>.bad, so the next call starts from an empty state
            return Expect(events="error", error=True)
        tr_ok = turn.get("transcript", "ok") == "ok"
        pend = self.pends.setdefault(sid, list(self.hist))
        # A lock failure leaves everything unread: the entries stay pending for the next Stop.
        if lock_fail or sid in self.lock:
            return Expect(events="error", error=True)
        if sid in self.crashed:                            # K42: a stale lock is broken, the Stop is evaluated normally
            self.crashed.discard(sid)
            self._broke = True
        s = self.st(sid)
        sc = s["scope"]
        notes = []

        # -- S5: the prose question of the final message (bulleted lines are exempt per )
        s5 = None
        lines = [ln for ln in final.get("lines", []) if ln.get("kind") != "fence" and ln.get("kind") != "blank"]
        for ln in reversed(lines[-30:]):
            if ln.get("kind") == "q" and ln.get("trig") and ln.get("endq") and not ln.get("bullet"):
                s5 = ln["key"]
                break
        viols = []
        if s5 is not None:
            viols.append(("S5", "S5:" + s5, s5))

        new_blocks, s4, wit = [], [], []
        prose_trigger = 0
        prose_open = choices = tool_inc = subret_inc = 0
        ret_dec = False
        if tr_ok:
            # pad entries drop everything before them (tail truncation drops the partial first line)
            cut = max([i for i, e in enumerate(pend) if e["k"] == "pad"], default=-1)
            scope = [e for e in pend[:cut + 1] if e["k"] == "sub"] + pend[cut + 1:]   # subagent files are separate files
            rm, hb = [], []
            main_prose = 0
            for e in scope:
                k = e["k"]
                if k in ("mut", "bash", "agent"):
                    tool_inc += 1
                if k == "agent" and e.get("ret") is not None:
                    subret_inc += 1
                    rm.append(e["ret"])
                if k == "agent_ret":
                    subret_inc += 1
                    rm.append(e["ret"])
                if k == "bgmsg":
                    rm.append(e["ret"])
                if k in ("text", "blockmsg"):
                    main_prose += e.get("prose", 0)
                if k == "sub":
                    for c in e["calls"]:
                        if c["t"] == "mut":
                            tool_inc += 1
                        elif c["t"] == "bash" and any(counted_file(p, True) for p in c["writes"]):
                            tool_inc += 1
                    if e.get("handback") is not None:
                        hb.append(e["handback"])
            if not in_tr:
                main_prose += final.get("prose", 0)
            rm_p = sum(_ret_prose(r) for r in rm)
            hb_p = sum(_ret_prose(r) for r in hb)
            prose_trigger = main_prose + max(rm_p, hb_p)           # A03: one returned text counts once
            prose_open = main_prose + max(rm_p, hb_p)
            choices = max(sum(r.get("choices", 0) for r in rm), sum(r.get("choices", 0) for r in hb))
            ret_dec = any(_ret_decision(r) for r in rm + hb)

            # -- V3 / V4 per block-bearing unit (an assistant message with decision-json blocks)
            units = []                      # (index in scope or len(scope) for the final message, blocks)
            for i, e in enumerate(scope):
                if e["k"] == "blockmsg":
                    units.append((i, e["blocks"]))
            if final.get("blocks") and not in_tr:
                units.append((len(scope), final["blocks"]))
            sub_files, sub_n = [], 0
            for e in scope:
                if e["k"] == "sub":
                    for c in e["calls"]:
                        if c["t"] == "mut":
                            sub_files.append(counted_file(c["path"], False))
                        elif c["t"] == "bash":
                            sub_files.extend(counted_file(p, True) for p in c["writes"])
            sub_files = [f for f in sub_files if f]
            seen = set()
            prev = -1
            v3, v4 = [], []
            first_unit = True
            for idx, blocks in units:
                files = set()
                for e in scope[prev + 1:idx]:
                    if e["k"] == "mut":
                        f = counted_file(e["path"], False)
                        if f:
                            files.add(f)
                    elif e["k"] == "bash":
                        files.update(f for f in (counted_file(p, True) for p in e["writes"]) if f)
                if first_unit:
                    files.update(sub_files)
                    first_unit = False
                prev = idx
                for b in blocks:
                    raw = b["raw"]
                    if raw in seen:
                        continue
                    seen.add(raw)
                    defects = block_defects(b, self.ref_owner.get(b["id"]) == sid)
                    if defects:
                        v3.append(("NJ:" + b["id"]) if b.get("defect") == "not_json" else b["id"])   # key = hash of the raw text
                        continue
                    if block_v4(b):
                        v4.append((b["id"], 0))
                    elif b["tier"][0] == "T0" and (len(files) > 5 or len(_dirs(files)) > 1):
                        v4.append((b["id"], len(files)))
                    new_blocks.append(b)
            if v3:
                viols.append(("V3", "V3:" + v3[0], v3[0]))
            if v4:
                top = max(v4, key=lambda x: x[1])[0]          # the key is the block with the most files, first on a tie
                viols.append(("V4", "V4:" + top, top))
            order = {"S5": 0, "V3": 1, "V4": 2}
            viols.sort(key=lambda v: order[v[0]])
            # -- counters
            if scope or final:
                sc["tool_use_total"] += tool_inc
                sc["subagent_returns_total"] += subret_inc
                sc["ret_decision"] = sc["ret_decision"] or ret_dec
                sc["prose_total"] += prose_open
                sc["choice_total"] += choices
            pend.clear()
            # >= PROGRESS_TOOLS tool calls since the last S5 hold re-arm the per-line S5 caps
            sp = s.get("s8_progress_tools")
            if sp is not None and sc["tool_use_total"] - sp >= 3:
                for k in [k for k in s["stop_keys"] if k.startswith("S5:")]:
                    s["stop_keys"].pop(k)
            # -- ledger and decisions
            dec = s["decisions"]
            overflow = max(0, s["decision_records"] - self._t12(dec))       # OPT-T17: T1/T2 only
            for b in new_blocks:
                prior = dec.get(b["id"])
                changed = prior is None or prior["raw"] != b["raw"]
                rev = 1 if prior is None else prior["rev"] + (1 if changed else 0)
                succ = prior["sup"] if prior else None
                if b.get("superseded_by") and b["superseded_by"] != b["id"]:
                    succ = b["superseded_by"]
                supersedes = sorted(o for o, v in dec.items() if o != b["id"] and v["sup"] == b["id"]) if prior is None else []
                if changed:
                    wit.append(("S4", "allow", "none", "ledger:r%d" % rev))          # OPT-G24: one witness event per ledger row
                    self.ledger.append({"sid": sid, "id": b["id"], "rev": rev, "supersedes": supersedes,
                                        "lesson": b.get("lesson"), "revisit": b["revisit"], "sup": b.get("superseded_by")})
                    if b.get("superseded_by") or b.get("lesson"):
                        s4.append(b)                     # A04: also when the earlier version carried the lesson
                if prior is not None or len(dec) < DECISIONS_MAX:
                    dec[b["id"]] = {"raw": b["raw"], "ver": b["ver"], "rev": rev, "sup": succ, "corr": bool(b.get("superseded_by") or b.get("lesson")),
                                 "tier": b["tier"][0] if b.get("tier") else None}
                elif not b.get("tier") or b["tier"][0] != "T0":
                    overflow += 1
            s["decision_records"] = min(1000, self._t12(dec) + overflow)
        # -- (transcript missing: S3 skipped, counters unchanged, marker kept; S5 and S3b-from-state still run)
        if not active:
            s["chain_blocked"] = False
            s["s3b_blocked"] = False          # S3b is once per chain; a fresh stop re-arms it
            s["s8_chain_blocked"] = False
        exp = Expect(unspecified=sorted(set(notes)))
        exp.alt = []
        ev = wit + [("S4", "allow", "none", None) for _ in s4]
        # S3b joins the list last, in both modes
        dr = self._stored(s["decisions"])          # S3b counts every decision, T0 included
        s3b = False
        incomplete = False
        if not bg:
            trig = (sc["tool_use_total"] >= TOOL_MIN or sc["subagent_returns_total"] >= SUBRET_MIN
                    or (sc["subagent_returns_total"] >= SUBRET_MIN_DECISION and sc["ret_decision"]) or prose_trigger >= PROSE_MIN)
            if dr == 0 and trig:
                claim_n = self.claims.get(sid, 0)
                if claim_n > 0:                  # 5, -7: a valid claim ledger with a decision row stands in for a record
                    exp.claim_n = claim_n
                else:
                    s3b = True
            elif dr >= 1 and sc["subagent_returns_total"] >= 1:
                units_n = -(-sc["prose_total"] // 2) + sc["choice_total"]
                if dr < -(-units_n // 2):
                    s3b = incomplete = True
        exp.tier_records = min(s["decision_records"], dr)       # never above the stored count (cap 200)
        if s3b:
            viols.append(("S3b", "S3b", None))
        ann = final.get("announce")
        if ann:
            akey = ann["key"] if isinstance(ann, dict) else str(ann)
            viols.append(("S8", "S8:" + akey, akey))
        stage = lambda c: c if c in ("S5", "S3b", "S8") else "S3"   # noqa: E731
        outc = lambda c, a="block": "prose" if c == "S5" else (("announced-step" if a == "block" else "announced-step-released") if c == "S8" else c)   # noqa: E731
        exp.viol_codes = [v[0] for v in viols]
        pending = list(viols)
        # interactive: S5, S3b and S8 can block; V3 and V4 stay event-only (stop_decide, design 17 )
        elig = viols if headless else [v for v in viols if v[0] in ("S5", "S3b", "S8")]
        chosen, rb, blocked = None, "none", False
        if elig:
            cand = None
            for v in elig:
                capped = s["s3b_blocked"] if v[0] == "S3b" else s["stop_keys"].get(v[1], 0) >= STOP_KEY_CAP
                if not capped:
                    cand = v
                    break
            if cand is None:
                chosen, rb = elig[0], "cap"
                exp.rel_block_n = s["stop_keys"].get(elig[0][1], 0)       # A02: the key's current count
            else:
                if cand[0] == "S8":
                    sess_cap = False                                              # S8 has no session cap
                    chain_cap = s.get("s8_chain_blocked", False)
                else:
                    sess_cap = s["session"].setdefault("family_blocks", {}).get(cand[0], 0) >= STOP_SESSION_CAP     # GAP-50m: per family
                    chain_cap = s["chain_blocked"]
                if sess_cap or chain_cap:
                    chosen = cand
                    rb = "cap" if sess_cap else "chain"
                    exp.rel_block_n = s["stop_keys"].get(cand[1], 0)          # A02: the key's current count
                else:
                    chosen, blocked = cand, True
                    s["stop_keys"][cand[1]] = s["stop_keys"].get(cand[1], 0) + 1
                    if cand[0] == "S8":
                        s["session"]["s8_stop_blocks"] = s["session"].get("s8_stop_blocks", 0) + 1
                        s["s8_chain_blocked"] = True
                    else:
                        s["session"]["stop_blocks"] += 1
                        s["session"]["family_blocks"][cand[0]] = s["session"]["family_blocks"].get(cand[0], 0) + 1
                        s["chain_blocked"] = True
                    if cand[0] == "S3b":
                        s["s3b_blocked"] = True
                    if cand[0] == "S5":
                        s["s8_progress_tools"] = s["scope"]["tool_use_total"]
                    exp.block_n = s["stop_keys"][cand[1]]
        if chosen is not None:
            exp.code = chosen[0]
        exp.released_by = "none" if blocked else rb
        if blocked:
            exp.block = True
        if headless:
            if not pending:
                ev.append(("S6", "allow", "none", "s6:allow"))
            elif blocked:
                ev.append((stage(chosen[0]), "block", "none", outc(chosen[0], "block")))
                ev.append(("S6", "allow", "none", "s6:block"))      # FC1, FC7: the S6 action stays allow; the outcome carries the block
            else:
                ev.append((stage(chosen[0]), "allow", rb, outc(chosen[0], "allow")))
                ev.append(("S6", "allow", "none", "s6:allow"))
            exp.events = ev
            return exp
        # interactive: one allow event per pending violation (the chosen S5, S3b or S8 carries the release), the block event
        # after them, and an S6 event on every Stop
        for v in pending:
            if blocked and v is chosen:
                continue
            rel = rb if (v is chosen and v[0] in ("S5", "S3b", "S8")) else "none"
            ev.append((stage(v[0]), "allow", rel, outc(v[0], "allow")))
        if blocked:
            ev.append((stage(chosen[0]), "block", "none", outc(chosen[0], "block")))
        ev.append(("S6", "allow", "none", "s6:block" if blocked else "s6:allow"))      # FC7: the outcome is "s6:" + the decision
        exp.events = ev
        # HOOK-CHANGE-TRIAGE hook-message-contract: stop-gate.py deleted the interactive V3/V4 systemMessage;
        # failure was "seed diffs list stop-system-message (expected True, actual None)"; verdict: TEST-WRONG;
        # evidence: SID-009 M3/M4; action: model edited (never a systemMessage on a non-blocking Stop).
        exp.system_message = False
        return exp

    @staticmethod
    def _t12(dec):
        n = 0
        for i, v in dec.items():
            if not (v["sup"] and v["sup"] != i and v["sup"] in dec) and v.get("tier") != "T0":
                n += 1
        return n

    @staticmethod
    def _stored(dec):
        n = 0
        for i, v in dec.items():
            if not (v["sup"] and v["sup"] != i and v["sup"] in dec):
                n += 1
        return n

    # ---- conduct hook, section 2 --------------------------------------------------------------------------
    def effective_rows(self, sid=None):
        """Ledger rows that stand for one decision each: last row per id; a row is dropped when a later row
 lists its id in `supersedes` or its own superseded_by names an id that stands."""
        order, last = [], {}
        for r in self.ledger:
            key = (r["sid"], r["id"])
            if key in last:
                order.remove(key)
            order.append(key)
            last[key] = r
        gone = set()
        for key in order:
            for o in last[key]["supersedes"]:
                gone.add((key[0], o))
        out = []
        for key in order:
            if key in gone:
                continue
            sb = last[key]["sup"]
            if sb and sb != key[1] and (key[0], sb) in last and (key[0], sb) not in gone:
                continue
            out.append(last[key])
        return out

    def conduct(self, sid, headless_env, event, kill=False, bypass=False, fault=False, agent_id=None, agent_type=None):
        """Predict the conduct text: variant, lessons (last 10 with a lesson, newest first) and open triggers."""
        if kill or bypass:
            return {"inject": False, "unspecified": []}              # A07: the switch silences the conduct text too
        if fault:
            return {"inject": False, "error": True, "unspecified": []}
        full = bool(headless_env)                                    # R3-A2-4: an interactive subagent gets its own text
        variant = "full" if full else ("subagent" if event == "SubagentStart" else "short")
        if event == "SubagentStart" and agent_type == "scope":
            variant = "scope"                                        # scope decisions live in scope.json
        # a SubagentStart of an agent id that has a conduct event already is a resume; the world gives no agent
        # transcript and never changes the text version, so the event store decides and the resume gets one line plus every lesson
        key = ("SubagentStart:" + agent_id) if event == "SubagentStart" and agent_id else None
        if key is not None:
            if key in self.conduct_keys:
                variant = "resume"
            self.conduct_keys.add(key)
        # lessons: last row per (sid, id) in write order, including replaced rows (their lessons stay)
        order, last = [], {}
        for r in self.ledger:
            key = (r["sid"], r["id"])
            if key in last:
                order.remove(key)
            order.append(key)
            last[key] = r
        lessons = [last[k]["id"] for k in order if last[k]["lesson"]][-LESSON_N:][::-1]
        # the conduct hook (option-pipeline-conduct.py, K32/K39) collects `supersedes` over EVERY row, replaced ones included,
        # unlike the library's last-row-only effective_ledger: a successor row's first revision keeps replacing its ids
        gone = {(r["sid"], o) for r in self.ledger for o in r["supersedes"] if o != r["id"]}
        def _open(k):
            sb = last[k]["sup"]
            if sb and sb != k[1] and (k[0], sb) in last and (k[0], sb) not in gone:
                return False                                         # a successor that stands replaces the row
            return k not in gone
        trig_rows = [last[k] for k in order if last[k]["revisit"] and _open(k)]
        triggers = [r["id"] for r in trig_rows][-TRIGGER_N:][::-1]
        return {"inject": True, "full": full, "variant": variant, "sid": sid, "lessons": lessons, "triggers": triggers,
                "header": bool(lessons), "unspecified": []}


# ---- R3-rework-1 (option ): reference counterparts of the escalation-record checks C9 and C10, the recommended-label
# deny, the CLI T0 V4 exemptions, the PostToolUse answer branch and the `resolved_by` trigger filter (docs/harness/option-pipeline-v2.md,
# the class-U escalation paragraph, V4 of a `decide.py record` T0 row, `record_answers`, the trigger rule of section 7.4). Own copies of the
# constants; the library is never imported here.
CLASS_U_REASONS = ("credential", "secret", "resource-access")
PROBE_KINDS = {"credential": ("sudo", "git", "http"), "secret": ("env", "http"), "resource-access": ("path", "git", "http")}
PROBE_MAX_AGE_S = 3600
FREE_TEXT_STORED = "(a free-text answer to a credential, secret or resource-access question; the text is not stored)"
V4_MAX_FILES = 5


def supply_labels_ok(labels):
    """C9, the answer form: every label supplies or declines, exactly one supplies."""
    labs = [str(x).strip() for x in labels or ()]
    if not labs or not all(_is_provide(x) or _is_freeonly(x) for x in labs):
        return False
    return sum(1 for x in labs if _is_provide(x)) == 1


def alternatives_ok(alts):
    """C9, the record side: at most one alternative besides `ask-user`."""
    if not isinstance(alts, list):
        return True
    return len([a for a in alts if not (isinstance(a, dict) and a.get("id") == "ask-user")]) <= 1


def probe_names_target(kind, target, text):
    """C10: the question names what the probe tried."""
    low = (text or "").lower()
    t = str(target or "").strip()
    if kind == "sudo":
        return bool(re.search(r"\bsudo\b", low))
    if not t:
        return False
    names = [t]
    if kind in ("git", "http"):
        m = re.match(r"^[a-z][a-z0-9+.-]*://[^/]*(/.*)?$", t, re.I)
        path = ((m.group(1) or "") if m else "").strip("/")
        if path.endswith(".git"):
            path = path[:-4]
        if path:
            names.append(path)
    elif kind == "path":
        base = t.rstrip("/").rsplit("/", 1)[-1]
        if base:
            names.append(base)
    return any(n.lower() in low for n in names)


def probe_valid(d, reason, text, now):
    p = d.get("access_probe") if isinstance(d, dict) else None
    if not isinstance(p, dict) or p.get("kind") not in PROBE_KINDS.get(reason, ()):
        return False
    code, at = p.get("exit"), p.get("at")
    if not isinstance(code, int) or isinstance(code, bool) or code == 0:
        return False
    if not isinstance(at, (int, float)) or isinstance(at, bool):
        return False
    if at > now + 60 or now - at > PROBE_MAX_AGE_S:
        return False
    return probe_names_target(p.get("kind"), p.get("target"), text)


def class_u_escalation(d, reason, labels, text, medium, now):
    """The deny reason of C9 or C10 for a class-U escalation record, or None. C9 first; the label shape only for a menu question."""
    if reason not in CLASS_U_REASONS:
        return None
    if not alternatives_ok(d.get("alternatives")) or (medium == "auq" and not supply_labels_ok(labels)):
        return "technical-choice-mixed"
    if not probe_valid(d, reason, text, now):
        return "no-access-probe"
    return None


def recommended_deny(labels, medium):
    """A valid user-only question offers no recommended answer: a label carrying "(recommended)" denies a menu question."""
    return medium == "auq" and any(re.search(r"\(\s*recommended\s*\)", str(x), re.I) for x in labels or ())


def cli_v4_charged(d, marker_lost, files, sub_files):
    """Whether the Stop hook charges the V4 file rule to a T0 record written by `decide.py`: the files of its transcript window minus
 the subagent files, unless the row is for a subagent (`recorded_for`), names its own files (`chosen_files` above 0), was
 answered by the user, or the scope marker is lost. Returns (charged, file_count, dir_count)."""
    if marker_lost or d.get("resolved_by") or d.get("recorded_for"):
        return False, 0, 0
    if isinstance(d.get("chosen_files"), int) and d["chosen_files"] > 0:
        return False, 0, 0
    own = sorted(set(files) - set(sub_files))
    dirs = {f.lstrip("/").split("/", 1)[0] for f in own}
    return (len(own) > V4_MAX_FILES or len(dirs) > 1), len(own), len(dirs)


def post_answers(tool_input, tool_response):
    """The (decision id, answer, labels) triples the PostToolUse branch records: the answers map is `tool_response.answers`
 when it is a map, else `tool_input.answers`; a question needs exactly one distinct `d-` id and a non-empty answer."""
    resp = tool_response if isinstance(tool_response, dict) else {}
    answers = resp.get("answers") if isinstance(resp.get("answers"), dict) else tool_input.get("answers")
    if not isinstance(answers, dict):
        return []
    out = []
    for q in tool_input.get("questions") or []:
        if not isinstance(q, dict):
            continue
        text = str(q.get("header", "") or "") + " " + str(q.get("question", "") or "")
        ids = []
        for i in re.findall(r"\bd-[a-z0-9][a-z0-9-]{2,63}\b", text):
            if i not in ids:
                ids.append(i)
        a = answers.get(q.get("question"))
        if isinstance(a, list):
            a = ", ".join(str(x) for x in a if isinstance(x, (str, int, float)))
        elif not isinstance(a, (str, int, float)):
            a = ""
        a = str(a).strip()
        if len(ids) != 1 or not a:
            continue
        opts = q.get("options") if isinstance(q.get("options"), list) else []
        out.append((ids[0], a, [str(o.get("label", "")) for o in opts if isinstance(o, dict)]))
    return out


def stored_answer(d, answer, labels):
    """The `user_answer` a class-U record keeps: free text that is no option label is never stored."""
    answer = str(answer or "").strip()[:500]
    if labels is not None and d.get("user_only_reason") in CLASS_U_REASONS and answer not in [str(x).strip() for x in labels]:
        return FREE_TEXT_STORED
    return answer


def trigger_open(d):
    """A decision keeps an open revisit trigger only when it was neither superseded nor answered by the user (`resolved_by` a string)."""
    rt = d.get("revisit_trigger")
    return isinstance(rt, str) and bool(rt.strip()) and not d.get("superseded_by") and not isinstance(d.get("resolved_by"), str)
