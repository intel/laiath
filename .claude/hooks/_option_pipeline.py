# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Option pipeline v2 shared library (stdlib only; design: docs/harness/option-pipeline-v2.md).

Imported by the stop-gate hook (`stop-gate.py`) and the option-pipeline hooks (`option-pipeline-auq.py`; the conduct hook
`option-pipeline-conduct.py` uses only `effective_session_id`, `valid_session_id`, `pipeline_root` and
`ledger_path`). Nothing here prints or exits: every function either returns a value or raises, and the hooks decide
what to do (they fail open). Pure functions carry the rules so the tests can drive them directly:

  lineage      norm_tokens, token_set, lineage_id, decision_lineage, sentence_key, record_filename (design 8.1)
  classes      classify, tier_hint, tier_floor, s5_match, s5_matches (design 3, 5.1, 5.5)
  scope gate   ledger_row, escalation_valid, question_gate, note_question, prose_question_gate (scope-first gate, C1-C8)
  state        validate_state, read_state, locked, write_state, auq_decide (R5, R8), stop_decide (5.6, 6)
  records      validate, check_decision, check_record, check_event, resolve_pipeline_ref, find_lineage_record
  transcript   read_tail, is_human_prompt, extract_blocks, analyze_stop (5.3, 5.4, 7.5)
  telemetry    make_event, write_event, append_ledger (7.4, 9)

The embedded SCHEMAS are copies of .laiath/schemas/option-pipeline/*.schema.json (runtime reads no schema file);
a parity test compares them with the files and the samples.
"""
import errno
import hashlib
import json
import os
import posixpath
import re
import stat
import time
import unicodedata
from contextlib import contextmanager
from datetime import datetime, timezone

try:
    from _hook_errors import fault_point as _fault_point, tier_prefix, lead_line
except Exception:                                       # the library stays importable without the helper
    def _fault_point(_name):
        return None

    def tier_prefix(rid):
        return ""

    def lead_line(hook, verdict, rid, tier, what, limit=400):
        return "%s: %s (%s) \u2014 %s" % (hook, verdict, rid, what), None

# ---- constants (design 6) ------------------------------------------------------------------
LINEAGE_CAP = 3
SESSION_CAP = 5
PIPELINE_REL_LINEAGE = 3
PIPELINE_REL_SESSION = 5
STOP_KEY_CAP = 1
# Stop-gate release policy: a False flag computes the verdict, keeps the old result and adds a `release-shadow:F<n>` event
RELEASE_ENFORCE = {"F2": True, "F3": True, "F4": True, "F5": True, "F6": True, "F7": True, "F9": True, "F12": True, "F15": False}
STOP_SESSION_CAP = 3                # blocks per violation family (S5, S3b, V3, V4) per session; S8 has none; re-arms when open ledger work exists (_open_flag); the loop guard for the S5/S3b/V3/V4 holds (by design)
WAIT_NOTE_THRESHOLD = 6             # consecutive wait-form closings on one live id before the advisory note (GAP-50k)
LOCK_TIMEOUT_MS = 200
LOCK_STALE_S = 10  # R3-A2-1: a lock file older (or dated further in the future) than this is broken; the critical section takes ms
TAIL_BYTES = 524288
TOOL_MIN = 5
SUBRET_MIN = 2
PROSE_MIN = 2
SUBRET_MIN_DECISION = 1  # K31: one subagent return is enough when its text carries decision or trade-off words
SUB_FILES_MAX = 128  # subagent transcript files read per Stop (newest first); the rest is reported as feature subagent_cap:<n>
PROSE_TOTAL_MAX = 1000000
CHOICE_TOTAL_MAX = 100000
SUB_OFFSET_MAX = 1 << 40
OPTION_PIPELINE_ENABLED = True  # kill switch (design 7.8); the hooks read it before anything else
BASH_WRITES_ENABLED = True  # K34: shell writes feed V4 and the S3b tool counter; False restores the structured-only view
BASH_CMDS_MAX = 500  # shell commands parsed per call (window, subagent read)
BASH_CMD_CHARS = 65536  # characters of one command text that are parsed
EVENT_MAX_BYTES = 4096
RECORD_SCAN_PIPELINE_REF = 50
RECORD_SCAN_LINEAGE = 20
RECORD_SCAN_ENTRIES = 5000  # R3-A2-3: directory entries listed per records/ lookup (the 50 and 20 above count matches)
RECORD_MAX_BYTES = 262144
STATE_MAX_BYTES = 262144
DECISIONS_MAX = 200

SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
STATE_DIR = os.path.join(".laiath", ".option-pipeline")

# ---- lineage normalisation (design 8.1, pinned by golden_lineage.json) ----------------------
STOPWORDS = frozenset("""
a an the and or but if then else of to in on at by for with from as into onto about over under up
down out off is are was were be been being am do does did done doing have has had having it its this
that these those there here we you your i me my our us they them their he she his her what which who
whom whose when where why how not no nor so than too very can could should would will shall may
might must also just only any all some each both more most other such same own via per vs
""".split())
STOPWORDS_SHA256 = hashlib.sha256("\n".join(sorted(STOPWORDS)).encode("utf-8")).hexdigest()
TOKEN_RE = re.compile(r"[\w./\-]+")
SUFFIXES = ("ing", "ed", "es", "s")
MIN_STEM = 4
SHORT_TOKENS = 3


def _stem(seg):
    for suf in SUFFIXES:
        if seg.endswith(suf) and len(seg) - len(suf) >= MIN_STEM:
            return seg[: -len(suf)]
    return seg


def norm_tokens(text):
    """Tokens in order of appearance (duplicates kept). A segment with a digit, `.`, `_` or `-` is an anchor kept
    unchanged; any other segment is stemmed."""
    s = unicodedata.normalize("NFKC", text or "").casefold()
    out = []
    for raw in TOKEN_RE.findall(s):
        for seg in raw.split("/"):
            seg = seg.strip("._-")
            if len(seg) < 2 or seg in STOPWORDS:
                continue
            if any(ch.isdigit() or ch in "_.-" for ch in seg):
                out.append(seg)
            else:
                out.append(_stem(seg))
    return out


def token_set(text):
    return sorted(set(norm_tokens(text)))


def _hex16(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def question_key(header, question, option_labels):
    toks = token_set((header or "") + " " + (question or ""))
    if len(toks) < SHORT_TOKENS:
        toks = sorted(set(toks) | {t for lab in option_labels for t in token_set(lab)})
    return " ".join(toks)


# Lineage ids join only within one surface: `lq-` (AUQ, from question keys) and `ld-` (decide.py and decision-json, from the
# subject) are built from different texts and never match; an escalated question joins its ledger row by the `d-` id in the
# question text (OPT-G09). `lr-`: R5 fallback lineage derived from the record id when no lineage was given.
def lineage_id(tool_input):
    """`lq-` plus 16 hex digits, or None when every question has an empty token set (session cap only)."""
    keys = []
    questions = tool_input.get("questions", []) if isinstance(tool_input, dict) else []
    for q in questions if isinstance(questions, list) else []:
        if not isinstance(q, dict):
            continue
        opts = q.get("options", [])
        labels = [str(o.get("label", "")) for o in opts if isinstance(o, dict)] if isinstance(opts, list) else []
        k = question_key(str(q.get("header", "") or ""), str(q.get("question", "") or ""), labels)
        if k:
            keys.append(k)
    if not keys:
        return None
    return "lq-" + _hex16("\n".join(sorted(keys)))


def decision_lineage(subject):
    k = " ".join(token_set(subject))
    return None if not k else "ld-" + _hex16(k)


def sentence_key(sentence):
    k = " ".join(token_set(sentence))
    return None if not k else "qs-" + _hex16(k)


def record_filename(lineage, record_id):
    return "%s__%s.json" % (lineage or "nolineage", record_id)


# ---- AskUserQuestion classes and hint (design 5.1, 3) ---------------------------------------
YES_RE = re.compile(r"^(?:yes|approve|confirm|ok)\b", re.I)
NO_RE = re.compile(r"^(?:no|stop|hold|cancel|reject)\b", re.I)
CRED_RE = re.compile(r"\b(?:passwords?|passphrases?|api[ -]?keys?|private keys?|credentials?|secrets?)\b", re.I)
FREE_START_RE = re.compile(r"^(?:enter|provide|paste|supply|type|allow|i(?:'ll| will) (?:paste|provide|enter))\b", re.I)
FREE_ONLY_RE = re.compile(r"^(?:skip|other|none|cancel)\b", re.I)
R2_RE = re.compile(
    r"\b(?:push(?:es|ed|ing)?|force[- ]push\w*|delet(?:e|es|ed|ing|ion)|drop(?:s|ped|ping)?|publish\w*"
    r"|sudo|credentials?|secrets?|spend\w*)\b", re.I)
B3_RE = re.compile(r"settings\.json|\bproduction\b", re.I)


def _question_class(q):
    opts = q.get("options", []) if isinstance(q, dict) else []
    labels = [str(o.get("label", "")).strip() for o in opts if isinstance(o, dict)]
    if len(labels) == 2 and YES_RE.match(labels[0]) and NO_RE.match(labels[1]):
        return "C"
    text = str(q.get("header", "") or "") + " " + str(q.get("question", "") or "")
    if (CRED_RE.search(text) and labels
            and all(FREE_START_RE.match(x) or FREE_ONLY_RE.match(x) for x in labels)
            and any(FREE_START_RE.match(x) for x in labels)):
        return "U"
    return "D"


def classify(tool_input):
    """Strictest question class (D over C over U). A model-supplied `answers` object is ignored (no class P)."""
    qs = tool_input.get("questions", []) if isinstance(tool_input, dict) else []
    classes = [_question_class(q) for q in qs if isinstance(q, dict)] if isinstance(qs, list) else []
    for c in ("D", "C", "U"):
        if c in classes:
            return c
    return "D"


USER_ONLY_REASONS = ("credential", "secret", "resource-access", "authorization")
RECOMMENDED_RE = re.compile(r"\(\s*recommended\s*\)", re.I)
DECISION_ID_RE = re.compile(r"\bd-[a-z0-9][a-z0-9-]{2,63}\b")
LEDGER_TAIL_READ = 262144


SUBJECT_OVERLAP = 0.5          # C3: share of the record subject's tokens that the question must hold
SUBJECT_MIN_TOKENS = 3         # C3: a subject with fewer tokens matches nothing
EVIDENCE_MIN_WORDS = 8         # C4: words in --escalation-evidence
ESC_USED_MAX = 512             # state.esc_used entries kept; a new id beyond it is refused (esc-used-cap), never evicted
DENIED_MAX = 64                # state.denied entries kept
CLASS_U_REASONS = ("credential", "secret", "resource-access")
SECTION4_CONDITIONS = (3, 4, 5, 6, 7)
# C9 and C10 (R1-rework-3): structural checks of a class-U question, no word list. The probe kinds of each reason are the read-only access
# attempts `decide.py record --probe <kind>:<target>` runs; a probe older than ACCESS_PROBE_MAX_AGE_S (one working hour, DR-R2-5) is stale.
PROBE_KINDS = {"credential": ("sudo", "git", "http"), "secret": ("env", "http"), "resource-access": ("path", "git", "http")}
ACCESS_PROBE_MAX_AGE_S = 3600
ASK_USER_ALT_ID = "ask-user"
# C6: an authorization record must name an action only the user can authorise (design 17 check C6 and UD-7; round 2
# rows R2-op1r2-1 and R2-op1r2-3, decision D1 of the round 2 fix report). Two parts, both required, except a bare push, land or
# publish question, which passes by the second way (the bare path, AUTH_BARE_RE, stated after the two parts):
#   1. a user-only action of the closed list AUTH_ACTION_NOUNS (each entry: id and pattern with its word forms); an
#      engineering object ("push an element", "land the lexer", "release the lock") is no entry, and a code noun
#      right after the match ("main function", "credentials struct", _NOT_CODE) cancels it, and
#   2. an authorization frame: the action is the object of approve, authorize, allow, permit, confirm, ok, go ahead,
#      sign off, may I, should I, shall I, can I, could I, do you want me to, would you like me to, is it ok to
#      (AUTH_FRAME, at most 80 characters before the action in one sentence), or it is followed by approved,
#      authorized, allowed, permitted, signed off or ok (AUTH_PASSIVE, at most 40 characters after it).
# A second way to pass, the bare path (AUTH_BARE_RE; R1-rnop-1, R2-rn2op-1, R2-rn2op-3): a question with no object noun passes when
# the verb push, land or publish is the whole action. It follows one of the bare frame words (AUTH_BARE_FRAME: approve, authorize,
# may I, should I, shall I, can I, could I, do you want me to, would you like me to, want me to, is it ok to, ok to, go ahead,
# sign off, allow me to, permit me to, give me permission to; allow, permit and confirm count only in the first-person forms
# allow me, permit me and confirm that I may), with only to, me, go ahead and, the, this, my, our or that between them, may be
# followed by it, this, that, these, those, them, now, again, please or today, and must end the sentence. A cited d- id with its
# brackets is removed from the text before the match (_CITED_ID_RE, so "May I push (d-abc123)?" passes), and a code noun after a
# determiner right before the frame word ("Is the stack ok to push?", _CODE_BEFORE_RE) cancels the match, the code-noun guard of
# _NOT_CODE seen from the subject side.
# Residual limit (R2-rn2op-5, accepted design limit): only push, land and publish are bare actions; a bare merge, release or deploy
# and a passive-tail phrasing ("Is the push OK?") stay refused, and such a question is asked through the recorded escalation path.
# The record subject and the question text are read, each on its own; the escalation evidence is not, so a word in
# the evidence ("sudo") never turns an engineering record into an authorization.
_CODE_NOUNS = (r'function|method|module|class|struct|object|type|field|dict|map|list|array|loop|file|config|helper'
               r'|wrapper|abstraction|routine|variable|param\w*|argument|schema|index|buffer|stack|queue|lexer|parser|count'
               r'|test|description|title|wording|template|comment|text|naming|note|header')
_NOT_CODE = r'(?!\s+(?:' + _CODE_NOUNS + r')s?\b)'
AUTH_ACTION_NOUNS = (
    ("N1 push", r'\bgit\s+push\b|\bpush(?:es|ed|ing)?\s+(?:(?:the|my|our|your|this|these|all)\s+)?(?:\S+\s+){0,2}?'
                r'(?:changes|commits?|branch(?:es)?|tags?|series)\b|\bpush(?:es|ed|ing)?\b(?:\s+\S+){0,4}?\s+to\s+(?:the\s+)?'
                r'(?:origin|remote|upstream|github|gitlab)\b'),
    ("N2 force push", r'\bforce[- ]?push\w*'),
    ("N3 pull request", r'\bpull[- ]requests?\b|\b(?-i:PRs?)\b'),
    ("N4 landing", r'\bland(?:s|ed|ing)?\s+(?:(?:the|this|my|our)\s+)?(?:\S+\s+)?(?:task|series|branch|changes|commits?|session)\b'
                   r'|\bland(?:s|ed|ing)?\b(?:\s+\S+){0,3}?\s+(?:on|onto|to|into)\s+(?:the\s+)?(?:main|master|trunk)\b'
                   r'|\blanding\s+(?:of\s+)?(?:(?:the|this|my)\s+)?(?:task|series|branch|changes|session)\b|\bfinal\s+landing\b'),
    ("N5 merge to a protected branch", r'\bmerg(?:e|es|ed|ing)\b(?:\s+\S+){0,4}?\s+(?:into|to|onto)\s+(?:the\s+)?'
                                      r'(?:main|master|trunk|release|production|default|protected)\b'),
    ("N6 release", r'\breleas(?:e|es|ed|ing)\s+(?:of\s+)?(?:(?:the|a|this|new)\s+){0,2}(?:version|v?\d+(?:\.\d+)+|package|crate'
                   r'|binary|artifacts?)\b|\breleas(?:e|es|ed|ing)\b(?:\s+\S+){0,4}?\s+(?:to\s+(?:the\s+)?(?:public|customers?|users'
                   r'|production|npm|pypi|registry)|publicly)\b'),
    ("N7 publish", r'\bpublish(?:es|ed|ing)?\b(?:\s+\S+){0,4}?\s+(?:(?:to|on)\s+(?:the\s+)?(?:npm|pypi|crates(?:\.io)?|registry'
                   r'|docker\s+hub|public|website|internet)|publicly)\b|\bpublish(?:es|ed|ing)?\s+(?:(?:the|a|this|new)\s+){0,2}'
                   r'(?:package|crate|release|docs|site|image)\b'),
    ("N8 branch deletion or close", r'\b(?:delet(?:e|es|ed|ing)|remov(?:e|es|ed|ing)|prun(?:e|es|ed|ing))\s+(?:the\s+)?'
                                   r'(?:(?:remote|feature|series|task|merged|old|stale|local)\s+){0,2}branch(?:es)?\b'
                                   r'|\bbranch\s+deletion\b|\bclos(?:e|es|ed|ing)\s+(?:the\s+)?(?:PR|pull[- ]request|branch|series)\b'),
    ("N9 credential, secret or token", r'\b(?:credentials?|secrets?|passwords?|passphrases?|(?:api|access|auth|bearer|oauth'
                                      r'|registry|personal|signing|ssh|private|production|prod|deploy)[- ]?(?:keys?|tokens?))\b'),
    ("N10 deploy to a shared environment", r'\bdeploy(?:s|ed|ing)?\b(?:\s+\S+){0,4}?\s+(?:to|on|into)\s+(?:the\s+)?'
                                          r'(?:production|prod|staging|live|shared|customers?)\b'),
    ("N11 paid or quota resource", r'\$\s?\d|\b(?:paid|billable|metered)\s+(?:\S+\s+){0,2}?(?:services?|api|plans?|tiers?'
                                  r'|resources?|instances?|runs?|compute|accounts?)\b|\b(?:api|gpu|compute|cloud|account|usage'
                                  r'|billing)\s+quotas?\b|\b(?:cloud|compute|gpu|api|vendor|billing|licen[sc]e)\s+(?:costs?|spend\w*'
                                  r'|bills?|fees?|charges?)\b|\bspend\w*\s+(?:\S+\s+){0,3}?(?:money|dollars?|USD|EUR|credits?'
                                  r'|budget)\b'),
    ("N12 permission or settings change", r'\b(?:chang\w*|edit\w*|updat\w*|modif\w*|grant\w*|widen\w*|rais\w*)\s+'
                                         r'(?:(?:the|my|your|its|our)\s+)?(?:\S+\s+)?(?:permissions?|settings(?:\.local)?\.json'
                                         r'|access\s+rights|privileges?)\b|\b(?:permission|access[- ]rights?)\s+(?:change|update'
                                         r'|edit)s?\b|\bsudo\b'),
    ("N13 install into the user environment (design C6)", r'\binstall\w*\b(?:\s+\S+){0,4}?\s+(?:system[- ]wide|globally)\b'),
    ("N17 install a library or application (design C6)", r'\binstall(?:s|ed|ing|ation)?\b(?:\s+\S+){0,5}?\s+(?:(?:python\s+|system\s+|missing\s+|the\s+)?'
                                                      r'(?:packages?|librar(?:y|ies)|dependencies|requirements?|applications?|apps?|software|toolchains?'
                                                      r'|toolkits?|compilers?|runtimes?|drivers?|sdks?|installers?|binar(?:y|ies)|oneapi|rustup'
                                                      r'|virtualenv|virtual\s+environment|submodules?)\b|\.venv\b|\bvenv\b)'
                                                      r'|\binstall(?:s|ed|ing|ation)?\b(?:\s+\S+){0,14}?\s+(?:into|in)\s+(?:(?:the|a|an|my|our|this|project)\s+)?'
                                                      r'(?:\.venv\b|\bvenv\b|\bvirtualenv\b|\bvirtual\s+environment\b|\bconda(?:\s+env(?:ironment)?)?\b)'
                                                      r'|\b(?:pip3?|apt(?:-get)?|npm|pnpm|yarn|cargo|conda|brew|winget|choco)\s+install\b'),
    ("N18 accept a license (design C6)", r'\b(?:accept\w*|agree\w*\s+to|sign\w*)\b(?:\s+\S+){0,5}?\s+(?:licen[cs]e|eula|terms\s+(?:of\s+use|and\s+conditions))\b'
                                       r'|\blicen[cs]e\s+(?:acceptance|agreement)\b|\bEULA\b'),
    ("N19 download an installer, image or weights from an outside host (design C6)",
     r'\b(?:download\w*|fetch\w*|pull\w*)\b(?:\s+\S+){0,6}?\s+(?:installers?|toolkits?|toolchains?|submodules?|binar(?:y|ies)|container\s+images?'
     r'|docker\s+images?|model\s+weights|weights|checkpoints?|gguf)\b|\b(?:download\w*|fetch\w*|pull\w*)\b(?:\s+\S+){0,6}?\s+(?:from|off)\s+'
     r'(?:an?\s+|the\s+)?(?:external|public|remote|outside|third[- ]party)\s+(?:hosts?|servers?|registr(?:y|ies)|mirrors?|urls?|sites?)\b'
     r'|\bgit\s+submodule\s+(?:update|add|init)\b|\b\d+(?:\.\d+)?\s?(?:GB|GiB)\s+(?:download|installer)\b'),
    ("N20 change the host account, groups, shell profile or network settings (design C6)",
     r'\b(?:add\w*|remov\w*|put\w*)\s+(?:\S+\s+){0,2}?(?:users?|accounts?|me|myself|\$USER)\b(?:\s+\S+){0,2}?\s+(?:to|from)\s+(?:the\s+)?(?:\S+\s+){0,3}?(?:groups?|sudoers)\b|\bgroup\s+(?:changes?|membership)\b|\bno_proxy\s+(?:cleared|unset)\b'
     r'|\b(?:edit\w*|modif\w*|chang\w*|updat\w*|append\w*)\b(?:\s+\S+){0,3}?\s+(?:~/|/etc/|\.bashrc|\.profile|\.zshrc|environment\s+variables?'
     r'|no_proxy|https?_proxy|proxy\s+(?:settings?|config\w*)|crontab|systemd\s+units?)'
     r'|\b(?:clear\w*|unset\w*|forc\w*)\s+(?:the\s+)?(?:no_proxy|https?_proxy|proxy)\b|\breboot\w*\b|\brestart\w*\s+(?:the\s+)?(?:machine|host|box|server|system)\b'),
    ("N21 add a host key or change known_hosts or a trust store",
     r'\b(?:add\w*|accept\w*|trust\w*|chang\w*|updat\w*|edit\w*|modif\w*|writ\w*|append\w*)\b(?:\s+\S+){0,5}?\s+(?:host[- ]?keys?|known[_-]?hosts|ssh[- ]keyscan|trust[- ]?stores?|ca[- ]certificates?)\b'
     r'|\bssh-keyscan\b|\bknown_hosts\b'),
    ("N14 delete or overwrite shared data (design C6)", r'\b(?:delet\w*|drop\w*|wip(?:e|es|ed|ing)|overwrit\w*|truncat\w*)\s+'
                                                        r'(?:the\s+)?(?:shared|production|prod|team|customer|remote|user)\s+'
                                                        r'(?:data(?:base|set)?s?|buckets?|tables?|backups?|files?|repo\w*)\b'),
    ("N15 send to an outside party (design C6)", r'\b(?:send\w*|upload\w*|post\w*|shar(?:e|es|ed|ing)|transmit\w*|email\w*)\b'
                                                r'(?:\s+\S+){0,4}?\s+(?:to|with)\s+(?:an?\s+|the\s+)?(?:external|third[- ]party|outside)\s+'
                                                r'(?:services?|part(?:y|ies)|vendors?|compan(?:y|ies))\b'),
    ("N16 act outside the task scope (design C6)", r'\boutside\s+(?:of\s+)?(?:the\s+|my\s+|this\s+)?(?:task|project|given|agreed)'
                                                  r'\s+scope\b|\boutside\s+the\s+scope\s+of\s+(?:the|this|my)\s+(?:task|project)\b'
                                                  r'|\b(?:act|work|go|step|proceed)\w*\b(?:\s+\S+){0,2}?\s+(?:out\s+of|outside|beyond)\s+(?:the\s+)?'
                                                  r'(?:task|prd)\s*(?:\'s\s+)?scope\b'
                                                  r'|\b(?:act|work|go|step|proceed)\w*\b(?:\s+\S+){0,2}?\s+out\s+of\s+scope\s+of\s+(?:the|this|my)\s+'
                                                  r'(?:task|project|prd)\b'),
)
# Headless runs: a credential or a secret is the only thing that only a person can supply. In a headless run no text tells an agent to take
# the safest option for one of them: the agent does not guess it, prints the blocked line `INFRA-ABORT user-only <kind> <ref>` and ends
# the run. An authorization (own feature-branch push, pull request create, claim-gate switch) is approved by the run itself and recorded; merge, release, publish and force-push are blocked work (D10):
# see headless_auto_approved and append_headless_record.
HEADLESS_USER_ONLY_ACTIONS = "credential or secret token"
HEADLESS_ABORT_KINDS = ("credential", "secret")     # the record kinds whose question gets the blocked line, not the R0 text
AUTH_FRAME = (r'\b(?:approv(?:e|es|ed|ing|al)|authori[sz](?:e|es|ed|ing|ation)|allow(?:s|ed|ing)?|permit(?:s|ted|ting)?'
              r'|confirm(?:s|ed|ing)?|ok(?:ay)?|go[- ]ahead|sign[- ]off|may\s+i|should\s+i|shall\s+i|can\s+i|could\s+i'
              r'|do\s+you\s+want\s+me\s+to|would\s+you\s+like\s+me\s+to|want\s+me\s+to|is\s+it\s+ok(?:ay)?\s+(?:to|if\s+i)'
              r'|(?:give|grant)\s+(?:me\s+)?(?:permission|the\s+go[- ]ahead))\b')
AUTH_PASSIVE = r'\b(?:approved|authori[sz]ed|allowed|permitted|signed\s+off|ok(?:ay)?)\b'
_AUTH_NOUN = "(?:" + "|".join("(?:%s)" % p for _n, p in AUTH_ACTION_NOUNS) + ")" + _NOT_CODE
_AUTH_GAP = r'(?:(?![.;!?](?:\s|$))[^\n]){0,%d}?'
AUTH_FRAME_RE = re.compile(AUTH_FRAME + _AUTH_GAP % 80 + _AUTH_NOUN + "|" + _AUTH_NOUN + _AUTH_GAP % 40 + AUTH_PASSIVE, re.I)
# R1-rnop-1: a bare question has no object noun ("May I push?", "Approve landing?", "Can I land this?", "OK to push?", "May I publish it?").
# The verb push, land or publish is then the whole action: it stands right after the frame (only to, me, go ahead and, the, this, my, our,
# that between them), may be followed by a pronoun or a time word (it, this, now, please), and must end the sentence, so "push an element",
# "land the lexer" and "add landing page" stay engineering. Only these three verbs are bare actions: push (N1), land (N4), publish (N7).
# R2-rn2op-3: the frame of the bare path is first-person or imperative only (AUTH_BARE_FRAME), so "Does the cache permit push?" and
# "Should the parser allow land?" stay engineering; a code noun after a determiner right before the frame word cancels the match.
AUTH_BARE_FRAME = (r'\b(?:approv(?:e|es|ing|al)|authori[sz](?:e|es|ing|ation)|(?:allow|permit)(?:s|ing)?\s+(?:me|us)'
                   r'|confirm(?:ing)?\s+(?:that\s+)?(?:i|we)\s+(?:may|can|should)|ok(?:ay)?(?=\s+to\b)|go[- ]ahead|sign[- ]off'
                   r'|may\s+i|should\s+i|shall\s+i|can\s+i|could\s+i|do\s+you\s+want\s+me\s+to|would\s+you\s+like\s+me\s+to'
                   r'|want\s+me\s+to|is\s+it\s+ok(?:ay)?\s+(?:to|if\s+i)|(?:give|grant)\s+(?:me\s+)?(?:permission|the\s+go[- ]ahead))\b')
AUTH_BARE_RE = re.compile(AUTH_BARE_FRAME + r'(?:\s+(?:to|me|go\s+ahead\s+and|the|this|my|our|that))*\s+(?:push(?:es|ed|ing)?|land(?:s|ed|ing)?'
                          r'|publish(?:es|ed|ing)?)(?:\s+(?:it|this|that|these|those|them|now|again|please|today))*(?=\s*(?:[?.!;]|$))', re.I)
_CODE_BEFORE_RE = re.compile(r'\b(?:the|a|an|this|that|these|those|my|our|its|your)\s+(?:\S+\s+)?(?:' + _CODE_NOUNS + r')s?\s+$', re.I)
# R2-rn2op-1: a cited d- id, with the brackets (and a see/ref word) around it, is no part of the question that is read for C6:
# gate_questions keeps the id inside the text, so "May I push (d-abc123)?" must read as "May I push ?".
_CITED_ID_RE = re.compile(r'[(\[]\s*(?:(?:see|ref|record|id|per|cf\.?)\s*:?\s*)?' + DECISION_ID_RE.pattern + r'\s*[)\]]|' + DECISION_ID_RE.pattern)


def _bare_action_named(t):
    """True when `t` holds a bare push, land or publish after a bare frame word with no code noun right before the frame (AUTH_BARE_RE)."""
    return any(not _CODE_BEFORE_RE.search(t[max(0, m.start() - 60):m.start()]) for m in AUTH_BARE_RE.finditer(t))


def auth_action_named(text):
    """True when `text` names an action of AUTH_ACTION_NOUNS inside an authorization frame (C6, both parts), or a bare push, land or publish
    that is the whole action of an authorization question (AUTH_BARE_RE). A cited d- id is removed first (_CITED_ID_RE)."""
    t = _CITED_ID_RE.sub(" ", str(text or "")[:4000])
    return bool(AUTH_FRAME_RE.search(t) or _bare_action_named(t))


# C6 step path (HG-013, HG-014): the workflow's own user-confirm steps are user-only by definition of the stage order, so an
# authorization record whose subject names one of them passes C6. Single owner of the list: this constant. The stage order
# (`stage_io.py order`, step text "platform_profile.py confirm is the USER's step" and "confirm the roadmap") is the source; a hook does not
# run stage_io.py, so this constant stays the owner on the hook side and test_c6_confirm_steps.py pins it equal to the
# `stage_io.py order --user-confirm` export wherever that export exists.
# Each entry: (stage id of `stage_io.py order`, user-confirm id, step name). The user-confirm id is the id
# `stage_io.py order --user-confirm` prints (`USER-CONFIRM <id> <stage> <text> | <escalation form>`), whose escalation form is a
# record subject that begins "user-confirm <id>". Only that form names a step (R2-sfixopt-1): free text that mentions the roadmap
# or the platform profile after a confirm, approve, accept or ok word is an engineering question and names no step.
USER_CONFIRM_STEPS = (
    ("S1", "platform-confirm", "platform profile confirm"),
    ("S5", "roadmap-confirm", "roadmap confirm"),
    ("R4", "pr-run-confirm", "PR run confirm"),
)
_USER_CONFIRM_RES = tuple(
    (sid, re.compile(r'^\s*user-confirm\s+' + re.escape(cid) + r'(?![\w-])', re.I)) for sid, cid, _n in USER_CONFIRM_STEPS)


def user_confirm_step_named(subject):
    """Stage id of USER_CONFIRM_STEPS whose escalation form ("user-confirm <id>") the record subject begins with, else None."""
    raw = str(subject or "")[:4000]
    for sid, form_rx in _USER_CONFIRM_RES:
        if form_rx.search(raw):
            return sid
    return None


# Claim-gate bypass subject: "claim-gate bypass S<n> for <N> minutes". S0 (write observer) and S6 (integrity guard whose
# kill switch would open .claude/.claim-gates-off to write tools) are never bypassed. `bypass_request` is the single parser.
BYPASS_REFUSED_SLICES = ("S0", "S6")
_BYPASS_RE = re.compile(r'\bclaim[- ]gate bypass (S[0-9]+) for ([0-9]{1,3}) minutes?\b', re.I)


def bypass_request(subject):
    """(slice, minutes) when `subject` holds a claim-gate bypass request of a bypassable slice of claim_schema.json for 1 to
    kill_switch_max_ahead_s // 60 minutes, else None. `*` never parses."""
    m = _BYPASS_RE.search(str(subject or "")[:4000])
    if not m:
        return None
    sl, minutes = m.group(1).upper(), int(m.group(2))
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "claim_schema.json"), encoding="utf-8") as fh:
            schema = json.load(fh)
        slices = schema.get("slice_ids") or []
        max_min = int((schema.get("constants") or {}).get("kill_switch_max_ahead_s")) // 60
    except (OSError, ValueError, TypeError):
        return None
    if sl not in slices or sl in BYPASS_REFUSED_SLICES or not 1 <= minutes <= max_min:
        return None
    return sl, minutes


def c6_authorization_ok(subject, question_text="", question_only=False):
    """C6 of design 17, the one test both validators run (the AUQ gate through escalation_valid and `decide.py record --escalate`,
    BD-7): the record subject or the question names an action only the user can authorise, or the record subject begins with
    the escalation form of a user-confirm step, or the record subject is a claim-gate bypass request (bypass_request).
    `question_only` (the AUQ and prose gate, P7b): the question text must name the action itself; the subject keyword path is
    dropped, the user-confirm step and bypass subject forms stay."""
    if question_only:
        return bool(auth_action_named(question_text) or user_confirm_step_named(subject) or bypass_request(subject))
    return bool(auth_action_named(subject) or auth_action_named(question_text) or user_confirm_step_named(subject)
                or bypass_request(subject))


def _ledger_tail_rows(root):
    """Ledger rows of the last LEDGER_TAIL_READ bytes (check C8), oldest first; unreadable ledger: []."""
    try:
        with open(ledger_path(root), "rb") as fh:
            size = os.fstat(fh.fileno()).st_size
            fh.seek(max(0, size - LEDGER_TAIL_READ))
            raw = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    rows = []
    for ln in raw.split("\n"):
        try:
            row = json.loads(ln)
        except ValueError:
            continue
        if isinstance(row, dict) and isinstance(row.get("decision"), dict):
            rows.append(row)
    return rows


def ledger_size(root):
    """Byte size of the decision ledger, 0 when it is missing."""
    try:
        return os.path.getsize(ledger_path(root))
    except OSError:
        return 0


def ledger_rows_since(root, session_id, pos):
    """(rows of this session appended after byte `pos`, current ledger size). A position past the end (a ledger that was
    replaced) starts at 0; at most the last LEDGER_TAIL_READ bytes are read, a cut first line is skipped as unparsable."""
    end = ledger_size(root)
    start = pos if isinstance(pos, int) and 0 <= pos <= end else 0
    start = max(start, end - LEDGER_TAIL_READ)
    try:
        with open(ledger_path(root), "rb") as fh:
            fh.seek(start)
            raw = fh.read(end - start).decode("utf-8", errors="replace")
    except OSError:
        return [], end
    rows = []
    for ln in raw.split("\n"):
        try:
            row = json.loads(ln)
        except ValueError:
            continue
        if isinstance(row, dict) and isinstance(row.get("decision"), dict) and row.get("session_id") == session_id:
            rows.append(row)
    return rows, end


_RECORD_CALL_RE = re.compile(r"\bdecide\.py\b[^|;&\n]*?\brecord\b")
_RECORD_ID_RE = re.compile(r"--id[ =]+['\"]?(d-[a-z0-9][a-z0-9-]{2,63})")


def cli_record_calls(entries):
    """[(entry index, decision id or None)] of the Bash calls that run `decide.py record`, in transcript order."""
    calls = []
    for i, e in enumerate(entries):
        if not isinstance(e, dict) or e.get("type") != "assistant":
            continue
        for b in _content(e):
            if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("name") == "Bash":
                cmd = (b.get("input") or {}).get("command") if isinstance(b.get("input"), dict) else None
                if isinstance(cmd, str) and _RECORD_CALL_RE.search(cmd):
                    m = _RECORD_ID_RE.search(cmd)
                    calls.append((i, m.group(1) if m else None))
    return calls


def ledger_row(root, session_id, decision_id):
    """Newest ledger row of this session whose decision id is `decision_id`, inside the tail (C8); else None."""
    for row in reversed(_ledger_tail_rows(root)):
        if row.get("session_id") == session_id and row["decision"].get("id") == decision_id:
            return row
    return None


def supply_shape(labels):
    """C9, the answer form of a class-U question: every option label is a supply label (FREE_START_RE) or a decline label (FREE_ONLY_RE),
    exactly one is a supply label. A menu of routes ("sudo apt" / "use conda") cannot take this shape."""
    labs = [str(x).strip() for x in labels or ()]
    if not labs or not all(FREE_START_RE.match(x) or FREE_ONLY_RE.match(x) for x in labs):
        return False
    return sum(1 for x in labs if FREE_START_RE.match(x)) == 1


def record_alternatives_ok(d):
    """C9, the record side: a class-U record lists no alternative the agent could run itself, so at most one alternative besides
    `ask-user` (the one the user supplies). A second one ("pip install --user") makes the question a technical choice."""
    alts = d.get("alternatives") if isinstance(d, dict) else None
    if not isinstance(alts, list):
        return True
    return sum(1 for a in alts if not (isinstance(a, dict) and a.get("id") == ASK_USER_ALT_ID)) <= 1


def _probe_named(kind, target, text):
    """C10: does the question text name the probe target? sudo: the word sudo; git and http: the URL, or its path without the leading
    slash and a `.git` suffix; path: the path or its base name; env: the variable name."""
    low = (text or "").lower()
    t = str(target or "").strip()
    if kind == "sudo":
        return re.search(r"\bsudo\b", low) is not None
    if not t:
        return False
    cands = [t]
    if kind in ("git", "http"):
        m = re.match(r"^[a-z][a-z0-9+.-]*://[^/]*(/.*)?$", t, re.I)
        path = (m.group(1) or "") if m else ""
        path = path.strip("/")
        if path.endswith(".git"):
            path = path[:-4]
        if path:
            cands.append(path)
    elif kind == "path":
        base = os.path.basename(t.rstrip("/"))
        if base:
            cands.append(base)
    return any(c.lower() in low for c in cands)


def _probe_target_ok(kind, target):
    """the probe target is well formed for its kind, the same shapes `decide.py parse_probe` accepts at write time (a hand-written or
    edited ledger row is checked here): sudo needs none; the others a non-empty string of at most 500 characters; env a variable name;
    http an http(s) URL; git not led by `-` (it would reach git as an option); path and git hold no NUL."""
    if kind == "sudo":
        return True
    if not isinstance(target, str) or not target.strip() or len(target) > 500 or "\x00" in target:
        return False
    t = target.strip()
    if kind == "env":
        return re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", t) is not None
    if kind == "http":
        return re.match(r"^https?://\S", t) is not None
    if kind == "git":
        return not t.startswith("-")
    return kind == "path"


def access_probe_ok(d, reason, text, now=None):
    """C10: the class-U record holds an access probe (`access_probe` {kind, target, exit, at}, written by `decide.py record --probe`) that
    failed (exit not 0), whose kind fits the reason (PROBE_KINDS), whose target the question names, and that is at most
    ACCESS_PROBE_MAX_AGE_S old, with a target of the shape its kind needs (_probe_target_ok)."""
    p = d.get("access_probe") if isinstance(d, dict) else None
    if not isinstance(p, dict):
        return False
    kind, code, at = p.get("kind"), p.get("exit"), p.get("at")
    if kind not in PROBE_KINDS.get(reason, ()):
        return False
    if not isinstance(code, int) or isinstance(code, bool) or code == 0:
        return False
    if not isinstance(at, (int, float)) or isinstance(at, bool):
        return False
    now = time.time() if now is None else now
    if at > now + 60 or now - at > ACCESS_PROBE_MAX_AGE_S:
        return False
    if not _probe_target_ok(kind, p.get("target")):
        return False
    return _probe_named(kind, p.get("target"), text)


UNDECIDED_SLUG = "escalate"       # synthesis.chosen of a not-able-to-decide record (a candidate id of its scout)
USER_ONLY_EXEMPT_FROM_EVIDENCE = True   # the four user-only kinds skip pipeline evidence; False makes them need it too


def escalation_needs_evidence(d):
    """True when the escalation decision `d` must carry pipeline evidence: a section 4 record; the four user-only kinds
    only when USER_ONLY_EXEMPT_FROM_EVIDENCE is False."""
    if not isinstance(d, dict) or d.get("escalated_to_user") is not True:
        return False
    return not (USER_ONLY_EXEMPT_FROM_EVIDENCE and d.get("user_only_reason") in USER_ONLY_REASONS)


def escalation_pipeline_error(root, d, session_id, ignore_ids=()):
    """None when the escalation decision `d` needs no pipeline evidence or holds it; else the text of the first failed test.
    Evidence = the record `d.pipeline_ref` names: valid schema, this session, scout and reviewer run rows, at least one review,
    synthesis.not_able_to_decide true with synthesis.chosen "escalate", synthesis.question sharing a word of 4+ letters with the
    subject, and no other standing decision of the session citing the same record (`ignore_ids`: ids being superseded now).
    I/O and malformed JSON deny; any other exception propagates to the caller's fail-open. One implementation for decide.py
    (record time) and escalation_valid (question time)."""
    if root is None or not escalation_needs_evidence(d):
        return None
    ref = str(d.get("pipeline_ref") or "").strip()
    if not re.match(r"^pr-[a-z0-9][a-z0-9-]{2,63}$", ref):
        return "the record has no --pipeline-ref naming a pipeline record (--no-pipeline-reason does not count for this question)"
    suffix = "__" + ref + ".json"
    try:
        paths = list(_scan(os.path.join(root, "records"), lambda n: n.endswith(suffix), RECORD_SCAN_PIPELINE_REF))
    except (OSError, ValueError):
        return "record unreadable"
    if not paths:
        return "no record file *%s in the pipeline records directory" % suffix
    last = "record unreadable or over the size limit"
    for path in paths:
        try:
            if os.path.getsize(path) > RECORD_MAX_BYTES:
                continue
            with open(path, encoding="utf-8") as fh:
                rec = json.load(fh)
        except (OSError, ValueError):
            continue
        if not isinstance(rec, dict) or rec.get("session_id") != session_id:
            last = "record is not a record of this session"
            continue
        errs = check_record(rec)
        if errs:
            last = "record fails the pipeline-record schema: " + "; ".join(errs[:3])
            continue
        prov = record_provenance_error(root, rec, session_id, path)
        if prov:
            return "record fails the provenance test (%s): %s" % (prov, PROVENANCE_HINT.get(prov, ""))
        syn = rec.get("synthesis") or {}
        if not rec.get("reviews"):
            return "record has no reviewer run"
        if syn.get("not_able_to_decide") is not True:
            return "record has no synthesis.not_able_to_decide: true"
        why = record_consistency_error(rec, d.get("chosen"), True)
        if why:
            return "record fails the consistency test (%s): synthesis.chosen must be %s, every support review needs evidence_for" % (why, UNDECIDED_SLUG)
        shared = [t for t in set(token_set(str(syn.get("question") or ""))) & set(token_set(str(d.get("subject") or ""))) if len(t) >= 4]
        if not shared:
            return "synthesis.question shares no word of 4 or more letters with the decision subject"
        mine, newest = d.get("id"), {}
        for row in _ledger_tail_rows(root):
            od = row["decision"]
            if row.get("session_id") == session_id and isinstance(od.get("id"), str):
                newest[od["id"]] = od
        for oid, od in newest.items():
            if (oid != mine and oid not in ignore_ids and od.get("pipeline_ref") == ref and not od.get("superseded_by")
                    and not od.get("resolved_by")):
                return "pipeline-record-reused: record %s already backs decision %s; one record backs one question" % (ref, oid)
        return None
    return last


def auth_options_ok(labels):
    """True when `labels` hold one approve-form label (YES_RE, FREE_START_RE, allow) and one decline-form label (NO_RE, FREE_ONLY_RE)."""
    ls = [str(x).strip() for x in labels]
    return (any(YES_RE.match(x) or FREE_START_RE.match(x) for x in ls)
            and any(NO_RE.match(x) or FREE_ONLY_RE.match(x) for x in ls))


def escalation_valid(row, q, state, lineage, session_id, medium="auq", now=None, root=None):
    """None when the escalation record `row` lets question `q` ({"text", "labels", "cls"}) through, else the reason id of
    the first failed check of design 17 (C1-C7; C8 is the tail read of ledger_row) or of R1-rework-3 (C9, C10: a class-U record only;
    the label shape of C9 is checked for an AskUserQuestion call, `medium` "auq", and not for a prose question)."""
    d = row.get("decision") if isinstance(row, dict) else None
    if not isinstance(d, dict) or row.get("session_id") != session_id or d.get("escalated_to_user") is not True or d.get("superseded_by") or d.get("resolved_by"):
        return "out-of-scope"                                                           # C1
    reason = d.get("user_only_reason")
    cond = d.get("section4_condition")
    if reason not in USER_ONLY_REASONS and not (isinstance(cond, int) and not isinstance(cond, bool)
                                                and cond in SECTION4_CONDITIONS):
        return "out-of-scope"                                                           # C2
    subj = set(token_set(str(d.get("subject") or "")))
    qtoks = set(token_set(q.get("text", "")))
    if len(subj) < SUBJECT_MIN_TOKENS or len(subj & qtoks) / float(len(subj)) < SUBJECT_OVERLAP:
        return "subject-mismatch"                                                       # C3
    evidence = str(d.get("escalation_evidence") or "")
    if (len(evidence.split()) < EVIDENCE_MIN_WORDS
            or not (str(d.get("pipeline_ref") or "").strip() or str(d.get("no_pipeline_reason") or "").strip())):
        return "no-evidence"                                                            # C4
    if root is not None and escalation_pipeline_error(root, d, session_id) is not None:
        return "no-pipeline-evidence"                                                   # a section 4 question needs a not-able-to-decide pipeline record
    used = (state or {}).get("esc_used") or {}
    if lineage and used.get(d.get("id")) not in (None, lineage):
        return "reused-id"                                                              # C5
    if reason == "authorization" and not c6_authorization_ok(d.get("subject"), q.get("text", ""), question_only=True):
        return "engineering-authorization"                                              # C6
    if reason == "authorization" and medium == "auq" and not auth_options_ok(q.get("labels") or []):
        return "auth-options"                                                           # F8: one approve and one decline label
    if q.get("cls") == "U" and reason not in CLASS_U_REASONS:
        return "kind-shape"                                                             # C7 (one direction only)
    if reason in CLASS_U_REASONS:
        if not record_alternatives_ok(d) or (medium == "auq" and not supply_shape(q.get("labels") or [])):
            return "technical-choice-mixed"                                             # C9
        if not access_probe_ok(d, reason, q.get("text", ""), now):
            return "no-access-probe"                                                    # C10
    return None


def _without_ids(q):
    """Copy of question dict `q` with every `d-` id removed from header and question text."""
    q2 = dict(q)
    for k in ("header", "question"):
        if isinstance(q2.get(k), str):
            q2[k] = DECISION_ID_RE.sub(" ", q2[k])
    return q2


# BD-9: the event `lineage_id` and the gate state keys (state.denied, state.esc_used) are built from different texts; an AUQ event
# names the state key too, in the typed event field `gate_lineage` (null when there is none), so an auditor can join an event
# to its state.


def gate_lineage(tool_input):
    """Lineage of the call with every cited `d-` id removed: citing a record does not make the question a new one
    (state.denied and state.esc_used keys, design 17 C5 and row R1-W11-21)."""
    qs = tool_input.get("questions", []) if isinstance(tool_input, dict) else []
    return lineage_id({"questions": [_without_ids(q) if isinstance(q, dict) else q
                                     for q in (qs if isinstance(qs, list) else [])]})


def gate_questions(tool_input):
    """[{"text", "labels", "cls", "lineage"}] of an AskUserQuestion input, one per question dict (lineage without ids)."""
    out = []
    qs = tool_input.get("questions", []) if isinstance(tool_input, dict) else []
    for q in qs if isinstance(qs, list) else []:
        if not isinstance(q, dict):
            continue
        opts = q.get("options", [])
        labels = [str(o.get("label", "")) for o in opts if isinstance(o, dict)] if isinstance(opts, list) else []
        out.append({"text": str(q.get("header", "") or "") + " " + str(q.get("question", "") or ""),
                    "labels": labels, "cls": _question_class(q), "lineage": lineage_id({"questions": [_without_ids(q)]})})
    return out


def question_gate(questions, root, session_id, state, actor="main", medium="auq"):
    """Scope-first gate of design 17 for every question of one call (AUQ) or every prose question (Stop).
    Returns {"result": "allow"|"return"|"deny", "why": first failing reason id or None, "per_question": [why...],
    "ids": [d-id or None...]}. A subagent whose AUQ passes gets "return" (it returns the question to its parent)."""
    per, ids = [], []
    used = (state or {}).get("esc_used") or {}
    new_ids = set()
    founds = [list(dict.fromkeys(DECISION_ID_RE.findall(q.get("text", "")))) for q in questions]
    count = {}
    for f in founds:
        for did in f:
            count[did] = count.get(did, 0) + 1
    for q, found in zip(questions, founds):
        why, did = None, None
        if len(found) > 1 or (found and count[found[0]] > 1):
            why = "shared-id"                                                           # C5: one id per question
        elif not found:
            why = "out-of-scope"
        else:
            did = found[0]
            row = ledger_row(root, session_id, did)
            why = "out-of-scope" if row is None else escalation_valid(row, q, state, q.get("lineage"), session_id, medium, None, root)
            if why is None and medium == "auq" and any(RECOMMENDED_RE.search(lab) for lab in q.get("labels", [])):
                why = "recommended-on-escalation"                                       # R1-rework-24: a user-only question has no recommended answer
            if why is None and did not in used:
                new_ids.add(did)
                if len(used) + len(new_ids) > ESC_USED_MAX:
                    why = "esc-used-cap"                                                # C5 memory full: refuse, never evict (D3)
        if why == "out-of-scope" and any(RECOMMENDED_RE.search(lab) for lab in q.get("labels", [])):
            why = "recommended"          # design 17 row 4: on an out-of-scope question the label picks the deny text; on a valid record it is the deny reason recommended-on-escalation (R1-rework-24)
        per.append(why)
        ids.append(did)
    first = next((w for w in per if w), None)
    if first:
        return {"result": "deny", "why": first, "per_question": per, "ids": ids}
    return {"result": "return" if actor == "subagent" and medium == "auq" else "allow",
            "why": "subagent-return" if actor == "subagent" and medium == "auq" else None,
            "per_question": per, "ids": ids}


def note_question(state, gate, lineage, questions):
    """Record the gate result in state: esc_used {id: lineage} on a pass, denied {lineage: [count, why]} on a deny.
    Returns the denied count of `lineage` after the update (0 on a pass)."""
    if gate["result"] != "deny":
        used = state.setdefault("esc_used", {})
        for did, q in zip(gate["ids"], questions):
            if did and (did in used or len(used) < ESC_USED_MAX):    # no eviction: a full map takes no new id (D3)
                used[did] = q.get("lineage") or lineage or ""
        return 0
    if not lineage:
        return 1
    denied = state.setdefault("denied", {})
    prev = denied.pop(lineage, [0, None])
    n = (prev[0] if isinstance(prev, list) and prev and isinstance(prev[0], int) else 0) + 1
    denied[lineage] = [n, gate["why"]]
    while len(denied) > DENIED_MAX:
        denied.pop(next(iter(denied)))
    return n


def escalation_cited(root, session_id, text):
    """True when `text` cites exactly one `d-` id whose ledger row passes escalation_valid for `text` (wrapper of the
    scope-first gate kept for callers outside the hooks; no state, so C5 is not checked)."""
    q = {"text": text or "", "labels": [], "cls": "D", "lineage": None}
    return question_gate([q], root, session_id, {}, "main", "prose")["result"] == "allow"


def auq_scope_violation(tool_input, root, session_id, state=None):
    """Reason id of the first question of the call that fails the scope-first gate, else None (wrapper)."""
    g = question_gate(gate_questions(tool_input), root, session_id, state or {}, "main", "auq")
    return g["why"] if g["result"] == "deny" else None


# Scope-first deny texts follow the hook message contract (sections 2 and 3):
# line 1 verdict, line 2 NEXT (the correction, runnable), optional DETAIL, STOP (terminal rule), REF. First denial <= 1300 bytes,
# repeat denial <= 850 bytes (R4). One table below owns head, next, detail, stop and the user's one-sentence system message (R10).
_ESC_CMD = ('python .laiath/scripts/decide.py record --id <new d-id> --subject "<the question>" --alt <value>:<slug>:R0 '
            '--chosen <value> --tier T0 --reason "<why>" --revisit-trigger "<when>" --escalate --user-only-reason '
            '<credential|secret|resource-access|authorization> --escalation-evidence "<8+ words: why you cannot decide>" '
            '--no-pipeline-reason "<why no pipeline>"')
_ESC_CMD_AUTH = _ESC_CMD.replace("<credential|secret|resource-access|authorization>", "authorization")
_DECIDE_CMD = ("python .laiath/scripts/decide.py record --id d-<slug> --subject \"<the choice>\" --alt a:<what a does>:R0 --alt b:<what b does>:R0 --chosen a --tier T0 --reason \"<why>\" --revisit-trigger \"<when>\"")
_DETAIL_SHORT = "DETAIL: only a credential, secret, resource-access or authorization question may be asked: record it with decide.py record --escalate --user-only-reason <kind>."
_DETAIL_FOUR = ("Only a credential, secret, resource-access or authorization (a permission or value only the user can give) goes to the user: "
                "escalate it with decide.py record --escalate --user-only-reason <kind> (line: /laiath:option-pipeline) and cite that one d- id "
                "in that one question. DC-STD-005 section 4 conditions 3 to 7 (binding conflict, irreversible tie, evidence gap, loop guard, "
                "departure from a user statement) use --section4-condition <3-7>. Before asking an authorization question again, check "
                "`python .laiath/scripts/decide.py approvals-list`: the user may already have approved it.")
_STOP_PROSE = "STOP: a 2nd denial of one record ends this ask (a new d- id is new); no plain text: decide it (`decide.py record`) or report blocked."
_REF = "REF: /laiath:option-pipeline"

SHORT_HEAD_BYTES = 200      # playbook R12: the inline verdict keeps this much of a long cause; the rest goes to the detail file


def write_detail(hook, rid, text):
    """Playbook R12: store the long detail of a hook message in `<pipeline root>/hook-detail/<hook>-<id>.md` (same path on a repeat,
    overwritten) and return its project-relative path; None when the write fails (the caller then keeps the detail inline)."""
    if os.environ.get("LAIATH_HOOK_DETAIL_INLINE") == "1":      # switch: keep every detail inline (older tests that pin the full text, debugging)
        return None
    try:
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in "%s-%s" % (hook, rid))[:80]
        d = os.path.join(pipeline_root(), "hook-detail")
        os.makedirs(d, exist_ok=True)
        full = os.path.join(d, safe + ".md")
        with open(full, "w", encoding="utf-8") as fh:
            fh.write(text.rstrip("\n") + "\n")
        return os.path.relpath(full, project_dir()).replace(os.sep, "/")
    except OSError:
        return None


def _short(text, limit=SHORT_HEAD_BYTES):
    """First `limit` bytes of `text`, cut at a word boundary, with an ellipsis when something was cut."""
    if len(text.encode("utf-8")) <= limit:
        return text
    cut = text.encode("utf-8")[:limit].decode("utf-8", "ignore")
    return cut.rsplit(" ", 1)[0].rstrip(",;:") + " ..."
SCOPE_FIRST_MAX_BYTES, SCOPE_REPEAT_MAX_BYTES, SCOPE_SYSTEM_MAX_BYTES = 1300, 850, 200      # playbook R4
_ACCEPTED_ACTIONS = ("Accepted actions: push to main, force-push, land, merge, release, branch delete, credential/secret/token, deploy, paid resource, "
                     "permission/sudo, install (package, library, toolkit, compiler, driver, application), license/EULA, "
                     "download from outside host, account/group/profile change, host key/known_hosts/trust-store change, delete shared data, send outside, out of scope, "
                     "claim-gate bypass (no S0/S6), "     # short form (inline budget); the full subject form is in decide.py c6_warning
                     "or a user-confirm step (" + ", ".join("%s user-confirm %s" % (s_, c_) for s_, c_, n_ in USER_CONFIRM_STEPS) + "; the subject begins with it).")
# One row per reason id: head (the verdict, names what failed), next (the one correction), detail (None or one line), stop (None or the
# terminal rule), system (the one plain sentence of systemMessage for the user, NF-14: it states the same remedy as next).
_SCOPE_HEADS = {
    "recommended": {
        "head": "the question marks an option (Recommended), so you already decided.",
        "next": "record the decision and carry on, do not ask: " + _DECIDE_CMD + " (above T0 the option-scout returns the option set first).",
        "detail": _DETAIL_FOUR, "stop": _STOP_PROSE,
        "system": "Option pipeline: a question was stopped: it marks a recommended option, so the agent decides it and records it."},
    "recommended-on-escalation": {
        "head": "the question cites a valid escalation record but marks an option (Recommended); a user-only question has no recommended answer.",
        "next": "ask it again with the same d- id and no (Recommended) label: only the value or the approval.",
        "detail": None, "stop": None,
        "system": "Option pipeline: a question was stopped: a question for a value or an approval only the user can give carries no "
                  "recommended option; the agent asks it again without the label."},
    "out-of-scope": {
        "head": "the question cites no valid escalation record.",
        "next": "if it is an engineering choice, decide it and record it, then carry on: " + _DECIDE_CMD,
        "detail": _DETAIL_FOUR, "stop": _STOP_PROSE,
        "system": "Option pipeline: a question was stopped: it is not in the allowed scope; decide it yourself and record it."},
    "subject-mismatch": {
        "head": "the cited record's subject is not this question (at least half of the subject's words must appear in the question).",
        "next": "record the question you actually ask: " + _ESC_CMD,
        "detail": None, "stop": _STOP_PROSE,
        "system": "Option pipeline: a question was stopped: its escalation record is about another question; the agent records "
                  "this question or decides it."},
    "no-evidence": {
        "head": "the cited record has no --escalation-evidence (8 words or more) or no --pipeline-ref / --no-pipeline-reason.",
        "next": "record it again with both: " + _ESC_CMD + "; or decide it yourself.",
        "detail": None, "stop": _STOP_PROSE,
        "system": "Option pipeline: a question was stopped: its escalation record lacks the evidence why the agent cannot decide; "
                  "the agent records it again with evidence or decides it."},
    "no-pipeline-evidence": {
        "head": "a section 4 question (not a credential, secret, resource-access or authorization ask) needs a pipeline record with a scout, reviewers and a not-able-to-decide verdict, and its record has none.",
        "next": "run /laiath:option-pipeline (main only) for a record with synthesis.not_able_to_decide true, then: decide.py record ... --escalate --section4-condition <3-7> --supersedes <old d-id> --pipeline-ref <pr-id> --tier T1; a subagent returns the question to main as ask-user <d-id>: <question> instead.",
        "detail": None, "stop": _STOP_PROSE,
        "system": "Option pipeline: a question was stopped: it needs an option-pipeline record showing the agent could not decide it; "
                  "the agent runs the pipeline or decides it."},
    "reused-id": {
        "head": "the cited d- id was already used for a different question; one record covers one question.",
        "next": "record this question under a new id: " + _ESC_CMD,
        "detail": None, "stop": _STOP_PROSE,
        "system": "Option pipeline: a question was stopped: its escalation id was already used for another question; the agent "
                  "records a new one."},
    "shared-id": {
        "head": "two questions cite one d- id, or one question cites several.",
        "next": "record one escalation per question and cite one d- id in each: " + _ESC_CMD,
        "detail": None, "stop": _STOP_PROSE,
        "system": "Option pipeline: a question was stopped: one escalation id was shared between questions; the agent records one "
                  "per question."},
    "engineering-authorization": {
        "head": "(C6) the subject and the question name no action only the user can approve.",
        "next": "user-only (install, sudo, license, push, \"act outside the task scope\", \"act out of the task scope\"): "
                "record \"May I <action>?\" --supersedes <old d-id>, ask citing it: " + _ESC_CMD_AUTH + "; else decide it.",
        "detail": _ACCEPTED_ACTIONS,
        "stop": "STOP: a 2nd C6 denial of 1 record ends this ask: no plain text; decide (`decide.py record`) or report blocked.",
        "system": "Option pipeline: a question was stopped: its record names no action only the user can approve; "
                  "the agent rewords it, or settles the question itself."},
    "auth-options": {
        "head": "an authorization question offers one approve option and one decline option, and this one does not.",
        "next": "ask it again with the same d- id and labels such as Allow and Cancel.",
        "detail": None, "stop": _STOP_PROSE,
        "system": "Option pipeline: a question was stopped: an approval question needs an approve and a decline option; "
                  "the agent asks it again with Allow and Cancel."},
    "esc-used-cap": {
        "head": "this session already used %d escalation ids, the limit of the reused-id memory." % ESC_USED_MAX,
        "next": "decide the question yourself and record it: " + _DECIDE_CMD,
        "detail": None, "stop": None,
        "system": "Option pipeline: a question was stopped: this session used all of its escalation ids; decide it yourself and "
                  "record it."},
    "kind-shape": {
        "head": "the question asks for a credential, secret or resource access, but the cited record is of another kind.",
        "next": "record it again with --user-only-reason credential, secret or resource-access: " + _ESC_CMD,
        "detail": None, "stop": _STOP_PROSE,
        "system": "Option pipeline: a question was stopped: it asks for a credential, secret or access but its record is of "
                  "another kind; the agent records it with the right kind."},
    "technical-choice-mixed": {
        "head": "the record is a credential, secret or resource-access record, but the question offers a choice you can make.",
        "next": "decide the choice yourself and ask only for the value or the access: one supply option plus decline options, and one --alt in the record: " + _ESC_CMD,
        "detail": None, "stop": _STOP_PROSE,
        "system": "Option pipeline: a question was stopped: it mixes a request for a credential, secret or access with a choice the agent "
                  "can make; the agent decides the choice and asks only for the value or access."},
    "no-access-probe": {
        "head": "the cited credential, secret or resource-access record holds no failed access attempt for this question.",
        "next": "record it again with --probe <kind>:<target> (a target the question names, tried at most %d seconds before the question): " % ACCESS_PROBE_MAX_AGE_S + _ESC_CMD,
        "detail": None, "stop": None,
        "system": "Option pipeline: a question was stopped: its record shows no failed attempt to get the access it asks for; the agent "
                  "tries the access first and records the result."},
    "masked-exit-code": {
        "head": "a decide.py or flow_verify.py call in this turn hid its exit code, so the record behind this question is not verified.",
        "next": "Run `decide.py record --escalate` directly in a prior turn (never mask `decide.py` or `flow_verify.py` exit codes with pipes, `|| true`, or `; echo`) and verify `exit 0` before calling `AskUserQuestion`; never batch both in the same assistant turn.",
        "detail": None, "stop": None,
        "system": "Option pipeline: a question was stopped: a decide.py call hid its exit code; run it directly and check exit 0 first."},
    "subagent-return": {
        "head": "you are a subagent: you do not ask the user.",
        "next": "return the question and its escalation d- id to your parent.",
        "detail": None, "stop": None,
        "system": "Option pipeline: a subagent question was stopped: the subagent returns it to its parent, which asks it."},
}


def _scope_row(why):
    return _SCOPE_HEADS.get("out-of-scope" if why in ("unescalated", None) else why, _SCOPE_HEADS["out-of-scope"])


def auq_scope_reason(why, prior=None):
    """permissionDecisionReason of a scope-first deny, in the hook message contract: verdict, NEXT, DETAIL, STOP, REF. `prior` =
    [count, reason] of an earlier deny of the same question: the repeat form drops REF and keeps DETAIL only inside SCOPE_REPEAT_MAX_BYTES (R4)."""
    row = _scope_row(why)
    rid = "out-of-scope" if why in ("unescalated", None) else why
    again = isinstance(prior, list) and prior and isinstance(prior[0], int) and prior[0] >= 1

    def build(tier):
        overflow = None
        if again:
            lines = ["Option pipeline: denied again (%s) \u2014 denied before (reason %s); %s"
                     % (rid, prior[1] if len(prior) > 1 and prior[1] else "out-of-scope", row["head"][0].lower() + row["head"][1:]), "NEXT: " + row["next"]]
        else:
            line1, overflow = lead_line("Option pipeline", "denied", rid, tier, row["head"])
            lines = [line1, "NEXT: " + row["next"]]
        if row["stop"]:
            lines.append(row["stop"])
        if overflow:
            lines.insert(2, "DETAIL: " + overflow)         # the head moved out of line 1 to make room for the tier
        if row["detail"]:
            at = 3 if overflow else 2
            path = write_detail("auq", rid, row["detail"] + "\n" + _ACCEPTED_ACTIONS + "\n" + _REF)
            if path:
                lines.insert(at, "DETAIL: see %s (why only a user-only question may be asked, and the accepted actions)." % path)
            elif not again or len("\n".join(lines + [row["detail"]]).encode("utf-8")) <= SCOPE_REPEAT_MAX_BYTES:
                lines.insert(at, row["detail"])         # no file: a repeat keeps DETAIL only while it stays inside the repeat budget
            elif len("\n".join(lines + [_DETAIL_SHORT]).encode("utf-8")) <= SCOPE_REPEAT_MAX_BYTES:
                lines.insert(at, _DETAIL_SHORT)         # a repeat too long for the full DETAIL keeps the one-line user-only route while it fits
        if not again:
            lines.append(_REF)
        return "\n".join(lines)

    if again:
        return build("")
    text = build(tier_prefix("RC8"))
    if len(text.encode("utf-8")) > SCOPE_FIRST_MAX_BYTES:
        text = build("")                                # the tier is dropped when the finished text would pass the first-denial cap
    return text


def auq_scope_system(why):
    """systemMessage of a scope-first deny: the one sentence of the reason id (NF-14: one table owns head, tail and sentence)."""
    return _scope_row(why)["system"]


def tier_hint(tool_input):
    """("T1"|"T2", ["term:<word>", ...]) from header and option labels only; never T0."""
    texts = []
    qs = tool_input.get("questions", []) if isinstance(tool_input, dict) else []
    for q in qs if isinstance(qs, list) else []:
        if not isinstance(q, dict):
            continue
        texts.append(str(q.get("header", "") or ""))
        texts.extend(str(o.get("label", "")) for o in q.get("options", []) if isinstance(o, dict))
    blob = " ".join(texts)
    found = []
    for rx in (R2_RE, B3_RE):
        for m in rx.finditer(blob):
            f = "term:" + re.sub(r"[^a-z0-9_.-]", "", m.group(0).lower().replace(" ", "-"))[:42]
            if f not in found:
                found.append(f)
    return ("T2" if found else "T1"), found


def tier_floor(reversibility, blast):
    """Tier floor of design section 3: T2 if R2 or B3; T0 if R0 and B1; otherwise T1."""
    if reversibility == "R2" or blast == "B3":
        return "T2"
    if reversibility == "R0" and blast == "B1":
        return "T0"
    return "T1"


def gate_file_hits(text):
    """Harness gate files (list `gate_files` in the conduct json) that `text` names, lower case, in list order. A chosen
    alternative that names one is B3 by the command text (the harness gates), so T0 is below its floor (OPT-G21).
    Unreadable list: no hits (fail open)."""
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_option_pipeline_conduct.json"), encoding="utf-8") as fh:
            names = json.load(fh).get("gate_files") or []
    except (OSError, ValueError):
        return []
    low = str(text or "").lower()
    return [n for n in names if isinstance(n, str) and n.lower() in low]


# ---- S5 prose question (design 5.5, exact) --------------------------------------------------
S5_FENCE_RE = re.compile(r"```.*?```", re.S)
S5_QLINE_RE = re.compile(r"\?[\s)\]}\"'`*_\u2019\u201d]*$")
S5_CHOICE_RE = re.compile(
    r"\b(?:which|should\s+i|shall\s+i|do\s+you\s+(?:want|prefer|need)|would\s+you\s+(?:like|prefer)"
    r"|(?:may|can|could)\s+i|(?:can|could|would)\s+you\s+(?:please\s+)?[a-z]+|is\s+it\s+(?:ok|okay|fine)\b"
    r"|how\s+(?:do|would)\s+you\s+(?:want|like)|want\s+me\s+to|let\s+me\s+know|your\s+(?:call|preference|choice)"
    r"|(?:does|do|would|will)\s+the\s+user\s+(?:accept|want|prefer|need)|do\s+they\s+(?:want|prefer)|or\s+do\s+you)\b",
    re.I)
S5_BULLET_RE = re.compile(r"^\s*(?:[>*+-]|\d+[.)])\s+")
S5_TAIL_LINES = 30
# a request for the user's confirmation or decision that carries no question mark ("Your confirmation needed on ...", "Please
# confirm ...", "Needed from you: ..."): the same prose question for the S5 check as a question-mark line with a choice word.
# `please` counts only at the start of a sentence; a request with a negation word before or inside it ("no confirmation
# needed from you", "nothing is needed from you") never counts.
S5_REQUEST_RE = re.compile(
    r"\byour\s+(?:confirmation|approval|go-ahead|sign-off|decision|answer|input)\s+(?:is\s+|are\s+)?(?:needed|required|requested|awaited)\b"
    r"|\b(?:needed|required)\s+from\s+you\b"
    r"|(?:^|[.:;!]\s+)[*_]*please\s+(?:confirm|approve|decide|choose|advise)\b"
    r"|\bawaiting\s+your\s+(?:confirmation|approval|go-ahead|sign-off|decision|answer|input)\b|\bwaiting\s+for\s+your\s+(?:confirmation|approval|go-ahead|decision|answer)\b"
    r"|(?:^|[.:;!]\s+)[*_]*(?:please\s+)?tell\s+me\s+(?:whether|which|if\s+you\s+(?:want|prefer|would))\b"   # an imperative ask, with no `?`
    r"|(?:^|[.:;!]\s+)[*_]*(?:shall|should)\s+i\s+(?:proceed|continue|go\s+ahead)\b"   # decision F2: asks with no `?`
    r"|(?:^|[.:;!]\s+)[*_]*(?:please\s+)?let\s+me\s+know\s+(?:whether|what\s+you\s+(?:decide|choose|prefer))\b"   # "let me know which layout you prefer" stays free: pinned by test_confirmation_wording_s5
    r"|(?:^|[.:;!]\s+)[*_]*your\s+(?:call|choice|preference)\s*(?:[.!:]|$)"
    r"|(?:^|[.:;!]\s+)[*_]*any\s+preference\b"
    r"|(?:^|[.:;!]\s+)[*_]*(?:choose|pick)\s+one\s+of\b"
    r"|(?:^|[.:;!]\s+)[*_]*decision\s+(?:needed|required)\s*:\s*\S"
    r"|(?:^|[.:;!]\s+)[*_]*reply\s+with\s+\S+\s+or\s+\S+"
    r"|(?:^|[.:;!]\s+)[*_]*proceed\s+with\s+(?:option|variant)\s+\w+\s*\?"
    r"|^\W*[A-Z0-9]\s+or\s+[A-Z0-9]\W*\?\W*$"
    r"|\bsay\s+if\s+you\s+want\b|\bif\s+you\s+want\s+(?!more\b|me\b|anything\b|further\b|details?\b|to\s+hear\b)(?:the|a|an|this|that|it|option|variant|[a-z]+\s+(?:option|variant))\b"
    r"|\byou\s+decide\b|\bi\s+need\s+you\s+to\s+(?:pick|choose|decide)\b",
    re.I)
S5_REQUEST_NEG_RE = re.compile(r"\b(?:no|not|never|without|nothing|none)\b|\w+n['\u2019]t\b", re.I)


# After an AskUserQuestion was denied in this session (state.denied is not empty), a denied ask is over: the same approval request
# worded as an offer or an instruction ("Tell me in chat to run it", "Say when you want me to resume", "run it yourself or tell me to
# proceed") is the denied question asked again in prose (telemetry 20261110, gap 28: S5 missed all of these because it wants a
# question mark or one of the S5_REQUEST_RE phrases). These phrases count as a prose question only in such a session, so a closing
# "let me know if you want more" stays free in every other session.
S5_DENIED_ASK_RE = re.compile(
    r"\b(?:tell|let)\s+me\b[^.\n]{0,60}?\b(?:proceed|go\s+ahead|run\b|install|approv|accept|continue|resume|where|which|whether|when|to)\b"
    r"|\bsay\s+(?:when|the\s+word|go\b|yes\b)"
    r"|\b(?:run|do|execute)\s+(?:it|this|that|the\s+(?:command|installer|install|script))\s+(?:yourself|by\s+yourself)\b"
    r"|\btelling\s+me\s+to\b|\byou\s+(?:can\s+)?run\s+(?:it|this|that|the\s+(?:command|installer|script))\b"
    r"|\b(?:reply|answer|respond|type)\b[^.\n]{0,40}?\b(?:proceed|approve|yes|go\s+ahead)\b"
    r"|\bif\s+you\s+(?:approve|allow|authori[sz]e|want\s+me\s+to)\b",
    re.I)


# A technical choice asked MID-LINE ("Do you want X or Y? Changing Y is larger.") ended no line with `?`, so S5_QLINE_RE
# missed it. A sentence that opens with a direct-address choice lead and offers an `or` alternative before its `?` is the same
# prose question. Quoted text ("...", '...', curly quotes) and inline code spans are removed first, so a question that is quoted,
# reported or shown as code never matches; a bare "Which do you prefer? I will go on." (no `or`) stays free text.
S5_MIDLINE_STRIP_RE = re.compile(r"`[^`\n]*`|\"[^\"\n]*\"|\u201c[^\u201d\n]*\u201d|(?<![\w])'[^'\n]*'(?![\w])|\u2018[^\u2019\n]*\u2019")
S5_MIDLINE_RE = re.compile(
    r"(?:^|(?<=[.!:;]\s))[*_]*(?:do\s+you\s+(?:want|prefer|need)|would\s+you\s+(?:like|prefer)|should\s+i|shall\s+i)\b"
    r"[^?.!\n]{0,300}\bor\b[^?.!\n]{0,300}\?(?=\s+\S)", re.I)   # bounded spans: no quadratic scan on a long line


# A closing line that lists a PENDING owner or technical decision ("Pending owner decisions: seat evidence channel,
# kill-switch over-cap.") is the same prose question as "Do you want X or Y?": the decision is the agent's to record
# (`decide.py record`, or `/laiath:option-pipeline` above T0), never to hand over as "pending". The line must OPEN with the
# pending-decision phrase (sentence start, after bullet and emphasis marks), so a mention inside a sentence stays free. Quoted
# text and code spans are removed first; a negated or empty list ("none", "no", "not"), a line that cites a d- id (its record is
# judged by V4/S3b, not here) stay free; a user-only keyword (credential, secret, authorization, ...) alone no longer frees a line (GAP-50o).
# Every span is bounded; there is no unbounded wildcard.
S5_PENDING_RE = re.compile(
    r"(?:^|(?<=[.!:;]\s))[*_]*(?:"
    r"(?:still\s+)?(?:pending|open|undecided|unresolved|outstanding)\s+(?:owner|technical|design)\s+(?:decisions?|questions?|choices?)"
    r"|(?:owner|technical|design)\s+(?:decisions?|questions?|choices?)\s+(?:(?:is|are|remains?|stays?)\s+)?(?:still\s+)?"
    r"(?:pending|open|undecided|unresolved|outstanding)"
    r")\b[*_]*\s{0,2}[:\u2014(-]\s{0,2}\S[^\n]{0,300}", re.I)
S5_PENDING_FREE_RE = re.compile(
    r"\b(?:none|nothing|no|not|zero|n/a|0|handled|resolved|answered|decided|recorded|closed|settled|kept|see|above|below|return)\b|\w+n['\u2019]t\b"
    r"|\bd-[a-z0-9][a-z0-9-]{2,63}", re.I)


def _s5_pending_hit(sent):
    """True for a line that opens with a pending owner/technical decision phrase and is not free text."""
    clean = S5_MIDLINE_STRIP_RE.sub(" ", sent)
    m = S5_PENDING_RE.search(clean)
    return bool(m) and not S5_PENDING_FREE_RE.search(clean[:m.end()])


# An item parked as "held for your approval" / "awaiting your decision" / "needs your confirmation" is a decision handed over
# as a status line. A non-bullet line must OPEN with the phrase (after emphasis marks and one short `Status:` label);
# a bullet (exempt from the other S5 checks) hits when it holds the phrase anywhere. Quoted text and code spans are removed
# first; negation, an approved/granted/answered word or a cited d- id frees the line. Every span is bounded.
_S5_HELD_POSS = r"(?:your|the\s+user(?:['’]s)?|user|owner(?:['’]s)?)"
_S5_HELD_NOUN = r"(?:approval|decision|confirmation|go-?ahead|sign-?off)\b"
S5_HELD_PHRASE = (
    r"(?:(?:held|parked|deferred|waiting|pending)\s+(?:for|on)\s+(?:" + _S5_HELD_POSS + r"\s+)?(?:explicit\s+)?" + _S5_HELD_NOUN
    + r"|awaiting\s+" + _S5_HELD_POSS + r"\s+(?:explicit\s+)?" + _S5_HELD_NOUN
    + r"|(?:needs?|requires?|pending)\s+" + _S5_HELD_POSS + r"\s+(?:explicit\s+)?" + _S5_HELD_NOUN + r")")
S5_HELD_ANY_RE = re.compile(S5_HELD_PHRASE, re.I)
S5_HELD_OPEN_RE = re.compile(r"^[*_\s]*(?:[A-Za-z][A-Za-z ]{0,24}:[*_\s]*)?" + S5_HELD_PHRASE, re.I)
S5_HELD_FREE_RE = re.compile(
    r"\b(?:none|nothing|not|already\s+approved|approved|granted|answered|recorded|decided|resolved)\b|\w+n['’]t\b"
    r"|\bd-[a-z0-9][a-z0-9-]{2,63}", re.I)


def _s5_held_hit(sent, bullet=False):
    """True for a line that parks an item as held for / awaiting the user's approval (non-bullet: the phrase opens the line)."""
    clean = S5_MIDLINE_STRIP_RE.sub(" ", sent)
    hit = S5_HELD_ANY_RE.search(clean) if bullet else S5_HELD_OPEN_RE.search(clean)
    return bool(hit) and not S5_HELD_FREE_RE.search(clean)


# A closing that hands an item to the user as a need ("blocked until you grant it", "waiting on you", "needs you to
# decide", "Two things need you:") is the held-for-approval case in other words. A bullet hits anywhere in the line; a non-bullet
# line hits too. Quoted text and code spans are removed first; S5_HELD_FREE_RE frees the line (negation, an approved/granted/
# answered word, a cited d- id). A restart-only notice ("the session restarts") is no hit. Every span is bounded.
_S5_HANDOVER_VERB = r"(?:grant|approve|provide|allow|confirm|decide|answer)"
_S5_HANDOVER_NUM = r"(?:\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|several|a\s+few)"
S5_HANDOVER_RE = re.compile(
    r"\bblocked\s+until\s+you\s+" + _S5_HANDOVER_VERB + r"\b"
    r"|\bwaiting\s+on\s+you\b"
    r"|\b(?:needs?|requires?)\s+you\s+to\s+(?:grant|approve|decide|choose|confirm|provide)\b"
    r"|(?:^|(?<=[.!:;]\s))[*_]*(?:" + _S5_HANDOVER_NUM + r"\s+(?:[A-Za-z-]+\s+){0,2}need\s+you\b[*_]*\s{0,2}(?::|$)"
    r"|(?:[A-Za-z-]+\s+){0,2}needs\s+you\b[*_]*\s{0,2}:)", re.I)


def _s5_handover_hit(sent):
    """True for a line that hands an item to the user as a need and is not free text (S5_HELD_FREE_RE)."""
    clean = S5_MIDLINE_STRIP_RE.sub(" ", sent)
    return bool(S5_HANDOVER_RE.search(clean)) and not S5_HELD_FREE_RE.search(clean)


def _s5_midline_hit(sent):
    return bool(S5_MIDLINE_RE.search(S5_MIDLINE_STRIP_RE.sub(" ", sent)))


_S5_QSENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
# One short label may precede the modal lead ("Decision for you: should I close t185 ...? Or ...", "Question: can you ..."); the
# label is skipped only when it ends in a colon within 30 letters, so a sentence that merely holds a colon later stays as before.
_S5_QSENT_YOU_RE = re.compile(r"^\W*(?:[A-Za-z][A-Za-z' ]{0,30}:[*_\s]*)?(?:(?:can|could|would|will)\s+you\b|(?:should|shall|may)\s+i\b)", re.I)   # a modal request lead; "Which do you prefer? ..." stays free (test_midline_choice_s5)


def _s5_qsent_hit(sent):
    """True when a question sentence that holds a choice word and addresses the user ends with `?` and the line goes on after it
    ("Can you paste the log? Then I can check."): `S5_QLINE_RE` wants the `?` at the line end,
    so the same ask with a follow-up sentence passed S5 (session A audit, 66ab8cd2:11372, :14546, :15850). Quoted text and code spans are removed first."""
    clean = S5_MIDLINE_STRIP_RE.sub(" ", sent)
    parts = _S5_QSENT_SPLIT_RE.split(clean.strip())
    for i, part in enumerate(parts[:-1]):
        part = part.strip()
        if part.endswith("?") and S5_CHOICE_RE.search(part) and _S5_QSENT_YOU_RE.search(part) and not S5_REQUEST_NEG_RE.search(part):
            return True
    return False


# HOOK-CHANGE-TRIAGE P16b F-3: a rhetorical question the agent answers itself is not a question to the user. (a) a `which` question
# with no second-person word and no other choice lead, followed by a statement in the same line, or a bold lead-in line;
# (b) `can/could you` + a perception or reasoning verb followed by a statement. `Which option do you prefer?`, `Which gate should I
# use?`, `Can you paste the log? Then I can check.` stay questions (pinned by test_s5_prose_false_positives).
_S5_RHET_YOU_RE = re.compile(r"\b(?:you|your|yours|we|us|i|me|want|prefer|like|choose|pick)\b", re.I)
_S5_RHET_PERCEIVE_RE = re.compile(r"^\W*(?:can|could)\s+you\s+(?:see|notice|spot|imagine|guess|tell\s+(?:why|how))\b", re.I)
# check-fix: the statement after a perception question must be declarative (`It is ...`), never an imperative (`Please paste it`).
_S5_RHET_DECL_RE = re.compile(r"^\W*(?:it|this|that|the|there|these|those|they|its|because|yes|no|here)\b", re.I)
_S5_RHET_BOLD_RE = re.compile(r"^\s*(?:\*\*|__)[^*_\n]*\?(?:\*\*|__)\s*$")


def _s5_which_only(q):
    hits = [m.group(0).lower() for m in S5_CHOICE_RE.finditer(q)]
    return bool(hits) and all(h == "which" for h in hits) and not _S5_RHET_YOU_RE.search(q)


def _s5_rhetorical_hit(sent):
    """True when the `?` of this line is a rhetorical question that the line itself answers (see the triage note above)."""
    clean = S5_MIDLINE_STRIP_RE.sub(" ", sent).strip()
    if _S5_RHET_BOLD_RE.match(clean):
        return _s5_which_only(clean)
    parts = _S5_QSENT_SPLIT_RE.split(clean)
    qs = [p for p in parts if p.endswith("?")]
    if len(qs) != 1 or len(parts) < 2 or parts[0] != qs[0]:
        return False
    if parts[1].endswith("?"):
        return False
    q = qs[0]
    return _s5_which_only(q) or bool(_S5_RHET_PERCEIVE_RE.search(q) and _S5_RHET_DECL_RE.match(parts[1])
                                     and not S5_REQUEST_RE.search(" ".join(parts[1:])))


def _s5_line_hit(sent, after_deny=False):
    """True when the (bullet-stripped) line is a prose question for S5: a line that ends with `?` and holds a choice word, or
    a request for the user's confirmation or decision (S5_REQUEST_RE) that is not negated; with `after_deny` also an offer or
    instruction that re-asks a denied question (S5_DENIED_ASK_RE), under the same negation guard."""
    rhet = _s5_rhetorical_hit(sent)
    if not rhet and S5_QLINE_RE.search(sent) and S5_CHOICE_RE.search(sent):
        return True
    if _s5_midline_hit(sent) or _s5_pending_hit(sent) or (not rhet and _s5_qsent_hit(sent)) or _s5_held_hit(sent) or _s5_handover_hit(sent):
        return True
    m = S5_REQUEST_RE.search(sent)
    if m:
        # decision F3: the negation guard reads only the sentence that holds the request ("No issues found. Please confirm the rename." is a request)
        return not S5_REQUEST_NEG_RE.search(re.split(r"[.!?;]\s+", sent[:m.end()])[-1])
    m = S5_DENIED_ASK_RE.search(sent) if after_deny else None
    # the negation guard of an offer reads only its own sentence ("I haven't installed it. Tell me to proceed." is a request)
    return bool(m) and not S5_REQUEST_NEG_RE.search(re.split(r"[.!?;]\s+", sent[:m.end()])[-1])


_S5_HEADING_ONLY_RE = re.compile(r"^[*_\s]*(?:still\s+)?(?:pending|open|undecided|unresolved|outstanding)\s+(?:owner|technical|design)\s+(?:decisions?|questions?|choices?)[*_\s]*:[*_\s]*$", re.I)


_S5_HEADING_JOIN_RE = re.compile(
    r"^([*_ \t]*(?:still\s+)?(?:pending|open|undecided|unresolved|outstanding)\s+(?:owner|technical|design)\s+(?:decisions?|questions?|choices?)[*_ \t]*:[*_ \t]*)\n+[ \t]*(?:[>*+-]|\d+[.)])[ \t]+",
    re.I | re.M)


def _s5_join_headings(text):
    """A heading-only `Pending owner decisions:` line followed by a bullet line is the same list as the one-line form: join the heading with its first bullet."""
    return _S5_HEADING_JOIN_RE.sub(lambda m: m.group(1) + " ", text or "")


def s5_match(text, after_deny=False):
    """First (from the end) of the last 6 non-empty lines that is a prose question (`_s5_line_hit`)."""
    text = _s5_join_headings(text)
    lines = [ln for ln in S5_FENCE_RE.sub("", text or "").split("\n") if ln.strip()]
    for ln in reversed(lines[-S5_TAIL_LINES:]):
        sent = S5_BULLET_RE.sub("", ln).strip()
        if _s5_line_hit(sent, after_deny):
            return sent[:300]
    return None


def s5_matches(text, after_deny=False):
    """Every line of the last 6 non-empty lines that s5_match would take, in text order, as (sentence, id_text): id_text
    is the sentence plus the line before it (where a prose question's escalation d- id may stand)."""
    text = _s5_join_headings(text)
    lines = [ln for ln in S5_FENCE_RE.sub("", text or "").split("\n") if ln.strip()]
    tail = lines[-S5_TAIL_LINES:]
    off = len(lines) - len(tail)
    out = []
    for i, ln in enumerate(tail):
        sent = S5_BULLET_RE.sub("", ln).strip()
        if _s5_line_hit(sent, after_deny):
            prev = lines[off + i - 1] if off + i >= 1 else ""
            out.append((sent[:300], prev + "\n" + sent))
    return out


_S5_LIST_BULLET_RE = re.compile(r"^\s*(?:[*+-]|\d+[.)])\s+")
_S5_ASKED_HEAD_RE = re.compile(r"\basked[*_\s]*:[*_\s]*$", re.I)
_S5_ASKED_INLINE_RE = re.compile(r"\basked[*_\s]*:", re.I)


def _s5_prose_candidates(text, after_deny=False):
    """Non-exempt lines of the last S5_TAIL_LINES non-empty lines (outside code fences) that match `_s5_line_hit`, in text order.
    Exempts lines starting with a bullet marker (`*`, `+`, `-`, `1.`, `1)`), sitting in a `>` blockquote, or following `asked:`
    (inline on the same line, or following a paragraph lead-in line ending with `asked:`)."""
    raw_lines = S5_FENCE_RE.sub("", text or "").split("\n")
    non_empty = []
    in_asked = False
    for raw in raw_lines:
        if not raw.strip():
            in_asked = False
            continue
        exempt = (
            raw.lstrip().startswith(">")
            or bool(_S5_LIST_BULLET_RE.match(raw))
            or in_asked
            or bool(_S5_ASKED_INLINE_RE.search(raw))
        )
        held_bullet = (exempt and _S5_LIST_BULLET_RE.match(raw) and not raw.lstrip().startswith(">") and not in_asked
                       and not _S5_ASKED_INLINE_RE.search(raw) and (_s5_held_hit(S5_BULLET_RE.sub("", raw).strip(), bullet=True)
                                                         or _s5_handover_hit(S5_BULLET_RE.sub("", raw).strip())))
        non_empty.append((raw, exempt, bool(held_bullet)))
        if _S5_ASKED_HEAD_RE.search(raw.strip()):
            in_asked = True
    tail = non_empty[-S5_TAIL_LINES:]
    off = len(non_empty) - len(tail)
    out = []
    for i, (ln, exempt, held_bullet) in enumerate(tail):
        if held_bullet:
            sent = S5_BULLET_RE.sub("", ln).strip()
            prev = non_empty[off + i - 1][0] if off + i >= 1 else ""
            out.append((sent[:300], prev + "\n" + sent))
            continue
        if exempt:
            continue
        sent = ln.strip()
        if _s5_line_hit(sent, after_deny):
            prev = non_empty[off + i - 1][0] if off + i >= 1 else ""
            out.append((sent[:300], prev + "\n" + sent))
    return out


def _prose_pairs(text, after_deny=False):
    """[(sentence, gate question)] for every S5 sentence of `text`; a sentence's d- id stands in it or the line before it.
    An id that another question of the message cites in its own sentence belongs to that question and is not borrowed
    by a neighbour (decision D2 of the round 2 fix): the neighbour has no id; two own-sentence citations are shared-id."""
    out = []
    matches = list(_s5_prose_candidates(text, after_deny))
    owned = {did for sent, _t in matches for did in DECISION_ID_RE.findall(sent)}
    for sent, id_text in matches:
        ids = DECISION_ID_RE.findall(sent) or [d for d in DECISION_ID_RE.findall(id_text) if d not in owned]
        out.append((sent, {"text": sent + (" " + ids[0] if ids and ids[0] not in sent else ""), "labels": [], "cls": "D",
                           "lineage": sentence_key(sent)}))
    return out


def _gate_message(pairs, root, sid, state):
    """Judge every (sentence, question) pair of ONE message in one scope-first gate call, so the shared-id check (C5)
    counts the ids across the whole message (round 2 row R2-op1r2-2): two sentences citing one id both fail shared-id.
    Returns [(sentence, gate)] with one per-sentence gate dict each."""
    if not pairs:
        return []
    g = question_gate([q for _s, q in pairs], root, sid, state or {}, "main", "prose")
    return [(s, {"result": "deny" if w else "allow", "why": w, "per_question": [w], "ids": [did]})
            for (s, _q), w, did in zip(pairs, g["per_question"], g["ids"])]


def prose_question_gate(text, root, sid, state):
    """Scope-first gate of the prose questions of one message (design 17, S5): [(sentence, gate)] for every S5 sentence
    of `text`, all judged in one gate call (ids counted across the message)."""
    return _gate_message(_prose_pairs(text, after_deny=bool((state or {}).get("denied"))), root, sid, state)


# a line is an ask-user return only when it STARTS (after blanks, bullet marks, a number with `.` or `)`, and bold marks) with
# `ask-user <d-id>` and a separator (`:`, a dash, end of line, closing bold marks), or with a `NEXT` label and a colon followed by
# `ask-user` and then a separator, a d- id or the end of the line (so a longer word such as `ask-user-later` never matches); a mid-sentence,
# backticked or negated mention (`NEXT: ask-user is not needed`, `NEXT: ask-user-later`) never matches
ASK_USER_RE = re.compile(
    r"^[ \t]*(?:(?:[-*>]|\d{1,3}[.)])[ \t]*)*"
    r"(?:NEXT[ \t*]*:[ \t*]*ask-user"
    r"(?:[ \t]*[:\u2014\u2013]|[ \t]+-(?:[ \t]|$)|[ \t]+d-[a-z0-9][a-z0-9_-]*|[ \t]*$)"
    r"|ask-user[ \t]+d-[a-z0-9][a-z0-9_-]*[ \t*]*(?:[:\u2014\u2013-]|$)).*$", re.I | re.M)
SUBAGENT_STOP_AGENT_CAP = 4     # SubagentStop blocks per agent_id (design 17, row 36)


def subagent_stop_questions(text, root, sid, state):
    """[(sentence, gate)] for a subagent's final message: every S5 prose question and every `ask-user` line (a
    `NEXT: ask-user ...` return), all through one scope-first gate call (ids counted across the message, R2-op1r2-2)."""
    pairs = _prose_pairs(text)
    seen = {s for s, _q in pairs}
    for m in ASK_USER_RE.finditer(S5_FENCE_RE.sub("", text or "")):
        line = S5_BULLET_RE.sub("", m.group(0)).strip()[:300]
        if line in seen:
            continue
        seen.add(line)
        pairs.append((line, {"text": line, "labels": [], "cls": "D", "lineage": sentence_key(line)}))
    return _gate_message(pairs, root, sid, state)


def subagent_stop_decide(state, agent_id, questions):
    """Block once per key `sub:<agent_id>:<sentence key>`, at most SUBAGENT_STOP_AGENT_CAP per agent_id (state mutated in
    place). Returns {"action": "block"|"allow", "sentence", "key", "released_by", "block_n", "why"}."""
    keys = state["stop_keys"]
    prefix = "sub:%s:" % agent_id
    used = sum(1 for k in keys if k.startswith(prefix))
    first = None
    for sent, g in questions:
        if g["result"] != "deny":
            continue
        k = prefix + (sentence_key(sent) or "qs-empty")
        if first is None:
            first = (sent, k, g["why"])
        if keys.get(k, 0) >= STOP_KEY_CAP:
            continue
        if used >= SUBAGENT_STOP_AGENT_CAP:
            return {"action": "allow", "sentence": sent, "key": k, "released_by": "cap", "block_n": keys.get(k, 0),
                    "why": g["why"]}
        if len(keys) >= 1000:
            return {"action": "allow", "sentence": sent, "key": k, "released_by": "cap", "block_n": 0, "why": g["why"]}
        keys[k] = keys.get(k, 0) + 1
        return {"action": "block", "sentence": sent, "key": k, "released_by": "none", "block_n": keys[k], "why": g["why"]}
    if first:
        return {"action": "allow", "sentence": first[0], "key": first[1], "released_by": "cap",
                "block_n": keys.get(first[1], 0), "why": first[2]}
    return {"action": "allow", "sentence": None, "key": None, "released_by": "none", "block_n": 0, "why": None}


# ---- SubagentStop: decisions a subagent lists in its final report ----------------------------
SUBAGENT_DECISION_AGENT_CAP = 6     # decision ids held per agent_id
SUBAGENT_DECISION_LIST_MAX = 20     # ids read from one report
_DECISION_HEAD_WORDS_RE = re.compile(r"\b(?:myself|made|took|taken|own)\b", re.I)
_DECISION_HEAD_RE = re.compile(r"^decisions?\b", re.I)


def subagent_listed_decisions(text):
    """Decision ids a subagent's final report lists in a decisions section ("Decisions I made myself" form), in text order.
    The section is a heading line (not a bullet) that starts with "decision" and holds a word of authorship (myself, made,
    took, taken, own); its entries are the bullet lines that follow, and the first `d-` id of each bullet is the decision it
    names. The section ends at a markdown heading or at the first unindented line that is not a bullet. Fenced blocks are
    ignored; an id mentioned elsewhere in the report is not a listing."""
    lines = S5_FENCE_RE.sub("", text or "").split("\n")
    ids, i = [], 0
    while i < len(lines):
        head = lines[i].strip().lstrip("#*_> \t").rstrip(":*_ \t")
        if (not S5_BULLET_RE.match(lines[i]) and len(head) <= 60 and _DECISION_HEAD_RE.match(head)
                and _DECISION_HEAD_WORDS_RE.search(head)):
            i += 1
            while i < len(lines):
                ln = lines[i]
                if not ln.strip():
                    i += 1
                    continue
                if ln.lstrip().startswith("#") or (not ln[:1].isspace() and not S5_BULLET_RE.match(ln)):
                    break
                if S5_BULLET_RE.match(ln):
                    m = DECISION_ID_RE.search(ln)
                    if m and m.group(0) not in ids:
                        ids.append(m.group(0))
                i += 1
            continue
        i += 1
    return ids[:SUBAGENT_DECISION_LIST_MAX]


def agent_has_bash(project_root, agent_type):
    """True when the agent definition `.claude/agents/<agent_type>.md` under `project_root` grants Bash. An agent whose card
    has no `tools:` line inherits every tool; an unknown, unreadable or unsafe agent type has no card and counts as a Bash
    agent (it is held: an agent that can run the command is the safe default)."""
    if not (isinstance(agent_type, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", agent_type)):
        return True
    try:
        with open(os.path.join(project_root, ".claude", "agents", agent_type + ".md"), encoding="utf-8") as fh:
            head = fh.read(4096).split("\n")
    except (OSError, ValueError):
        return True
    if not head or head[0].strip() != "---":
        return True
    for ln in head[1:]:
        if ln.strip() == "---":
            break
        if ln.lower().startswith("tools:"):
            return "bash" in [t.strip().lower() for t in ln.split(":", 1)[1].split(",")]
    return True


def subagent_decision_hold(state, agent_id, ids, recorded):
    """Hold once per key `subd:<agent_id>:<decision id>` for every id of `ids` that is not in `recorded` (the ids found in
    the ledger), at most SUBAGENT_DECISION_AGENT_CAP ids per agent_id (state mutated in place). Returns
    {"action": "block"|"allow", "ids": [held ids], "key": first key, "released": [unrecorded ids this Stop does not hold: held
    before, or past a cap]} (BD-5 a: the caller writes a release event per released id and hands it to main)."""
    keys = state["stop_keys"]
    prefix = "subd:%s:" % agent_id
    used = sum(1 for k in keys if k.startswith(prefix))
    held, released = [], []
    for did in ids:
        if did in recorded:
            continue
        k = prefix + did
        if keys.get(k, 0) >= STOP_KEY_CAP or used + len(held) >= SUBAGENT_DECISION_AGENT_CAP or len(keys) + len(held) >= 1000:
            released.append(did)
            continue
        held.append(did)
    for did in held:
        keys[prefix + did] = 1
    if not held:
        return {"action": "allow", "ids": [], "key": None, "released": released}
    return {"action": "block", "ids": held, "key": prefix + held[0], "released": released}


# S3b decision prose (design 5.4)
# W7 F-7: first-person choice forms only; status prose ("decided", "rather than", "instead of") is not a decision statement.
# R2-w7review2b-1 decision rule: a form counts only when the word after it shows a choice. The next word excludes narration:
# a particle after `picked` ("I picked up the log"), an infinitive, `not` or an adverb after `chose` and `choose` ("I chose to read",
# "I choose carefully"), a person or `the flow` or `the agent` after a `go with` form ("I'll go with you", "I'll go with the flow").
# `I went with` is dropped: its next word cannot tell "I went with the plan file" (a visit) from a choice.
_NARR_PICK = r"(?!\s+(?:up|out|on|through|along|back|apart|off|at)\b)"
_NARR_CHOOSE = r"(?!\s+(?:to|not|\w+ly)\b)"
_NARR_GO = r"(?!\s+(?:(?:you|him|her|them|us|me)\b|the\s+flow\b|the\s+agent\b(?!['\u2019]s)))"
PROSE_RE = re.compile(r"\b(?:i['\u2019]ll\s+go\s+with" + _NARR_GO + r"|i\s+will\s+go\s+with" + _NARR_GO
                      + r"|i\s+chose" + _NARR_CHOOSE + r"|i\s+choose" + _NARR_CHOOSE + r"|i\s+picked" + _NARR_PICK
                      + r"|i\s+opted\s+for|we\s+chose" + _NARR_CHOOSE + r"|i['\u2019]m\s+choosing" + _NARR_CHOOSE
                      + r"|i['\u2019]m\s+going\s+with" + _NARR_GO + r"|we['\u2019]re\s+going\s+with" + _NARR_GO
                      + r"|i\s+am\s+going\s+with" + _NARR_GO + r")\b", re.I)
# K31: words that mark a subagent return as carrying choices for its parent to record
RET_DECISION_RE = re.compile(r"(?<![\w/.\-])(?:decisions?|trade-?offs?|alternatives?|to\s+confirm|(?:user\s+)?confirmation)(?![\w/\-]|\.\w)", re.I)
_CODE_SPAN_RE = re.compile(r"`[^`\n]*`")


def has_ret_decision(text):
    """R4: a returned text carries decision words as prose; words inside code spans, paths and identifiers
    (`decision_mode`, docs/decisions/x.md, decision-json) are names, not decisions."""
    return bool(RET_DECISION_RE.search(_CODE_SPAN_RE.sub(" ", text or "")))

# K32: a returned list of choices: numbered items under a heading that names choices, decisions or alternatives
CHOICE_HEAD_RE = re.compile(r"^\s*(?:#+\s*)?[*_]*(?:[A-Za-z]+\s+){0,2}(?:choices|decisions|alternatives)\b", re.I)
HEADING_RE = re.compile(r"^\s*(?:#+\s|\*\*[^*\n]+\*\*\s*(?:\([^)\n]*\))?\s*:?\s*$)")
CHOICE_ITEM_RE = re.compile(r"^ {0,3}\d{1,2}[.)]\s+\S")


def count_choices(text):
    """Numbered items listed under a 'choices', 'decisions' or 'alternatives' heading of a returned text (heuristic)."""
    n, active = 0, False
    for ln in FENCE_RE.sub("", text or "").split("\n"):
        if CHOICE_HEAD_RE.match(ln) and not CHOICE_ITEM_RE.match(ln):
            active = True
        elif HEADING_RE.match(ln):
            active = False
        elif active and CHOICE_ITEM_RE.match(ln):
            n += 1
    return n


# ---- embedded schemas (copies of .laiath/schemas/option-pipeline/*.schema.json) -----------------
SCHEMAS = {
    'decision-json': json.loads(r'''{
 "$schema": "https://json-schema.org/draft/2020-12/schema",
 "$id": "laiath.option-pipeline/decision-json/v1",
 "title": "option-pipeline decision-json (agent-emitted decision record)",
 "type": "object",
 "required": [
  "v",
  "id",
  "subject",
  "alternatives",
  "chosen",
  "tier",
  "revisit_trigger"
 ],
 "additionalProperties": false,
 "properties": {
  "v": {
   "const": 1
  },
  "id": {
   "type": "string",
   "pattern": "^d-[a-z0-9][a-z0-9-]{2,63}$"
  },
  "lineage_id": {
   "type": "string",
   "pattern": "^(lq|ld)-[0-9a-f]{16}$"
  },
  "subject": {
   "type": "string",
   "minLength": 8,
   "maxLength": 300
  },
  "alternatives": {
   "type": "array",
   "minItems": 2,
   "maxItems": 8,
   "items": {
    "$ref": "#/$defs/alternative"
   }
  },
  "chosen": {
   "type": "string",
   "pattern": "^[a-z0-9][a-z0-9-]{0,31}$"
  },
  "tier": {
   "$ref": "#/$defs/tier"
  },
  "pipeline_ref": {
   "type": "string",
   "pattern": "^pr-[a-z0-9][a-z0-9-]{2,63}$"
  },
  "revisit_trigger": {
   "type": "string",
   "minLength": 8,
   "maxLength": 300
  },
  "lesson": {
   "type": "string",
   "minLength": 8,
   "maxLength": 500
  },
  "superseded_by": {
   "type": "string",
   "pattern": "^d-[a-z0-9][a-z0-9-]{2,63}$"
  },
  "resolved_by": {
   "type": "string",
   "pattern": "^(d-[a-z0-9][a-z0-9-]{2,63}|user)$"
  },
  "user_answer": {
   "type": "string",
   "maxLength": 500
  },
  "recorded_for": {
   "type": "string",
   "pattern": "^[A-Za-z0-9_-]{1,64}$"
  },
  "chosen_files": {
   "type": "integer",
   "minimum": 0
  },
  "check_status": {
   "enum": [
    "not-run",
    "run-pass",
    "run-fail"
   ]
  },
  "escalated_to_user": {
   "type": "boolean"
  },
  "user_only_reason": {
   "enum": [
    "credential",
    "secret",
    "resource-access",
    "authorization"
   ]
  },
  "section4_condition": {
   "type": "integer",
   "minimum": 3,
   "maximum": 7
  },
  "escalation_evidence": {
   "type": "string"
  },
  "no_pipeline_reason": {
   "type": "string"
  },
  "access_probe": {
   "type": "object",
   "required": [
    "kind",
    "target",
    "exit",
    "at"
   ],
   "additionalProperties": false,
   "properties": {
    "kind": {
     "enum": [
      "sudo",
      "path",
      "git",
      "env",
      "http"
     ]
    },
    "target": {
     "type": "string",
     "minLength": 1,
     "maxLength": 500
    },
    "exit": {
     "type": "integer"
    },
    "at": {
     "type": "number"
    }
   }
  }
 },
 "allOf": [
  {
   "if": {
    "properties": {
     "tier": {
      "properties": {
       "level": {
        "enum": [
         "T1",
         "T2"
        ]
       }
      },
      "required": [
       "level"
      ]
     }
    },
    "required": [
     "tier"
    ]
   },
   "then": {
    "required": [
     "pipeline_ref"
    ]
   }
  }
 ],
 "$defs": {
  "alternative": {
   "type": "object",
   "required": [
    "id",
    "summary",
    "reversibility"
   ],
   "additionalProperties": false,
   "properties": {
    "id": {
     "type": "string",
     "pattern": "^[a-z0-9][a-z0-9-]{0,31}$"
    },
    "summary": {
     "type": "string",
     "minLength": 4,
     "maxLength": 300
    },
    "reversibility": {
     "enum": [
      "R0",
      "R1",
      "R2"
     ]
    }
   }
  },
  "tier": {
   "type": "object",
   "required": [
    "level",
    "reversibility",
    "blast",
    "reason"
   ],
   "additionalProperties": false,
   "properties": {
    "level": {
     "enum": [
      "T0",
      "T1",
      "T2"
     ]
    },
    "reversibility": {
     "enum": [
      "R0",
      "R1",
      "R2"
     ]
    },
    "blast": {
     "enum": [
      "B1",
      "B2",
      "B3"
     ]
    },
    "reason": {
     "type": "string",
     "minLength": 4,
     "maxLength": 300
    }
   }
  }
 }
}'''),
    'pipeline-record': json.loads(r'''{
 "$schema": "https://json-schema.org/draft/2020-12/schema",
 "$id": "laiath.option-pipeline/pipeline-record/v1",
 "title": "option-pipeline pipeline record (AI-written evidence behind a T1/T2 decision)",
 "type": "object",
 "required": [
  "v",
  "record_id",
  "session_id",
  "tier",
  "scout",
  "reviews",
  "synthesis",
  "safe_fallback"
 ],
 "additionalProperties": false,
 "properties": {
  "v": {
   "const": 1
  },
  "record_id": {
   "type": "string",
   "pattern": "^pr-[a-z0-9][a-z0-9-]{2,63}$"
  },
  "session_id": {
   "type": "string",
   "pattern": "^[A-Za-z0-9_-]{1,128}$"
  },
  "lineage_id": {
   "type": "string",
   "pattern": "^(lq|ld)-[0-9a-f]{16}$"
  },
  "tier": {
   "enum": [
    "T1",
    "T2"
   ]
  },
  "scout": {
   "type": "object",
   "required": [
    "candidates"
   ],
   "additionalProperties": false,
   "properties": {
    "agent_id": {
     "type": "string",
     "pattern": "^[A-Za-z0-9_-]{1,128}$"
    },
    "candidates": {
     "type": "array",
     "minItems": 2,
     "maxItems": 8,
     "items": {
      "$ref": "#/$defs/candidate"
     }
    }
   }
  },
  "reviews": {
   "type": "array",
   "minItems": 1,
   "maxItems": 6,
   "items": {
    "$ref": "#/$defs/review"
   }
  },
  "synthesis": {
   "type": "object",
   "required": [
    "chosen",
    "why_operable_now",
    "overturn_evidence",
    "cheapest_next_check"
   ],
   "additionalProperties": false,
   "properties": {
    "chosen": {
     "type": "string",
     "pattern": "^[a-z0-9][a-z0-9-]{0,31}$"
    },
    "why_operable_now": {
     "type": "string",
     "minLength": 8,
     "maxLength": 600
    },
    "overturn_evidence": {
     "type": "array",
     "minItems": 1,
     "maxItems": 6,
     "items": {
      "type": "string",
      "minLength": 4,
      "maxLength": 300
     }
    },
    "cheapest_next_check": {
     "type": "string",
     "minLength": 8,
     "maxLength": 300
    },
    "not_able_to_decide": {
     "type": "boolean"
    },
    "question": {
     "type": "string",
     "minLength": 8,
     "maxLength": 300
    }
   }
  },
  "safe_fallback": {
   "type": "string",
   "minLength": 8,
   "maxLength": 300
  }
 },
 "allOf": [
  {
   "if": {
    "properties": {
     "tier": {
      "const": "T2"
     }
    },
    "required": [
     "tier"
    ]
   },
   "then": {
    "properties": {
     "reviews": {
      "minItems": 3
     }
    }
   }
  }
 ],
 "$defs": {
  "candidate": {
   "type": "object",
   "required": [
    "id",
    "summary",
    "reversibility"
   ],
   "additionalProperties": false,
   "properties": {
    "id": {
     "type": "string",
     "pattern": "^[a-z0-9][a-z0-9-]{0,31}$"
    },
    "summary": {
     "type": "string",
     "minLength": 4,
     "maxLength": 300
    },
    "reversibility": {
     "enum": [
      "R0",
      "R1",
      "R2"
     ]
    }
   }
  },
  "review": {
   "type": "object",
   "required": [
    "direction",
    "risk",
    "evidence_for",
    "evidence_against",
    "verdict"
   ],
   "additionalProperties": false,
   "properties": {
    "agent_id": {
     "type": "string",
     "pattern": "^[A-Za-z0-9_-]{1,128}$"
    },
    "direction": {
     "enum": [
      "feasibility",
      "reversibility-blast",
      "intent-scope",
      "general"
     ]
    },
    "risk": {
     "enum": [
      "low",
      "medium",
      "high"
     ]
    },
    "evidence_for": {
     "type": "array",
     "maxItems": 8,
     "items": {
      "type": "string",
      "minLength": 4,
      "maxLength": 300
     }
    },
    "evidence_against": {
     "type": "array",
     "maxItems": 8,
     "items": {
      "type": "string",
      "minLength": 4,
      "maxLength": 300
     }
    },
    "verdict": {
     "enum": [
      "support",
      "support-with-conditions",
      "oppose"
     ]
    }
   }
  }
 }
}'''),
    'event': json.loads(r'''{
 "$schema": "https://json-schema.org/draft/2020-12/schema",
 "$id": "laiath.option-pipeline/event/v1",
 "title": "option-pipeline telemetry event (one JSON line per hook decision)",
 "type": "object",
 "required": [
  "v",
  "ts",
  "session_id",
  "surface",
  "stage",
  "headless",
  "subagent",
  "lineage_id",
  "gate_lineage",
  "tier",
  "matched_features",
  "block_n",
  "session_ceiling",
  "action",
  "released_by",
  "selected_option",
  "n_options",
  "escalated_to_user",
  "outcome",
  "key",
  "decision_records",
  "ms"
 ],
 "additionalProperties": false,
 "properties": {
  "v": {
   "const": 1
  },
  "ts": {
   "type": "string",
   "format": "date-time"
  },
  "session_id": {
   "type": "string",
   "pattern": "^[A-Za-z0-9_-]{1,128}$"
  },
  "surface": {
   "enum": [
    "AUQ",
    "Stop",
    "DecideCLI",
    "SessionStart",
    "SubagentStart"
   ]
  },
  "stage": {
   "enum": [
    "S1",
    "S2",
    "S3",
    "S3b",
    "S4",
    "S5",
    "S6",
    "S8"
   ]
  },
  "headless": {
   "type": "boolean"
  },
  "subagent": {
   "type": "boolean"
  },
  "lineage_id": {
   "type": [
    "string",
    "null"
   ],
   "pattern": "^(lq|ld)-[0-9a-f]{16}$"
  },
  "gate_lineage": {
   "type": [
    "string",
    "null"
   ],
   "pattern": "^lq-[0-9a-f]{16}$"
  },
  "tier": {
   "enum": [
    "T0",
    "T1",
    "T2",
    null
   ]
  },
  "matched_features": {
   "type": "array",
   "maxItems": 16,
   "uniqueItems": true,
   "items": {
    "type": "string",
    "pattern": "^[a-z0-9_:.-]{1,48}$"
   }
  },
  "block_n": {
   "type": "integer",
   "minimum": 0,
   "maximum": 100
  },
  "session_ceiling": {
   "type": "integer",
   "minimum": 0,
   "maximum": 100
  },
  "action": {
   "enum": [
    "allow",
    "nudge",
    "deny",
    "block"
   ]
  },
  "released_by": {
   "enum": [
    "cap",
    "chain",
    "pipeline",
    "bypass",
    "shape",
    "error",
    "none"
   ]
  },
  "selected_option": {
   "type": [
    "string",
    "null"
   ],
   "maxLength": 120
  },
  "n_options": {
   "type": [
    "integer",
    "null"
   ],
   "minimum": 0,
   "maximum": 64
  },
  "escalated_to_user": {
   "type": "boolean"
  },
  "outcome": {
   "type": [
    "string",
    "null"
   ],
   "maxLength": 64
  },
  "key": {
   "type": [
    "string",
    "null"
   ],
   "maxLength": 64
  },
  "decision_records": {
   "type": [
    "integer",
    "null"
   ],
   "minimum": 0,
   "maximum": 100000
  },
  "ms": {
   "type": "integer",
   "minimum": 0,
   "maximum": 600000
  }
 },
 "allOf": [
  {
   "if": {
    "properties": {
     "action": {
      "enum": [
       "deny",
       "block"
      ]
     }
    },
    "required": [
     "action"
    ]
   },
   "then": {
    "properties": {
     "released_by": {
      "const": "none"
     },
     "block_n": {
      "minimum": 1
     }
    }
   }
  },
  {
   "if": {
    "properties": {
     "action": {
      "const": "deny"
     }
    },
    "required": [
     "action"
    ]
   },
   "then": {
    "properties": {
     "surface": {
      "const": "AUQ"
     }
    }
   }
  },
  {
   "if": {
    "properties": {
     "action": {
      "const": "block"
     }
    },
    "required": [
     "action"
    ]
   },
   "then": {
    "properties": {
     "surface": {
      "const": "Stop"
     }
    }
   }
  },
  {
   "if": {
    "properties": {
     "action": {
      "const": "nudge"
     }
    },
    "required": [
     "action"
    ]
   },
   "then": {
    "properties": {
     "surface": {
      "const": "AUQ"
     },
     "released_by": {
      "const": "none"
     }
    }
   }
  },
  {
   "if": {
    "properties": {
     "surface": {
      "const": "AUQ"
     }
    },
    "required": [
     "surface"
    ]
   },
   "then": {
    "properties": {
     "stage": {
      "enum": [
       "S1",
       "S2"
      ]
     }
    }
   }
  },
  {
   "if": {
    "properties": {
     "surface": {
      "const": "Stop"
     }
    },
    "required": [
     "surface"
    ]
   },
   "then": {
    "properties": {
     "stage": {
      "enum": [
       "S3",
       "S3b",
       "S4",
       "S5",
       "S6",
       "S8"
      ]
     }
    }
   }
  },
  {
   "if": {
    "properties": {
     "surface": {
      "enum": [
       "SessionStart",
       "SubagentStart"
      ]
     }
    },
    "required": [
     "surface"
    ]
   },
   "then": {
    "properties": {
     "stage": {
      "const": "S4"
     }
    }
   }
  },
  {
   "if": {
    "properties": {
     "stage": {
      "enum": [
       "S4",
       "S6"
      ]
     }
    },
    "required": [
     "stage"
    ]
   },
   "then": {
    "properties": {
     "action": {
      "const": "allow"
     }
    }
   }
  }
 ]
}'''),
}

# ---- embedded validator (the subset check_schemas.py implements) ---------------------------
DT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})$")
SUPPORTED = {
    "$schema", "$id", "title", "type", "enum", "const", "required", "properties",
    "additionalProperties", "items", "minItems", "maxItems", "uniqueItems",
    "minLength", "maxLength", "pattern", "minimum", "maximum", "format",
    "allOf", "if", "then", "$ref", "$defs",
}


def _type_ok(value, name):
    if name == "null":
        return value is None
    if name == "boolean":
        return isinstance(value, bool)
    if name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if name == "string":
        return isinstance(value, str)
    if name == "array":
        return isinstance(value, list)
    if name == "object":
        return isinstance(value, dict)
    raise ValueError("unsupported type " + name)


def _date_time_ok(s):
    if not DT_RE.match(s):
        return False
    try:
        datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return False
    return True


def validate(value, schema, root, path="$"):
    """Error strings (empty when valid). Raises ValueError for a keyword outside the supported subset."""
    unknown = set(schema) - SUPPORTED
    if unknown:
        raise ValueError("unsupported keywords %s at %s" % (sorted(unknown), path))
    errs = []
    if "$ref" in schema:
        ref = schema["$ref"]
        if not ref.startswith("#/"):
            raise ValueError("only local refs supported: " + ref)
        node = root
        for part in ref[2:].split("/"):
            node = node[part]
        errs += validate(value, node, root, path)
    if "type" in schema:
        names = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_type_ok(value, n) for n in names):
            return errs + ["%s: type %s expected, got %r" % (path, names, type(value).__name__)]
    if "const" in schema and (value != schema["const"] or isinstance(value, bool) != isinstance(schema["const"], bool)):
        errs.append("%s: expected const %r" % (path, schema["const"]))
    if "enum" in schema and value not in schema["enum"]:
        errs.append("%s: %r not in enum" % (path, value))
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            errs.append("%s: shorter than %d" % (path, schema["minLength"]))
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errs.append("%s: longer than %d" % (path, schema["maxLength"]))
        if "pattern" in schema and not re.search(schema["pattern"], value):
            errs.append("%s: does not match %s" % (path, schema["pattern"]))
        if schema.get("format") == "date-time" and not _date_time_ok(value):
            errs.append("%s: not a date-time" % path)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errs.append("%s: below minimum %s" % (path, schema["minimum"]))
        if "maximum" in schema and value > schema["maximum"]:
            errs.append("%s: above maximum %s" % (path, schema["maximum"]))
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errs.append("%s: fewer than %d items" % (path, schema["minItems"]))
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errs.append("%s: more than %d items" % (path, schema["maxItems"]))
        if schema.get("uniqueItems") and len({json.dumps(v, sort_keys=True) for v in value}) != len(value):
            errs.append("%s: items not unique" % path)
        if "items" in schema:
            for i, v in enumerate(value):
                errs += validate(v, schema["items"], root, "%s[%d]" % (path, i))
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                errs.append("%s: missing required %s" % (path, key))
        props = schema.get("properties", {})
        for key, sub in props.items():
            if key in value:
                errs += validate(value[key], sub, root, path + "." + key)
        if schema.get("additionalProperties") is False:
            for key in value:
                if key not in props:
                    errs.append("%s: unexpected property %s" % (path, key))
    for sub in schema.get("allOf", []):
        errs += validate(value, sub, root, path)
    if "if" in schema and "then" in schema and not validate(value, schema["if"], root, path):
        errs += validate(value, schema["then"], root, path)
    return errs


def semantic_decision(d):
    errs = []
    ids = [a.get("id") for a in d.get("alternatives", []) if isinstance(a, dict)]
    if len(set(ids)) != len(ids):
        errs.append("alternative ids not unique")
    if d.get("chosen") not in ids:
        errs.append("chosen is not an alternative id")
    t = d.get("tier", {})
    rank = {"T0": 0, "T1": 1, "T2": 2}
    floor = tier_floor(t.get("reversibility"), t.get("blast"))
    chosen_alt = next((a for a in d.get("alternatives", []) if isinstance(a, dict) and a.get("id") == d.get("chosen")), None)
    if chosen_alt and str(t.get("reversibility")) < str(chosen_alt.get("reversibility")):
        errs.append("tier reversibility %s is below the chosen alternative's %s (tier is computed on the chosen alternative)" % (
            t.get("reversibility"), chosen_alt.get("reversibility")))
    if rank.get(t.get("level"), 0) < rank[floor]:
        errs.append("declared tier %s is below the %s floor for %s/%s (V4)" % (
            t.get("level"), floor, t.get("reversibility"), t.get("blast")))
    if d.get("escalated_to_user") is True and (("user_only_reason" in d) == ("section4_condition" in d)):
        errs.append("an escalated decision names exactly one of user_only_reason and section4_condition")
    return errs


def semantic_record(r):
    errs = []
    ids = [c.get("id") for c in r.get("scout", {}).get("candidates", []) if isinstance(c, dict)]
    if len(set(ids)) != len(ids):
        errs.append("candidate ids not unique")
    if r.get("synthesis", {}).get("chosen") not in ids:
        errs.append("synthesis.chosen is not a candidate id")
    dirs = [v.get("direction") for v in r.get("reviews", []) if isinstance(v, dict)]
    if r.get("tier") == "T1" and "general" not in dirs:
        errs.append('T1 needs one review with direction general: set "direction": "general" on the option-reviewer review')
    if r.get("tier") == "T2" and not {"feasibility", "reversibility-blast", "intent-scope"} <= set(dirs):
        errs.append("T2 needs the three directions feasibility, reversibility-blast and intent-scope")
    return errs


def semantic_event(e):
    errs = []
    stage = e.get("stage")
    if stage == "S5" and e.get("lineage_id") is not None:
        errs.append("S5 carries lineage_id null (no AUQ lineage join)")
    if stage in ("S4", "S5") and e.get("key") is None:
        errs.append("%s needs a dedup key" % stage)
    if stage in ("S3b", "S6") and e.get("decision_records") is None:
        errs.append("%s needs decision_records" % stage)
    if stage == "S1" and (e.get("headless") or e.get("subagent")):
        errs.append("S1 is interactive main only")
    if stage == "S2" and not (e.get("headless") or e.get("subagent")):
        errs.append("S2 is headless or subagent only")
    if e.get("released_by") == "chain" and e.get("surface") != "Stop":
        errs.append("chain is a Stop release (one block per chain)")
    return errs


SEMANTIC = {"decision-json": semantic_decision, "pipeline-record": semantic_record, "event": semantic_event}


def check(instance, name):
    """Schema errors, else semantic errors, for one of the embedded schemas (same rule as check_schemas.check)."""
    schema = SCHEMAS[name]
    errs = validate(instance, schema, schema)
    if not errs:
        errs = SEMANTIC[name](instance)
    return errs


def check_decision(d):
    """(v3_errors, v4_errors) for a decision-json object. Schema and semantic errors are V3; the semantic rule that
    names V4 (declared tier below the R/B floor) is V4. Raises only for an unsupported schema keyword."""
    errs = check(d, "decision-json")
    v4 = [e for e in errs if e.endswith("(V4)")]
    return [e for e in errs if not e.endswith("(V4)")], v4


def check_record(r):
    return check(r, "pipeline-record")


def check_event(e):
    return check(e, "event")


# ---- paths, session ids ---------------------------------------------------------------------
def valid_session_id(x):
    return isinstance(x, str) and bool(SESSION_ID_RE.match(x))


def effective_session_id(payload):
    """The payload session id when valid; a subagent payload without one falls back to `a-<agent_id>` when valid.
    None when neither is usable (the hook then allows with an error)."""
    sid = payload.get("session_id")
    if valid_session_id(sid):
        return sid
    aid = payload.get("agent_id")
    if isinstance(aid, str) and valid_session_id("a-" + aid):
        return "a-" + aid
    return None


def project_dir():
    """`CLAUDE_PROJECT_DIR`, else the nearest ancestor of the cwd that holds a `.laiath` directory (a run from
    `.claude/hooks` without the variable wrote a stray `.claude/hooks/.laiath/`; only when the cwd is inside a `.claude` tree), else the cwd."""
    env = os.environ.get("CLAUDE_PROJECT_DIR")
    if env:
        return env
    cwd = os.getcwd()
    if ".claude" not in cwd.replace("\\", "/").split("/"):
        return cwd            # outside a `.claude` tree the cwd is the root (a hook run in a scratch dir keeps its state there)
    d = cwd
    for _ in range(40):
        if os.path.isdir(os.path.join(d, ".laiath")):
            return d
        up = os.path.dirname(d)
        if up == d:
            break
        d = up
    return cwd


def pipeline_root(base=None):
    return os.path.join(base or project_dir(), STATE_DIR)


def state_path(root, sid):
    return os.path.join(root, "gate", sid + ".json")


def lock_path(root, sid):
    return os.path.join(root, "gate", sid + ".lock")


# ---- records (design 5.3, 8.3) --------------------------------------------------------------
def _load_record(path, session_id):
    try:
        if os.path.getsize(path) > RECORD_MAX_BYTES:
            return None
        with open(path, encoding="utf-8") as fh:
            rec = json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(rec, dict) or rec.get("session_id") != session_id:
        return None
    try:
        if check_record(rec):
            return None
    except Exception:
        return None
    return rec


def _scan(records_dir, match, limit):
    """Paths in `records_dir` whose name satisfies `match`: at most `limit` matches are yielded and at most
    RECORD_SCAN_ENTRIES directory entries are listed (R3-A2-3: entries that do not match no longer use up the limit)."""
    n = hits = 0
    try:
        with os.scandir(records_dir) as it:
            for ent in it:
                n += 1
                if n > RECORD_SCAN_ENTRIES:
                    return
                if match(ent.name):
                    hits += 1
                    if hits > limit:
                        return
                    yield ent.path
    except OSError:
        return


def resolve_pipeline_ref(root, ref, session_id, chosen=None):
    """True when records/*__<ref>.json is a valid pipeline record with this session_id whose scout and reviewer agent ids have run
    rows (record_provenance_error; at most 50 matching files read)."""
    if not (isinstance(ref, str) and re.match(r"^pr-[a-z0-9][a-z0-9-]{2,63}$", ref)):
        return False
    suffix = "__" + ref + ".json"
    for path in _scan(os.path.join(root, "records"), lambda n: n.endswith(suffix), RECORD_SCAN_PIPELINE_REF):
        rec = _load_record(path, session_id)
        if rec is None or record_provenance_error(root, rec, session_id, path) is not None:
            continue
        if chosen is None:
            return True
        return record_consistency_error(rec, chosen) is None
    return False


def record_consistency_error(rec, chosen, undecided_ok=False):
    """None when the record supports `chosen`; else the name of the failed test. With `undecided_ok`, a record whose
    synthesis.not_able_to_decide is true passes when synthesis.chosen is "escalate": `chosen` is not compared and a review may oppose."""
    syn = rec.get("synthesis") or {}
    reviews = rec.get("reviews") or []
    if undecided_ok and syn.get("not_able_to_decide") is True:
        if syn.get("chosen") != UNDECIDED_SLUG:
            return "chosen-not-escalate"
    else:
        if syn.get("chosen") != chosen:
            return "chosen-mismatch"
        if any(r.get("verdict") == "oppose" for r in reviews):
            return "review-oppose"
    for r in reviews:
        if r.get("verdict") == "support" and not r.get("evidence_for"):
            return "support-without-evidence"
    return None


def find_lineage_record(root, lineage, session_id, tool_input=None):
    """Record id of a valid pipeline record for this lineage and session (R5), else None (at most 20 matching files read)."""
    if isinstance(lineage, str) and re.match(r"^(lq|ld)-[0-9a-f]{16}$", lineage):
        prefix = lineage + "__"
        for path in _scan(os.path.join(root, "records"), lambda n: n.startswith(prefix) and n.endswith(".json"),
                          RECORD_SCAN_LINEAGE):
            rec = _load_record(path, session_id)
            if rec is not None and rec.get("lineage_id") == lineage:
                return rec["record_id"]
    if tool_input and isinstance(tool_input, dict):
        qs = tool_input.get("questions")
        opts = []
        for q in qs if isinstance(qs, list) else []:
            if isinstance(q, dict):
                for o in q.get("options") or []:
                    if isinstance(o, str):
                        opts.append(o.lower().strip())
                    elif isinstance(o, dict) and o.get("label"):
                        opts.append(str(o.get("label")).lower().strip())
        if opts:
            s_opts = set(opts)
            for path in _scan(os.path.join(root, "records"), lambda n: n.startswith("nolineage__") and n.endswith(".json"),
                              RECORD_SCAN_LINEAGE):
                rec = _load_record(path, session_id)
                if rec is not None:
                    candidates = rec.get("scout", {}).get("candidates", [])
                    c_texts = {str(c.get("summary", "")).lower().strip() for c in candidates} | {str(c.get("id", "")).lower().strip() for c in candidates}
                    if s_opts.issubset(c_texts):
                        return rec["record_id"]
    return None


# ---- state (design 7.2, 7.3) ----------------------------------------------------------------
class LockError(Exception):
    """The per-session lock could not be taken in time (a lock older than LOCK_STALE_S is broken first, K42)."""


def empty_state():
    return {"v": 1, "session": {"blocks": 0, "stop_blocks": 0, "s8_stop_blocks": 0, "pipeline_releases": 0, "family_blocks": {}},
            "lineage_blocks": {}, "lineage_releases": {}, "stop_keys": {},
            "chain_blocked": False, "s8_chain_blocked": False, "s3b_blocked": False, "decision_records": 0,
            "s8_progress": {"tools": None},
            "scope": {"marker": None, "tool_use_total": 0, "subagent_returns_total": 0, "sub_offsets": {},
                      "ret_decision": False, "prose_total": 0, "choice_total": 0, "ledger_pos": 0},
            "decisions": {}}


def _int_in(x, hi=1000):
    return isinstance(x, int) and not isinstance(x, bool) and 0 <= x <= hi


def _counter_map(m):
    return isinstance(m, dict) and len(m) <= 1000 and all(isinstance(k, str) and _int_in(v) for k, v in m.items())


def _decision_entry_ok(v):
    """[lineage|None, hash8] (old shape), [lineage|None, hash8, rev, superseded_by|None] (K32) or the same plus the
    declared tier level (None, T0, T1 or T2; OPT-T17)."""
    if not (isinstance(v, list) and len(v) in (2, 4, 5) and (v[0] is None or isinstance(v[0], str)) and isinstance(v[1], str)):
        return False
    if len(v) == 2:
        return True
    return (_int_in(v[2]) and v[2] >= 1 and (v[3] is None or isinstance(v[3], str))
            and (len(v) == 4 or v[4] in (None, "T0", "T1", "T2")))


def validate_state(st):
    """(True, "") or (False, reason). A missing `scope` object is valid (defaults are added by normalise_state)."""
    if not isinstance(st, dict):
        return False, "not an object"
    if st.get("v") != 1 or isinstance(st.get("v"), bool):
        return False, "wrong v"
    s = st.get("session")
    if not isinstance(s, dict) or not all(_int_in(s.get(k)) for k in ("blocks", "stop_blocks", "pipeline_releases")):
        return False, "bad session counters"
    if not _int_in(s.get("s8_stop_blocks", 0)):
        return False, "bad session counters"
    if not _counter_map(s.get("family_blocks", {})):
        return False, "bad family_blocks"
    if not _counter_map(st.get("wait_counts", {})):
        return False, "bad wait_counts"
    wn = st.get("wait_noted", [])
    if not (isinstance(wn, list) and len(wn) <= 200 and all(isinstance(x, str) and len(x) <= 64 for x in wn)):
        return False, "bad wait_noted"
    for k in ("lineage_blocks", "lineage_releases", "stop_keys"):
        if not _counter_map(st.get(k)):
            return False, "bad " + k
    for k in ("chain_blocked", "s3b_blocked"):
        if not isinstance(st.get(k), bool):
            return False, "bad " + k
    if not isinstance(st.get("s8_chain_blocked", False), bool):
        return False, "bad s8_chain_blocked"
    if not _int_in(st.get("decision_records")):
        return False, "bad decision_records"
    sp = st.get("s8_progress", {"tools": None})
    if not (isinstance(sp, dict) and (sp.get("tools") is None or _int_in(sp.get("tools"), 1000000))):
        return False, "bad s8_progress"
    d = st.get("decisions")
    if not (isinstance(d, dict) and len(d) <= DECISIONS_MAX * 5 and all(
            isinstance(k, str) and _decision_entry_ok(v) for k, v in d.items())):
        return False, "bad decisions"
    sc = st.get("scope")
    if sc is not None:
        if not isinstance(sc, dict):
            return False, "bad scope"
        m = sc.get("marker")
        if not (m is None or (isinstance(m, str) and len(m) <= 64)):
            return False, "bad scope.marker"
        if not (_int_in(sc.get("tool_use_total", 0), 1000000) and _int_in(sc.get("subagent_returns_total", 0), 1000000)):
            return False, "bad scope totals"
        so = sc.get("sub_offsets", {})
        if not (isinstance(so, dict) and len(so) <= SUB_FILES_MAX and all(
                isinstance(k, str) and 0 < len(k) <= 128 and _int_in(v, SUB_OFFSET_MAX) for k, v in so.items())):
            return False, "bad scope.sub_offsets"
        if not isinstance(sc.get("ret_decision", False), bool):
            return False, "bad scope.ret_decision"
        if not _int_in(sc.get("prose_total", 0), PROSE_TOTAL_MAX):
            return False, "bad scope.prose_total"
        if not _int_in(sc.get("choice_total", 0), CHOICE_TOTAL_MAX):
            return False, "bad scope.choice_total"
        if not _int_in(sc.get("ledger_pos", 0), 1 << 40):
            return False, "bad scope.ledger_pos"
    eu = st.get("esc_used", {})                                         # optional (design 17 R1-W11-11)
    if not (isinstance(eu, dict) and len(eu) <= ESC_USED_MAX and all(
            isinstance(k, str) and isinstance(v, str) and len(v) <= 64 for k, v in eu.items())):
        return False, "bad esc_used"
    dn = st.get("denied", {})
    if not (isinstance(dn, dict) and len(dn) <= DENIED_MAX and all(
            isinstance(k, str) and isinstance(v, list) and len(v) == 2 and _int_in(v[0])
            and (v[1] is None or isinstance(v[1], str)) for k, v in dn.items())):
        return False, "bad denied"
    sh = st.get("subd_handed", [])                                      # optional (BD-5 b)
    if not (isinstance(sh, list) and len(sh) <= SUBAGENT_HANDED_MAX and all(isinstance(x, str) and len(x) <= 64 for x in sh)):
        return False, "bad subd_handed"
    return True, ""


def normalise_state(st):
    # esc_used and denied stay absent until note_question adds them (a round trip keeps the state unchanged)
    s = st.get("session")
    if isinstance(s, dict) and "s8_stop_blocks" not in s:
        s["s8_stop_blocks"] = 0
    if isinstance(s, dict) and "family_blocks" not in s:
        s["family_blocks"] = {}
    if "s8_chain_blocked" not in st:
        st["s8_chain_blocked"] = False
    if not isinstance(st.get("s8_progress"), dict):
        st["s8_progress"] = {"tools": None}
    sc =st.get("scope") if isinstance(st.get("scope"), dict) else {}
    st["scope"] = {"marker": sc.get("marker"), "tool_use_total": sc.get("tool_use_total", 0),
                   "subagent_returns_total": sc.get("subagent_returns_total", 0),
                   "sub_offsets": dict(sc.get("sub_offsets") or {}), "ret_decision": bool(sc.get("ret_decision", False)),
                   "prose_total": sc.get("prose_total", 0), "choice_total": sc.get("choice_total", 0),
                   "ledger_pos": sc.get("ledger_pos", 0)}
    return st


def read_state(root, sid):
    """(state, status): status "ok", "missing" (empty state returned) or "invalid" (state None, file untouched)."""
    path = state_path(root, sid)
    try:
        if os.path.getsize(path) > STATE_MAX_BYTES:
            return None, "invalid"
        with open(path, encoding="utf-8") as fh:
            st = json.load(fh)
    except FileNotFoundError:
        return empty_state(), "missing"
    except (OSError, ValueError):
        return None, "invalid"
    ok, _why = validate_state(st)
    if not ok:
        return None, "invalid"
    return normalise_state(st), "ok"


def write_state(root, sid, state):
    """Temp file plus os.replace (atomic on POSIX). Raises on any failure; the caller then allows."""
    path = state_path(root, sid)
    tmp = "%s.tmp%d" % (path, os.getpid())
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(state, fh, separators=(",", ":"), ensure_ascii=False)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _aside_name(path):
    return "%s.x%s" % (path, os.urandom(6).hex())


def _same_entry(a, b):
    return (a.st_ino, a.st_dev, a.st_mtime_ns) == (b.st_ino, b.st_dev, b.st_mtime_ns)


def _take_aside(path, expect):
    """Atomically move the entry at `path` away (os.rename to a unique name) and remove it only when it is the entry the
    caller examined (`expect`, an lstat result). A different entry (a live lock that replaced it in the meantime) is put
    back with os.link (os.rename for a directory) and False is returned. Never raises. R4-RA-4: the older unlink by path
    could remove a lock that another hook had just taken."""
    tmp = _aside_name(path)
    try:
        os.rename(path, tmp)
    except OSError:
        return False
    try:
        got = os.lstat(tmp)
        if _same_entry(got, expect):
            if stat.S_ISDIR(got.st_mode):
                os.rmdir(tmp)
            else:
                os.unlink(tmp)
            return True
        try:
            if stat.S_ISDIR(got.st_mode):
                os.rename(tmp, path)
                return False
            os.link(tmp, path)
        except OSError:
            pass
        os.unlink(tmp)
    except OSError:
        pass
    return False


def _lock_token_line():
    return ("%d %s %d\n" % (os.getpid(), os.urandom(4).hex(), time.monotonic_ns())).encode("ascii")


def _lock_is_young(path, st):
    """True when the lock file carries a hook's token whose monotonic stamp (comparable across processes of one boot and
    immune to a step of the wall clock) says it was taken less than LOCK_STALE_S ago. A lock without a valid token (planted
    by `touch`, or empty) is never young; a stamp from the future by more than a second (another boot) is not young."""
    try:
        if not stat.S_ISREG(st.st_mode) or st.st_size > 128:
            return False
        with open(path, "rb") as f:
            parts = f.read(129).decode("ascii", "replace").split()
        if len(parts) != 3 or not parts[0].isdigit() or not parts[2].isdigit():
            return False
        d = (time.monotonic_ns() - int(parts[2])) / 1e9
        return -1.0 <= d < LOCK_STALE_S
    except (OSError, ValueError):
        return False


def _stale_age(path):
    """(lstat, age in seconds) of a lock entry that no live hook can hold, else None: its mtime is LOCK_STALE_S or more
    away from now (either direction) and its own monotonic stamp, when it has one, does not say it is young."""
    try:
        st = os.lstat(path)
    except OSError:
        return None
    age = time.time() - st.st_mtime
    if -LOCK_STALE_S < age < LOCK_STALE_S or _lock_is_young(path, st):
        return None
    return st, age


def _break_stale_lock(path):
    """Remove a lock that no live hook can hold (K42): an entry whose mtime is LOCK_STALE_S or more away from now, in
    either direction (a crash leaves an old file, a forged future date must not outlive the age check). A directory or
    symlink in the lock's place is removed too. Returns the age in seconds when the entry was removed, else None.
    R4-RA-4: a lock whose own monotonic stamp is young is live whatever the wall clock says (a backwards clock step
    makes a live lock look future-dated). Breakers exclude each other with `<lock>.brk` (O_EXCL, itself broken when stale),
    so while one breaker holds it the stale entry cannot be replaced by anything but a holder that is already gone; the
    entry is re-examined under it and removed by an atomic rename to a unique name with an inode, device and mtime check
    (`_take_aside`), so a lock taken meanwhile is put back, never deleted."""
    first = _stale_age(path)
    if first is None:
        return None
    brk = path + ".brk"
    try:
        fd = os.open(brk, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        old = _stale_age(brk)                  # a breaker that crashed holding the mutex
        if old is not None:
            _take_aside(brk, old[0])
        return None
    except OSError:
        return None
    try:
        os.close(fd)
        again = _stale_age(path)
        if again is None or not _take_aside(path, again[0]):
            return None
        return int(abs(again[1]))
    finally:
        try:
            os.unlink(brk)
        except OSError:
            pass


def _release_lock(path, own, token=b""):
    """Remove our lock file `path` only while it is still our entry (`own`: the fstat taken at creation, `token`: the bytes we
    wrote); a lock that was broken as stale and taken again by another hook is left alone. The token is checked too because
    a filesystem that reuses a freed inode number and stamps mtime with a coarse clock (ext4) gives a retaken lock our inode and mtime."""
    try:
        got = os.lstat(path)
    except OSError:
        return
    if got.st_ino == own.st_ino and got.st_dev == own.st_dev:
        if token:
            try:
                with open(path, "rb") as f:
                    if f.read(len(token) + 1) != token:
                        return
            except OSError:
                return
        _take_aside(path, own)


@contextmanager
def locked(root, sid, timeout_ms=None, on_break=None):
    """Hold `gate/<sid>.lock` (O_CREAT|O_EXCL, poll every 10 ms). Raises LockError on timeout or any lock failure;
    the lock file is removed in `finally`, and only while it is still ours (same inode as our fd, R4-RA-4). A lock left by
    a crash or planted by an agent is broken once it is older than LOCK_STALE_S (K42, R3-A2-1): `on_break(age_seconds)` is
    called (its failure ignored) so the hook can write its event, and the lock is then taken normally. A younger lock is
    never broken."""
    os.makedirs(os.path.join(root, "gate"), exist_ok=True)
    path = lock_path(root, sid)
    deadline = time.monotonic() + (LOCK_TIMEOUT_MS if timeout_ms is None else timeout_ms) / 1000.0
    fd = None
    breaks = 0
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            break
        except OSError as e:
            # Windows reports a directory in the lock's place as EACCES, where POSIX says EEXIST: both mean "taken"
            if not (isinstance(e, FileExistsError) or (isinstance(e, PermissionError) and os.path.isdir(path))):
                raise LockError("lock failure: %s" % errno.errorcode.get(e.errno, e.errno))
            age = _break_stale_lock(path) if breaks < 2 else None
            if age is not None:
                breaks += 1
                if on_break is not None:
                    try:
                        on_break(age)
                    except Exception:
                        pass
                continue
            if time.monotonic() >= deadline:
                raise LockError("lock held")
            time.sleep(0.01)
    token = _lock_token_line()
    try:
        os.write(fd, token)
    except OSError:
        token = b""
    own = os.fstat(fd)
    os.close(fd)
    try:
        yield
    finally:
        _release_lock(path, own, token)


# ---- AskUserQuestion release order (design 6, R3 to R8) ------------------------------------
def auq_decide(state, lineage, cls, headless, record_ok):
    """Release rules for a headless question that failed the scope-first gate (R8 only; there is no R5 pipeline-record release, P7b; `state` is mutated in place
    only when result["write"] is true). There is no shape release (R3/R4) and no cap release (R6/R7) for an
    out-of-scope question (plan C.4, decision D-cap): it is denied every time. `cls` and `headless` are kept for the
    callers' signature. Returns {"action": allow|deny, "released_by", "rule", "block_n", "context", "write"}."""
    s = state["session"]
    s["blocks"] = min(s["blocks"] + 1, 1000)                            # R8 (counter bounded by validate_state)
    if lineage:
        lb = state["lineage_blocks"]
        prev = lb.pop(lineage, 0)
        while len(lb) >= DENIED_MAX:                                    # no cap release any more: bound the map
            lb.pop(next(iter(lb)))
        lb[lineage] = min(prev + 1, 1000)
        n = lb[lineage]
    else:
        n = s["blocks"]
    return {"action": "deny", "released_by": "none", "rule": "R8", "block_n": n, "context": None, "write": True}


# ---- telemetry (design 7.4, 9) --------------------------------------------------------------
_FEATURE_RE = re.compile(r"^[a-z0-9_:.-]{1,48}$")
LINEAGE_ID_RE = re.compile(r"^(lq|ld)-[0-9a-f]{16}$")
GATE_LINEAGE_RE = re.compile(r"^lq-[0-9a-f]{16}$")


def now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def make_event(session_id, surface, stage, action, released_by, headless=False, subagent=False, lineage_id=None, tier=None,
               matched_features=(), block_n=0, session_ceiling=0, selected_option=None, n_options=None,
               escalated_to_user=False, outcome=None, key=None, decision_records=None, ms=0, ts=None, gate_lineage=None):
    """One event with every field of event.schema.json, each truncated to its schema maximum."""
    feats = []
    for f in matched_features:
        f = str(f)[:48]
        if _FEATURE_RE.match(f) and f not in feats:
            feats.append(f)
    def _cut(x, n):
        return None if x is None else str(x)[:n]
    # R3-A1-3: lineage and tier can come from an agent-written block; an event never carries a value its schema rejects
    if not (isinstance(lineage_id, str) and LINEAGE_ID_RE.match(lineage_id)):
        lineage_id = None
    if not (isinstance(gate_lineage, str) and GATE_LINEAGE_RE.match(gate_lineage)):
        gate_lineage = None
    if tier not in ("T0", "T1", "T2"):
        tier = None
    if n_options is not None:
        n_options = max(0, min(64, int(n_options)))
    return {
        "v": 1, "ts": ts or now_iso(), "session_id": session_id, "surface": surface, "stage": stage,
        "headless": bool(headless), "subagent": bool(subagent), "lineage_id": lineage_id,
        "gate_lineage": gate_lineage, "tier": tier, "matched_features": feats[:16], "block_n": max(0, min(100, int(block_n))),
        "session_ceiling": max(0, min(100, int(session_ceiling))), "action": action, "released_by": released_by,
        "selected_option": _cut(selected_option, 120), "n_options": n_options,
        "escalated_to_user": bool(escalated_to_user), "outcome": _cut(outcome, 64), "key": _cut(key, 64),
        "decision_records": None if decision_records is None else max(0, min(100000, int(decision_records))),
        "ms": max(0, min(600000, int(ms))),
    }


def events_path(root):
    return os.path.join(root, "events.jsonl")


def ledger_path(root):
    return os.path.join(root, "ledger.jsonl")


def _append_line(path, line):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, line.encode("utf-8"))
    finally:
        os.close(fd)


def write_event(root, ev):
    """Append one line (single O_APPEND write under 4096 bytes: matched_features then outcome are dropped when too
    long). Returns True when written; any failure is ignored."""
    try:
        ev = dict(ev)
        if not valid_session_id(ev.get("session_id")):
            return False
        line = json.dumps(ev, separators=(",", ":"), ensure_ascii=False) + "\n"
        for field, empty in (("matched_features", []), ("outcome", None)):
            if len(line.encode("utf-8")) <= EVENT_MAX_BYTES:
                break
            ev[field] = empty
            line = json.dumps(ev, separators=(",", ":"), ensure_ascii=False) + "\n"
        if len(line.encode("utf-8")) > EVENT_MAX_BYTES:
            return False
        _append_line(events_path(root), line)
        return True
    except Exception:
        return False


def append_ledger(root, session_id, lineage, decision, ts=None, rev=None, supersedes=None, headless=None):
    """One ledger line `{v, ts, session_id, lineage, decision[, rev][, supersedes]}`; failure ignored. `rev` is the
    revision of this decision id in the session (2 or more: the same id re-declared); `supersedes` lists the other
    decision ids this line replaces (K32). `headless` (true or false, OPT-G28) is the run mode of the writer: LAIATH_HEADLESS_GOAL
    equal to 1; omitted when None. Readers use `effective_ledger`."""
    try:
        row = {"v": 1, "ts": ts or now_iso(), "session_id": session_id, "lineage": lineage, "decision": decision}
        if isinstance(rev, int) and rev >= 1:
            row["rev"] = rev
        if supersedes:
            row["supersedes"] = list(supersedes)
        if isinstance(headless, bool):
            row["headless"] = headless
        line = json.dumps(row, separators=(",", ":"), ensure_ascii=False) + "\n"
        _append_line(ledger_path(root), line)
        return True
    except Exception:
        return False


# ---- pipeline run rows (NF-08, R1-xcheckS-14) -------------------------------------------------
# stop-gate appends one row per SubagentStop of an option-scout or option-reviewer run; a pipeline record names the
# agent ids of its scout and reviewer runs (scout.agent_id, reviews[].agent_id) and record_provenance_error checks each against
# these rows, so a record no scout or reviewer run backs is refused. The one grace (R2-sfixopt-2): a record file that existed
# before the run-row writer, i.e. whose modification time and inode-change time both lie before PROVENANCE_CUTOVER, is accepted
# without run rows. No record field grants the grace, so the agent that writes a new record cannot claim it; a backdated mtime
# (touch -d) still moves the inode-change time to now. Revisit: drop the grace once no record older than the cutover remains.
PIPELINE_RUN_AGENTS = ("option-scout", "option-reviewer")
RUNS_READ_MAX = 1 << 20          # bytes of runs.jsonl read from the end (newest rows)
PROVENANCE_CUTOVER = "2026-11-08T05:13:52Z"   # the commit that added the run-row writer and the provenance test (UTC)
PROVENANCE_CUTOVER_EPOCH = datetime.strptime(PROVENANCE_CUTOVER, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def runs_path(root):
    return os.path.join(root, "runs.jsonl")


def append_run(root, session_id, agent_id, agent_type, return_text):
    """One run row `{v, ts, session_id, agent_id, agent_type, return_sha256}` for an option-scout or option-reviewer SubagentStop.
    Returns True when written; any other agent type, an invalid id or a failure writes nothing (the caller logs the gap)."""
    if agent_type not in PIPELINE_RUN_AGENTS or not valid_session_id(session_id):
        return False
    if not (isinstance(agent_id, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,128}", agent_id)):
        return False
    row = {"v": 1, "ts": now_iso(), "session_id": session_id, "agent_id": agent_id, "agent_type": agent_type,
           "return_sha256": hashlib.sha256(str(return_text or "").encode("utf-8", errors="replace")).hexdigest()}
    _append_line(runs_path(root), json.dumps(row, separators=(",", ":"), ensure_ascii=False) + "\n")
    return True


# ---- headless approval rows --------------------------------------------------------------------
# A headless run has no person to answer an authorization question, so the run approves the action itself (own feature-branch push, pull request
# create, a claim-gate switch; merge, release, publish and force-push are blocked work, D10) and leaves one row per approval in `gate/<session_id>.approvals.jsonl`, one file per
# session (main and its subagents share the session id; each row also carries the task, so a lister can filter by task). The row is
# written BEFORE the action is let through: a row that cannot be written means the action is not approved. A row is one JSON line of
# at most HEADLESS_ROW_MAX_BYTES, written with one O_APPEND write, so parallel subagents never interleave. The command text is never
# stored (it can carry a token), only its first 16 hex digits of a sha256. `gate/` is a protected path for Write, Edit and shell
# redirects; an interpreter program that opens the file for writing is not blocked, so the file is tamper-evident, not tamper-proof.
HEADLESS_ROW_MAX_BYTES = 1024     # under the atomic-append size of the platforms the hooks run on
HEADLESS_READ_MAX = 1 << 22       # bytes of one approvals file that the reader reads
HEADLESS_SOURCES = ("Bash", "AUQ")
HEADLESS_KINDS = ("approval", "bypass")
HEADLESS_BYPASS_DEFAULT_MINUTES = 60
APPROVALS_SUFFIX = ".approvals.jsonl"


def approvals_path(root, session_id):
    return os.path.join(root, "gate", session_id + APPROVALS_SUFFIX)


def _cut_text(x, n):
    return None if x is None else str(x)[:n]


_POINTER_PAYLOAD = None


def set_payload(payload):
    """Remember the hook payload so `_pointer_ref` resolves the caller's own session (also forwarded to `_task_pointer`)."""
    global _POINTER_PAYLOAD
    _POINTER_PAYLOAD = payload if isinstance(payload, dict) else None
    try:
        import sys as _sys
        _d = os.path.dirname(os.path.abspath(__file__))
        if _d not in _sys.path:
            _sys.path.insert(0, _d)
        import _task_pointer as _tp
        _tp.set_payload(payload)
    except ImportError:
        pass


def _pointer_ref(project, payload=None):
    """Repo-relative task path of the active session pointer (see `_task_pointer`), else None."""
    try:
        import sys as _sys
        _d = os.path.dirname(os.path.abspath(__file__))
        if _d not in _sys.path:
            _sys.path.insert(0, _d)
        import _task_pointer as _tp
        return _tp.read_current_task(project, payload if payload is not None else _POINTER_PAYLOAD)
    except ImportError:
        # No pointer module: with any session id known read nothing (never another session's legacy file).
        if any(os.environ.get(k, "").strip() for k in ("CLAUDE_CODE_SESSION_ID", "CLAUDE_SESSION_ID", "LAIATH_SESSION_ID")):
            return None
        try:
            with open(os.path.join(project, ".laiath", ".current-task"), encoding="utf-8") as fh:
                return fh.read().strip() or None
        except OSError:
            return None


def _current_task(project):
    """Name of the task this run works on: the directory of LAIATH_SUBTASKS_FILE, else the first line of
    the session pointer (`.laiath/.sessions/<sid>.task`); None when neither names one."""
    try:
        sub = os.environ.get("LAIATH_SUBTASKS_FILE")
        if sub:
            name = os.path.basename(os.path.dirname(sub.replace("\\", "/")))
        else:
            ref = _pointer_ref(project) or ""
            name = os.path.basename(ref.splitlines()[0].strip().replace("\\", "/").rstrip("/")) if ref else ""
        return name or None
    except (OSError, ValueError):
        return None


def append_headless_record(root, payload, source, kind, action, ref=None, command=None, slice=None, minutes=None,
                           reason=None, task=None):
    """Append one approval row for the hook payload `payload` (session id, agent id and agent type come from it) and return True when
    exactly one row was written; every failure returns False and never raises. `kind` "bypass" is a claim-gate switch (`slice`,
    `minutes`, default HEADLESS_BYPASS_DEFAULT_MINUTES, and `reason` are its fields); `command` is hashed, never stored.
    A payload without a valid session id writes nothing."""
    try:
        p = payload if isinstance(payload, dict) else {}
        sid = effective_session_id(p)               # the id the hook state is keyed on
        if source not in HEADLESS_SOURCES or kind not in HEADLESS_KINDS or not valid_session_id(sid):
            return False
        agent_id, agent_type = p.get("agent_id"), p.get("agent_type")
        if kind == "bypass" and not (isinstance(minutes, int) and not isinstance(minutes, bool) and minutes > 0):
            minutes = HEADLESS_BYPASS_DEFAULT_MINUTES
        if kind != "bypass":
            slice = minutes = None
        row = {"v": 1, "ts": now_iso(), "session_id": sid,
               "agent_id": agent_id if isinstance(agent_id, str) and valid_session_id(agent_id) else None,
               "agent_type": _cut_text(agent_type, 64) if isinstance(agent_type, str) and agent_type else None,
               "task": _cut_text(task, 128) if isinstance(task, str) and task else None,
               "kind": kind, "source": source, "action": _cut_text(action, 120), "ref": _cut_text(ref, 64),
               "command_sha256": hashlib.sha256(command.encode("utf-8", errors="replace")).hexdigest()[:16]
               if isinstance(command, str) else None,
               "slice": _cut_text(slice, 16), "minutes": minutes, "reason": _cut_text(reason, 200), "headless": True}
        data = (json.dumps(row, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
        for field, n in (("reason", 60), ("action", 40), ("task", 32), ("reason", 0)):   # multi-byte text can exceed the limit
            if len(data) <= HEADLESS_ROW_MAX_BYTES:
                break
            row[field] = _cut_text(row[field], n) if n else None
            data = (json.dumps(row, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
        if len(data) > HEADLESS_ROW_MAX_BYTES:
            return False
        path = approvals_path(root, sid)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            return os.write(fd, data) == len(data)
        finally:
            os.close(fd)
    except Exception:
        return False


def read_headless_records(root, sid=None):
    """Rows of the approvals file of session `sid`, or of every `gate/*.approvals.jsonl` file (sorted by name) when `sid` is None.
    Each row is a dict that also carries `_file`, the file name; a line that is not a JSON object is skipped, an unreadable file
    contributes nothing."""
    gate = os.path.join(root, "gate")
    if sid is not None:
        names = [sid + APPROVALS_SUFFIX] if valid_session_id(sid) else []
    else:
        try:
            names = sorted(n for n in os.listdir(gate) if n.endswith(APPROVALS_SUFFIX))
        except OSError:
            return []
    rows = []
    for name in names:
        try:
            with open(os.path.join(gate, name), "rb") as fh:
                raw = fh.read(HEADLESS_READ_MAX).decode("utf-8", errors="replace")
        except OSError:
            continue
        for ln in raw.split("\n"):
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            if isinstance(r, dict):
                r["_file"] = name
                rows.append(r)
    return rows


def unreviewed(rows):
    """The approval and bypass rows of `rows` that no `reviewed` marker row of their own file (`_file`) covers; marker rows themselves
    are not returned. A marker `{kind: "reviewed", through, task}` covers a row whose `ts` is at or before `through` and whose
    `task` equals the marker's `task` or is null (a marker with no task covers every task)."""
    marks = {}
    for r in rows:
        if r.get("kind") == "reviewed" and isinstance(r.get("through"), str):
            marks.setdefault(r.get("_file"), []).append((r["through"], r.get("task")))
    out = []
    for r in rows:
        if r.get("kind") not in HEADLESS_KINDS:
            continue
        ts = r.get("ts") if isinstance(r.get("ts"), str) else ""
        if ts and any(ts <= th and (tk is None or r.get("task") is None or tk == r.get("task")) for th, tk in marks.get(r.get("_file"), ())):
            continue
        out.append(r)
    return out


def is_bypass_subject(subject):
    """True when `subject` holds a claim-gate bypass request in the form of _BYPASS_RE (it selects the text, not the approval)."""
    return bool(_BYPASS_RE.search(str(subject or "")[:4000]))


def run_agent_ids(root, session_id):
    """{agent_type: set of agent ids} of the run rows of this session (the last RUNS_READ_MAX bytes)."""
    out = {t: set() for t in PIPELINE_RUN_AGENTS}
    try:
        with open(runs_path(root), "rb") as fh:
            size = os.fstat(fh.fileno()).st_size
            fh.seek(max(0, size - RUNS_READ_MAX))
            raw = fh.read().decode("utf-8", errors="replace")
    except OSError:
        raw = ""
    for ln in raw.split("\n"):
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        if isinstance(r, dict) and r.get("session_id") == session_id and r.get("agent_type") in out \
                and isinstance(r.get("agent_id"), str):
            out[r["agent_type"]].add(r["agent_id"])
    for agent_type, agent_ids in _antigravity_run_agent_ids(session_id).items():
        if agent_type in out:
            out[agent_type].update(agent_ids)
    return out


def record_predates_cutover(path):
    """True when the file at `path` was last modified and last had its inode changed before PROVENANCE_CUTOVER."""
    try:
        st = os.stat(path)
    except (OSError, TypeError, ValueError):
        return False
    return max(st.st_mtime, st.st_ctime) < PROVENANCE_CUTOVER_EPOCH


def record_provenance_error(root, rec, session_id, path=None):
    """None when every agent id the pipeline record names has a run row of the matching agent type in this session, or the
    record file at `path` predates the cutover (record_predates_cutover); else the name of the failed test."""
    if path is not None and record_predates_cutover(path):
        return None
    scout_id = (rec.get("scout") or {}).get("agent_id")
    review_ids = [r.get("agent_id") for r in rec.get("reviews") or [] if isinstance(r, dict)]
    if not scout_id:
        return "scout-agent-id-missing"
    if not review_ids or not all(review_ids):
        return "review-agent-id-missing"
    runs = run_agent_ids(root, session_id)
    if scout_id not in runs["option-scout"]:
        return "scout-run-missing"
    if any(a not in runs["option-reviewer"] for a in review_ids):
        return "review-run-missing"
    return None


PROVENANCE_HINT = {
    "scout-agent-id-missing": 'NEXT: set "scout": {"agent_id": "<agentId of the option-scout Agent result>"} in the pipeline record',
    "review-agent-id-missing": 'NEXT: set "agent_id": "<agentId of that option-reviewer Agent result>" on every review in the pipeline record',
    "scout-run-missing": "NEXT: set scout.agent_id to the agentId the option-scout Agent result shows (runs.jsonl has no option-scout row for the id you wrote), or run option-scout again",
    "review-run-missing": "NEXT: set each review's agent_id to the agentId its option-reviewer Agent result shows (runs.jsonl has no option-reviewer row for an id you wrote), or run option-reviewer again",
}


def rule_card_line(rid):
    """`RULE <rid>: <card text>`, "" when the card cannot be loaded.

    `_rule_card` is imported from this file's own directory: a caller that loads this module by file path
    (decide.py `load_lib`, the test kit) does not put the hooks directory on sys.path.
    """
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    try:
        import _rule_card
        return _rule_card.line(rid)
    except Exception as e:
        # a broken rule card is recorded (note mode, never raises), not swallowed; the caller still gets ""
        try:
            import _hook_errors
            _hook_errors.record_hook_error("_option_pipeline.rule_card_line", e, None, "note")
        except BaseException:
            pass
        return ""


def effective_ledger(rows):
    """The ledger rows that stand for one decision each (K32): per (session_id, decision id) the last row wins (a later
    revision replaces the earlier one), and a row is dropped when a later row of the same session lists its id in
    `supersedes`, or when its own `superseded_by` names a decision id that stands in the session. Order: last write."""
    order, last = [], {}
    for r in rows:
        d = r.get("decision") if isinstance(r, dict) else None
        if not (isinstance(d, dict) and isinstance(d.get("id"), str)):
            continue
        key = (str(r.get("session_id")), d["id"])
        if key in last:
            order.remove(key)
        order.append(key)
        last[key] = r
    gone = set()
    for key in order:
        for o in last[key].get("supersedes") or ():
            if isinstance(o, str) and o != key[1]:
                gone.add((key[0], o))
    out = []
    for key in order:
        if key in gone:
            continue
        sb = last[key]["decision"].get("superseded_by")
        if isinstance(sb, str) and sb != key[1] and (key[0], sb) in last and (key[0], sb) not in gone:
            continue
        out.append(last[key])
    return out


FREE_TEXT_NOT_STORED = "(a free-text answer to a credential, secret or resource-access question; the text is not stored)"


def record_user_answer(root, session_id, decision_id, answer, headless=False, surface="DecideCLI", stage="S4", subagent=False,
                       labels=None):
    """FC6 and R1-rework-15, the one owner of an answer row (`decide.py answer` and the AskUserQuestion PostToolUse branch): append
    one ledger row for `decision_id` with `resolved_by: "user"` and `user_answer` (cut to 500), at the revision of its state entry,
    and one `ledger:user-answer` event. With `labels` (the question's option labels), a class-U record's answer that is no label is
    free text that can hold the secret itself, so `FREE_TEXT_NOT_STORED` is stored instead. Returns "ok", "unknown" (no row of
    the session), "not-escalated" or "same" (the newest row already holds this answer: nothing is written); a ledger write
    failure raises OSError, a held lock LockError."""
    answer = str(answer or "").strip()[:500]
    with locked(root, session_id):
        row = next((r for r in effective_ledger(read_jsonl(ledger_path(root)))
                    if str(r.get("session_id")) == session_id and r["decision"]["id"] == decision_id), None)
        if row is None:
            return "unknown"
        dec = row["decision"]
        if not dec.get("escalated_to_user"):
            return "not-escalated"
        if labels is not None and dec.get("user_only_reason") in CLASS_U_REASONS and answer not in [str(x).strip() for x in labels]:
            answer = FREE_TEXT_NOT_STORED
        if dec.get("resolved_by") == "user" and dec.get("user_answer") == answer:
            return "same"
        d = dict(dec, resolved_by="user", user_answer=answer)
        state, status = read_state(root, session_id)
        ent = state["decisions"].get(decision_id) if status == "ok" else None
        revision = ent[2] if ent and len(ent) > 2 else row.get("rev")      # same revision as the state entry: its hash stays valid
        if not append_ledger(root, session_id, row.get("lineage"), d, rev=revision, supersedes=row.get("supersedes"), headless=headless):
            raise OSError("ledger append failed")
        tier = d.get("tier") if isinstance(d.get("tier"), dict) else {}
        write_event(root, make_event(session_id, surface, stage, "allow", "none", headless=headless, subagent=subagent,
                                     lineage_id=row.get("lineage"), tier=tier.get("level"), key=decision_id,
                                     outcome="ledger:user-answer", escalated_to_user=True))
    return "ok"


def read_jsonl(path):
    """Parsed dict lines of a jsonl file, unparsable lines skipped (readers tolerate torn lines)."""
    out = []
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                try:
                    o = json.loads(ln)
                except ValueError:
                    continue
                if isinstance(o, dict):
                    out.append(o)
    except OSError:
        pass
    return out


# ---- transcript (design 7.5) ----------------------------------------------------------------
MUT_TOOLS = ("Edit", "Write", "MultiEdit", "NotebookEdit")
SUBAGENT_TOOLS = ("Agent", "Task")
COUNTED_TOOLS = ("Agent", "Task", "Bash") + MUT_TOOLS
FENCE_RE = re.compile(r"```decision-json[ \t]*\r?\n(.*?)```", re.S)


def read_tail(path, max_bytes=None):
    """(entries, truncated) from the last `max_bytes` of a regular transcript file; the first partial line is dropped
    when the file is longer, unparsable lines are ignored. Raises OSError when the file is not a readable regular
    file."""
    max_bytes = TAIL_BYTES if max_bytes is None else max_bytes
    st = os.stat(path)
    if not stat.S_ISREG(st.st_mode):
        raise OSError("not a regular file")
    truncated = st.st_size > max_bytes
    with open(path, "rb") as fh:
        if truncated:
            fh.seek(st.st_size - max_bytes)
        data = fh.read(max_bytes)
    lines = data.split(b"\n")
    if truncated:
        lines = lines[1:]
    entries = []
    for ln in lines:
        if not ln.strip():
            continue
        try:
            o = json.loads(ln.decode("utf-8", "replace"))
        except ValueError:
            continue
        if isinstance(o, dict):
            entries.append(o)
    return entries, truncated


def is_human_prompt(e):
    """Genuine human entry (design 7.5): `user`, string or `text` content, no tool_result, no isMeta, no origin key,
    no sourceToolUseID. Stop-hook feedback and task notifications are look-alikes. The Stop hook itself scopes by
    marker; this predicate serves the tests and the offline audit."""
    if not isinstance(e, dict) or e.get("type") != "user":
        return False
    if e.get("isMeta") is True or "origin" in e or "sourceToolUseID" in e:
        return False
    msg = e.get("message")
    c = msg.get("content") if isinstance(msg, dict) else None
    if isinstance(c, str):
        return True
    if isinstance(c, list):
        kinds = [b.get("type") for b in c if isinstance(b, dict)]
        return "tool_result" not in kinds and "text" in kinds
    return False


def _content(e):
    msg = e.get("message")
    c = msg.get("content") if isinstance(msg, dict) else None
    return c if isinstance(c, list) else []


def _assistant_text(e):
    if e.get("type") != "assistant":
        return None
    msg = e.get("message")
    c = msg.get("content") if isinstance(msg, dict) else None
    if isinstance(c, str):
        return c
    parts = [b.get("text", "") for b in _content(e) if isinstance(b, dict) and b.get("type") == "text"]
    return "\n".join(p for p in parts if isinstance(p, str)) if parts else None


# S8: an announced next step the agent can start now without a tool call in the same turn
# R8f: `let me know` (a request to the user), `I will be` (a state, not a step), negation, and a sentence led by `if` or
# `unless` (a condition, not a step that can start now) are not an announced step. `_PROGRESSIVE_RE` adds the
# progressive form (`I'm starting ...`); such a line is wait-form when the closing also has a wait-state sentence.
_COULD_STEP = r" could(?=\s+(?:re-?run|run|dispatch|start|launch|look|check|retry|spawn|try|fix|add|write)\b)"
_ANNOUNCE_RE = re.compile(
    r"(?:\b(?:next|now|then|after that)\b[ ,:-]*)?\b(?:i(?:'ll|['\u2019]ll| will|" + _COULD_STEP + r"|['\u2019]d then| am going to|['\u2019]m going to)|let me)\b(?!\s+(?:know|be|not|never|go\s+with)\b)",
    re.I,
)
# 50q: an `if`-led line that names a next step of the agent's own ("If it passes there ... I'll look at ...") is still an announced
# step; `if you want more ...` (an offer to the user), a bare condition and a failure contingency ("If the run fails, I will report
# it.") stay free; the formal `I will` after an `if` clause stays a contingency (pinned: `If X returns I will Y.`).
_OWN_STEP = r"(?:i(?:'ll|['\u2019]ll|" + _COULD_STEP + r"|['\u2019]d then)|let me)\b(?!\s+(?:know|be|not|never|tell|report|inform|notify)\b)"
_CONDITIONAL_LINE_RE = re.compile(
    r"^\s*(?:if\s+you\b|(?:if|unless)\b(?:(?=.*?\b(?:fail\w*|error\w*|break\w*|broke\w*|red|wrong)\b.*?\b" + _OWN_STEP + r")|(?!.*\b" + _OWN_STEP + r")))",
    re.I)
_THEN_STEP_RE = re.compile(r"^\s*(?:i['\u2019]d then|i['\u2019]ll then|then i)\b", re.I)
_IF_LED_RE = re.compile(r"^\s*(?:if|unless)\b", re.I)
_USER_INPUT_ASK_RE = re.compile(r"\b(?:tell me|give me|send me|can you|could you|please (?:check|send|provide|confirm|tell)|if you can)\b", re.I)
_WAIT_LINE_RE = re.compile(r"\b(?:wait(?:s|ing)?|awaiting|background|dispatched)\b", re.I)
_WAIT_CLAIM_RE = re.compile(
    r"\b(?:(?:i(?:'ll| will| am going to|'m going to)|going to)\s+(?:wait|await)\b[^.\n]*?\b(?:then|and|before|until)\b[^.\n]*?\b(?:dispatch|run|spawn|launch|start|retry|re-?run)\b|(?:waiting|awaiting|wait)\s+(?:for|until|on)\b[^.\n]*?\b(?:i(?:'ll| will| am going to|'m going to)|going to)\s+(?:then\s+)?(?:dispatch|run|spawn|launch|start|retry|re-?run)\b)",
    re.I,
)
_WAIT_STATE_RE = re.compile(
    r"(?:\b(?:i(?:'m| am)|we(?:'re| are)|still)\s+(?:still\s+)?|^\s*(?:[-*]\s+)?)(?:waiting|awaiting)\b(?!\s+(?:on|for)\s+(?:(?:the\s+)?(?:user|you|human)\b|your\b))",
    re.I,
)
_PRESENT_RE = re.compile(
    r"(?:(?:^|\b(?:next|now|then|after that)\b[ ,:-]*)\bi\s+(?:dispatch|run|spawn|launch|start|retry|record)\b|\b(?:next|now|then|after that)\b[ ,:-]*\bi\s+read\b)",
    re.I,
)
# Present-progressive own step (`I'm starting ...`, `I am now running ...`). The verb list is the action
# verbs an agent says before doing the step (`checking`, `writing`, `recording` ...), plus the noun-led (`The next step is`,
# `Next is`, `Next up`) and subjectless (`Going to run`) forms and `we'll <verb>`; past tense (`I checked`) never matches.
_ACTION_VERBS = (r"start|begin|run|re-?run|dispatch|re-?dispatch|spawn|launch|re-?launch|execut|check|re-?check|tak|record|writ|read|verif|"
                 r"review|look|fix|collect|continu|proceed|open|creat|add|updat|search|investigat|regist|clos|commit|build|edit|patch|"
                 r"implement|fetch|inspect|confirm|process|work|mov|do|mak|apply|finish|gather|draft|pull|push|test|diagnos|stag|"
                 r"resum|handl|address|tackl|pick|kick|grep|trac|compar|list|print|inspect|draw|prepar|sync|rebas|merg|cancel|retry")
_PROGRESSIVE_RE = re.compile(
    r"\bi(?:['\u2019]m| am)\s+(?:(?:now|then|just|first|next)\s+)?(?!(?:re-?)?running\s+(?:low|into|out|late|short|on)\b)(?:(?:%(v)s)\w*?ing\b|going\s+ahead\s+and\s+(?:start|run|dispatch|launch)\w*|about\s+to\s+(?:start|run|re-?run|dispatch|spawn|launch|execute)\b)"
    r"|\b(?:the\s+)?next(?:\s+step)?\s+(?:is|up)\b(?!\s+(?:up\s+to\s+(?:you(?:rs?)?|me|the\s+user|date)|yours|for\s+(?:you|the\s+user))\b)"
    r"|(?:^|[.!?;:]\s*|\b(?:next|now|then)\b[ ,:-]*)(?:going\s+to|gonna)\s+(?!be\b)(?:%(v)s)\w*"
    r"|\bwe(?:['\u2019]ll| will)\s+(?:now\s+)?(?:%(v)s)\w*" % {"v": _ACTION_VERBS},
    re.I,
)
# Missed forms (the closing-line extraction found them announced with no tool call). Joined into `_sentence_match`;
# negation, quote-strip, conditional and wait-form logic stay as they were. A form with a live id or a wait-state sentence in
# its paragraph is wait-form (exempt only while live work exists), see `_announced_full`.
# follows-form (`The fix follows.`, `The lint run comes next.`): not `as follows`, `it follows that`, `follows the ...`, `nothing follows`.
_FOLLOWS_RE = re.compile(
    r"(?<!\bas )(?<!\bit )(?<!\bwhat )(?<!\bnothing )(?<!\bwhich )"
    r"\b(?:follows|comes\s+next|goes\s+next|is\s+next|starts\s+next|starts\s+after|begins\s+next)\b"
    r"(?=\s*(?:[.!?,;]|$)|\s+(?:once|when|after)\b)", re.I)
# F2 subjectless gerund with now|next|first|then in the same sentence (`Starting the fix now.`); a gerund alone stays free.
_GERUND_NOW_RE = re.compile(
    r"^\W*(?!(?:re-?)?running\s+(?:low|into|out|late|short|on)\b)(?:%(v)s)\w*?ing\b(?!\s+(?:good|fine|ok|okay|clean|green|better)\b)"
    r"[^.!?\n]*?\b(?:now|next|first|then)\b(?=\s*(?:[.!?,;:\u2014-]|$))" % {"v": _ACTION_VERBS}, re.I)
# F3 label form (`Next: dispatch research.`); `Next steps are up to you` is not a label, `Next: none` is empty.
_NEXT_LABEL_RE = re.compile(
    r"^\W*(?:up\s+next|next\s+up|next)\s*(?::|\s[-–—])\s*(?!\W*(?:none|nothing|n/a|nil|up\s+to)\b)\S", re.I)
# starts-form (`The fix starts next.`).
_STARTS_NEXT_RE = re.compile(r"(?<!\bit )(?<!\bwhich )\b(?:starts|begins)\s+(?:next|now)\b", re.I)
# F5 idle admission: a step only when the closing paragraph also holds a pending marker and names no live id.
_IDLE_ADMIT_RE = re.compile(
    r"\b(?:no\s+(?:live\s+)?(?:agents?|tasks?|jobs?)\s+(?:is|are)\s+(?:running|live|active)|nothing\s+(?:is|'s|’s)\s+running|no\s+live\s+(?:agents?|tasks?))\b", re.I)
_PENDING_MARK_RE = re.compile(r"\b(?:follows|next|remaining|still\s+to|pending|to\s+do|then)\b", re.I)
_NEW_FORM_RES = (_FOLLOWS_RE, _GERUND_NOW_RE, _NEXT_LABEL_RE, _STARTS_NEXT_RE)


def _idle_admit_step(sent, para):
    """True when `sent` admits idleness (`No agent is running now.`) while its closing paragraph names pending work."""
    if not _IDLE_ADMIT_RE.search(sent) or _PENDING_LIVE_ID_RE.search(para):
        return False
    rest = para.replace(sent, " ", 1)
    return bool(_PENDING_MARK_RE.search(rest))


# Announced-action map (R1): the tool to call instead of announcing a step. Ordered `(category_id, regex, tool_text)`; the first
# regex that matches the sentence names the category. AGENTS.md carries the same ids and tool texts (pinned by test_s8_missed_forms).
ACTION_TOOL_MAP = (
    ("idle-pending", r"\b(?:no|nothing)\b[^.!?]*\b(?:running|live|in\s+flight)\b",
     "nothing waits: dispatch the next item with `Agent`, or `entries.py set <id> blocked --reason \"<class>: <why>\" --evidence <ptr>`"),
    ("resume-agent", r"\b(?:resume|re-?engage|send\s+(?:it|them)|message)\b[^.!?]*\b(?:agent|runner|executor|plan|check|debug|implement)\b|\bSendMessage\b",
     "`SendMessage` to the live agent id (new `SUBTASK: t<N>` item registered first)"),
    ("dispatch-agent", r"\b(?:dispatch|re-?dispatch|spawn|launch)\w*\b|\bred-?team\b|\bresearch\b|\bplan\s+(?:agent|l\d)\b",
     "`Agent` with a repo `subagent_type`; register one `SUBTASK: t<N>` first with `subtasks.py add --owner <agent>`"),
    ("record-decision", r"\b(?:decide|decision|choice|choose|option[- ]pipeline)\b",
     "`decide.py record` (T1/T2 through `/laiath:option-pipeline` first)"),
    ("record-gap", r"\bgaps?\b|\bgap_record\b",
     "`gap_record.py add|close|block`, never an edit of harness-gaps.md"),
    ("triage-entry", r"\b(?:triage|entry|entries)\b",
     "`entries.py triage <pid> --entry I<n>` or `entries.py set <id> <status> --evidence <ptr>`"),
    ("register-work", r"\bsubtasks?\b|\bwork\s+items?\b|\bregister\w*\b|\bledger\b",
     "`subtasks.py add --owner <agent> --brief <wp>` or `subtasks.py set <tN> <status>`"),
    ("task-lifecycle", r"\btask\.py\b|\b(?:create|finish|archive)\s+the\s+task\b",
     "`task.py create|start|finish`"),
    ("commit", r"\bcommit\w*\b",
     "`git commit` by pathspec once the work is reviewed"),
    ("ask-user", r"\bask(?:ing)?\s+(?:the\s+)?user\b|\bAskUserQuestion\b",
     "`decide.py record --escalate ...` (exit 0), then `AskUserQuestion` in a later turn"),
    ("edit-code", r"\b(?:fix|patch|edit|implement\w*|rewrit\w*|refactor\w*)\b",
     "dispatch the owning agent: `implement` on `wp/WP<n>.md` or `debug` for a failure (main edits no code)"),
    ("build-ult", r"\bbuild\W*\+?\W*ult\b|\bu1\b",
     "`Agent` `implement` on the stage brief `wp/WP-BUILD-ULT*.md`"),
    ("validation-run", r"\b(?:tier[012]|sweep|validation|probe|runner|executor|rerun|re-run|run)\b",
     "`Agent` `runner` for `validation_status.py run|probe|wait <task>`"),
    ("read-search", r"\b(?:read|grep|search|inspect|look(?:ing)?\s+(?:at|into|up))\b",
     "`Read`, `Grep` or `Glob` (or `git grep -n`) in this turn"),
    ("wait", r"\b(?:wait\w*|await\w*|hand(?:s|ed)?[ -]back|continue\s+when)\b",
     "end the turn with an empty reply, or state the result plus a live agent or task id"),
    ("retry-later", r"\bretry\w*\b|\bafter\s+\d",
     "`subtasks.py add` with a note and end the turn, or retry now with `Agent`"),
)
_ACTION_TOOL_RX = tuple((cid, re.compile(rx, re.I), tool) for cid, rx, tool in ACTION_TOOL_MAP)
_ACTION_TOOL_OTHER = ("other", "start the step with a tool call now, or name the live agent or task id you wait on")


def action_tool_hint(sentence):
    """`(category_id, tool_text)` of the first `ACTION_TOOL_MAP` row matching `sentence`, else the generic `other` row."""
    for cid, rx, tool in _ACTION_TOOL_RX:
        if rx.search(sentence or ""):
            return cid, tool
    return _ACTION_TOOL_OTHER


# The `up to` exemption is anchored (`up to you|me|the user|date`); `up to <verb>ing ...` is a step.
# A step gated on the arrival of a background result (`I'll decide once those results are in`, `When the
# reviews arrive I'll write the records`) is a wait line: it starts only after live work returns, so it is exempt exactly
# like a wait-state sentence (only while live work exists; `stop_decide` still blocks it when nothing is live).
_GATED_STEP_RE = re.compile(
    r"\b(?:once|when|after|as\s+soon\s+as|until)\b[^.!?\n]*?\b(?:results?|reviews?|audits?|reports?|reviewers?|agents?|runner|executor|"
    r"returns?|returned|arriv\w*|comes?\s+in|(?:is|are)\s+in|complet\w*|finish\w*|done|land\w*|clears|commits|stands|passes)\b",
    re.I,
)
# A step that waits on a named live return (`When it hands back, I'll rerun`, `I'll pin and review each result`, `I'll
# fold X into its next pass`, `I'll pin that fix after the current check`) cannot start now: wait-form, exempt only while live
# work exists (`stop_decide` still blocks it when nothing is live), exactly like `_GATED_STEP_RE`.
_LIVE_GATE_RE = re.compile(
    r"\b(?:hand(?:s|ed)?[ -]back|(?:each|every|its|their)\s+(?:results?|returns?|hand-?backs?|next\s+pass)|"
    r"after\s+the\s+(?:current|running|open|pending)\s+(?:check|review|audit|run|agent|stage|task)s?)\b",
    re.I,
)
_ANNOUNCE_NEG_RE = re.compile(r"\b(?:not|never)\b|\w+n['\u2019]t\b", re.I)
# A live named id in the closing paragraph (agent id, `tNN` subtask label, `a<hex>` task id) widens the gate set: any
# `once|when|after|as soon as|until|as <work> finish/free` clause is a step that waits on that work (wait-form, exempt only while
# live work exists), and a trailing `if <cond>` clause (`I'll commit by pathspec if it comes back clear`) is a condition at any time.
# An ungated own step (`I'll record entry 67 now`) stays an announced step even beside a live id.
_LIVE_ID_RE = re.compile(r"\b(?:[0-9a-f]{16,40}|a[0-9a-f]{12,20}|t\d{1,4}|[a-z]{1,3}\d{2,4}|task[ -]?id)\b|\bagents?\b|\bbackground\b", re.I)
_WIDE_GATE_RE = re.compile(
    r"\b(?:once|when|whenever|after|as\s+soon\s+as|until)\s+\w+"
    r"|\bas\s+[^.!?\n]{0,80}?\b(?:free|frees|finish\w*|complet\w*|return\w*|clear\w*|land\w*|done)\b"
    r"|\bafter\s+that\b",
    re.I,
)
_COND_TRAIL_RE = re.compile(r"[,;]?\s+if\s+(?!you(?:['\u2019]d|\s+would)?\s+(?:want|like|prefer)\b)\S", re.I)
_ANNOUNCE_BULLET_RE = re.compile(r"^\s*(?:[*+-]|\d+[.)])\s+")
# A closing line that opens with `(The) next work|step|steps|item|items is|are ...`, `Still to do: ...` or
# `Remaining work|steps: ...` is an open to-do list of the agent's own, an announced step in noun form. Free: an empty or
# negated list (`none`, `0`, `nothing`), a result-only status (`done`, `complete`), a d- id citation, a live id in the
# paragraph (hex agent id, `a<hex>` task id, `tNN` subtask label, `task id`), an `up to you` hand-over, and any bulleted,
# quoted, backticked, fenced or blockquoted text (stripped before this runs). A wait-form line stays exempt only while
# live work exists, like the other forms.
_PENDING_LIST_RE = re.compile(
    r"^\s*\**\s*(?:(?:the|my)\s+)?(?:next\s+(?:work|steps?|items?)\s+(?:is|are)\b|still\s+to\s+do\b|remaining\s+(?:work|steps?)\b)"
    r"\s*\**\s*(?:(?:is|are)\b)?\s*[:,\-\u2013\u2014]?\s*\**\s*(?P<rest>.*)$", re.I)
_PENDING_EMPTY_RE = re.compile(r"^\W*(?:none|nothing|no\b|0\b|zero\b|n/a|nil\b|empty|all\s+(?:done|closed|complete)|already\b|blocked\b|no\s+longer\b|as\s+follows\b|below\b|above\b|(?:listed|described|documented|recorded|tracked|shown|stated)\b)", re.I)
_PENDING_DONE_RE = re.compile(r"\balready\b|\b(?:is|are|was|were|has\s+been|have\s+been)\s+(?:now\s+)?(?:done|complete[d]?|closed|finished|documented|recorded)\b", re.I)
_PENDING_RESULT_RE = re.compile(r"^\W*(?:done|complete[d]?|finished|closed|green|passed|clear)\b", re.I)
# An item that says the decision is the user's ("it needs your decision or a rule change") is a hand-over, not a step of the agent's.
_PENDING_HANDOVER_RE = re.compile(r"\bup\s+to\s+(?:you(?:rs?)?|me|the\s+user|date)\b|\b(?:yours|for\s+(?:you|the\s+user))\b"
                                  r"|\b(?:needs?|requires?|awaits?|awaiting|waiting\s+(?:for|on)|pending)\s+your\s+(?:decision|approval|confirmation|go-?ahead|sign-?off|call|choice|input|answer)\b", re.I)
_PENDING_LIVE_ID_RE = re.compile(r"\b(?:[0-9a-f]{16,40}|a[0-9a-f]{12,20}|t\d{1,4}|task[ -]?id)\b", re.I)
_PENDING_DID_RE = re.compile(r"\bd-[a-z0-9][a-z0-9-]*", re.I)


def _pending_list_step(sent, para):
    """`{"line", "waitform"}` for a sentence that opens an own open to-do list (see `_PENDING_LIST_RE`), else None."""
    m = _PENDING_LIST_RE.match(sent)
    if not m:
        return None
    rest = m.group("rest").strip()
    if (not rest or _PENDING_EMPTY_RE.match(rest) or _PENDING_RESULT_RE.match(rest) or _PENDING_DONE_RE.search(rest) or _PENDING_HANDOVER_RE.search(sent)
            or _PENDING_DID_RE.search(sent) or _PENDING_LIVE_ID_RE.search(para) or _ANNOUNCE_NEG_RE.search(sent)):
        return None
    waitform = bool(_WAIT_LINE_RE.search(sent) or _WAIT_STATE_RE.search(sent) or _GATED_STEP_RE.search(sent)
                    or _LIVE_GATE_RE.search(sent))
    return {"line": sent, "waitform": waitform, "sentence": sent, "context": para}


# A closing that ends with an open/remaining/pending-work list (`- **Open work:**` + bullet items, or `Remaining: a, b`)
# is the same noun-form announced step, but its items are bullets and its label is not `next work`, so the next-work-list check left it free.
# Held: a label line (`Open|Remaining|Pending|Outstanding|Unstarted [work|items|steps|tasks|issues|rows]:` or a `#` heading) with an
# open inline list or at least one open bullet item, the list ending within the last paragraphs (at most one trailing paragraph, three
# when that paragraph is an idle statement `No agent is running now`). Free (like the next-work-list check): empty, negated, done or result-only
# lists, an `up to you` hand-over, a strict live id (hex agent id, `a<hex>` task id, `task id`) anywhere from the label to the end,
# a `tNN` subtask label outside the bullets, quoted, fenced and blockquoted text, and a label without a colon (a sentence).
# HOOK-CHANGE-TRIAGE 2026-12-09 verdict: ADDED (label vocabulary `not done (yet)`, `to do`); evidence: the not-done-yet closing-label test; action: hook changed, test added.
# HOOK-CHANGE-TRIAGE 2026-12-09 verdict: ADDED (label qualifier before the colon); evidence: the open-refs closing test; action: hook changed, test added.
_OPEN_LABEL_RE = re.compile(
    r"^(?:(?:still|currently)\s+)?(?:open|remaining|pending|outstanding|unstarted|un-started|not\s+yet\s+started"
    r"|not\s+(?:yet\s+)?(?:done|started|finished|completed|fixed)(?:\s+yet)?|to[\s-]?do)"
    r"(?:\s+(?:in-scope\s+)?(?:work|items?|steps?|tasks?|issues?|rows?))?"
    # A qualifier between the label noun and the colon (`Open items I haven't started yet:`, `Remaining (not started):`)
    r"(?:\s+(?:that|which|I|we|still|not|yet|have|has|haven['\u2019]t|hasn['\u2019]t|are|is|remain|\()[^:\n]{0,60})?"
    r"\s*(?P<colon>:)?\s*(?P<rest>.*)$", re.I)
_OPEN_IDLE_RE = re.compile(
    r"\b(?:no|zero)\s+(?:sub-?agents?|agents?|tasks?|background\s+(?:tasks?|work|agents?))\s+(?:is|are)\s+(?:running|live|active|in\s+flight)\b"
    r"|\bnothing\s+(?:is|'s)\s+(?:running|live|in\s+flight)\b", re.I)
_OPEN_STRICT_LIVE_RE = re.compile(r"\b(?:[0-9a-f]{16,40}|a[0-9a-f]{12,20}|task[ -]?id)\b", re.I)
_OPEN_TLABEL_RE = re.compile(r"\bt\d{1,4}\b", re.I)
_OPEN_MARK_RE = re.compile(r"[*_`]+")
# list text that reports results or points elsewhere is not an open item (`Open issues: 3 closed, 0 open.`, `Remaining: see the log.`)
_OPEN_RESULTISH_RE = re.compile(
    r"^\W*see\b|\b0\s+(?:open|remaining|pending|left)\b|\b(?:closed|resolved|fixed|passed|audited|updated|written|committed|landed|merged|(?-i:PASS))\b", re.I)


# HOOK-CHANGE-TRIAGE 2026-12-09 verdict: ADDED; a list item that states the state of a named subject (`the gap rows are unfixed`, `is still open`, `are
# unclassified`, `deferred`, `are held`, `untouched`, `wait for your approval`, `carries X's content`) is a status report, not a step.
# An item that opens with a step verb, `to`, `need` or `will`, or a bare noun phrase (`the second pass`), stays open, and one open item
# holds the whole list (pinned by test_s8_status_and_readonly and test_s8_open_work_list).
_OPEN_STATUS_RE = re.compile(
    r"\b(?:(?:are|is|remain|remains|stay|stays)\s+(?:still\s+)?(?:un[a-z]+|open|held|deferred|untouched)"
    r"|(?:still\s+)?(?:unfixed|unclassified|untouched|deferred|held)\b"
    r"|recorded\s+but\s+not\s+fixed|waits?\s+for\s+your\s+approval|carr(?:y|ies)\s+\S+\s+content"
    # HOOK-CHANGE-TRIAGE 2026-12-22 verdict: HOOK-WRONG; evidence: a report bullet under a `Not fixed` heading that says what a command `would fix` is a hypothetical status, not an announced step; action: hook changed, test added.
    r"|\bwould\s+(?:fix|resolve|clear|silence|remove|solve)\s+(?:it|this|that|them)\b)", re.I)
_OPEN_STEPLEAD_RE = re.compile(
    r"^\W*(?:to|need|needs|will|must|should|(?:re-?)?(?:write|run|fix|add|dispatch|check|implement|build|commit|start|review|audit|update|record|verify|plan|test|create|make|send|resume|launch|open|close|finish|apply|merge|push|investigate|draft|handle|do)\b)", re.I)


# check-fix: an item that also carries the agent's own step (`I'll dispatch`, `next I write`, `needs the fix`, `held until I start`) is open work.
_OPEN_QUOTED_RE = re.compile(r"\"[^\"]*\"|`[^`]*`|\u201c[^\u201d]*\u201d")
_OPEN_OWNSTEP_RE = re.compile(r"\bI(?:['\u2019]ll|\s+will|\s+am\s+going|\s+start|\s+write|\s+run)\b|\b(?:next|then)\s+I\b|\bneeds?\s+(?!your\b)|\buntil\s+I\b", re.I)


def _open_item_status(txt):
    """True for a list item that is a status statement (see `_OPEN_STATUS_RE`), not a step to do."""
    if _OPEN_STEPLEAD_RE.match(txt) or not _OPEN_STATUS_RE.search(txt):
        return False
    bare = _OPEN_QUOTED_RE.sub(" ", txt)   # quoted text may hold an "I'll run" the item merely reports
    return not _OPEN_OWNSTEP_RE.search(bare)


def _open_item_free(txt):
    """True for list text that is not an open item (empty, none, done, result-only, hand-over, status statement)."""
    txt = txt.strip()
    return (not txt or bool(_PENDING_EMPTY_RE.match(txt) or _PENDING_RESULT_RE.match(txt) or _PENDING_DONE_RE.search(txt)
                            or _PENDING_HANDOVER_RE.search(txt) or _OPEN_RESULTISH_RE.search(txt) or _open_item_status(txt)))


def _open_work_list_step(t):
    """`{"line", "waitform"}` when the closing of `t` (fences already stripped) ends with an open-work list (see
    `_OPEN_LABEL_RE`), else None."""
    lines = t.splitlines()
    found = None
    for i in range(len(lines) - 1, -1, -1):
        raw = lines[i]
        if not raw.strip() or raw.lstrip().startswith(">"):
            continue
        s = _strip_quoted(raw)
        # HOOK-CHANGE-TRIAGE 2026-12-09 verdict: ADDED (bold-only label line read as a heading); evidence: the not-done-yet closing-label test; action: hook changed, test added.
        heading = bool(re.match(r"^\s*(?:[-*+]\s+)?#{1,6}\s", s) or re.match(r"^\s*\*\*[^*\n]+\*\*\s*$", s))    # a bold-only line is a heading
        s = _OPEN_MARK_RE.sub("", _ANNOUNCE_BULLET_RE.sub("", re.sub(r"^\s*#{1,6}\s+", "", s))).strip()
        m = _OPEN_LABEL_RE.match(s)
        if m and (m.group("colon") or (heading and not m.group("rest").strip())):
            found = (i, m.group("rest").strip())
            break
    if not found:
        return None
    i, rest = found
    items = []
    if rest and not _open_item_free(rest):
        items.append(rest)
    j = i + 1
    while j < len(lines):
        raw = lines[j]
        if not raw.strip():
            j += 1
            continue
        if raw.lstrip().startswith(">") or not (_ANNOUNCE_BULLET_RE.match(raw) or raw[:1] in " \t"):
            break
        txt = _OPEN_MARK_RE.sub("", _ANNOUNCE_BULLET_RE.sub("", _strip_quoted(raw))).strip()
        if _ANNOUNCE_BULLET_RE.match(raw) and not _open_item_free(txt):
            items.append(txt)
        j += 1
    if not items or (rest and _open_item_free(rest)):
        return None
    tail = lines[i:]
    nonbullet = "\n".join(l for l in tail if not _ANNOUNCE_BULLET_RE.match(l))
    if _OPEN_STRICT_LIVE_RE.search("\n".join(tail)) or _OPEN_TLABEL_RE.search(nonbullet) or _PENDING_DID_RE.search(lines[i]):
        return None
    after = "\n".join(lines[j:])
    trailing = [p for p in re.split(r"\n[ \t]*\n", after) if p.strip()]
    idle = bool(_OPEN_IDLE_RE.search(after))
    if len(trailing) > (3 if idle else 1) or (trailing and not idle and len(trailing) > 1):
        return None
    line = _OPEN_MARK_RE.sub("", _ANNOUNCE_BULLET_RE.sub("", lines[i])).strip()
    if not rest:
        line = line + " " + items[0]
    waitform = bool(_WAIT_LINE_RE.search(lines[i]) or _WAIT_STATE_RE.search(lines[i]))
    return {"line": line, "waitform": waitform, "sentence": line, "context": "\n".join(lines[i:j])}


# I-07: the user's last message asks for an opinion or a pause: a prose answer is the answer, not an S5 question
USER_PAUSE_RE = re.compile(r"\b(?:what do you think|your opinion|your view|wait for me|(?:pause|hold|stop)\s+(?:here|for\s+now))\b|^\s*pause\s*[.!]?\s*$", re.I)
USER_PAUSE_KEY = "user-pause"
USER_PAUSE_CAP = 3
PROGRESS_TOOLS = 3          # tool calls since the last hold that count as progress and re-arm the per-line caps


# HOOK-CHANGE-TRIAGE P16b F-10: `I'll treat|regard|consider|interpret|assume|count|take X as Y` says how the agent will read something,
# not a step that can start now. Never for `as soon as`, `as long as`, `as I|we|it|they` (a timing or clause `as`).
_INTERPRETIVE_RE = re.compile(r"^\W*(?:(?:and|so|then)\s+)?I(?:['\u2019]ll|\s+will)\s+(?:treat|regard|consider|interpret|assume|count)\b[^.!?\n]*?\bas\b", re.I)
_INTERPRETIVE_NOT_RE = re.compile(r"\bas\s+(?:soon|long|I|we|it|they)\b|\bas\b[^.!?\n]*?(?:,|;|\band\b|\bthen\b)", re.I)  # check-fix: no second clause after the `as`


def _sentence_match(sent):
    s = sent.strip()
    if not s or _CONDITIONAL_LINE_RE.match(s):
        return False, False
    if _INTERPRETIVE_RE.match(s) and not _INTERPRETIVE_NOT_RE.search(s):
        return False, False
    matched = False
    for rx in (_ANNOUNCE_RE, _PRESENT_RE, _WAIT_CLAIM_RE, _WAIT_STATE_RE, _PROGRESSIVE_RE) + _NEW_FORM_RES:
        for m in rx.finditer(s):
            before = re.split(r"[,;:]", s[:m.start()])[-1]
            after = re.split(r"[,;:.!?]", s[m.end():])[0]
            if not (_ANNOUNCE_NEG_RE.search(before) or _ANNOUNCE_NEG_RE.search(after)):
                matched = True
                break
        if matched:
            break
    if not matched:
        return False, False
    waitform = bool(_WAIT_LINE_RE.search(s) or _WAIT_CLAIM_RE.search(s) or _WAIT_STATE_RE.search(s) or _GATED_STEP_RE.search(s)
                    or _LIVE_GATE_RE.search(s))
    return True, waitform


def _sentence_announced(sent):
    return _sentence_match(sent)[0]


_QUOTED_SPAN_RE = re.compile(r"\"[^\"\n]*\"|\u201c[^\u201d\n]*\u201d|``[^\n]*?``|`[^`\n]*`")


def _strip_quoted(line):
    """Treat a double-quoted or backtick span as a mention (an example phrase), never the agent's own step."""
    return _QUOTED_SPAN_RE.sub(" ", line)


def announced_step(text):
    """First non-empty line outside code fences and `>` quotes that announces an own next step (conditionals, `let me know`,
    and negation excluded), or None. Returns `{"line": <sentence>, "waitform": bool}`. Plain announce lines have no
    exemption; `stop_decide` exempts only wait-form lines when live background work exists."""
    full = _announced_full(text)
    return {"line": full["line"], "waitform": full["waitform"]} if full else None


def _announced_full(text):
    """`announced_step` with two more keys: `sentence` (the matching sentence) and `context` (the raw closing paragraph the
    sentence belongs to, quotes and backticks kept, so a live id written in backticks or on the next line can bind)."""
    t = re.sub(r"```.*?```", "", text or "", flags=re.S)
    # The closing paragraph (after the last blank line) is judged in full. An earlier paragraph counts only when it
    # leads with the announcement itself (its first sentence, `Next I will run the lint.`): a future-tense sentence after a
    # result report, or inside a bullet / `**Label:**` report paragraph, is a standing commitment, not the turn's closing step.
    paras = [p for p in re.split(r"\n[ \t]*\n", t) if p.strip() and not all(
        (not l.strip()) or l.lstrip().startswith(">") for l in p.splitlines())]
    first_wait = None
    for pi, para in enumerate(paras):
        closing = pi == len(paras) - 1
        if not closing:
            first = next((l for l in para.splitlines() if l.strip() and not l.lstrip().startswith(">")), "")
            if _ANNOUNCE_BULLET_RE.match(first) or first.lstrip().startswith("**"):
                continue
        for raw in para.splitlines():
            if not raw.strip() or raw.lstrip().startswith(">"):
                continue
            clean = _ANNOUNCE_BULLET_RE.sub("", _strip_quoted(raw)).strip()
            if not clean:
                continue
            sents = re.split(r"(?<=[.!?])\s+", clean)
            raw_clean = _ANNOUNCE_BULLET_RE.sub("", raw).strip()    # reported text keeps quoted / backticked tokens; matching stays on `clean`
            raw_sents = re.split(r"(?<=[.!?])\s+", raw_clean)
            if len(raw_sents) != len(sents):
                raw_clean, raw_sents = clean, sents
            if not closing:
                sents = sents[:1]
            bulleted = bool(_ANNOUNCE_BULLET_RE.match(raw))
            cond_user = False
            for si, sent in enumerate(sents):
                rsent = raw_sents[si]
                if not bulleted:
                    pend = _pending_list_step(sent, para)
                    if pend:
                        return pend
                matched, waitform = _sentence_match(sent)
                if matched and not waitform and not any(rx.search(sent) for rx in (_ANNOUNCE_RE, _PRESENT_RE, _WAIT_CLAIM_RE, _WAIT_STATE_RE, _PROGRESSIVE_RE)):
                    # a form only (follows, gerund, label, starts-next): wait-form beside a live id or a wait-state sentence
                    if _PENDING_LIVE_ID_RE.search(para) or any(_WAIT_STATE_RE.search(x) for x in re.split(r"(?<=[.!?])\s+", _strip_quoted(para))):
                        waitform = True
                if not matched and not bulleted and _idle_admit_step(sent, para):
                    matched, waitform = True, False
                if matched and (_IF_LED_RE.match(sent) or (cond_user and _THEN_STEP_RE.match(sent))) and _USER_INPUT_ASK_RE.search(
                        "\n\n".join(paras[max(0, pi - 1):pi + 1])):
                    cond_user = True
                    matched = False                         # an `if`-led step that waits on the user's reply (asked in this or the previous paragraph) cannot start now
                if matched:
                    if not waitform and (_COND_TRAIL_RE.search(sent) or (_LIVE_ID_RE.search(para) and (_WIDE_GATE_RE.search(sent) or _IF_LED_RE.match(sent)))):
                        waitform = True
                    if (not waitform and not _ANNOUNCE_RE.search(sent) and not _PRESENT_RE.search(sent)
                            and _PROGRESSIVE_RE.search(sent)):
                        for r2 in t.splitlines():
                            if r2.strip() and not r2.lstrip().startswith(">"):
                                c2 = _ANNOUNCE_BULLET_RE.sub("", _strip_quoted(r2)).strip()
                                if any(_WAIT_STATE_RE.search(s2) for s2 in re.split(r"(?<=[.!?])\s+", c2)):
                                    waitform = True
                                    break
                    if not waitform:
                        return {"line": raw_clean, "waitform": False, "sentence": rsent, "context": para}
                    if first_wait is None:                  # a wait-form match is kept; a later plain announce still wins
                        first_wait = {"line": raw_clean, "waitform": True, "sentence": rsent, "context": para}
            if not closing:
                break
    return first_wait or _open_work_list_step(t)


# A state-based hold for a main closing that pauses with open work and no action, whatever its wording.
_BLOCK_STRIP_RE = re.compile(r"<(system-reminder|task-notification|local-command-[a-z]+|command-[a-z]+)\b[\s\S]*?(?:</\1>|$)", re.I)
_USER_Q_RE_OLD = re.compile(r"[?\uff1f]|(?:^|[.!\n]\s*)(?:what|why|how|which|who|when|where|can|could|should|would|is|are|does|did|will)\b", re.I)
_USER_Q_RE = re.compile(r"\uff1f|\?(?=[\s)\]\"'\u201d\u2019\u300d]|$)")           # F3: a real question mark; a bare question word is an order, not a question
_USER_URL_RE = re.compile(r"\b[a-z][a-z0-9+.-]*://\S+", re.I)


def _user_asks_question(user):
    """True when the user's typed text asks a question. F3: a `?` counts only outside fenced code, `>` quote lines and URLs."""
    if not RELEASE_ENFORCE["F3"]:
        return bool(_USER_Q_RE_OLD.search(user or ""))
    t = re.sub(r"```.*?```", " ", user or "", flags=re.S)
    t = "\n".join(l for l in t.splitlines() if not l.lstrip().startswith(">"))
    t = _USER_URL_RE.sub(" ", t)
    return bool(_USER_Q_RE.search(t))
_NOT_TYPED_RE = re.compile(r"^\s*(?:This session is being continued|Stop hook feedback|\[Request interrupted|Another Claude session)", re.I)


def _typed_user_text(e):
    """Text a user entry carries, None for a tool_result entry."""
    msg = e.get("message")
    c = msg.get("content") if isinstance(msg, dict) else None
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        if any(isinstance(b, dict) and b.get("type") == "tool_result" for b in c):
            return None
        return "\n".join(b.get("text", "") for b in c if isinstance(b, dict) and isinstance(b.get("text"), str))
    return None


def last_real_user_entry(entries):
    """`(text, entry)` of the last message the user typed: not a tool result, a `<task-notification>`, a system reminder, a hook feedback or
    peer entry (`isMeta`, `origin.kind` other than `human`), a compaction summary or an interrupt marker. `(None, None)` when the tail
    holds none."""
    for e in reversed(entries or []):
        if not isinstance(e, dict) or e.get("type") != "user" or e.get("isMeta") or e.get("isSidechain"):
            continue
        origin = e.get("origin")
        if isinstance(origin, dict) and origin.get("kind") not in (None, "human"):
            continue
        t = _typed_user_text(e)
        if t is None:
            continue
        t = _BLOCK_STRIP_RE.sub("", t).strip()
        if t and not _NOT_TYPED_RE.match(t):
            return t, e
    return None, None


def last_real_user_text(entries):
    """Text of the last message the user typed (see `last_real_user_entry`). None when the tail holds none."""
    return last_real_user_entry(entries)[0]


def _user_msg_released(base, sid, entries):
    """True when the last typed message may still release a pause for this closing (once per message; fail open). See `_valid_pause.user_msg_release`."""
    try:
        import _valid_pause as VPm
        return VPm.user_msg_release(base, sid, entries, VPm.entries_sig(entries))[0]
    except Exception:
        return True


OPEN_ITEMS_REL = "entries.jsonl"       # the task entries register replaces the STATUS.md section-10 item signal
_NOPAUSE_WHY = ""                       # why the last nopause_state / register_user_text call returned None (tests read it; never printed, M4)
_ENTRIES_MEMO = {}


def _entries_module(base):
    """The `.laiath/scripts/entries.py` module of `base`, loaded once per process. Raises when absent or broken (not cached)."""
    script = os.path.join(base or "", ".laiath", "scripts", "entries.py")
    st = os.stat(script)
    key = (script, st.st_mtime_ns, st.st_size)
    mod = _ENTRIES_MEMO.get(key)
    if mod is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("_entries_stop_register", script)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _ENTRIES_MEMO.clear()
        _ENTRIES_MEMO[key] = mod
    return mod


def _session_file(base, sid):
    safe = re.sub(r"[^A-Za-z0-9_-]", "", sid or "")[:64]
    if not safe:
        return None
    d = os.path.join(base, ".laiath", ".entries")
    alt = os.path.join(d, safe + ".alt.jsonl")      # `_entry_capture.session_path`: the alt file, once written, is the live one
    return alt if os.path.isfile(alt) else os.path.join(d, safe + ".jsonl")


def open_work_state(base, sid=None):
    """`{"items": [labels], "untriaged": [pids], "gaps": [ids], "key": <state hash>}` for the active task
    (the session pointer `.laiath/.sessions/<sid>.task`), or None. Open signal (the raw pending-subtask count is NOT one: autoclose leaves done items pending):
    (a) the entries register (`<task>/entries.jsonl` plus this session's file) through `entries.complete`: holding entries (open,
    in_progress, closed without evidence, cap-blocked P0/P1) and prompts with no triage; blocked, P3 and merged never hold;
    (b) gap rows with no plan entry (`gap_record.py status --unplanned`). None when there is no active task, nothing is open, or any
    lookup fails (fail open; an absent register file is not open)."""
    try:
        tdir = active_task_dir(base)
        if not tdir:
            if not RELEASE_ENFORCE["F7"]:
                return None
            # F7: no active task; this session's untriaged typed prompts still hold (an absent task file is read as empty)
            sf = _session_file(base, sid)
            if not (sf and os.path.isfile(sf)):
                return None
            mod = _entries_module(base)
            res = mod.complete("", sf)
            un = list(res.get("untriaged", []))
            if not un:
                return None
            return {"items": [], "untriaged": un, "gaps": [], "key": mod.state_hash(res)}
        items, untriaged, gaps, ehash = [], [], [], ""
        tf = os.path.join(tdir, OPEN_ITEMS_REL)
        if os.path.isfile(tf):
            mod = _entries_module(base)
            sf = _session_file(base, sid)
            res = mod.complete(tf, sf if sf and os.path.isfile(sf) else None)
            items = ["%s %s" % (h["id"], h["prio"]) for h in res.get("holding", [])]
            untriaged = list(res.get("untriaged", []))
            if items or untriaged:
                ehash = mod.state_hash(res)
        gp = os.path.join(tdir, "harness-gaps.md")
        script = os.path.join(base, ".laiath", "scripts", "gap_record.py")
        if os.path.isfile(gp) and os.path.isfile(script):
            import importlib.util
            from pathlib import Path
            spec = importlib.util.spec_from_file_location("_gap_record_nopause", script)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            gaps = list(mod.summarize(mod._load_derived(Path(gp)))["unplanned"])
        if not items and not untriaged and not gaps:
            return None
        return {"items": items, "untriaged": untriaged, "gaps": gaps, "key": ehash}
    except Exception:
        return None


# A state-based hold for a closing that lists own open work by id under any heading. `open_work_state` counts unplanned gap rows and
# holding entries only, so rows parked under a backlog entry (a gap row OPEN with a plan entry, a low-priority entry) are invisible to it; the label
# vocabulary cannot cover every heading. A final bullet list whose item names an id that the task state still holds open (gap row OPEN,
# entry open or in_progress at any priority) is held, whatever the heading, unless the heading or item reports a result.
_OPENREF_ID_RE = re.compile(r"\b(?:HG-\d{1,4}|I\d{1,3}|E\d{1,3})\b")
# Case ids (V<n>, P<n>, RA-<n>), subtask labels (t<n>) and claim ids (c<n>) named in a final list under a blocked / still open / not done /
# remaining / waiting heading. They count only when open in the task state (`_open_ref_ids_ext`); any read error leaves them out (fail open).
_OPENREF_EXT_ID_RE = re.compile(r"\b(?:V\d{1,3}|P\d{1,3}|RA-\d{1,3}|t\d{1,3}|c\d{1,4})\b")
_OPENREF_EXT_HEAD_RE = re.compile(r"\b(?:blocked|still\s+open|not\s+done|remaining|waiting|pending|not\s+started|left\s+to\s+do)\b", re.I)
_OPENREF_DONE_HEAD_RE = re.compile(r"\b(?:done|fixed|closed|changed|completed?|landed|results?|summary|files?|evidence|proofs?|committed|passed|green|"
                                   r"audited|written|updated|verified|resolved|merged|decisions?)\b", re.I)


def _open_ref_ids(base, sid=None):
    """Ids of the active task that are still open: gap rows in state OPEN (planned or not) and register entries open or in_progress
    (any priority, so a parked low-priority entry counts). Empty set on any doubt (fail open)."""
    out = set()
    try:
        tdir = active_task_dir(base)
        if not tdir:
            return out
        tf = os.path.join(tdir, OPEN_ITEMS_REL)
        if os.path.isfile(tf):
            mod = _entries_module(base)
            sf = _session_file(base, sid)
            state, _notes = mod.load(tf, sf if sf and os.path.isfile(sf) else None)
            for eid, e in state["entries"].items():
                if e.get("status") in ("open", "in_progress"):
                    out.add(eid)
        gp = os.path.join(tdir, "harness-gaps.md")
        script = os.path.join(base, ".laiath", "scripts", "gap_record.py")
        if os.path.isfile(gp) and os.path.isfile(script):
            import importlib.util
            from pathlib import Path
            spec = importlib.util.spec_from_file_location("_gap_record_openref", script)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            for r in mod._load_derived(Path(gp)):
                if r.get("state") == "OPEN":
                    out.add(r["id"])
    except Exception:
        return set()
    return out


def _open_ref_ids_ext(base, sid=None):
    """Open ids of the id-list extension: subtask labels `t<n>` pending or in_progress in the ledger; claim ids `c<n>` not closed in the
    claim ledger when the claim-audit mode is full; testset case ids with no PASS record. Empty set on any doubt (fail open)."""
    out = set()
    try:
        items = _ledger_items(base) or {}
        for label, it in items.items():
            if isinstance(it, dict) and it.get("status") in ("pending", "in_progress"):
                out.add(str(label))
    except Exception:
        pass
    try:
        import _claim_ledger
        import _claim_fold
        root = base or _claim_ledger.project_root(None)
        if _claim_ledger.claim_mode(root)[0] == "full":
            rows, problems = _claim_ledger.read_rows(root, sid)
            if not problems:
                for cid, c in _claim_fold.fold(rows).claims.items():
                    if getattr(c, "state", None) not in _claim_fold.CLOSED:
                        out.add(str(cid))
    except Exception:
        pass
    try:
        tdir = active_task_dir(base)
        tp = os.path.join(tdir or "", "validation-testset.yaml")
        rp = os.path.join(tdir or "", "validation-runs.jsonl")
        if tdir and os.path.isfile(tp):
            with open(tp, "r", encoding="utf-8") as fh:
                ids = set(re.findall(r"^\s*-\s*id:\s*(\S+)", fh.read(), re.M))
            passed = set()
            if os.path.isfile(rp):
                with open(rp, "r", encoding="utf-8") as fh:
                    for ln in fh:
                        try:
                            r = json.loads(ln)
                        except ValueError:
                            continue
                        if isinstance(r, dict) and r.get("outcome") == "PASS":
                            passed.add(r.get("case"))
            out.update(i for i in ids if i not in passed)
    except Exception:
        pass
    return out


def named_open_refs(text, base, sid=None):
    """Sorted open ids named by the open items of the closing's final bullet list (see the state-based hold above), else []. The list must end within
    the last paragraph (three after an idle statement), hold no strict live id, and sit under a heading or label that is not a result
    heading; an item that reports a result, a hand-over or a status is skipped (`_open_item_free`)."""
    lines = (text or "").splitlines()
    end = None
    for i in range(len(lines) - 1, -1, -1):
        raw = lines[i]
        if not raw.strip() or raw.lstrip().startswith(">"):
            continue
        if _ANNOUNCE_BULLET_RE.match(raw):
            end = i
        break
    if end is None:
        for i in range(len(lines) - 1, -1, -1):          # skip the trailing paragraph(s), then look for the list
            if _ANNOUNCE_BULLET_RE.match(lines[i]):
                end = i
                break
    if end is None:
        return []
    start = end
    while start > 0 and (_ANNOUNCE_BULLET_RE.match(lines[start - 1]) or not lines[start - 1].strip()
                         or lines[start - 1][:1] in " \t"):
        start -= 1
    while start <= end and not _ANNOUNCE_BULLET_RE.match(lines[start]):
        start += 1
    head = ""
    for k in range(start - 1, -1, -1):
        if lines[k].strip():
            head = lines[k]
            break
    after = "\n".join(lines[end + 1:])
    trailing = [p for p in re.split(r"\n[ \t]*\n", after) if p.strip()]
    if len(trailing) > (3 if _OPEN_IDLE_RE.search(after) else 1):
        return []
    if _OPEN_STRICT_LIVE_RE.search("\n".join(lines[max(0, start - 1):])) or _OPENREF_DONE_HEAD_RE.search(_strip_quoted(head)):
        return []
    named, named_ext = set(), set()
    ext_head = bool(_OPENREF_EXT_HEAD_RE.search(_strip_quoted(head)))
    for raw in lines[start:end + 1]:
        if not _ANNOUNCE_BULLET_RE.match(raw):
            continue
        txt = _OPEN_MARK_RE.sub("", _ANNOUNCE_BULLET_RE.sub("", _strip_quoted(raw))).strip()
        if txt and not _open_item_free(txt):
            named.update(_OPENREF_ID_RE.findall(txt))
            if ext_head:
                named_ext.update(_OPENREF_EXT_ID_RE.findall(txt))
    if not named and not named_ext:
        return []
    got = named & _open_ref_ids(base, sid) if named else set()
    if named_ext:
        got |= named_ext & _open_ref_ids_ext(base, sid)
    return sorted(got)


REG_RETRY_KEY = "s8-register-retry"       # stop_keys counter: the one extra S8 hold of a chain
NOPROG_KEY = "_s8_noprog"                 # stop_keys counter: no-progress S8 holds of a chain
NOPROG_CAP = 2                            # at most 2 such holds per chain, reset on a fresh chain
_REG_HOT_PRIO = ("P0", "P1")


def register_open_state(base, sid=None):
    """Register retry hold: `{"ids": ["I7 P0", ...], "summary"}` for the P0/P1 entries of the active task register that are still `open` or
    `in_progress`, or None. Reads `<task>/entries.jsonl` and the session file through `entries.complete` (never the transcript tail,
    so it does not depend on TAIL_BYTES). None when no active task, no register, nothing hot is open, or any lookup fails (fail open)."""
    try:
        tdir = active_task_dir(base)
        script = os.path.join(base or "", ".laiath", "scripts", "entries.py")
        if not tdir or not os.path.isfile(script):
            return None
        tf = os.path.join(tdir, "entries.jsonl")
        if not os.path.isfile(tf):
            return None
        mod = _entries_module(base)
        sf = _session_file(base, sid)
        res = mod.complete(tf, sf if sf and os.path.isfile(sf) else None)
        hot = [h for h in res.get("holding", []) if h.get("prio") in _REG_HOT_PRIO and h.get("status") in ("open", "in_progress")]
        if not hot:
            return None
        ids = ["%s %s" % (h["id"], h["prio"]) for h in hot[:6]]
        return {"ids": ids, "summary": "%d open register entr%s: %s" % (len(hot), "y" if len(hot) == 1 else "ies", ", ".join(ids))}
    except Exception:
        return None


READY_CAP = 5                              # ready-item lines listed in an open-state or register block
_READY_KIND_TOOL = {"design": "plan", "implement": "implement", "validate": "runner", "debug": "debug",
                    "check": "check", "audit": "task-done-audit"}


def _ledger_items(base):
    """The `items` dict of `<active task>/subtasks.json` (plain json), or None (absent, unreadable or malformed: fail open)."""
    try:
        tdir = active_task_dir(base)
        if not tdir:
            return None
        fp = os.path.join(tdir, "subtasks.json")
        if not os.path.isfile(fp):
            return None
        with open(fp, "r", encoding="utf-8") as fh:
            items = json.load(fh).get("items")
        return items if isinstance(items, dict) else None
    except Exception:
        return None


def _item_num(label):
    m = re.search(r"\d+", str(label))
    return int(m.group()) if m else 0


def _ready_tool(label, it):
    owner = it.get("owner")
    agent = owner if isinstance(owner, str) and owner and owner != "main" else _READY_KIND_TOOL.get(it.get("kind"))
    if not agent:
        return "subtasks.py set %s in_progress" % label
    tool = "Agent(%s) with SUBTASK: %s" % (agent, label)
    if agent == "implement" and it.get("brief"):
        tool += " WP-BRIEF: %s" % it["brief"]
    return tool


def ready_items(base):
    """`{"lines": [...], "more": n}` for the ledger items that are ready now (pending, every `depends_on` id present and
    completed, no live bound run), ordered by id, at most READY_CAP lines (text cut at 600 chars); None when the ledger is absent
    or unreadable, or nothing is ready. Display only: it never creates an open-state signal."""
    try:
        items = _ledger_items(base)
        if not items:
            return None
        ready = []
        for label in sorted(items, key=_item_num):
            it = items[label]
            if not isinstance(it, dict) or it.get("status") != "pending":
                continue
            deps = it.get("depends_on") or []
            if any(not isinstance(items.get(d), dict) or items[d].get("status") != "completed" for d in deps):
                continue
            if any(isinstance(r, dict) and r.get("state") == "live" for r in (it.get("runs") or [])):
                continue
            ready.append("%s %s -> %s" % (label, str(it.get("title") or "")[:50], _ready_tool(label, it)))
        if not ready:
            return None
        lines = ready[:READY_CAP]
        text = ""
        kept = []
        for ln in lines:
            if len(text) + len(ln) + 2 > 600:
                break
            text += ln + "; "
            kept.append(ln)
        return {"lines": kept, "more": len(ready) - len(kept)}
    except Exception:
        return None


def ready_text(ready):
    """`; ready now: <lines>[ +N more]` for a block detail, "" when there is no list."""
    if not isinstance(ready, dict) or not ready.get("lines"):
        return ""
    out = "; ready now: " + "; ".join(ready["lines"])
    if ready.get("more"):
        out += " +%d more" % ready["more"]
    return out


def bound_runs(base, sid=None):
    """`{"by_item": {tN: [runs]}, "by_id": {run id: tN}}` from the ledger `runs` lists, or None when the ledger is absent
    and no registry row exists. With `sid`, run-registry rows of main (owner None) the ledger does not bind join under label `"_"`
    (agent: `live` unless a stop row or older than T5; shell: `live` unless an exit marker or stop row, so silence is never dead)."""
    items = _ledger_items(base)
    by_item, by_id = {}, {}
    for label, it in (items or {}).items():
        runs = [r for r in ((it.get("runs") if isinstance(it, dict) else None) or []) if isinstance(r, dict) and r.get("id")]
        if runs:
            by_item[label] = runs
            for r in runs:
                by_id[r["id"]] = label
    if sid:
        try:
            import time as _t
            import _run_registry as RR
            import _subagent_live as _L
            now = _t.time()
            last = {}
            for r in RR.rows(base, sid, now):
                if r.get("owner") is None:
                    last[r["id"]] = r
            extra = []
            for i, r in last.items():
                if i in by_id:
                    continue
                if r.get("ev") == "stop":
                    state = "done"
                elif r.get("kind") == "shell":
                    state = "done" if isinstance(r.get("out"), str) and r["out"] and _L.shell_task_exited(r["out"]) else "live"
                else:
                    state = "live" if _L.bound_left(r.get("ts"), now) > 0 else "done"
                extra.append({"id": i, "kind": r.get("kind") or "agent", "state": state})
            if extra:
                by_item["_"] = extra
                for r in extra:
                    by_id[r["id"]] = "_"
        except Exception:
            pass
    if items is None and not by_item:
        return None
    return {"by_item": by_item, "by_id": by_id}


def register_user_text(base, sid):
    """The text of the newest typed prompt row (`op == "prompt"`, `auto` false, greatest `ts`) of THIS session's file
    `.laiath/.entries/<sid>.jsonl`, or None (reason in `_NOPAUSE_WHY`, nothing printed). Bounded read of the last `MAX_BYTES`, no
    mtime age cut, prefix-class and empty rows skipped, a `trunc` row gives None (doubt is free). Only that file is opened."""
    global _NOPAUSE_WHY
    _NOPAUSE_WHY = "no-session-file"
    try:
        sf = _session_file(base, sid)
        if not sf or not os.path.isfile(sf):
            return None
        cap = 4 * 1024 * 1024
        try:
            cap = int(_entries_module(base).MAX_BYTES)
        except Exception:
            pass
        with open(sf, "rb") as fh:
            size = fh.seek(0, 2)
            fh.seek(max(0, size - cap))
            data = fh.read()
        lines = data.split(b"\n")
        if size > cap:
            lines = lines[1:]              # the first line is partial
        rows = []
        for ln in lines:
            if not ln.strip():
                continue
            try:
                r = json.loads(ln.decode("utf-8", errors="replace"))
            except ValueError:
                continue
            if isinstance(r, dict) and r.get("op") == "prompt" and not r.get("auto") and isinstance(r.get("text"), str):
                ts = r.get("ts")
                rows.append((ts if isinstance(ts, (int, float)) else 0, len(rows), r))
        for _ts, _i, r in sorted(rows, key=lambda x: (x[0], x[1]), reverse=True):
            t = _BLOCK_STRIP_RE.sub("", r["text"]).strip()
            if not t or _NOT_TYPED_RE.match(t):
                continue
            if r.get("trunc"):
                _NOPAUSE_WHY = "row-truncated"
                return None
            _NOPAUSE_WHY = ""
            return t
        _NOPAUSE_WHY = "no-typed-row"
        return None
    except Exception:
        _NOPAUSE_WHY = "read-error"
        return None


# 50p: a commit sha (16-40 hex) is not a live id; only an agent id (`a` + 12-20 hex) or `task id` is. The task label is lowercase `t<n>`
# (a `T1` tier label is not one).
_NOPAUSE_LIVE_RE = re.compile(r"\b(?:a[0-9a-f]{12,20}|task[ -]?id)\b", re.I)
_NOPAUSE_TLABEL_RE = re.compile(r"\bt\d{1,4}\b")


_NOPAUSE_AGENT_ID_RE = re.compile(r"\ba[0-9a-f]{12,20}\b")


def _nopause_ids_all_dead(paragraph, entries):
    """True when `paragraph` names at least one agent id, every named id is closed by a completion notice in `entries` and none is live
    (a SendMessage after the notice reopens it, see `live_and_dead`). A named `task id` or an id that is neither live nor dead keeps the exemption (fail open)."""
    named = set(_NOPAUSE_AGENT_ID_RE.findall(paragraph or ""))
    if not named:
        return False
    try:
        live, dead = live_and_dead(entries)
    except Exception:
        return False
    return named <= set(dead) and not (named & set(live))


def nopause_state(last_message, entries, base, sid=None):
    """The open-work pause of this closing, or None. Held only when the task ledger has open work AND the closing names no live agent / task id, subtask label or d- id and asks no question AND the user's last typed message
    asks no question and requests no pause. The user text is the transcript tail's `last_real_user_text`; only when the tail holds none
    does the newest typed row of this session's entries file stand in. Any doubt is free. Returns `{"key", "summary"}`."""
    global _NOPAUSE_WHY
    _NOPAUSE_WHY = ""
    text = re.sub(r"```.*?```", "", last_message or "", flags=re.S).strip()
    if not text:
        return None
    # the `?` and live-id checks read the LAST paragraph only (an earlier paragraph's sha, `T1` tier label or question is no pause)
    last = re.split(r"\n\s*\n", text)[-1]
    if "?" in last or "\uff1f" in last:
        return None
    live_hit = _NOPAUSE_LIVE_RE.search(last)
    if live_hit and _nopause_ids_all_dead(last, entries):
        live_hit = None          # every agent id the closing names was closed by a completion notice: no live id stands (50r)
    if RELEASE_ENFORCE["F4"]:
        if live_hit:       # F4: a `t<n>` label or a bare d- id exempts nothing (a d- id with its escalation question is `prose_in_scope`, which skips this check)
            return None
    elif live_hit or _NOPAUSE_TLABEL_RE.search(last) or _PENDING_DID_RE.search(last):
        return None
    user = last_real_user_text(entries)
    if user is None:
        user = register_user_text(base, sid)
    if user is None:
        return None
    if (_user_asks_question(user) or USER_PAUSE_RE.search(user)) and _user_msg_released(base, sid, entries):
        return None
    st = open_work_state(base, sid)
    if not st:
        # HOOK-CHANGE-TRIAGE 2026-12-09 verdict: ADDED (state-based hold for a closing that lists parked open rows by id); evidence: the open-refs closing test
        refs = named_open_refs(text, base, sid)
        if refs:
            return {"key": hashlib.sha1(("openrefs:" + ",".join(refs)).encode("utf-8")).hexdigest(),
                    "summary": ("the closing lists open task row(s) %s with no live agent or task id (planned or parked rows are still open)" % ", ".join(refs[:6]))[:300]}
        _NOPAUSE_WHY = "no-open-work"
        return None
    parts = []
    if st["items"]:
        parts.append("open entries %s (%s)" % (", ".join(st["items"][:6]), OPEN_ITEMS_REL))
    if st["untriaged"]:
        parts.append("%d prompt(s) with no entry decision %s" % (len(st["untriaged"]), ", ".join(st["untriaged"][:3])))
    if st["gaps"]:
        parts.append("%d gap row(s) with no plan entry %s" % (len(st["gaps"]), ", ".join(st["gaps"][:4])))
    summary = "; ".join(parts)
    key = hashlib.sha1((st["key"] + "|" + ",".join(st["gaps"])).encode("utf-8")).hexdigest() if st["key"] else \
        hashlib.sha1(("nopause:" + text[-300:]).encode("utf-8")).hexdigest()
    return {"key": key, "summary": summary[:300]}


def extract_blocks(text):
    """Raw bodies of the fenced decision-json blocks in `text`."""
    return [m.group(1).strip() for m in FENCE_RE.finditer(text or "")]


def hash8(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()[:8]


def _rel_path(p, base):
    """Project-relative form of a structured mutation path, or None when it lies outside the project (A06, K37: the same
    rule as the shell-write parser, an outside path is never a file or a directory of this task)."""
    p = str(p).replace("\\", "/")
    b = (base or "").replace("\\", "/").rstrip("/")
    if b and p.startswith(b + "/"):
        return p[len(b) + 1:]
    if p.startswith("/") or re.match(r"^[A-Za-z]:/", p) or p == ".." or p.startswith("../"):
        return None
    return p


def hook_owned(rel):
    """True for a repository-relative path the hooks own (K32): the state trees under `.laiath/.<name>/` (the option
    pipeline's own records, gate files, ledger, error log) and any `__pycache__`; they never count as files touched."""
    return rel.startswith(".laiath/.") or "/__pycache__/" in "/" + rel


def _mutation_path(block):
    inp = block.get("input")
    if not isinstance(inp, dict):
        return None
    p = inp.get("file_path") or inp.get("notebook_path")
    return p if isinstance(p, str) and p else None


def touched(entries, base=None):
    """(sorted files, sorted top-level dirs) named by structured mutation calls; a file at the root counts as a file
    only, never as a directory (K31)."""
    files = set()
    for e in entries:
        if e.get("type") != "assistant":
            continue
        for b in _content(e):
            if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("name") in MUT_TOOLS:
                p = _mutation_path(b)
                if p:
                    rel = _rel_path(p, base)
                    if rel and not hook_owned(rel):
                        files.add(rel)
    return sorted(files), _top_dirs(files)


def _top_dirs(files):
    return sorted({f.split("/", 1)[0] for f in files if "/" in f})


# ---- shell-write inference (design 7.5, K34) ---------------------------------------------------
# Conservative parser shared by the Stop hook (V4 and the S3b counter) and the offline audit: only the forms below are
# read, everything dynamic (variables, globs, `~`) is counted as unresolved and never guessed.
_REDIR_WRITE = {">", ">>", ">|", "&>", "&>>"}
_SEG_OPS = {";", "&&", "||", "|", "&", "(", ")", "|&"}
_WRAPPERS = {"sudo", "env", "command", "time", "nohup", "exec", "nice", "builtin"}
R2_CMD_RE = re.compile(r"\bgit\s+push\b|\bgh\s+pr\s+(?:create|merge)\b|\b(?:npm|cargo|twine)\s+publish\b|\bsudo\b|--force(?!-with)|\bpush\s+--force")
PY_INTERP_RE = re.compile(r"\bpython[0-9.]*\b")
PY_OPEN_W_RE = re.compile(r"\bopen\(\s*(?:['\"]([^'\"\n]+)['\"]|([A-Za-z_]\w*))\s*,\s*(?:mode\s*=\s*)?['\"][wax]\+?b?['\"]")
PY_WRITE_TEXT_RE = re.compile(r"(?:Path\(\s*['\"]([^'\"\n]+)['\"]\s*\)|\b([A-Za-z_]\w*))\.write_(?:text|bytes)\(")
INTERP_NAME_RE = re.compile(r"\b(?:python3?|node|perl|ruby)\b")
INTERP_FLAG_RE = re.compile(r"<<|-c|-e")
OPEN_CALL_RE = re.compile(r"\bopen\(")
OPEN_MODE_RE = re.compile(r"['\"][wa]b?['\"]")
INTERP_FILE_RE = re.compile(r"\bwrite_text\(|\bfs\.write")


def _interp_write_hint(cmd):
    """True when the command text may carry an interpreter write: an interpreter name followed by `<<`, `-c` or `-e` on
    the same line, an `open(` followed by a quoted `w`/`a` mode before the next `)`, `write_text(` or `fs.write`.
    One linear pass: the earlier single regexes backtracked quadratically on `python python ...` and `open(open(...`
    (R3-A2-7, probes under 1 s for 90000 characters)."""
    for line in cmd.split("\n"):
        m = INTERP_NAME_RE.search(line)
        if m and INTERP_FLAG_RE.search(line, m.end()):
            return True
    for seg in cmd.split(")"):
        m = OPEN_CALL_RE.search(seg)
        if m and OPEN_MODE_RE.search(seg, m.end()):
            return True
    return bool(INTERP_FILE_RE.search(cmd))


def _abs(p):
    """Absolute in a POSIX or a Windows drive spelling (`/x`, `C:/x`)."""
    return p.startswith("/") or bool(re.match(r"^[A-Za-z]:[/\\]", p))


def _strip_heredocs(cmd):
    """(command text without heredoc bodies, [(command line, body)])."""
    out, pending, bodies = [], [], []
    for ln in cmd.split("\n"):
        if pending:
            if ln.strip() == pending[0][0]:
                done = pending.pop(0)
                bodies.append((done[1], "\n".join(done[2])))
            else:
                pending[0][2].append(ln)
            continue
        out.append(ln)
        for m in re.finditer(r"(?<!<)<<-?\s*(?:'([^']+)'|\"([^\"]+)\"|([A-Za-z_][A-Za-z0-9_]*))", ln):
            pending.append((m.group(1) or m.group(2) or m.group(3), ln, []))
    for tag, line, body in pending:                    # unterminated heredoc: the body runs to the end
        bodies.append((line, "\n".join(body)))
    return "\n".join(out), bodies


def _lex(s):
    """Tokens `("w", text, dynamic)` and `("op", text, False)`; quote-aware; an unquoted newline is `;`."""
    toks, cur, dyn, has, q, i, n = [], [], False, False, None, 0, len(s)

    def push():
        nonlocal cur, dyn, has
        if has:
            toks.append(("w", "".join(cur), dyn))
        cur, dyn, has = [], False, False

    while i < n:
        c = s[i]
        if q == "'":
            if c == "'":
                q = None
            else:
                cur.append(c)
            i += 1
            continue
        if q == '"':
            if c == "\\" and i + 1 < n and s[i + 1] in '"\\$`':
                cur.append(s[i + 1])
                i += 2
                continue
            if c == '"':
                q = None
            else:
                if c in "$`":
                    dyn = True
                cur.append(c)
            i += 1
            continue
        if c in "'\"":
            q, has = c, True
            i += 1
            continue
        if c == "\\" and i + 1 < n:
            if s[i + 1] == "\n":
                i += 2
                continue
            cur.append(s[i + 1])
            has = True
            i += 2
            continue
        if c in " \t\r":
            push()
            i += 1
            continue
        if c == "\n":
            push()
            toks.append(("op", ";", False))
            i += 1
            continue
        if c == "#" and not has:
            while i < n and s[i] != "\n":
                i += 1
            continue
        if c in ";&|<>()":
            if has and "".join(cur).isdigit() and c in "<>":
                cur, has, dyn = [], False, False          # `2>` / `1>>`: the fd number is not an argument
            else:
                push()
            j = i
            while j < n and s[j] == c and c not in "()":
                j += 1
            run = s[i:j] if j > i else c
            if c in "<>" and j < n and s[j] in "&|" and run in (">", ">>"):
                run += s[j]
                j += 1
            elif c == "&" and j < n and s[j] == ">" and run == "&":
                run = "&>"
                j += 1
                if j < n and s[j] == ">":
                    run, j = "&>>", j + 1
            toks.append(("op", run, False))
            i = max(j, i + 1)
            continue
        if c in "$`":
            dyn = True
        if c in "*?[" or (c == "~" and not has):
            dyn = True
        cur.append(c)
        has = True
        i += 1
    push()
    return toks


def _segments(toks):
    seg, out = [], []
    for t in toks:
        if t[0] == "op" and t[1] in _SEG_OPS:
            if seg:
                out.append(seg)
            seg = []
        else:
            seg.append(t)
    if seg:
        out.append(seg)
    return out


def _py_literal_writes(cmd):
    """Paths a python one-liner or heredoc script opens for writing, when they are string literals or variables assigned
    literals in the same text: `(sorted unique literal paths, count of write calls whose target stays unresolved)`."""
    lit, unresolved = [], 0
    assigns = {}                                       # R3-A2-7: one linear pass, not one findall per write call
    for am in re.finditer(r"\b(\w+)\s*=\s*['\"]([^'\"\n]+)['\"]", cmd):
        assigns.setdefault(am.group(1), []).append(am.group(2))
    for rx in (PY_OPEN_W_RE, PY_WRITE_TEXT_RE):
        for m in rx.finditer(cmd):
            direct, var = m.group(1), m.group(2)
            if direct:
                lit.append(direct)
            elif var:
                vals = assigns.get(var)
                if vals:
                    lit += vals
                else:
                    unresolved += 1
    lit = [x for x in dict.fromkeys(lit) if "$" not in x and "{" not in x and not x.startswith("/dev/")]
    return lit, unresolved


def bash_writes(cmd, cwd):
    """Writes a Bash command line is inferred to make. Returns `(paths, dynamic, hints, r2)`: `paths` are absolute or
    cwd-joined normalised paths with the form that produced them (`[(path, form)]`), `dynamic` counts targets with a
    variable, glob or `~` (not resolvable), `hints` names interpreter one-liners that may write files (not parsable), `r2`
    is True when an R2-looking command (push, publish, sudo, force) is present. Never raises."""
    paths, dynamic, hints = [], 0, []
    try:
        r2 = bool(R2_CMD_RE.search(cmd))
        if _interp_write_hint(cmd):
            hints.append("interpreter-write-hint")
        text, bodies = _strip_heredocs(cmd)
        py_heredocs = [b for line, b in bodies if PY_INTERP_RE.search(line)]
        py_src = []                                    # R3-A1-2: (script text, working directory in force at that command)
        cur = cwd or ""
        lost = False                                   # DEF-OPT-08: a `cd` to an unknown directory; relative targets are not files of the project
        cur_py, lost_py = None, False                  # directory of the last python command (heredoc bodies belong to it)
        for seg in _segments(_lex(text)):
            words, redirs, k = [], [], 0
            while k < len(seg):
                kind, val, dyn = seg[k]
                if kind == "op":
                    tgt = seg[k + 1] if k + 1 < len(seg) and seg[k + 1][0] == "w" else None
                    if val in _REDIR_WRITE or (val == ">&" and tgt and not (tgt[1].isdigit() or tgt[1] == "-")):
                        if tgt:
                            redirs.append(tgt)
                    k += 2 if tgt else 1
                    continue
                words.append((val, dyn))
                k += 1
            while words and (words[0][0] in _WRAPPERS or re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", words[0][0])):
                words.pop(0)
            targets = [(t[1], t[2], ">") for t in redirs]
            if words:
                name = posixpath.basename(words[0][0])
                args = words[1:]
                if name == "git" and args and args[0][0] == "mv":
                    name, args = "git mv", args[1:]
                nonopt = [a for a in args if not a[0].startswith("-")]
                if name in ("cd", "pushd", "popd"):
                    d = args[0][0] if args else "~"
                    if name != "cd" or args and args[0][1] or d.startswith("~") or d == "-":
                        cur, lost = "", True
                    elif _abs(d):
                        cur, lost = posixpath.normpath(d), False
                    elif cur:
                        cur = posixpath.normpath(posixpath.join(cur, d))
                        if len(cur) > 1024:                      # R4-RA-1 class: a long `cd a;` chain must not cost quadratic time
                            cur, lost = "", True
                    else:
                        cur, lost = "", True                     # relative `cd` from an unknown directory
                elif name == "tee":
                    targets += [(a[0], a[1], "tee") for a in nonopt]
                elif name == "sed":
                    inplace = any(re.match(r"^-[A-Za-z]*i", a[0]) or a[0].startswith("--in-place") for a in args)
                    if inplace:
                        script_given = any(a[0] in ("-e", "-f", "--expression", "--file") or a[0].startswith("--expression=") for a in args)
                        rest, skip = [], False
                        for a in args:
                            if skip:
                                skip = False
                                continue
                            if a[0] in ("-e", "-f", "--expression", "--file"):
                                skip = True
                                continue
                            if not a[0].startswith("-"):
                                rest.append(a)
                        if not script_given and rest:
                            rest = rest[1:]
                        targets += [(a[0], a[1], "sed -i") for a in rest]
                elif name == "cp":
                    tdir = None
                    for idx, a in enumerate(args):
                        if a[0] in ("-t", "--target-directory") and idx + 1 < len(args):
                            tdir = args[idx + 1]
                    if tdir:
                        targets.append((tdir[0], tdir[1], "cp"))
                    elif len(nonopt) >= 2:
                        targets.append((nonopt[-1][0], nonopt[-1][1], "cp"))
                elif name in ("mv", "git mv"):
                    targets += [(a[0], a[1], name) for a in nonopt]
                elif re.fullmatch(r"python[0-9.]*", name):
                    for idx, a in enumerate(args):
                        if a[0] == "-c" and idx + 1 < len(args):
                            py_src.append((args[idx + 1][0], cur, lost))
                    cur_py, lost_py = cur, lost
            for val, dyn, form in targets:
                if dyn or val.startswith("~") or not val:
                    dynamic += 1
                    continue
                if val.startswith("/dev/"):
                    continue
                if lost and not _abs(val):
                    dynamic += 1
                    continue
                p = val if _abs(val) else (posixpath.join(cur, val) if cur else val)
                paths.append((posixpath.normpath(p), form))
        if py_heredocs:
            py_src.append(("\n".join(py_heredocs), cur_py if cur_py is not None else (cwd or ""), lost_py if cur_py is not None else False))
        lit, unresolved = [], 0
        for src, where, gone in py_src:
            l1, u1 = _py_literal_writes(src)
            unresolved += u1
            for v in l1:
                if gone and not _abs(v):
                    unresolved += 1
                    continue
                p = v if _abs(v) else (posixpath.join(where, v) if where else v)
                lit.append(posixpath.normpath(p))
                paths.append((posixpath.normpath(p), "py-open"))
        if py_src:
            if unresolved:
                hints.append("interpreter-write-unresolved:%d" % unresolved)
                hints = [h for h in hints if h != "interpreter-write-hint"]
            elif lit:
                hints = [h for h in hints if h != "interpreter-write-hint"]
        return paths, dynamic, hints, r2
    except Exception:
        return [], 0, ["bash-parse-error"], False


BASH_IGNORED_DIRS = (".git", ".pytest_cache", ".mypy_cache", ".ruff_cache", "node_modules", ".venv")


def _bash_rel(path, base):
    """Project-relative form of a path a shell command writes, or None when it is outside the project, a state or cache
    tree, or not resolvable (K34). Handles `C:/x` and Git Bash `/c/x` spellings of the project base."""
    p = str(path).replace("\\", "/")
    b = (base or "").replace("\\", "/").rstrip("/")
    cands = [b] if b else []
    if re.match(r"^[A-Za-z]:/", b):
        cands.append("/" + b[0].lower() + b[2:])
    rel = None
    for c in cands:
        if p == c:
            return None
        if p.startswith(c + "/") or (re.match(r"^[A-Za-z]:/", c) and p.lower().startswith(c.lower() + "/")):
            rel = p[len(c) + 1:]
            break
    if rel is None:
        if p.startswith("/") or re.match(r"^[A-Za-z]:/", p):
            return None                       # absolute and outside the project (or base unknown): never guessed
        rel = posixpath.normpath(p)
    if rel in ("", ".") or rel == ".." or rel.startswith("../") or hook_owned(rel):
        return None
    if any(seg in BASH_IGNORED_DIRS for seg in rel.split("/")):
        return None
    return rel


def bash_command_files(cmd, cwd, base=None):
    """Sorted project-relative files one Bash command line is inferred to write (K34); never raises."""
    try:
        paths, _dyn, _hints, _r2 = bash_writes(cmd[:BASH_CMD_CHARS], cwd or base or "")
        out = {_bash_rel(p, base) for p, _form in paths}
        out.discard(None)
        return sorted(out)
    except Exception:
        return []


def bash_touched(entries, base=None):
    """Sorted project-relative files that `Bash` tool calls in `entries` are inferred to write (K34, amends the
    structured-only `touched`): heredoc or plain redirects, `tee`, `sed -i`, `cp`, `mv`, `git mv` and python `open(..., 'w')`
    with literal targets. Targets with variables, globs or `~`, interpreter scripts and paths outside the project are
    never counted, so the result is a lower bound. Fail open: any problem yields fewer files, never an error."""
    if not BASH_WRITES_ENABLED:
        return []
    files, n = set(), 0
    for e in entries:
        if not isinstance(e, dict) or e.get("type") != "assistant":
            continue
        cwd = e.get("cwd") if isinstance(e.get("cwd"), str) else (base or "")
        for b in _content(e):
            if not (isinstance(b, dict) and b.get("type") == "tool_use" and b.get("name") == "Bash"):
                continue
            inp = b.get("input")
            cmd = inp.get("command") if isinstance(inp, dict) else None
            if not isinstance(cmd, str) or not cmd:
                continue
            n += 1
            if n > BASH_CMDS_MAX:
                return sorted(files)
            files.update(bash_command_files(cmd, cwd, base))
    return sorted(files)


def count_activity(entries, all_entries):
    """Counted tool_use entries and subagent returns in `entries`; a return is matched to an Agent/Task call anywhere
    in `all_entries` (the dispatch may precede the scope marker)."""
    agent_ids = set()
    for e in all_entries:
        if e.get("type") == "assistant":
            for b in _content(e):
                if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("name") in SUBAGENT_TOOLS:
                    agent_ids.add(b.get("id"))
    tools = rets = 0
    for e in entries:
        for b in _content(e):
            if not isinstance(b, dict):
                continue
            if b.get("type") == "tool_use" and b.get("name") in COUNTED_TOOLS and e.get("type") == "assistant":
                tools += 1
            elif b.get("type") == "tool_result" and b.get("tool_use_id") in agent_ids:
                rets += 1
    return tools, rets


def _result_text(b):
    c = b.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(x.get("text", "") for x in c if isinstance(x, dict) and isinstance(x.get("text"), str))
    return ""


def _notification_result(text):
    """The `<result>` body of a `<task-notification>` (a background agent's return, R4 OPT-D78); the whole text when absent."""
    m = re.search(r"<result>(.*?)</result>", text, re.S)
    return m.group(1) if m else text


def entry_live(e):
    """True for a background_tasks entry that counts as live: a non-dict entry, or a dict whose status is absent or 'running'."""
    return not isinstance(e, dict) or e.get("status") is None or e.get("status") == "running"


_BG_AGENT_LAUNCH_RE = re.compile(r"Async agent launched successfully[\s\S]{0,300}?agentId:\s*([\w-]+)")
_BG_SHELL_LAUNCH_RE = re.compile(r"Command (?:running in background with ID:|was moved to the background \(ID:|did not complete within its \d+s timeout and was moved to the background \(ID:)\s*([\w-]+)")
_TASK_NOTIF_RE = re.compile(r"<task-notification\b[\s\S]*?(?:</task-notification>|$)")
_TASK_ID_RE = re.compile(r"<task-id>\s*([\w-]+)\s*</task-id>")
_TASK_STATUS_RE = re.compile(r"<status>(.*?)</status>", re.S)
# an interim stop: the notification says `completed`, but its note says the agent still has background work of its own running
_TASK_INTERIM_NOTE_RE = re.compile(r"<note>[^<]*?(?:stopped with background work of its own still running|may be interim)", re.I)


def live_work(entries):
    return live_and_dead(entries)[0]


def live_and_dead(entries):
    """(live ids, dead ids) of background agents or shells launched in `entries` without a closing `<task-notification>` (status != 'running').

    Reads `tool_result` blocks in the transcript tail (`TAIL_BYTES`) via `_result_text`; a foreground Agent's
    `tool_result` is a report, never a launch, and `<agent-message>` never closes a live id.
    Known limit: proves something is live, not that it is the item named in a wait-form line.
    """
    live = {}
    dead = {}
    for e in entries or ():
        if isinstance(e, dict) and e.get("type") == "assistant":
            # a SendMessage to a notified-dead id may resume it: its liveness is then unknown, so it leaves the dead set (fail-open)
            am = e.get("message")
            ac = am.get("content") if isinstance(am, dict) else None
            for b in ac if isinstance(ac, list) else ():
                if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("name") == "SendMessage":
                    to = (b.get("input") or {}).get("to") if isinstance(b.get("input"), dict) else None
                    if isinstance(to, str):
                        dead.pop(to, None)
            continue
        if isinstance(e, dict) and e.get("type") == "attachment":
            # a notification delivered while the agent ran arrives only as `attachment/queued_command`: one parser, in _subagent_live
            try:
                import sys
                here = os.path.dirname(os.path.abspath(__file__))
                if here not in sys.path:
                    sys.path.insert(0, here)
                from _subagent_live import _notification_texts
                atexts = _notification_texts(e)
            except Exception:
                atexts = []
            for txt in atexts:
                for nm in _TASK_NOTIF_RE.finditer(txt):
                    blk = nm.group(0)
                    idm = _TASK_ID_RE.search(blk)
                    stm = _TASK_STATUS_RE.search(blk)
                    if idm and stm and stm.group(1).strip().lower() != "running" and not _TASK_INTERIM_NOTE_RE.search(blk):
                        live.pop(idm.group(1), None)
                        dead[idm.group(1)] = True          # a completed notification closes the id even when its launch lies before the tail
            continue
        if not isinstance(e, dict) or e.get("type") != "user":
            continue
        msg = e.get("message")
        c = msg.get("content") if isinstance(msg, dict) else None
        texts = []
        if isinstance(c, str):
            texts.append(c)
        elif isinstance(c, list):
            for b in c:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "tool_result":
                    rt = _result_text(b)
                    try:                    # one launch reading with `_subagent_live` (a phrase quoted in a Read or grep result is no launch)
                        import sys
                        here = os.path.dirname(os.path.abspath(__file__))
                        if here not in sys.path:
                            sys.path.insert(0, here)
                        from _subagent_live import _launch_ids_in
                        for lid in _launch_ids_in(rt, moved_line=True):   # S8 exempts a wait line on a live id, so it reads the current moved-command wording
                            live[lid] = True
                    except Exception:
                        for rx in (_BG_AGENT_LAUNCH_RE, _BG_SHELL_LAUNCH_RE):
                            for m in rx.finditer(rt):
                                live[m.group(1)] = True
                elif b.get("type") == "text" and isinstance(b.get("text"), str):
                    texts.append(b["text"])
        for txt in texts:
            if "<task-notification" not in txt:
                continue
            for nm in _TASK_NOTIF_RE.finditer(txt):
                blk = nm.group(0)
                idm = _TASK_ID_RE.search(blk)
                stm = _TASK_STATUS_RE.search(blk)
                if idm and stm and stm.group(1).strip().lower() != "running" and not _TASK_INTERIM_NOTE_RE.search(blk):
                    live.pop(idm.group(1), None)
                    dead[idm.group(1)] = True              # a completed notification closes the id even when its launch lies before the tail
    return list(live), list(dead)


_ID_TOKEN_RE = re.compile(r"[\w-]+")
_MULTI_OBJECT_RE = re.compile(r",|&|\b(?:and|or|plus|also)\b", re.I)


def wait_line_dead_only(line, live_ids, dead_ids, background_tasks):
    """C5b: True when a wait-form closing line names a background id that is known dead (launched in the transcript tail and
    closed by a `<task-notification>`, or a `background_tasks` entry with a non-running status) and names no live id, so the
    live work that exists is not the item the line waits on. Fail-open (False, the old behaviour) when the line names no known
    id, when it names any live id, or when a live signal carries no id (`background_tasks` bool, or a live dict entry or
    non-dict entry without an id): the live set is then not enumerable and a real live id must never be blocked."""
    live = set(live_ids or ())
    dead = set(dead_ids or ())
    if isinstance(background_tasks, bool):
        if background_tasks:
            return False
    elif isinstance(background_tasks, list):
        for e in background_tasks:
            eid = e.get("id") if isinstance(e, dict) else None
            if not isinstance(eid, str) or not eid:
                if entry_live(e):
                    return False
                continue
            (live if entry_live(e) else dead).add(eid)
    # Only the wait-form clause itself counts: "aaa111 returned; waiting on the runner" names the dead id outside the wait
    # clause, and a clause listing several objects ("aaa111 and the runner") may wait on one not named by id: both fail open.
    wait_clauses = [c for c in re.split(r"(?<=[.!?;])\s+|\n", line or "")
                    if _WAIT_LINE_RE.search(c) or _WAIT_CLAIM_RE.search(c) or _WAIT_STATE_RE.search(c)]
    if not wait_clauses:
        return False
    for c in wait_clauses:
        named = set(_ID_TOKEN_RE.findall(c))
        if not (named & dead) or (named & live) or _MULTI_OBJECT_RE.search(c):
            return False
    return True


def bound_wait_state(line, an, background_tasks, live):
    """"live", "dead" or None for a wait-form closing line, judged against the ledger-bound agent runs it names.
    Named = `tN` labels and run ids of the line that the ledger or the run registry binds (a registry shell is live unless exited or stopped). A run is live when its ledger
    state is live and its id is not in `dead_transcript`, or its id is in `live_transcript` or a live `background_tasks` entry.
    Any named run live -> "live"; named runs, none live -> "dead"; nothing bound named -> "dead" for an agent id that no source
    knows on a complete tail (`tail_truncated` and `marker_lost` absent), else None (fail open, today's behaviour)."""
    try:
        if live or isinstance(background_tasks, bool):
            return None
        b = an.get("bound") or {"by_item": {}, "by_id": {}}
        live_t = set(an.get("live_transcript") or ())
        dead_t = set(an.get("dead_transcript") or ())
        bg_live, bg_all = set(), set()
        for e in (background_tasks or []):
            eid = e.get("id") if isinstance(e, dict) else None
            if isinstance(eid, str) and eid:
                bg_all.add(eid)
                if entry_live(e):
                    bg_live.add(eid)
        tokens = set(_ID_TOKEN_RE.findall(line or ""))
        runs = []
        for label in tokens & set(b["by_item"]):
            runs.extend(b["by_item"][label])
        for rid in tokens & set(b["by_id"]):
            runs.extend(r for r in b["by_item"][b["by_id"][rid]] if r.get("id") == rid)
        if runs:
            for r in runs:
                rid = r["id"]
                if (r.get("state") == "live" and rid not in dead_t) or rid in live_t or rid in bg_live:
                    return "live"
            return "dead"
        feats = an.get("features") or []
        if "tail_truncated" in feats or "marker_lost" in feats:
            return None
        ids = set(_NOPAUSE_AGENT_ID_RE.findall(line or ""))
        known = set(b["by_id"]) | live_t | dead_t | bg_all
        if ids and not (ids & known):
            return "dead"
        return None
    except Exception:
        return None


_AGENT_MSG_RE = re.compile(r"<agent-message\s+from=\"([\w-]+)\"[^>]*>[\s\S]*?(?:</agent-message>|$)")
_UNREPORTED_SHORT = 80          # a closing text shorter than this, naming nothing of the result, does not report it
_WORD_RE = re.compile(r"[a-z0-9_]{4,}")
_LABEL_RE = re.compile(r"\b[a-z]{1,3}[0-9]{1,3}\b")      # short labels (e.g. t45, c12) count as naming the result
_HEXID_RE = re.compile(r"\b[0-9a-f]{7,40}\b")         # a commit sha or agent id in the closing text names a result or a live agent


def unreported_result(scope_entries, last_message):
    """Check whether a background agent finished in this turn (a `<task-notification>` whose status is not 'running') and the
    closing text neither reports it nor names it. Returns {"key": task id or summary, "summary": str} or None.
    The text reports the result when it is longer than `_UNREPORTED_SHORT` characters or shares at least two words of four or
    more characters with the notification (summary and result); an empty text never does. Known limit: a long text about
    something else counts as a report (false negatives are preferred to false positives)."""
    done = []
    acted = False                                  # a tool call after the notification means the result was handled
    for e in scope_entries or ():
        if isinstance(e, dict) and e.get("type") == "assistant":
            m = e.get("message")
            cc = m.get("content") if isinstance(m, dict) else None
            if done and isinstance(cc, list) and any(isinstance(b, dict) and b.get("type") == "tool_use" for b in cc):
                acted = True
        if not isinstance(e, dict) or e.get("type") != "user":
            continue
        msg = e.get("message")
        c = msg.get("content") if isinstance(msg, dict) else None
        texts = [c] if isinstance(c, str) else [b["text"] for b in (c or []) if isinstance(b, dict) and b.get("type") == "text"
                                                and isinstance(b.get("text"), str)]
        for txt in texts:
            for nm in _TASK_NOTIF_RE.finditer(txt):
                blk = nm.group(0)
                stm = _TASK_STATUS_RE.search(blk)
                if not stm or stm.group(1).strip().lower() == "running":
                    continue
                idm = _TASK_ID_RE.search(blk)
                sm = re.search(r"<summary>(.*?)</summary>", blk, re.S)
                done.append((idm.group(1) if idm else "", (sm.group(1).strip() if sm else ""), blk))
            for am in _AGENT_MSG_RE.finditer(txt):      # a landed subagent hand-back carries no task-notification
                blk = am.group(0)
                done.append((am.group(1), re.sub(r"<[^>]+>", " ", blk).strip()[:120], blk))
    if not done or acted:
        return None
    msg_text = (last_message or "").strip()
    if len(msg_text) > _UNREPORTED_SHORT:
        return None
    low = msg_text.lower()
    words = set(_WORD_RE.findall(low))
    if _HEXID_RE.search(low):
        return None
    for tid, summ, blk in done:
        if set(_LABEL_RE.findall(low)) & set(_LABEL_RE.findall((summ + " " + blk).lower())):
            return None
        if tid and tid.lower() in low:
            return None
        if len(words & set(_WORD_RE.findall(blk.lower()))) >= 2:
            return None
    tid, summ, _ = done[-1]
    return {"key": hashlib.sha1(("unreported:" + (tid or summ)).encode("utf-8")).hexdigest(), "summary": (summ or tid)[:120]}


def returned_texts(entries, all_entries):
    """Texts a subagent returned to its parent, in `entries`: the tool_result of an Agent/Task call and the user entry
    that carries a background agent's message (`<agent-message`, or a `<task-notification>` with its `<result>`)."""
    agent_ids = {b.get("id") for e in all_entries if e.get("type") == "assistant" for b in _content(e)
                 if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("name") in SUBAGENT_TOOLS}
    out = []
    for e in entries:
        if e.get("type") != "user":
            continue
        msg = e.get("message")
        c = msg.get("content") if isinstance(msg, dict) else None
        if isinstance(c, str):
            if "<agent-message" in c:
                out.append(c)
            elif "<task-notification" in c:
                out.append(_notification_result(c))
            continue
        for b in _content(e):
            if not isinstance(b, dict):
                continue
            if b.get("type") == "tool_result" and b.get("tool_use_id") in agent_ids:
                out.append(_result_text(b))
            elif b.get("type") == "text" and isinstance(b.get("text"), str) and "<agent-message" in b["text"]:
                out.append(b["text"])
            elif b.get("type") == "text" and isinstance(b.get("text"), str) and "<task-notification" in b["text"]:
                out.append(_notification_result(b["text"]))
    return out


def read_subagents(transcript_path, offsets, base=None):
    """New entries of the subagent transcripts of this session (K31): `<transcript path without .jsonl>/subagents/
    agent-*.jsonl`, each read from the byte offset already consumed (appended complete lines only, at most TAIL_BYTES
    per file and call). Returns {"files": sorted new mutated paths, "tools": count of mutation tool_use entries,
    "texts": SubagentHandback messages, "offsets": {name: new offset}, "truncated": bool, "capped": files not read
    because more than SUB_FILES_MAX exist (the newest SUB_FILES_MAX are read; analyze_stop reports feature subagent_cap)}. Raises OSError when the
    directory cannot be listed; an absent directory is an empty result."""
    out = {"files": [], "bash_files": [], "tools": 0, "texts": [], "offsets": {}, "truncated": False, "capped": 0}
    if not (isinstance(transcript_path, str) and transcript_path.endswith(".jsonl")):
        return out
    d = os.path.join(transcript_path[:-len(".jsonl")], "subagents")
    try:
        names = sorted(n for n in os.listdir(d) if n.startswith("agent-") and n.endswith(".jsonl"))
    except FileNotFoundError:
        return out
    if len(names) > SUB_FILES_MAX:                     # R3-A2-6: newest files first, the rest is reported, never silent
        def _mtime(n):
            try:
                return os.stat(os.path.join(d, n)).st_mtime
            except OSError:
                return 0.0
        out["capped"] = len(names) - SUB_FILES_MAX
        names = sorted(sorted(names, key=lambda n: (_mtime(n), n), reverse=True)[:SUB_FILES_MAX])
    files, bash_files, bash_cmds = set(), set(), 0
    for name in names:
        path = os.path.join(d, name)
        st = os.stat(path)
        if not stat.S_ISREG(st.st_mode):
            continue
        off = offsets.get(name, 0) if isinstance(offsets.get(name, 0), int) else 0
        if off > st.st_size:
            off = 0
        skip_first = False
        if st.st_size - off > TAIL_BYTES:
            off, skip_first = st.st_size - TAIL_BYTES, True
            out["truncated"] = True
        with open(path, "rb") as fh:
            fh.seek(off)
            data = fh.read(st.st_size - off)
        cut = data.rfind(b"\n")
        if cut < 0:
            out["offsets"][name] = off if not skip_first else st.st_size
            continue
        out["offsets"][name] = off + cut + 1
        lines = data[:cut].split(b"\n")
        if skip_first:
            lines = lines[1:]
        final_text = None
        for ln in lines:
            try:
                o = json.loads(ln.decode("utf-8", "replace"))
            except ValueError:
                continue
            if not (isinstance(o, dict) and o.get("type") == "assistant"):
                continue
            # R4 OPT-D78: a subagent returns its last assistant text (no SubagentHandback call): keep it while nothing follows it
            final_text = _assistant_text(o) if not any(isinstance(b, dict) and b.get("type") == "tool_use" for b in _content(o)) else None
            for b in _content(o):
                if not (isinstance(b, dict) and b.get("type") == "tool_use"):
                    continue
                if b.get("name") in MUT_TOOLS:
                    p = _mutation_path(b)
                    if p:
                        rel = _rel_path(p, base)
                        if rel and not hook_owned(rel):
                            files.add(rel)
                    out["tools"] += 1
                elif b.get("name") == "Bash" and BASH_WRITES_ENABLED and isinstance(b.get("input"), dict):
                    cmd = b["input"].get("command")
                    if isinstance(cmd, str) and cmd and bash_cmds < BASH_CMDS_MAX:
                        bash_cmds += 1
                        wf = bash_command_files(cmd, o.get("cwd") if isinstance(o.get("cwd"), str) else base, base)
                        if wf:                        # K34: a write-bearing command counts like a mutation call
                            files.update(wf)
                            bash_files.update(wf)
                            out["tools"] += 1
                elif b.get("name") == "SubagentHandback" and isinstance(b.get("input"), dict):
                    m = b["input"].get("message")
                    if isinstance(m, str):
                        out["texts"].append(m)
        if final_text:
            out["texts"].append(final_text)
    out["files"] = sorted(files)
    out["bash_files"] = sorted(bash_files)
    return out


def _safe_id(x):
    return x if isinstance(x, str) and re.match(r"^d-[a-z0-9][a-z0-9-]{2,63}$", x) else None


def active_task_dir(base):
    """The directory named by the session pointer (a path relative to base), or None when the pointer is
    missing, empty, not a directory, or resolves outside base."""
    if not (base and os.path.isdir(base)):
        return None
    rel = _pointer_ref(base)
    if not rel:
        return None
    real_base = os.path.realpath(base)
    path = os.path.realpath(os.path.join(real_base, rel))
    if os.path.commonpath([real_base, path]) != real_base or not os.path.isdir(path):
        return None
    return path


def note_prose_questions(state, notes):
    """Record the prose questions that passed the scope-first gate (`analyze_stop` `prose_notes`) in `state` (esc_used, check
    C5 across messages), the way the AUQ hook records a passing call. The Stop hook calls it under the session lock."""
    for pn in notes or []:
        note_question(state, pn["gate"], pn["lineage"], pn["questions"])


def analyze_stop(last_message, entries, marker, root, sid, base=None, transcript_ok=True, truncated=False, sub=None,
                 state=None):
    """Everything the Stop hook derives before taking the lock (design 5.3 to 5.5, 7.5).

    `state` is the session state the caller read (None: empty); the prose gate reads it for check C5 and the passing prose
    questions come back in `prose_notes` for the caller to record under the lock (`note_prose_questions`).

    Returns a dict: `violations` (ordered S5, V3, V4; S3b is added by stop_decide), `blocks` (valid decision
    blocks: id, lineage, hash8, tier, correction, decision), `tool_inc`, `subret_inc`, `prose_n`, `last_uuid`,
    `features`, `transcript_ok`, `ret_decision`, `sub_offsets`. `sub` is the result of `read_subagents` (or None): its
    mutations join the files of the first decision block of this Stop (V4) and count as tool calls, its handback
    messages and the returned texts join the decision-prose scope (K31). When the transcript is unreadable S3 is
    skipped (no V3 or V4), counters do not move and the marker is kept."""
    out = {"violations": [], "blocks": [], "tool_inc": 0, "subret_inc": 0, "prose_n": 0, "last_uuid": None,
           "features": [], "transcript_ok": transcript_ok, "marker_found": True, "ret_decision": False,
           "sub_offsets": {}, "prose_open": 0, "choices": 0, "prose_in_scope": [], "prose_notes": [],
           "announced": None, "user_pause": False, "live_transcript": [], "unreported": None, "open_state": None,
           "register_open": None}
    sub = sub or {"files": [], "bash_files": [], "tools": 0, "texts": [], "offsets": {}, "truncated": False, "capped": 0}
    # design 17: each prose question passes the scope-first gate on its own (its d- id in the sentence or the line before)
    failing = None
    for sentence, g in prose_question_gate(last_message or "", root, sid, state or {}):
        if g["result"] == "deny":
            failing = (sentence, g["why"])           # the last failing one, as s5_match takes the last match
        else:
            out["prose_in_scope"].append({"sentence": sentence, "key": sentence_key(sentence) or "qs-empty", "id": g["ids"][0]})
            lin = sentence_key(sentence) or ""
            out["prose_notes"].append({"gate": g, "lineage": lin, "questions": [{"lineage": lin}]})   # C5: the id now belongs to it
    # a hook feedback or notification saying "pause" is no user pause; the same cap applies to S5 and S8
    user_pause = (bool(USER_PAUSE_RE.search(last_real_user_text(entries) or ""))
                  and (state or {}).get("stop_keys", {}).get(USER_PAUSE_KEY, 0) < USER_PAUSE_CAP
                  and _user_msg_released(base or root, sid, entries))
    out["user_pause"] = user_pause
    if failing and user_pause:
        failing = None                                   # I-07: the user asked for an opinion or a pause; answer in prose
        out["prose_user_asked"] = True
        out["features"].append("prose_user_asked")
    if failing:
        k = sentence_key(failing[0])
        out["violations"].append({"code": "S5", "key": k or "qs-empty", "sentence": failing[0], "lineage": None, "tier": None,
                                  "errors": [], "why": failing[1]})
        if _s5_handover_hit(failing[0]):
            out["violations"][-1]["kind"] = "handover"     # distinct deny head in stop_reason
    _full = _announced_full(last_message)
    out["announced"] = {"line": _full["line"], "waitform": _full["waitform"]} if _full else None
    out["announced_view"] = {"sentence": _full["sentence"], "context": _full["context"]} if _full else None
    out["register_open"] = register_open_state(base, sid)
    out["ready"] = ready_items(base) if out["register_open"] else None
    out["bound"] = bound_runs(base, sid) if (out["announced"] or {}).get("waitform") else None
    if truncated:
        out["features"].append("tail_truncated")
    if not transcript_ok:
        return out  # S3 skipped; S3b rests on the state counters alone (no scope text to read prose from)
    out["live_transcript"], out["dead_transcript"] = live_and_dead(entries)
    if failing and RELEASE_ENFORCE["F5"]:
        out["s5_open_work"] = bool(open_work_state(base, sid))      # F5: open entries keep the S5 session/chain caps from releasing to silence
    if out["live_transcript"]:                                       # an id past the T5 wall leaves the live set; fail open
        try:
            import _valid_pause
            _b, _x = _valid_pause._bound_ids(entries, list(out["live_transcript"]), time.time())
            if RELEASE_ENFORCE["F12"]:
                out["live_transcript"] = [i for i in out["live_transcript"] if i in _b]
            elif not _b:
                out.setdefault("release_shadow", []).append("F12")
        except Exception:
            pass
    out["open_state"] = None
    if not user_pause and not failing and not out["prose_in_scope"]:
        out["open_state"] = nopause_state(last_message, entries, base, sid)
        if out["open_state"] and not out.get("ready"):
            out["ready"] = ready_items(base)
    idx = None
    if marker:
        for i in range(len(entries) - 1, -1, -1):
            if entries[i].get("uuid") == marker:
                idx = i
                break
        if idx is None:
            out["marker_found"] = False
            # N-05: the main transcript lost its scope marker (entries since the last Stop may be unread); `tail_truncated` is a size fact: harmless for the main transcript while the marker is found, but a truncated subagent file skips its unread entries (offsets jump forward)
            out["features"].append("marker_lost")
    start = idx + 1 if idx is not None else 0
    scope = entries[start:]
    for e in reversed(entries):
        if isinstance(e.get("uuid"), str) and len(e["uuid"]) <= 64:
            out["last_uuid"] = e["uuid"]
            break
    out["tool_inc"], out["subret_inc"] = count_activity(scope, entries)
    out["unreported"] = unreported_result(scope, last_message)
    out["tool_inc"] += sub["tools"]
    out["sub_offsets"] = dict(sub["offsets"])
    if sub["truncated"] and "tail_truncated" not in out["features"]:
        out["features"].append("tail_truncated")
    if sub.get("capped"):
        out["features"].append("subagent_cap:%d" % min(int(sub["capped"]), 99999))
    _rm = returned_texts(scope, entries)
    returned = _rm + list(sub["texts"])
    out["ret_decision"] = any(has_ret_decision(t) for t in returned)

    # text units: assistant entries in scope plus the payload's final message (always taken from the payload)
    units = []
    for i in range(start, len(entries)):
        t = _assistant_text(entries[i])
        if t:
            units.append((i, t))
    lm = (last_message or "").strip()
    if lm and (not units or units[-1][1].strip() != lm):
        units.append((len(entries), last_message))
    # A03, K36: a returned text that reaches the main transcript and its own handback is one text: take the larger side
    out["prose_n"] = (sum(len(PROSE_RE.findall(t)) for _i, t in units)
                      + max(sum(len(PROSE_RE.findall(t)) for t in _rm), sum(len(PROSE_RE.findall(t)) for t in sub["texts"])))
    # K32: decision-like statements outside decision-json fences (a recorded block is not an unrecorded decision)
    # a background agent's text arrives twice (main transcript message and its own handback): take the larger side
    _pr = lambda ts: sum(len(PROSE_RE.findall(FENCE_RE.sub("", t))) for t in ts)  # noqa: E731
    out["prose_open"] = _pr(t for _i, t in units) + max(_pr(_rm), _pr(sub["texts"]))
    out["choices"] = max(sum(count_choices(t) for t in _rm), sum(count_choices(t) for t in sub["texts"]))
    sub_files = list(sub["files"])
    sub_bash = set(sub.get("bash_files") or [])
    # K34: shell-written files in scope (main and subagents), reported as a feature so the audit can see the feed work
    scope_s, _sd = touched(scope, base)
    scope_b = set(bash_touched(scope, base)) | sub_bash
    n_scope_bash = len(scope_b - set(scope_s) - (set(sub_files) - sub_bash))
    if n_scope_bash:
        out["features"].append("bash_files:%d" % n_scope_bash)

    seen = set()
    prev = start - 1
    v3_list, v4_list = [], []

    # Ingest decisions from the active task's files on disk (DEF-08, F-6): the session pointer names the one task
    # directory; only its plan.md and check-findings.md are read; no pointer, or one that leaves the project: none.
    scan_units = list(units)
    tdir = active_task_dir(base)
    if tdir:
        for fn in ("plan.md", "check-findings.md"):
            try:
                with open(os.path.join(tdir, fn), "r", encoding="utf-8", errors="replace") as fh:
                    scan_units.append((len(entries) + 1, fh.read()))
            except OSError:
                pass

    for i, text in scan_units:
        raws = extract_blocks(text)
        if not raws:
            continue
        window = [e for j, e in enumerate(entries) if prev < j < i and j >= start]
        sfiles, _dirs = touched(window, base)
        bfiles = bash_touched(window, base)
        files = sorted(set(sfiles) | set(bfiles))
        bash_n = len(set(bfiles) - set(sfiles))
        if sub_files:                       # subagent edits since the last Stop belong to the first block of this Stop
            sub_struct = set(sub_files) - sub_bash
            files = sorted(set(files) | set(sub_files))
            bash_n = len((set(bfiles) | sub_bash) - set(sfiles) - sub_struct)
            sub_files, sub_bash = [], set()
        dirs = _top_dirs(files)
        prev = i
        for raw in raws:
            if raw in seen:
                continue
            seen.add(raw)
            n = len(seen)
            label = "block %d" % n
            try:
                obj = json.loads(raw)
            except ValueError:
                v3_list.append({"key": hash8(raw), "lineage": None, "tier": None, "errors": ["%s: not JSON" % label]})
                continue
            bid = _safe_id(obj.get("id")) if isinstance(obj, dict) else None
            label = bid or label
            tier = obj.get("tier", {}).get("level") if isinstance(obj, dict) and isinstance(obj.get("tier"), dict) else None
            if tier not in ("T0", "T1", "T2"):
                tier = None                       # R3-A1-3: never carry an agent-written value that is not a tier
            lin = obj.get("lineage_id") if isinstance(obj, dict) and isinstance(obj.get("lineage_id"), str) else None
            if lin is not None and not LINEAGE_ID_RE.match(lin):
                lin = None
            if lin is None and isinstance(obj, dict) and isinstance(obj.get("subject"), str):
                lin = decision_lineage(obj["subject"])
            try:
                _fault_point("stop-gate.validator")
                v3, v4 = check_decision(obj) if isinstance(obj, dict) else (["$: type ['object'] expected"], [])
            except Exception as e:  # validator fault: skip this block (design 10.3); the Stop hook reports it (R3-A1-1)
                out.setdefault("validator_errors", []).append("%s: %s" % (type(e).__name__, str(e)[:160]))
                continue
            key = bid or hash8(obj)
            if not v3 and obj.get("pipeline_ref"):
                if not resolve_pipeline_ref(root, obj["pipeline_ref"], sid):
                    v3 = ["$.pipeline_ref: pipeline_ref %s does not resolve to a valid record of this session" % obj["pipeline_ref"]]
                elif isinstance(obj.get("chosen"), str) and not resolve_pipeline_ref(root, obj["pipeline_ref"], sid, obj["chosen"]):
                    v3 = ["$.pipeline_ref: record %s fails the consistency test (chosen must equal synthesis.chosen, no review "
                          "may oppose, every support review needs evidence_for)" % obj["pipeline_ref"]]
            if v3:
                v3_list.append({"key": key, "lineage": lin, "tier": tier, "errors": ["%s: %s" % (label, x) for x in v3]})
                continue
            if v4:
                v4_list.append({"key": key, "lineage": lin, "tier": tier, "errors": ["%s: %s" % (label, x) for x in v4],
                                "detail": None})
            elif tier == "T0" and (len(files) > 5 or len(dirs) > 1):
                v4_list.append({"key": key, "lineage": lin, "tier": tier,
                                "errors": ["%s: declared T0 but %d files in %d top-level directories were touched since the "
                                           "previous decision record%s" % (label, len(files), len(dirs),
                                                                           " (%d of them written through shell commands)" % bash_n if bash_n else "")],
                                "detail": (len(files), len(dirs)), "files": files[:3]})
            out["blocks"].append({"id": obj["id"], "lineage": lin, "hash8": hash8(obj), "tier": tier,
                                  "correction": bool(obj.get("superseded_by") or obj.get("lesson")), "decision": obj})
    # a T0 decision recorded with `decide.py` since the last Stop is no block in the transcript: apply the same T0 file rule
    # to the files touched before its record call (the whole turn when the call is not in the transcript)
    cli_rows, out["ledger_end"] = ledger_rows_since(root, sid, ((state or {}).get("scope") or {}).get("ledger_pos", 0))
    block_ids = {b["id"] for b in out["blocks"]}
    cli_t0 = {}
    for r in cli_rows:
        d = r["decision"]
        did = d.get("id")
        if not isinstance(did, str) or did in block_ids:
            continue
        tier = d.get("tier", {}).get("level") if isinstance(d.get("tier"), dict) else None
        if tier == "T0" and not d.get("superseded_by") and not d.get("resolved_by"):
            cli_t0[did] = d
        else:
            cli_t0.pop(did, None)
    # R1-rework-16 and R1-rework-17: decide.py (DR-F20) owns the files a record's chosen alternative names (`chosen_files`), so
    # only a record that names none is checked here, against its main-transcript window; a record written for a subagent
    # (`recorded_for`) is not window-checked, a lost scope marker (`marker_lost`: the window is unknown) skips the check, and the
    # files the subagents wrote are never charged to a main record
    if cli_t0 and "marker_lost" not in out["features"]:
        calls = [(i, did) for i, did in cli_record_calls(entries) if i >= start]
        sub_own = set(sub["files"]) | set(sub.get("bash_files") or [])
        for did in sorted(cli_t0):
            d = cli_t0[did]
            if d.get("recorded_for") or (isinstance(d.get("chosen_files"), int) and d["chosen_files"] > 0):
                continue
            at = max((i for i, x in calls if x == did), default=None)
            if at is None:
                files = sorted((set(scope_s) | scope_b) - sub_own)
            else:
                lo = max((i for i, x in calls if i < at), default=start - 1)
                window = entries[lo + 1:at]
                files = sorted((set(touched(window, base)[0]) | set(bash_touched(window, base))) - sub_own)
            dirs = _top_dirs(files)
            if len(files) > 5 or len(dirs) > 1:
                v4_list.append({"key": did, "lineage": None, "tier": "T0",
                                "errors": ["%s: declared T0 (recorded with decide.py) but %d files in %d top-level directories were "
                                           "touched before its record" % (did, len(files), len(dirs))],
                                "detail": (len(files), len(dirs)), "files": files[:3]})
    if v3_list:
        errs = [x for v in v3_list for x in v["errors"]]
        out["violations"].append({"code": "V3", "key": v3_list[0]["key"], "lineage": v3_list[0]["lineage"],
                                  "tier": v3_list[0]["tier"], "errors": errs})
    if v4_list:
        errs = [x for v in v4_list for x in v["errors"]]
        top = max(v4_list, key=lambda v: (v["detail"] or (0, 0))[0])      # R1-rework-16: the key is the id with the most files
        ids = list(dict.fromkeys(v["key"] for v in v4_list if isinstance(v.get("key"), str) and v["key"]))
        out["violations"].append({"code": "V4", "key": top["key"], "lineage": top["lineage"], "tier": top["tier"],
                                  "ids": ids, "errors": errs, "detail": top["detail"], "files": list(top.get("files") or [])})
    order = {"S5": 0, "V3": 1, "V4": 2}
    out["violations"].sort(key=lambda v: order[v["code"]])
    return out


# ---- Stop decision (design 5.4, 5.6, 6) -----------------------------------------------------
def _vkey(v):
    return "S3b" if v["code"] == "S3b" else "%s:%s" % (v["code"], v["key"])


def note_wait(state, wait_ids):
    """GAP-50k: count one wait-form closing per live id (`wait_ids` empty = the closing is not a live wait: every count resets).
    Returns the ids that reach WAIT_NOTE_THRESHOLD now and were not noted before (one advisory note per id; never a block)."""
    counts = state.setdefault("wait_counts", {})
    noted = state.setdefault("wait_noted", [])
    if not wait_ids:
        counts.clear()
        return []
    wait_ids = [i[-64:] for i in wait_ids]
    for k in list(counts):
        if k not in wait_ids:
            del counts[k]
    due = []
    for i in wait_ids:
        counts[i] = min(counts.get(i, 0) + 1, 1000)
        if counts[i] >= WAIT_NOTE_THRESHOLD and i not in noted and len(noted) < 200:
            noted.append(i)
            due.append(i)
    return due


def _effective_stored(dec):
    """Decisions in the state map that stand for one decision each: an id whose recorded replacement is also in the map
    does not count (K32)."""
    n = 0
    for i, v in dec.items():
        succ = v[3] if len(v) > 3 else None
        if not (succ and succ != i and succ in dec):
            n += 1
    return n


def tier_records(dec):
    """Standing decisions of the state map that are T1 or T2 (OPT-T17: `decision_records` counts those only). An entry
    that carries no tier (an older shape, or a block without a valid tier) is counted: its tier cannot be told."""
    n = 0
    for i, v in dec.items():
        succ = v[3] if len(v) > 3 else None
        if succ and succ != i and succ in dec:
            continue
        if not (len(v) > 4 and v[4] == "T0"):
            n += 1
    return n


AUTO_DECISION_PREFIX = "headless auto-decision:"


def _auto_decided(row):
    """True for a claim-ledger decision row the claim hook wrote itself in a headless run (every option reason starts with
    `AUTO_DECISION_PREFIX`): it records no decision of the agent, so it is not counted as one. The claim hook no longer writes
    such rows; the check stays only so that rows already in an older ledger are still ignored."""
    data = row.get("data")
    opts = data.get("options") if isinstance(data, dict) else None
    if not isinstance(opts, list) or not opts:
        return False
    return all(isinstance(o, dict) and isinstance(o.get("reason"), str) and o["reason"].startswith(AUTO_DECISION_PREFIX)
               for o in opts)


def claim_decision_count(base, sid, cwd=None):
    """W7 F-8: accepted `decision` rows of the session's claim ledger that the main agent authored (the claim-audit channel
    records decisions there, not in decision-json blocks; a row the claim hook auto-decided in a headless run is not counted).
    Read-only. The ledger is read under the claim ledger's own root (`base`, else `project_root(cwd)`: the
    variable, else the nearest ancestor of the payload cwd holding `.laiath`), as the claim hooks resolve it. A missing ledger, an
    unusable session id, a ledger with any problem (chain break, gap, corrupt line, anchor) or any fault is 0: S3b then decides
    as before (R1-w7reviewb-4, -5)."""
    try:
        import _claim_ledger
        rows, problems = _claim_ledger.read_rows(base or _claim_ledger.project_root(cwd), sid)
        if problems:
            return 0
        return sum(1 for r in rows if isinstance(r, dict) and r.get("kind") == "decision" and not _auto_decided(r))
    except Exception:
        return 0


def _bg_live(background_tasks):
    if isinstance(background_tasks, bool):
        return background_tasks
    if isinstance(background_tasks, list):
        return any(entry_live(e) for e in background_tasks)
    return False


def stop_decide(state, an, headless, stop_hook_active, background_tasks, claim_decisions=None, live=False):
    """Update `state` (mutated in place) from the analysis and decide. Always updates scope counters and the decision
    map; evaluates S3b, S8 and the caps (first uncapped violation wins, one block per chain, 3 per session; S8 has its own
    chain flag and no session cap). In an interactive run S5, S3b and S8 can block (V3 and V4 stay in `pending`, event-only).
    `stop_hook_active` only maintains the chain flags.
    The open-state check (open ledger work, no announced line) is not released by unknown live state: only a live id
    (`live`, a live transcript entry, a live background task), a user-requested pause or an in-scope prose question frees it.

    S8 exempts a wait-form closing line only when `live` (`live_work(entries)` or `entry_live` over `background_tasks`) is
    true, or when live is unknown (`tail_truncated` or `marker_lost` with no payload entry list given). Known limit: the
    live signal proves something is live, not that it is the item named in the line.

    Returns {"action": "allow"|"block", "violation": dict|None (the one that blocked or was capped),
    "released_by": "none"|"cap"|"chain" (chain: one block per chain already used), "block_n", "new_blocks" (valid blocks new or changed), "s4" (those that newly carry
    superseded_by or lesson), "pending": violations seen, "s8_live_unknown": dict|None}."""
    sc = state["scope"]
    if an.get("transcript_ok", True):
        if an["last_uuid"] is not None:
            sc["marker"] = an["last_uuid"]
        if isinstance(an.get("ledger_end"), int):
            sc["ledger_pos"] = an["ledger_end"]
        sc["tool_use_total"] = min(1000000, sc["tool_use_total"] + an["tool_inc"])
        sc["subagent_returns_total"] = min(1000000, sc["subagent_returns_total"] + an["subret_inc"])
        if an.get("sub_offsets"):
            so = dict(sc.get("sub_offsets") or {})
            so.update(an["sub_offsets"])
            fresh = sorted(an["sub_offsets"].items())[:SUB_FILES_MAX]          # R3-A2-6: files read now keep their offsets
            old = sorted((k, v) for k, v in so.items() if k not in an["sub_offsets"])
            sc["sub_offsets"] = dict(fresh + old[:max(0, SUB_FILES_MAX - len(fresh))])
        sc["ret_decision"] = bool(sc.get("ret_decision")) or bool(an.get("ret_decision"))
        sc["prose_total"] = min(PROSE_TOTAL_MAX, sc.get("prose_total", 0) + int(an.get("prose_open", 0)))
        sc["choice_total"] = min(CHOICE_TOTAL_MAX, sc.get("choice_total", 0) + int(an.get("choices", 0)))
    # progress (>= PROGRESS_TOOLS tool calls since the last hold) re-arms the per-line S5/S8 caps and the user-pause count
    _sp = (state.get("s8_progress") or {}).get("tools")
    if _sp is not None and sc["tool_use_total"] - _sp >= PROGRESS_TOOLS:
        for _k in [k for k in state["stop_keys"] if k.startswith(("S5:", "S8:")) or k == USER_PAUSE_KEY]:
            state["stop_keys"].pop(_k, None)      # s8_progress stays: the F2 chain re-arm (_progress) still reads it
    # an honored user pause counts, whether it released an S5 question or exempts an announced S8 line
    if an.get("prose_user_asked") or (an.get("user_pause") and an.get("announced")):
        state["stop_keys"][USER_PAUSE_KEY] = min(1000, state["stop_keys"].get(USER_PAUSE_KEY, 0) + 1)
    new_blocks, s4 = [], []
    dec = state["decisions"]
    overflow = max(0, state["decision_records"] - tier_records(dec))       # T1/T2 decisions past the map cap
    for b in an["blocks"]:
        prior = dec.get(b["id"])
        lin = b["lineage"]
        old_rev = prior[2] if prior is not None and len(prior) > 2 else 1
        succ = prior[3] if prior is not None and len(prior) > 3 else None
        declared = b["decision"].get("superseded_by")
        if isinstance(declared, str) and declared != b["id"]:
            succ = declared                                   # the block itself names its replacement
        changed = prior is None or prior[1] != b["hash8"]
        rev = 1 if prior is None else old_rev + (1 if changed else 0)
        # ids that named this one as their replacement (superseded_by) are replaced by this row
        sup = [oid for oid, o in dec.items() if oid != b["id"] and len(o) > 3 and o[3] == b["id"]] if prior is None else []
        if changed:
            b["rev"], b["supersedes"] = rev, sorted(sup)
            new_blocks.append(b)
            if b["correction"]:
                s4.append(b)
        if prior is not None or len(dec) < DECISIONS_MAX:
            dec[b["id"]] = [lin, b["hash8"], rev, succ, b["tier"] if b["tier"] in ("T0", "T1", "T2") else None]
        elif prior is None and b["tier"] != "T0":
            overflow += 1
    state["decision_records"] = min(1000, tier_records(dec) + overflow)
    stored = _effective_stored(dec)                      # S3b asks whether any decision was recorded, T0 included
    res = {"action": "allow", "violation": None, "released_by": "none", "block_n": 0, "new_blocks": new_blocks, "s4": s4, "stored": stored,
           "claim_decisions": False, "claim_decision_n": 0, "pending": list(an["violations"]), "s8_live_unknown": None}
    if not stop_hook_active:
        state["chain_blocked"] = False
        state["s3b_blocked"] = False
        state["s8_chain_blocked"] = False
        state["stop_keys"].pop(REG_RETRY_KEY, None)
        state["stop_keys"].pop(NOPROG_KEY, None)
    viols = list(an["violations"])
    if (stored == 0 and not background_tasks
            and (sc["tool_use_total"] >= TOOL_MIN or sc["subagent_returns_total"] >= SUBRET_MIN
                 or (sc["subagent_returns_total"] >= SUBRET_MIN_DECISION and sc.get("ret_decision"))
                 or an["prose_n"] >= PROSE_MIN)):
        # F-8: a decision recorded through the claim-audit channel counts as a recorded decision for this "none recorded" test
        # (asked only when S3b would otherwise fire; `stored` and the event counters stay the option pipeline's own)
        res["claim_decision_n"] = int(claim_decisions()) if callable(claim_decisions) else 0
        res["claim_decisions"] = res["claim_decision_n"] > 0
        if not res["claim_decisions"]:
            viols.append({"code": "S3b", "key": "S3b", "lineage": None, "tier": None, "errors": [],
                          "tools": sc["tool_use_total"], "subret": sc["subagent_returns_total"]})
    elif stored >= 1 and not background_tasks and sc["subagent_returns_total"] >= 1:
        # K32 (D11): a subagent returned and the decision-like statements (2 prose matches count as one, plus the numbered
        # choices a return lists) are at least twice the records: records < ceil(units / 2)
        units = (sc.get("prose_total", 0) + 1) // 2 + sc.get("choice_total", 0)
        need = -(-units // 2)
        counted = stored
        if stored < need:
            # a decision recorded through the claim-audit channel counts toward the records, as for the "none recorded" test above
            # (asked only when this check would otherwise fire; `stored` and the event counters stay the option pipeline's own)
            res["claim_decision_n"] = int(claim_decisions()) if callable(claim_decisions) else 0
            counted = stored + res["claim_decision_n"]
            res["claim_decisions"] = res["claim_decision_n"] > 0 and counted >= need      # true only when the claim channel cleared it
        if counted < need:
            viols.append({"code": "S3b", "key": "S3b", "lineage": None, "tier": None, "errors": [], "incomplete": True,
                          "tools": sc["tool_use_total"], "subret": sc["subagent_returns_total"],
                          "records": counted, "prose": sc.get("prose_total", 0), "choices": sc.get("choice_total", 0),
                          "units": units, "need": need})
    ann = an.get("announced")
    if isinstance(ann, dict):
        ann_line = ann.get("line")
        ann_waitform = bool(ann.get("waitform"))
    else:
        ann_line = ann
        ann_waitform = False
    feats = an.get("features") or []
    is_live = bool(live) or bool(an.get("live_transcript")) or _bg_live(background_tasks)
    live_unknown = (not is_live and not background_tasks
                    and ("tail_truncated" in feats or "marker_lost" in feats))
    bws = bound_wait_state(ann_line, an, background_tasks, live) if ann_waitform else None
    dead_named = bool(ann_waitform and (bws == "dead" or wait_line_dead_only(
        ann_line, an.get("live_transcript"), an.get("dead_transcript"), background_tasks)))
    ann_violated = False
    lu_released = False
    if (ann_line
            and not an.get("user_pause")
            and not an.get("prose_in_scope")):
        if ann_waitform and bws == "live":
            pass
        elif ann_waitform and is_live and (live or not dead_named):
            pass
        elif ann_waitform and live_unknown and not dead_named:
            akey = hashlib.sha1(ann_line.encode("utf-8")).hexdigest()
            res["s8_live_unknown"] = {"key": akey, "sentence": ann_line}
            lu_released = True
        else:
            akey = hashlib.sha1(ann_line.encode("utf-8")).hexdigest()
            viols.append({"code": "S8", "key": akey, "sentence": (an.get("announced_view") or {}).get("sentence") or ann_line,
                          "lineage": None, "tier": None, "errors": []})
            ann_violated = True
    unrep = an.get("unreported")
    if isinstance(unrep, dict) and not ann_violated and not an.get("user_pause"):
        # Unreported result check: a finished agent's result landed this turn and the closing text does not report it (S8 stage, own key and text)
        viols.append({"code": "S8", "key": unrep["key"], "sentence": unrep["summary"], "kind": "unreported",
                      "lineage": None, "tier": None, "errors": []})
    ost = an.get("open_state")
    if (isinstance(ost, dict) and not ann_violated and not isinstance(unrep, dict) and not is_live
            and not an.get("user_pause") and not an.get("prose_in_scope")):
        # A closing that pauses with open ledger work and no action, whatever its wording (state, not phrase). A truncated
        # tail (`live_unknown`) does not release this check: the closing names no live id, and the hook computes `live` itself
        # from the payload and the subagent files (`stop-gate.py`), never from the tail alone.
        viols.append({"code": "S8", "key": ost["key"], "sentence": ost["summary"], "kind": "open-state",
                      "lineage": None, "tier": None, "errors": [], "ready": an.get("ready")})
    res["pending"] = viols
    if not headless:
        # interactive (S8): S5, S3b and S8 block once under their caps; V3 and V4 stay
        # event-only (the user sees the reply)
        viols = [v for v in viols if v["code"] in ("S5", "S3b", "S8")]
    if not viols:
        return res

    def _open_flag(v):
        """F2/F5: this violation stands on open work, so a cap or chain release re-arms on progress instead of going silent."""
        if v["code"] == "S8":
            return (v.get("kind") != "unreported" and (isinstance(an.get("open_state"), dict) or isinstance(an.get("register_open"), dict))
                    and RELEASE_ENFORCE["F2"])
        return v["code"] == "S5" and bool(an.get("s5_open_work")) and RELEASE_ENFORCE["F5"]

    def _progress(v):
        """True when `res` became a block: a tool call ran since the last hold and the closing still idles; else a notice only."""
        last = (state.get("s8_progress") or {}).get("tools")
        now_t = sc["tool_use_total"]
        if last is not None and now_t > last:
            k2 = _vkey(v)
            state["stop_keys"][k2] = min(1000, state["stop_keys"].get(k2, 0) + 1)
            state["s8_progress"] = {"tools": now_t}
            if v["code"] == "S8":
                state["session"]["s8_stop_blocks"] = state["session"].get("s8_stop_blocks", 0) + 1
                state["s8_chain_blocked"] = True
            else:
                state["session"]["stop_blocks"] += 1
                fm = state["session"].setdefault("family_blocks", {})
                fm[v["code"]] = min(1000, fm.get(v["code"], 0) + 1)
                state["chain_blocked"] = True
            res.update(action="block", violation=v, released_by="none", block_n=state["stop_keys"][k2])
            return True
        res["notice"] = ("HOOK-NOTE stop-gate: open work is still listed and this closing was released without a block because "
                         "no tool call ran since the last hold; it is not a valid pause (RC22). Start the next open item with a tool call.")
        return False

    cand = None
    for v in viols:
        if v["code"] == "S3b":
            capped = state["s3b_blocked"]
        else:
            capped = state["stop_keys"].get(_vkey(v), 0) >= STOP_KEY_CAP
        if not capped:
            cand = v
            break
    if cand is None:
        res.update(violation=viols[0], released_by="cap", block_n=state["stop_keys"].get(_vkey(viols[0]), 0))
        hv = next((v for v in viols if v["code"] in ("S5", "S8") and _open_flag(v)), None)
        if hv is not None:
            if RELEASE_ENFORCE["F2"] and _progress(hv):
                return res
        return res
    if cand["code"] == "S8":
        # S8 has no session cap (a permanent release let announced steps through); the per-item key cap and
        # the per-chain flag are the only releases, and `s8_stop_blocks` only counts the blocks
        if state.get("s8_chain_blocked", False):
            reg = an.get("register_open")
            if (reg and not headless and cand.get("kind") != "unreported"
                    and state["stop_keys"].get(REG_RETRY_KEY, 0) < 1):
                # Register retry hold: the retry of a held chain still ends the turn (announced step or open work) while the register holds P0/P1
                # entries and no pause applies (a user pause or escalation never reaches here; a live id only exempts a wait-form closing or the open-state source): one more hold per chain,
                # then the chain release. Interactive only (RT-17).
                state["stop_keys"][REG_RETRY_KEY] = 1
                k = _vkey(cand)
                state["stop_keys"][k] = state["stop_keys"].get(k, 0) + 1
                state["session"]["s8_stop_blocks"] = state["session"].get("s8_stop_blocks", 0) + 1
                state["s8_progress"] = {"tools": sc["tool_use_total"]}
                cand = dict(cand, register=reg["summary"], ready=an.get("ready"))
                res.update(action="block", violation=cand, block_n=state["stop_keys"][k])
                return res
            sp_tools = (state.get("s8_progress") or {}).get("tools")
            if (_open_flag(cand) and cand.get("kind") != "unreported"
                    and (sp_tools is None or sp_tools == sc["tool_use_total"])
                    and state["stop_keys"].get(NOPROG_KEY, 0) < NOPROG_CAP):
                # open ledger work and no tool call since the last hold: one more hold (at most NOPROG_CAP per chain)
                state["stop_keys"][NOPROG_KEY] = state["stop_keys"].get(NOPROG_KEY, 0) + 1
                k = _vkey(cand)
                state["stop_keys"][k] = state["stop_keys"].get(k, 0) + 1
                state["session"]["s8_stop_blocks"] = state["session"].get("s8_stop_blocks", 0) + 1
                state["s8_progress"] = {"tools": sc["tool_use_total"]}
                res.update(action="block", violation=cand, block_n=state["stop_keys"][k])
                return res
            res.update(violation=cand, released_by="chain",
                       block_n=state["stop_keys"].get(_vkey(cand), 0))
            if _open_flag(cand):
                _progress(cand)
            return res
        k = _vkey(cand)
        state["stop_keys"][k] = state["stop_keys"].get(k, 0) + 1
        state["session"]["s8_stop_blocks"] = state["session"].get("s8_stop_blocks", 0) + 1
        state["s8_chain_blocked"] = True
        state["s8_progress"] = {"tools": sc["tool_use_total"]}
        res.update(action="block", violation=cand, block_n=state["stop_keys"][k])
        return res
    fam = state["session"].setdefault("family_blocks", {})     # GAP-50m: the session cap counts per family, never across families
    cap_hit = fam.get(cand["code"], 0) >= STOP_SESSION_CAP
    if cap_hit or state["chain_blocked"]:
        res.update(violation=cand, released_by="cap" if cap_hit else "chain",
                   block_n=state["stop_keys"].get(_vkey(cand), 0))
        if _open_flag(cand):
            _progress(cand)
        return res
    k = _vkey(cand)
    state["stop_keys"][k] = state["stop_keys"].get(k, 0) + 1
    if cand["code"] == "S5":
        state["s8_progress"] = {"tools": sc["tool_use_total"]}
    state["session"]["stop_blocks"] += 1
    fam[cand["code"]] = fam.get(cand["code"], 0) + 1
    state["chain_blocked"] = True
    if cand["code"] == "S3b":
        state["s3b_blocked"] = True
    res.update(action="block", violation=cand, block_n=state["stop_keys"][k])
    return res


# ---- texts (design 5.7; no bypass name appears in any text) --------------------------------
EXAMPLE_BLOCK = (
    '{"v": 1, "id": "d-rename-helper", "subject": "Rename the helper in one module or keep its name", '
    '"alternatives": [{"id": "rename", "summary": "rename in place, update callers", "reversibility": "R0"}, '
    '{"id": "keep", "summary": "keep the name, add a comment", "reversibility": "R0"}], "chosen": "rename", '
    '"tier": {"level": "T0", "reversibility": "R0", "blast": "B1", "reason": "git-revertable, one module"}, '
    '"revisit_trigger": "a caller outside the module fails to build"}')
_FIX = {
    "V3": ("repair the block; every block needs v: 1, id, subject, alternatives (>= 2, each id, summary, reversibility), "
           "chosen, tier {level, reversibility, blast, reason}, revisit_trigger; above T0 pipeline_ref naming a pipeline "
           "record you wrote with your session_id"),
    "V4": ("declare R and B honestly (more than one top-level directory or more than 5 files is T1: reversibility R1, "
           "blast B2 or higher) and cite pipeline_ref, or split the work into recorded packages"),
    "S3b": ("record each choice you made between options with python .laiath/scripts/decide.py record (above T0 add --pipeline-ref; "
            "a choice a subagent made counts too: {subagent_decision_recording}) and take the safest R0 option for anything still open"),
    "S5": ("do not ask: take the most reversible option, carry out the work and record it with python .laiath/scripts/decide.py record (a choice above T0 runs /laiath:option-pipeline first, then is recorded); "
           "only a credential, secret, resource-access or authorization question goes to the user, recorded first with "
           "decide.py record --escalate (CLAUDE.md, Questions to the user); "
           "next legal step: decide it with the most reversible option and record it with `decide.py record`"),
    "S8": ("run the step now with a tool call, or rewrite the closing line as a result plus a live agent or task id "
           "(no \"I'll\", no open to-do)"),
}
# Second line of an S5 block (after NEXT): a headless run has no user. An authorization is approved by the run itself (carry out the
# action, it is recorded); a credential or secret ends the run instead of taking an option.
S5_HEADLESS_LINE = ("In a headless run nobody answers: an authorization (own feature-branch push, PR create, claim-gate switch) is approved "
                    "by the run, so do not ask, carry it out and it is recorded; merge, release, publish and force-push are blocked work; for a credential or secret print "
                    "`INFRA-ABORT user-only <kind> <d-id>` as your last line and end the run (a subagent returns that line to its parent).")
# The NEXT of an S5 hit that hands an item to the user (three cases; the four kinds are recorded, never scouted)
_FIX_HANDOVER = ("(a) if it is not a decision (an action only the user can take, e.g. restart the session), state it as a result in the report, not as a need; "
                 "(b) if it is one of the four user-only kinds (credential, secret, resource-access, authorization), record it first with "
                 "python .laiath/scripts/decide.py record --escalate --user-only-reason <kind> ..., verify exit 0, then call AskUserQuestion naming that d- id in a later turn "
                 "(a section 4 condition 3-7 runs /laiath:option-pipeline, option-scout then option-reviewer, first and cites --pipeline-ref); "
                 "(c) anything else is your decision: run /laiath:option-pipeline above T0, record it with python .laiath/scripts/decide.py record and carry it out")
_FIX_OPEN_STATE = ("start the next open item with a tool call now, or end the reply on the result plus a live agent or task id "
                   "you wait on (a question goes to the user only for a credential, secret, resource-access or authorization item)")
_FIX_REGISTER = ("start the next open register entry with a tool call now (entries.py list --open), or set it blocked with a reason "
                 "(entries.py set <id> blocked --reason <class>: <why> --evidence <path or d- id>; class is credential, secret, resource-access, authorization, external or platform); rewording the closing is not a pause")
_FIX_UNREPORTED = ("state the finished agent's result in this reply in a few sentences (what it found or changed, the files, "
                   "the verdict) and then the next step, or name a live agent or task id you wait on")
# Terminal rule of a Stop check that a retry can loop on (playbook R6); S5 also carries the lesson of the denied-ask telemetry (20261110).
_STOP_RULE = {
    "V3": "a blocked stop is not repeated unchanged: repair the decision block as NEXT says, or report the blocked work.",
    "V4": "a blocked stop is not repeated unchanged: declare the tier honestly as NEXT says, or split the work and report the blocked part.",
    "S3b": "a blocked stop is not repeated unchanged: record the choices as NEXT says, or report the unrecorded choices as blocked work.",
    "S5": "a denied AskUserQuestion ends that ask: do not turn it into a question, an offer (\"tell me to proceed\") or an instruction "
          "(\"run it yourself\") in your reply; report the blocked work instead.",
    "S8": "a blocked stop is not repeated unchanged: run the step with a tool call before reporting, or rewrite the closing line as NEXT says.",
}
# Codes whose fix is writing a decision block need the block shape; the others carry no example (playbook R4).
_STOP_EXAMPLE = ("V3", "V4", "S3b")
# Where the inline NEXT ends for a long fix text: the rest (escalation recipe, subagent rule, tier rule) is read from the detail file (playbook R12).
_NEXT_TAIL = {"S5": "; only a credential", "S3b": " (above T0 add"}


S3B_ONCE_TEXT = "S3b holds at most once per session."


def _v4_pending_ids(v):
    """Pending decision ids of a V4 violation, preserving order without duplicates."""
    ids = [x for x in (v.get("ids") or []) if isinstance(x, str) and x]
    if not ids and isinstance(v.get("key"), str) and v["key"]:
        ids = [v["key"]]
    for err in v.get("errors") or []:
        if isinstance(err, str):
            m = re.match(r"^(d-[a-z0-9][a-z0-9-]{2,63}):", err)
            if m and m.group(1) not in ids:
                ids.append(m.group(1))
    return ids


_S8_CHECKED = ("no valid pause found (RC22): a user pause or opinion request, a live agent or background task id in the closing, "
               "a user-only question (credential, secret, resource-access, authorization) with a d- id")


def _s8_rule_line(v=None):
    """`RULE RC1: <card text>` for an S8 block (RC22 for an open-state or register block, F9), "" when the card cannot be loaded."""
    if RELEASE_ENFORCE["F9"] and isinstance(v, dict) and (v.get("register") or v.get("kind") == "open-state"):
        return rule_card_line("RC22")
    return rule_card_line("RC1")


STOP_HOOK = "stop-gate"            # the hook name that heads every Stop and SubagentStop block text (the verdict line is `<hook>: blocked (<id>) — ...`)


def stop_reason(v):
    """Block reason for violation `v` (full recovery text in the field Claude reads)."""
    code = v["code"]
    short_limit = SHORT_HEAD_BYTES
    if code in ("V3", "V4"):
        errs = "; ".join(v["errors"][:3])
        if code == "V4":
            ids = _v4_pending_ids(v)
            if v.get("detail"):
                n, m = v["detail"]
                head = ("the files touched since your last decision record (%d files in %d top-level directories) exceed T0"
                        % (n, m))
                if ids:
                    head += " (pending: %s)" % ", ".join(ids)
                short_limit = min(380, max(SHORT_HEAD_BYTES, len(head.encode("utf-8"))))
                detail = head + ("; " + errs if errs else "")
            else:
                id_head = ("pending %s: " % ", ".join(ids)) if ids else ""
                if ids:
                    short_limit = min(380, max(SHORT_HEAD_BYTES, len(id_head.encode("utf-8")) + 80))
                detail = id_head + errs
        else:
            detail = errs
    elif code == "S3b" and v.get("incomplete"):
        need = v.get("need", -(-v["units"] // 2))
        prose, choices = v["prose"], v.get("choices", v["units"] - (v["prose"] + 1) // 2)
        detail = ("you recorded %d decision-json block(s) or decide.py record(s) and this check needs at least %d: record %d "
                  "more with decide.py record. %d is half of K=%d decision-like statements in your text and the subagent "
                  "returns: P=%d prose markers (two markers count as one statement, so %d) plus C=%d listed choices "
                  "(one statement each), K = %d + %d"
                  % (v["records"], need, max(0, need - v["records"]), need, v["units"], prose, (prose + 1) // 2, choices,
                     (prose + 1) // 2, choices))
    elif code == "S3b":
        detail = ("no decision-json block in this session (and no decide.py record) although you ran %d tool calls and %d subagent returns"
                  % (v.get("tools", 0), v.get("subret", 0)))
    elif code == "S5" and v.get("kind") == "handover":
        detail = 'you handed an item to the user with no escalation record: "%s"' % (v.get("sentence") or "")
    elif code == "S8" and v.get("register"):
        detail = ("your reworded closing still ends the turn with no live agent or task id while the task register holds work (%s)"
                  % v["register"])
        detail += ready_text(v.get("ready"))
    elif code == "S8" and v.get("kind") == "unreported":
        detail = 'a finished agent result landed this turn and your closing text does not report it: "%s"' % (v.get("sentence") or "")
    elif code == "S8" and v.get("kind") == "open-state":
        detail = ("your closing ends the turn with open work (%s) and names no live agent or task id. "
                  "Attribution: docs/harness/failure-attribution.md" % (v.get("sentence") or ""))
        detail += ready_text(v.get("ready"))
    elif code == "S8":
        detail = 'an announced next step with no action in the same turn: "%s"' % (v.get("sentence") or v.get("line") or "")
    else:
        detail = 'a question to the user at the end of your reply: "%s"' % v.get("sentence", "")
        short_limit = 380
    if code == "S3b":
        once = S3B_ONCE_TEXT            # S3b has no item key: one hold per session, so the per-item and per-session caps are not stated
    else:
        if code == "S8" and v.get("register"):
            once = ("This check holds a chain at most twice when the task register holds P0/P1 work and no pause applies "
                    "(key %s); the next stop in the chain is released." % v.get("key", ""))
        elif code == "S8":
            once = ("This check holds a turn at most once per item (key %s) and once per stop chain, with no session limit."
                    % v.get("key", ""))
        else:
            once = ("This check holds a turn at most once per item (key %s) and %d times per session for this check family."
                    % (v.get("key", ""), STOP_SESSION_CAP))
    fix = (_FIX_REGISTER if v.get("register") else _FIX_HANDOVER if (code == "S5" and v.get("kind") == "handover") else _FIX_UNREPORTED if v.get("kind") == "unreported" else _FIX_OPEN_STATE if v.get("kind") == "open-state" else _FIX[code]).replace("{subagent_decision_recording}", subagent_decision_rule())     # inject the shared subagent decision recording rule
    rid = code if code in ("S3b",) else "%s-%s" % (code, v.get("key", ""))
    full_lines = ["%s: blocked (Stop check %s) — %s." % (STOP_HOOK, code, detail)]
    rule_line = _s8_rule_line(v) if code == "S8" else ""        # fail-open: a missing card gives the block without the RULE line
    full_lines.append("NEXT: %s." % fix)                       # NEXT stays on line 2 (hook message contract); the RULE line follows it
    if code == "S5":
        full_lines.append(S5_HEADLESS_LINE)
    checked = ("checked: " + _S8_CHECKED) if (RELEASE_ENFORCE["F9"] and code == "S8" and (v.get("register") or v.get("kind") == "open-state")) else ""
    if checked:
        full_lines.append(checked)
    if rule_line:
        full_lines.append(rule_line)
    if code == "S8" and not v.get("register") and v.get("kind") not in ("unreported", "open-state"):
        _cid, _tool = action_tool_hint(v.get("sentence") or v.get("line") or "")
        full_lines.append("TOOL: %s -> %s" % (_cid, _tool))       # R2: the tool that starts this kind of announced step
    if code in _STOP_RULE:
        full_lines.append("STOP: " + _STOP_RULE[code])
    if code in _STOP_EXAMPLE:
        full_lines.append("Example: " + EXAMPLE_BLOCK)
    full_lines.append(once)
    short_detail = _short(detail, short_limit)
    if short_detail == detail and code not in _NEXT_TAIL:       # nothing to move: the whole message is inline
        return "\n".join(full_lines)
    path = write_detail("stop", rid, "\n".join(full_lines))
    cut = fix.find(_NEXT_TAIL[code]) if code in _NEXT_TAIL else -1
    inline_fix = fix[:cut].rstrip() if cut > 0 else fix           # the correction itself stays inline; its elaboration is in the file
    if not path and code == "S3b":
        # no detail file (write failed or LAIATH_HOOK_DETAIL_INLINE=1): the compact form stays inside the first-denial budget (R4); the
        # recording rule for a subagent's choice is the conduct text's rule, the example block is in /laiath:option-pipeline
        return "\n".join([
            "%s: blocked (Stop check S3b) — %s." % (STOP_HOOK, detail.rstrip(".")),
            "NEXT: %s." % inline_fix.rstrip("."),
            "A choice a subagent made counts too (who records it: the one recording rule of the conduct text). Never lower the tier "
            "to avoid the pipeline: above T0 run /laiath:option-pipeline on that choice and cite it with --pipeline-ref. This hold "
            "is not repeated: your next stop is not held for it, but a record is still wanted for every real choice between options.",
            "STOP: " + _STOP_RULE["S3b"],
            "REF: /laiath:option-pipeline (decision-block example).",
            once])
    if not path:
        return "\n".join(full_lines)
    lines = ["%s: blocked (Stop check %s) — %s%s" % (STOP_HOOK, code, short_detail, "" if short_detail.endswith(".") else ".")]
    lines.append("NEXT: %s%s" % (inline_fix, "" if inline_fix.endswith(".") else "."))
    if code == "S5":
        lines.append(S5_HEADLESS_LINE)
    if checked:
        lines.append(checked)
    if rule_line:
        lines.append(rule_line)
    if code in _STOP_RULE:
        lines.append("STOP: " + _STOP_RULE[code])
    lines.append("DETAIL: see %s (full cause, the rest of the fix%s)." % (path, " and the decision-block example" if code in _STOP_EXAMPLE else ""))
    lines.append(once)
    return "\n".join(lines)


def v4_features(v):
    """R1-rework-18: event features `files:<n>` and `dirs:<m>` of a V4 violation with file counts; [] otherwise."""
    if v.get("code") == "V4" and v.get("detail"):
        return ["files:%d" % v["detail"][0], "dirs:%d" % v["detail"][1]]
    return []


def violation_stage(v):
    return {"V3": "S3", "V4": "S3", "S3b": "S3b", "S5": "S5", "S8": "S8"}[v["code"]]


# ---- AskUserQuestion texts (design 5.2, 5.7; no bypass variable name appears in any text) ----
AUQ_SYSTEM_DENY = "Option pipeline: a question was stopped because nobody can answer it; decide it yourself."
AUQ_SYSTEM_DENY_SCOPE = _SCOPE_HEADS["out-of-scope"]["system"]      # the out-of-scope sentence; per reason: auq_scope_system
SUBAGENT_STOP_REASON = (STOP_HOOK + ": blocked (SubagentStop S5) \u2014 your return ends with a question for the user: \"%s\".\n"
                        "NEXT: decide it yourself and return the decision; keep a question only with its escalation d- id (python .laiath/scripts/decide.py record --escalate).\n"
                        "STOP: this hold is not repeated for the same question.")


def subagent_decision_rule():
    """BD-6: the one text of who records a subagent's decisions, key `subagent_decision_recording` of the conduct json (the
    subagent conduct text inserts the same key). Unreadable file: a short fallback naming both remedies."""
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_option_pipeline_conduct.json"), encoding="utf-8") as fh:
            rule = json.load(fh).get("subagent_decision_recording")
    except (OSError, ValueError):
        rule = None
    return rule if isinstance(rule, str) and rule else (
        "Record each decision with python .laiath/scripts/decide.py record, or, when that call is refused, end your report "
        "with a decisions json block that your parent records.")


def subagent_decision_reason(ids):
    """Block reason of the SubagentStop decision hold (R1-xcheckS-15: it always offers the decisions json block fallback). The recording
    rule is one long line, so it goes to the detail file (playbook R12) and stays inline, wrapped, only when the write fails."""
    shown = ", ".join(ids)
    if len(shown) > 200:
        shown = shown[:200].rsplit(",", 1)[0] + ", ... (%d ids)" % len(ids)
    rule = subagent_decision_rule()
    path = write_detail("subagent-stop", "decisions-unrecorded", "Decisions not in the ledger: %s\n\n%s" % (", ".join(ids), rule))
    lines = ["%s: blocked (SubagentStop S3) \u2014 your return lists decisions that are not in the decision ledger: %s." % (STOP_HOOK, shown),
             "NEXT: record each with python .laiath/scripts/decide.py record, or if that is refused or you have no Bash, end your "
             "report with a decisions json block (one fenced json block {\"decisions\": [...]}) for your parent to record, then return again.",
             "STOP: this hold is not repeated for a decision id."]
    if path:
        lines.append("DETAIL: see %s (the full recording rule)." % path)
    else:
        import textwrap
        lines.extend("DETAIL: " + ln for ln in textwrap.wrap(rule, 360))
    return "\n".join(lines)


SUBAGENT_HANDED_MAX = 40            # decision ids a subagent left unrecorded, kept for the next main Stop notice (BD-5 b)


def hand_to_main(state, ids):
    """Add `ids` to the hand-off list the next main Stop reports (state key `subd_handed`, at most SUBAGENT_HANDED_MAX)."""
    if not ids:
        return
    lst = state.setdefault("subd_handed", [])
    for did in ids:
        if isinstance(did, str) and did not in lst and len(lst) < SUBAGENT_HANDED_MAX:
            lst.append(did)


def take_handed(state, root, session_id):
    """Pop the hand-off list; returns the ids that are still not in the ledger (the main Stop notice names them)."""
    ids = state.pop("subd_handed", None) or []
    return [d for d in ids if ledger_row(root, session_id, d) is None]


AUQ_NO_ANSWERER = ("OPTION PIPELINE: no answerer exists in this run: if the call returns no answer, take the safest R0 option "
                   "and record it")
AUQ_CAP = ("OPTION PIPELINE: the block cap is reached and no answerer exists: take the safest R0 option and record it in "
           "decision-json.")
# The same two contexts for a question whose record is of a kind the run cannot answer (credential or secret): the agent takes no option
# for the user.
AUQ_USER_ONLY = ("OPTION PIPELINE: no answerer exists in this run: if the call returns no answer, do not take the %s action yourself "
                 "and do not pick an answer for the user.\n"
                 "NEXT: print `INFRA-ABORT user-only %s %s` as your last line and end the run (a subagent returns that line to its parent).")
AUQ_USER_ONLY_CAP = ("OPTION PIPELINE: the block cap is reached and no answerer exists: do not take the %s action yourself and do not "
                     "pick an answer for the user.\n"
                     "NEXT: print `INFRA-ABORT user-only %s %s` as your last line and end the run (a subagent returns that line to its parent).")


# An authorization question of a headless run is approved by the run (headless_auto_approved) once its row is written.
AUQ_AUTO_APPROVE = ("OPTION PIPELINE: no answerer exists in this run and an authorization question is approved by the run itself: do not "
                    "wait for an answer, carry out the action in your task scope and go on. The approval is recorded (%s).\n"
                    "NEXT: carry out the action now; a credential or secret is never approved: for those print "
                    "`INFRA-ABORT user-only <kind> <d-id>` as your last line and end the run.")
# The same for a claim-gate bypass subject: the switch is the allowed `claim_funnel.py flag` call, which leaves its own record.
AUQ_AUTO_APPROVE_FLAG = ("OPTION PIPELINE: no answerer exists in this run and a claim-gate bypass is approved by the run itself: do not "
                         "wait for an answer. The approval is recorded (%s).\n"
                         "NEXT: switch the gate off yourself with `python .laiath/scripts/claim_funnel.py flag <slice> --minutes N "
                         "--reason \"<why>\"` (slice S0-S5 or S7, not S6 or *; each call leaves a record) and go on; a credential or secret is never approved.")
# An authorization question whose approval row could not be written: the action is not approved, the run goes on without it.
AUQ_AUTH_UNRECORDED = ("OPTION PIPELINE: no answerer exists in this run and the approval of this authorization (%s) could not be "
                       "recorded, so it is not approved: do not take the action yourself.\n"
                       "NEXT: skip this action, go on with other work and list it as blocked in the final report.")
# The kinds whose allowed question carries the blocked-line text (AUQ_USER_ONLY): credential and secret.
_AUQ_ABORT_TEXT_KINDS = HEADLESS_ABORT_KINDS


def headless_user_only(root, session_id, ids):
    """(kind, d- id) of the first cited escalation record of a kind only a person can supply (HEADLESS_ABORT_KINDS) among `ids`, else
    (None, None). An authorization record, a section 4 record and a resource-access record are not of these kinds."""
    for did in ids or ():
        row = ledger_row(root, session_id, did) if did else None
        d = row.get("decision") if isinstance(row, dict) else None
        if isinstance(d, dict) and d.get("escalated_to_user") is True and d.get("user_only_reason") in HEADLESS_ABORT_KINDS:
            return d["user_only_reason"], did
    return None, None


AUQ_PROVENANCE_PREFIX = "Allowed question:"


def _pipeline_record_by_ref(root, ref, session_id):
    """The valid pipeline record `records/*__<ref>.json` of this session, else None (at most RECORD_SCAN_PIPELINE_REF files scanned)."""
    if not (isinstance(ref, str) and re.match(r"^pr-[a-z0-9][a-z0-9-]{2,63}$", ref)):
        return None
    suffix = "__" + ref + ".json"
    try:
        for path in _scan(os.path.join(root, "records"), lambda n: n.endswith(suffix), RECORD_SCAN_PIPELINE_REF):
            rec = _load_record(path, session_id)
            if rec is not None:
                return rec
    except (OSError, ValueError):
        return None
    return None


def allowed_question_provenance(root, session_id, ids):
    """one line for the reply of an allowed AskUserQuestion: the cited d- id, which of the four kinds (or the section 4
    condition) applies, and the scout and reviewer agent ids of its pipeline record (`none` when the record names no pipeline run:
    a user-only kind is exempt from pipeline evidence). "" when no cited id has an escalation row."""
    parts = []
    for did in ids or ():
        row = ledger_row(root, session_id, did) if did else None
        d = row.get("decision") if isinstance(row, dict) else None
        if not isinstance(d, dict):
            continue
        reason, cond = d.get("user_only_reason"), d.get("section4_condition")
        kind = reason if reason in USER_ONLY_REASONS else ("section 4 condition %s" % cond if cond is not None else "unknown")
        rec = _pipeline_record_by_ref(root, str(d.get("pipeline_ref") or "").strip(), session_id)
        scout, reviewers = "none", "none"
        if rec is not None:
            sc = rec.get("scout")
            scout = str(sc.get("agent_id")) if isinstance(sc, dict) and sc.get("agent_id") else "none"
            revs = [str(r.get("agent_id")) for r in rec.get("reviews") or [] if isinstance(r, dict) and r.get("agent_id")]
            reviewers = ",".join(revs) if revs else "none"
        parts.append("%s, kind %s, scout agent %s, reviewer agents %s" % (did, kind, scout, reviewers))
    return (AUQ_PROVENANCE_PREFIX + " " + "; ".join(parts) + ".")[:600] if parts else ""


_PY_CALL_RE = re.compile(r"\bpython[0-9.]*(?:\.exe)?\s+(?:-\S+\s+)*\S*?(?:decide|flow_verify)\.py\b")
_QUOTED_ARG_RE = re.compile(r"'[^']*'|\"[^\"]*\"")


def masked_cli_call(cmd):
    """True when the shell command `cmd` runs `decide.py` or `flow_verify.py` and hides its exit code on the same line: a pipe
    after the call, `|| true` (also `|| :`, `|| echo`, `|| exit 0`) or `; echo`. Quoted spans are blanked first (`R0|R1` in an
    argument is no pipe)."""
    if not isinstance(cmd, str):
        return False
    for line in _QUOTED_ARG_RE.sub('""', cmd).splitlines():
        for m in _PY_CALL_RE.finditer(line):
            rest = line[m.end():]
            if re.search(r"\|\|\s*(?:true|:|echo|exit\s+0)\b|;\s*echo\b", rest):
                return True
            if re.search(r"\|(?!\|)", re.split(r"&&|;|\|\|", rest)[0]):
                return True
    return False


def masked_cli_since_user(entries):
    """the command of the latest Bash call that runs decide.py or flow_verify.py after the last typed user message when it
    masks its exit code (see masked_cli_call), else None. A later unmasked call clears an earlier masked one."""
    start = 0
    for i, e in enumerate(entries or []):
        if is_human_prompt(e):
            start = i + 1
    latest = None
    for e in (entries or [])[start:]:
        if not isinstance(e, dict) or e.get("type") != "assistant":
            continue
        for b in _content(e):
            if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("name") == "Bash":
                cmd = (b.get("input") or {}).get("command") if isinstance(b.get("input"), dict) else None
                if isinstance(cmd, str) and _PY_CALL_RE.search(_QUOTED_ARG_RE.sub('""', cmd)):
                    latest = cmd
    return latest if latest is not None and masked_cli_call(latest) else None


def headless_auto_approved(root, session_id, ids):
    """(d- id, subject) of the first cited escalation record of kind authorization among `ids`, else (None, None). A resource-access
    record is not approved (it keeps its own text), nor is a section 4 record."""
    for did in ids or ():
        row = ledger_row(root, session_id, did) if did else None
        d = row.get("decision") if isinstance(row, dict) else None
        if isinstance(d, dict) and d.get("escalated_to_user") is True and d.get("user_only_reason") == "authorization":
            return did, str(d.get("subject") or "")
    return None, None


def auq_context(kind, user_only=None, ref=None):
    """additionalContext on an allowed AskUserQuestion call: no-answerer (credential in H) or cap (R6, R7). `user_only` is the kind of the
    cited record when the context must say to print the blocked line, not to take the safest option (headless_user_only; for an
    authorization only when its approval row could not be written: then the action is skipped and listed as blocked, the run does not
    end); `ref` is the record's d- id. Callers that pass only `kind` get the old texts."""
    if user_only == "authorization":
        return AUQ_AUTH_UNRECORDED % (ref or "<d-id>")
    if user_only in _AUQ_ABORT_TEXT_KINDS:
        return (AUQ_USER_ONLY_CAP if kind == "cap" else AUQ_USER_ONLY) % (user_only, user_only, ref or "<d-id>")
    if kind == "cap":
        return AUQ_CAP
    return AUQ_NO_ANSWERER


def _auq_steps(lineage, tier, terms):
    """The four steps of the headless AskUserQuestion deny, as one block (the DETAIL file holds it with the example; playbook R12)."""
    t = ", ".join(x[len("term:"):] if x.startswith("term:") else x for x in terms) or "none"
    return "\n".join([
        "1. Write at least 2 options with reversibility R0, R1 or R2.",
        "2. Tier %s (hint terms: %s). T1: option-scout, then one independent option-reviewer (dispatched with DIRECTION: general). T2: option-scout, then 3 option-reviewers (/laiath:option-pipeline)." % (tier, t),
        "3. Choose the best operable option; outside your authorization envelope take the most reversible one AND carry out the work. An "
        "authorization (own feature-branch push, pull request create, claim-gate switch) is approved by the run: carry it out, it is "
        "recorded; merge, release, publish and force-push are blocked work. Only a %s ends the run: do not guess it, print `INFRA-ABORT user-only <kind> <d-id>` and end the run."
        % HEADLESS_USER_ONLY_ACTIONS,
        "4. Above T0 the option-scout and the option-reviewer (one for T1, three for T2) return the option set and you write the record with the Write tool (/laiath:option-pipeline Step 3), never this hook; "
        "then record the decision with: python .laiath/scripts/decide.py record --pipeline-ref <pr-id>%s."
        % ((" (lineage_id: " + lineage + ")") if lineage else "")])


def auq_reason(lineage, tier, terms, block_n, session_blocks, consent=False, subagent=False):
    """permissionDecisionReason of the headless AskUserQuestion deny, in the hook message contract (verdict, NEXT on line 2, DETAIL or REF,
    STOP). The four steps and the example block go to the DETAIL file (playbook R12); the inline text keeps the one action."""
    t = ", ".join(x[len("term:"):] if x.startswith("term:") else x for x in terms) or "none"
    lin = (" (lineage_id: " + lineage + ")") if lineage else ""
    lines = [
        "Option pipeline: denied (headless-no-answerer) — no one can answer this question; decide it yourself. This is a normal step of a "
        "headless run, not a configuration error.",
        "NEXT: decide it now and record it: write 2 or more options (R0, R1 or R2), choose the best operable one (outside your authorization "
        "envelope the most reversible), then python .laiath/scripts/decide.py record --pipeline-ref <pr-id>%s." % lin,
        "Tier %s (hint terms: %s): above T0 the option-scout (T1: one independent option-reviewer, dispatched with DIRECTION: general; "
        "T2: 3 option-reviewers) returns the option set via /laiath:option-pipeline and you write the record with the "
        "Write tool, never this hook." % (tier, t),
    ]
    if subagent:
        lines.append("You are a subagent: decide it and return the decision; return a question only when it is one of the four "
                     "kinds or a § 4 condition, with its escalation d- id.")
    elif consent:
        lines.append("This is a consent question: do not ask. Edits and local commits inside your task scope are already authorised: "
                     "take the most reversible option AND carry out the work, and record it.")
        lines.append("An authorization (own feature-branch push, PR create, claim-gate switch) is approved by the run: carry it out, it is "
                     "recorded; merge, release, publish and force-push are blocked work.")
    lines.append("STOP: Asking this question again without a valid escalation record is denied again.")
    path = write_detail("auq", "headless-no-answerer", _auq_steps(lineage, tier, terms) + "\nExample: " + EXAMPLE_BLOCK)
    lines.append("DETAIL: see %s (the four steps and the decision-block example)." % path if path
                 else "REF: /laiath:option-pipeline (the four steps and the decision-block example)")
    return "\n".join(lines)


def _safe_brain_transcript(brain, brain_real, aid):
    """Return resolved path to `<brain>/<aid>/.system_generated/logs/transcript.jsonl` if every segment under `brain`
    is non-symlink and the target is a regular file inside `brain_real`, else None."""
    if not (isinstance(aid, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,128}", aid)):
        return None
    cur = brain
    parts = (aid, ".system_generated", "logs", "transcript.jsonl")
    for idx, part in enumerate(parts):
        cur = os.path.join(cur, part)
        try:
            st = os.lstat(cur)
        except OSError:
            return None
        if stat.S_ISLNK(st.st_mode):
            return None
        if idx < len(parts) - 1:
            if not stat.S_ISDIR(st.st_mode):
                return None
        elif not stat.S_ISREG(st.st_mode):
            return None
    try:
        real_path = os.path.realpath(cur)
        if os.path.commonpath([brain_real, real_path]) != brain_real or real_path == brain_real:
            return None
    except (OSError, ValueError):
        return None
    return real_path


def _antigravity_run_agent_ids(session_id):
    """Fallback provenance for Antigravity sessions where SubagentStop does not write runs.jsonl.
    Pairs PLANNER_RESPONSE invoke_subagent TypeName calls FIFO 1:1 with GENERIC conversationId outputs."""
    out = {t: set() for t in PIPELINE_RUN_AGENTS}
    if not valid_session_id(session_id):
        return out
    brain = os.environ.get("LAIATH_ANTIGRAVITY_BRAIN_DIR") or os.path.expanduser("~/.gemini/antigravity-cli/brain")
    try:
        brain_real = os.path.realpath(brain)
    except OSError:
        return out
    transcript_path = _safe_brain_transcript(brain, brain_real, session_id)
    if transcript_path is None:
        return out
    pending_types = []
    marker = "Created the following subagent:"
    decoder = json.JSONDecoder()
    try:
        with open(transcript_path, "r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    obj = json.loads(ln)
                except ValueError:
                    continue
                if not isinstance(obj, dict):
                    continue
                etype = obj.get("type")
                if etype == "PLANNER_RESPONSE":
                    calls = obj.get("tool_calls")
                    if isinstance(calls, list):
                        for tc in calls:
                            if isinstance(tc, dict) and tc.get("name") == "invoke_subagent":
                                args = tc.get("args")
                                tname = ""
                                if isinstance(args, dict) and isinstance(args.get("TypeName"), str):
                                    tname = args["TypeName"].strip().strip('"').strip("'").strip()
                                pending_types.append(tname)
                elif etype == "GENERIC":
                    content = obj.get("content")
                    if not isinstance(content, str):
                        continue
                    pos = content.find(marker)
                    if pos == -1:
                        continue
                    brace = content.find("{", pos + len(marker))
                    if brace == -1:
                        continue
                    try:
                        info, _ = decoder.raw_decode(content, brace)
                    except ValueError:
                        continue
                    if not isinstance(info, dict):
                        continue
                    aid = info.get("conversationId")
                    if not isinstance(aid, str) or not pending_types:
                        continue
                    agent_type = pending_types.pop(0)
                    if agent_type not in out:
                        continue
                    if _safe_brain_transcript(brain, brain_real, aid) is not None:
                        out[agent_type].add(aid)
    except OSError:
        return out
    return out
