# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Claim-audit schema loader and pure functions (claim-audit plan sections 3 and 6.1: severity, versions, upcasters).

`claim_schema.json` next to this file is the single source of enums, constants, the event-owner matrix and
the text blocks that `.laiath/scripts/gen_claim_text.py` writes into the agent prompts. Stdlib only.
"""
import fnmatch
import hashlib
import json
import math
import os
import re
import stat
import unicodedata

_HERE = os.path.dirname(os.path.abspath(__file__))
_CACHE = {}


_PLACEHOLDER = re.compile(r"\{const:(\w+)\}")
_GENERATED = ("deny_text", "text", "author_block_text", "block_text", "ladder_text")        # sections whose sentences state numbers: written with `{const:<name>}` placeholders


def _resolve(value, consts):
    """Replace every `{const:<name>}` of a schema sentence by the value of that entry of `constants` (a name that is not
    a constant raises KeyError at load, so a stale placeholder cannot ship)."""
    if isinstance(value, str):
        return _PLACEHOLDER.sub(lambda m: str(consts[m.group(1)]), value)
    if isinstance(value, list):
        return [_resolve(v, consts) for v in value]
    if isinstance(value, dict):
        return {k: _resolve(v, consts) for k, v in value.items()}
    return value


def schema(path=None):
    """The schema file, loaded once. The sentences of `deny_text` and `text` carry no literal copy of a constant: they
    hold `{const:<name>}` placeholders resolved here, so a changed constant changes every sentence that states it."""
    p = path or os.path.join(_HERE, "claim_schema.json")
    if p not in _CACHE:
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        for key in _GENERATED:
            data[key] = _resolve(data[key], data["constants"])
        _CACHE[p] = data
    return _CACHE[p]


def const(name):
    return schema()["constants"][name]


def _pick(values, order, two):
    """Median of ordinal values; for two values `two` is 'high' or 'low'."""
    idx = sorted(order.index(x) for x in values)
    if len(idx) % 2:
        return order[idx[len(idx) // 2]]
    lo, hi = idx[len(idx) // 2 - 1], idx[len(idx) // 2]
    return order[hi if two == "high" else lo]


def severity(findings, critical=False, irreversible_downstream=False):
    """Severity 1..3 from the non-CONFIRM findings (plan section 3).

    Per ordinal field: scope (wording < premise < core) median, higher of two; impact
    (none < doc < part < irreversible) median, higher of two; cost (S < M < L) median, lower of two.
    No findings (INSUFFICIENT-only): 2 if critical or irreversible_downstream, else 1.
    """
    s = schema()["enums"]
    if not findings:
        return 2 if (critical or irreversible_downstream) else 1
    scope = _pick([f["scope"] for f in findings], s["finding_scope"], "high")
    impact = _pick([f["impact"] for f in findings], s["finding_impact"], "high")
    cost = _pick([f["cost"] for f in findings], s["finding_cost"], "low")
    if scope == "wording":
        return 1
    if impact == "irreversible":
        return 2 if cost == "S" else 3
    if impact == "part":
        return 1 if cost == "L" else 2
    if impact == "doc":
        return 2 if cost == "S" else 1
    return 1


def is_critical(declared_critical, claim_kind, downstream_agent):
    """Criticality floor: declared critical, root-cause kind, or a critical downstream agent."""
    return bool(declared_critical or claim_kind == "root_cause"
                or downstream_agent in schema()["guarded_downstream_set"])


def as_list(v):
    """A list from an untrusted field: the list itself, else an empty one (a number, bool, string or object is not
    iterated). Every iteration over an author or ledger field that has not passed `validate_claim` goes through it (R1-T1)."""
    return v if isinstance(v, list) else []


def finite_number(v):
    """True for an int or float that is finite (not a bool, not NaN, not Infinity). Every number read from a file a hook
    or an operator wrote (a spool `ts`, a row `at`) is checked with it: `json.loads` accepts `Infinity` and `NaN` (R3-X-3), and an
    integer too large for a float (`10**400`) is no finite number either (`math.isfinite` raises `OverflowError` on it; S2 sweep)."""
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return False
    try:
        return math.isfinite(v)
    except OverflowError:
        return False


def as_dict(v):
    """The object itself, else an empty one: the sibling of `as_list` for an untrusted mapping field (R2-X-1). Every
    `dict(...)` over an author or ledger field goes through it, so a truthy non-mapping never raises."""
    return v if isinstance(v, dict) else {}


def norm_text(text):
    """Text comparison rule (plan section 5): exact after whitespace collapse and strip."""
    try:
        return " ".join(str(text or "").split())
    except ValueError:                                 # an int beyond the digit limit of `str()` is no text
        return ""


def is_placeholder(text):
    """The one placeholder test (R19-C-4): a text is a placeholder when its first character after the whitespace collapse
    and strip is `<` (the form of every template token, `<claim sentence>`). A real claim or reason that must start
    with `<` is written so that it does not (`the <name> field must ...`). `claim` and `amendment.reason` use it."""
    return norm_text(text).startswith("<")


# UD-1 (R1-ca1-6, R2-ca1r2-3, DR-F9): the words that carry no content of a claim. `_NEGATION_WORDS`: negations in English and the
# common other-language ones (`no`, `not`, `none`, `nothing`, `nil`, `null`, `zero`, `0`, `na` for `n/a` and `n a`, `nope`, `nada`, `nay`,
# `keine`, `nein`, `nichts`, `нет`, `ничего`, `ne`, `aucun`, `rien`, ...). `_FILLER_WORDS`: the word `claim` and the filler of a "no claim"
# line (`declared`, `needed`, `applicable`, `whatsoever`, `at this time`, `has been made`, `here`, `to make`, ...). A text whose every token is
# one of them (or a run of them written together, `noclaim`) has no substantive token and is bare.
_NEGATION_WORDS = frozenset((
    "no", "not", "none", "nothing", "nil", "null", "zero", "0", "na", "nor", "nope", "nada", "nay", "nah",
    "keine", "kein", "keiner", "nein", "nicht", "nichts", "нет", "ничего", "не", "ne", "pas", "aucun", "aucune", "rien"))
_FILLER_WORDS = frozenset((
    "claim", "claims", "declared", "declare", "declaring", "need", "needs", "needed", "necessary", "require", "requires", "required",
    "applicable", "apply", "applies", "make", "made", "more", "further", "additional", "any", "all", "at", "to",
    "here", "there", "this", "that", "it", "its", "is", "are", "was", "were", "be", "been", "have", "has", "had", "a", "an", "the",
    "for", "of", "in", "on", "and", "or", "so", "far", "yet", "ever", "now", "currently", "time", "whatsoever", "really", "just", "also"))
_NO_CLAIM_WORDS = _NEGATION_WORDS | _FILLER_WORDS
_NO_CLAIM_WORD_MAX = max(len(w) for w in _NO_CLAIM_WORDS)
_CONTENT_FLOOR = 3          # DR-F9: a text with a negation needs this many distinct content tokens (4 or more letters, in neither list)
_CONTENT_MIN_LETTERS = 4
_ANGLE_TOKEN = re.compile(r"<[^<>]*>")           # a template token (`<reason>`) states nothing
# letters that render blank but are no format character (category Lo or So, so a `Cf` strip keeps them): the Hangul fillers
# U+3164, U+115F, U+1160, U+FFA0 (NFKC maps U+FFA0 to U+3164) and the braille blank U+2800 (R2-ca1r2-4); they are deleted like `Cf`
_BLANK_LETTERS = frozenset("\u3164\u115f\u1160\uffa0\u2800")
_SEPARATOR_CATEGORIES = ("Zs", "Zl", "Zp")


def _no_claim_tokens(text):
    """The tokens of a claim text after the normalisation of UD-1: Unicode NFKC and case folding (`NO` and full-width `ｎｏ`), template tokens
    `<...>` dropped, every format character (category `Cf`: zero-width space and joiner, soft hyphen, bidi marks) and every blank letter
    (`_BLANK_LETTERS`) deleted, a space, line or paragraph separator (category `Zs`, `Zl`, `Zp`) a separator, a lone `n` and `a` with a dot,
    slash (also the division and fraction slash) or only a space between them read `na` (`n/a`, `n. a.`, `n a`, `n\u2215a`), the dots,
    slashes and apostrophes inside a word deleted, every other non-word character a separator."""
    s = unicodedata.normalize("NFKC", norm_text(text)).casefold()
    s = _ANGLE_TOKEN.sub(" ", s)
    s = "".join(" " if unicodedata.category(ch) in _SEPARATOR_CATEGORIES else ch for ch in s
                if unicodedata.category(ch) != "Cf" and ch not in _BLANK_LETTERS)
    s = re.sub(r"\bn\s*[/.\u2215\u2044\\]?\s*a\b", "na", s)       # `N / A`, `n. a.`, `n a`, `n\u2215a`
    s = re.sub(r"[./'\u2019\u2215\u2044]", "", s)
    return [t for t in re.split(r"[\W_]+", s) if t]


def _is_no_claim_word(tok):
    """One no-claim word, or a run of two or more of them written together (`noclaim`, `nonono...`, which a zero-width character leaves
    behind). Every token is segmented whatever its length (R2-ca1r2-4: no length exempts a run); the work is linear in the token length
    (at most `_NO_CLAIM_WORD_MAX` split points per character), and `is_bare_no_claim` bounds the whole text by the claim length cap."""
    if tok in _NO_CLAIM_WORDS:
        return True
    n = len(tok)
    ok = [True] + [False] * n                    # ok[i]: tok[:i] is a run of words of two or more characters
    for i in range(2, n + 1):
        ok[i] = any(ok[j] and tok[j:i] in _NO_CLAIM_WORDS for j in range(max(0, i - _NO_CLAIM_WORD_MAX), i - 1))
    return ok[n]


def is_bare_no_claim(text):
    """UD-1: does the claim text hold no substantive token, so that it is only a negation (`no claim`, `none`, `n/a`, `No claim declared: <reason>`,
    `no claim at all`, `no claims necessary`, `no claim - n/a`, a zero-width character inside `no claim`)? The claim is mandatory and a "no claim"
    claim is registered and audited like any other, so it must state what was checked and why no more claims are needed. The rule is
    structural, not a list of spellings: normalise the text (`_no_claim_tokens`), drop every negation and filler word, and the claim is bare when no
    substantive token remains. A sentence that says what was checked keeps substantive tokens (`No claim: the change is documentation only and
    no code path is touched`) and is accepted; its content is for the reviewers to audit.

    Content floor (DR-F9, R2-ca1r2-5): a text that holds a negation (a `_NEGATION_WORDS` token, or a run of no-claim words written together)
    is also bare when fewer than `_CONTENT_FLOOR` distinct content tokens remain (a token of `_CONTENT_MIN_LETTERS` or more letters that is
    in neither word list and is no run of them), so a negation phrase or language the lists miss (`no claim: fine`, `keine Angabe`) is refused
    by its shape. The refusal text states the floor, so a genuine author adds words. A text with no negation is not floored (`the cache is
    bounded` is an ordinary short claim). Residual risk (accepted by DR-F9): a determined author writes three plain filler words that are in
    neither list, a look-alike letter from another script is a substantive token, and a genuine short negation (`no lock is held`) is
    refused until it names one more thing. Input bound (R2-ca1r2-7): a text over the claim cap (`supplement_text_max_chars`) is not
    tokenised here (False); `validate_claim` runs the length check first and refuses it for length."""
    t = norm_text(text)
    if len(t) > const("supplement_text_max_chars"):
        return False
    toks = _no_claim_tokens(t)
    if all(_is_no_claim_word(x) for x in toks):
        return True
    if not any(x in _NEGATION_WORDS or (x not in _NO_CLAIM_WORDS and _is_no_claim_word(x)) for x in toks):
        return False
    content = {x for x in toks if sum(c.isalpha() for c in x) >= _CONTENT_MIN_LETTERS and not _is_no_claim_word(x)}
    return len(content) < _CONTENT_FLOOR


_EXT_REF = re.compile(r"^[^\s:]+:[^\s:]+$")
_COVERS_TOKEN = re.compile(r"[A-Za-z0-9_.*-]+")
_LINE_SUFFIX = re.compile(r":\d+$")
FORWARD_PREFIXES = ("target:", "future:", "planned:")      # read as the plain path after them; the path must exist (G10)


def covers_tokens(value):
    """Comma-separated WP scope tokens of `covers_wp`, or None when invalid (non-string, blank, empty token, bare `*`, or off-grammar)."""
    if not isinstance(value, str) or not value.strip():
        return None
    tokens = [t.strip() for t in value.split(",")]
    if any(not t or t == "*" or not _COVERS_TOKEN.fullmatch(t) for t in tokens):
        return None
    return tokens


_BRIEF_EVIDENCE = re.compile(r"(?:^|/)(?:wp|fix)/([^/\s]+)\.md$")


def own_brief_evidence(evidence, tokens):
    """First evidence path that is a `wp/` or `fix/` brief whose file stem a `covers_wp` token matches (the claim's own brief), else None. Total."""
    if not tokens:
        return None
    for e in as_list(evidence):
        if not isinstance(e, str) or e.strip().startswith("cmd:"):
            continue
        path = evidence_path(e)
        m = _BRIEF_EVIDENCE.search(path)
        if m and any(fnmatch.fnmatchcase(m.group(1), t) for t in tokens):
            return path
    return None


def evidence_path(item):
    """Repo path of a non-`cmd:` evidence item: `<path>` or `<path>:<digits>` (plan 5.1 evidence grammar).
    Strips forward-looking prefixes (`target:`, `future:`, `planned:`); the stripped path must exist like any other (G10)."""
    s = str(item).strip()
    for prefix in FORWARD_PREFIXES:
        if s.startswith(prefix):
            s = s[len(prefix):].strip()
            break
    return _LINE_SUFFIX.sub("", s)


def _confined(item, root=None):
    """Is the repo path of an evidence item inside the repo root? Lexical rule always (relative, no `..` segment); with
    a `root` the resolved path (symlinks followed) must also stay under the resolved root (plan 5.1)."""
    path = evidence_path(item)
    if os.path.isabs(path) or path.startswith(("/", "\\")) or ".." in re.split(r"[\\/]", path):
        return False
    if root is None:
        return True
    try:
        base = os.path.realpath(root)
        full = os.path.realpath(os.path.join(root, path))
    except (OSError, ValueError):                 # a NUL byte or an unresolvable path is outside the root, not a crash
        return False
    return full == base or full.startswith(base + os.sep)


def _missing_evidence_note(e, root, cwd, is_forward):
    parts = [f"resolved against checkout root {root}"]
    if is_forward:
        parts.append("a forward-looking path supports no claim")
    if isinstance(cwd, str) and cwd.strip():
        try:
            if os.path.realpath(cwd) != os.path.realpath(root) and os.path.exists(os.path.join(cwd, evidence_path(e))):
                parts.append(f"exists in cwd {cwd} but blind reviewers read from checkout root {root}")
        except (OSError, ValueError):
            pass
    return " (" + "; ".join(parts) + ")"


def _evidence_problems(evidence, root=None, cwd=None):
    if not isinstance(evidence, list) or not evidence:
        return ["evidence needs at least one item"]
    out = []
    for e in evidence:
        if not isinstance(e, str) or not e.strip():
            out.append("evidence item must be a non-blank string")
            continue
        e = e.strip()
        if e.startswith("cmd:"):
            if not e[4:].strip():
                out.append("evidence cmd: item is empty")
            continue
        is_forward = any(e.startswith(p) for p in FORWARD_PREFIXES)
        if not _confined(e, root):
            out.append(f"evidence path outside the repo root: {e}")
        elif root is not None and not os.path.exists(os.path.join(root, evidence_path(e))):
            # G10: a forward-looking prefix is no exemption; a path that does not exist yet supports no claim (a PASS rests on evidence that exists)
            out.append(f"evidence path missing: {e}{_missing_evidence_note(e, root, cwd, is_forward)}")
        elif root is not None:
            # a path that exists but that a reviewer seat cannot read supports no claim either
            unreadable = _unreadable_evidence_problem(e, os.path.join(root, evidence_path(e)))
            if unreadable:
                out.append(unreadable)
    return out


def _evidence_line(item):
    """The `:<digits>` line suffix of a non-`cmd:` evidence item as an int, else None."""
    m = _LINE_SUFFIX.search(str(item).strip())
    return int(m.group()[1:]) if m else None


def _unreadable_evidence_problem(e, full):
    """Problem text for an existing evidence path a seat cannot read, else None: a regular file over
    `EVIDENCE_READ_MAX_BYTES`, a path that does not open (or is not a regular file while a `:<line>` suffix names a
    line), or a `:<line>` past the end of the file. A path with no line suffix, a directory with no suffix and every
    `cmd:` item (not passed here) stay accepted. Opened non-blocking and checked with `fstat` like `_file_hash`; the
    line count stops at the cited line and at `EVIDENCE_READ_MAX_BYTES` read, so it never reads more than a seat does."""
    line = _evidence_line(e)
    fd = None
    try:
        fd = os.open(full, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOCTTY", 0))
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            if line is None:
                return None
            return (f"evidence path not readable: {e} (not a regular file, so line {line} names nothing; "
                    f"cite a regular file or drop the :{line} suffix)")
        if st.st_size > EVIDENCE_READ_MAX_BYTES:
            return (f"evidence file too large for a reviewer seat: {e} ({st.st_size} bytes, a seat reads at most "
                    f"{EVIDENCE_READ_MAX_BYTES}); cite a smaller file or a cmd: item")
        if line is None:
            return None
        seen, chars = 0, 0
        with os.fdopen(fd, "r", encoding="utf-8", errors="replace") as fh:
            fd = None                                  # fdopen owns the descriptor now
            for text in fh:
                seen += 1
                chars += len(text)
                if seen >= line or chars > EVIDENCE_READ_MAX_BYTES:
                    return None
        return f"evidence line past the end of the file: {e} (the file has {seen} lines; cite a line from 1 to {seen})"
    except (OSError, ValueError) as exc:
        return f"evidence path not readable: {e} ({exc.__class__.__name__}: {exc}); cite a readable file or a cmd: item"
    finally:
        if fd is not None:
            os.close(fd)


def _length_problems(claim):
    """The author's text must fit what the reviewers are shown (plan 5.1 `Length caps`): a claim over
    `supplement_text_max_chars`, an evidence item or amendment reason over `supplement_item_max_chars` (measured after
    the whitespace collapse that storage applies) or more than `evidence_max_items` evidence items are refused `entry`,
    so no vote and no PASS covers text or evidence the reviewers did not read."""
    out, text_cap, item_cap = [], const("supplement_text_max_chars"), const("supplement_item_max_chars")
    if isinstance(claim.get("claim"), str) and len(norm_text(claim["claim"])) > text_cap:
        out.append(f"entry: claim longer than {text_cap} characters")
    ev = claim.get("evidence")
    if isinstance(ev, list):
        if len(ev) > const("evidence_max_items"):
            out.append(f"entry: more than {const('evidence_max_items')} evidence items")
        if any(isinstance(e, str) and len(norm_text(e)) > item_cap for e in ev):
            out.append(f"entry: an evidence item is longer than {item_cap} characters")
    am = claim.get("amendment")
    if isinstance(am, dict) and isinstance(am.get("reason"), str) and len(norm_text(am["reason"])) > item_cap:
        out.append(f"entry: amendment.reason longer than {item_cap} characters")
    for field in ("label", "reason_pass_wrong", "covers_wp"):          # the other stored free-text fields (R21-B-1): the item cap
        if isinstance(claim.get(field), str) and len(norm_text(claim[field])) > item_cap:
            out.append(f"entry: {field} longer than {item_cap} characters")
    return out


def evidence_hashes(evidence, root):
    """sha256 per readable repo-path item, keyed by the path without a line suffix; unreadable, outside-the-root and
    `cmd:` items are absent (the absence is the record)."""
    out = {}
    for e in as_list(evidence):
        if isinstance(e, str) and e.strip() and not e.strip().startswith("cmd:") and _confined(e.strip(), root):
            path = evidence_path(e)
            digest = _file_hash(os.path.join(root, path))
            if digest:
                out[path] = digest
    return out


EVIDENCE_READ_MAX_BYTES = 8 * 1024 * 1024       # an evidence file over this is not hashed (absent, like an unreadable one)


def _file_hash(full):
    """sha256 of a regular file of at most `EVIDENCE_READ_MAX_BYTES`, else None. Opened non-blocking and checked with
    `fstat` after the open, so a FIFO or device never stalls the hook; read in bounded chunks, never whole (R1-B-3)."""
    fd = None
    try:
        fd = os.open(full, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOCTTY", 0))
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > EVIDENCE_READ_MAX_BYTES:
            return None
        h, total = hashlib.sha256(), 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                return h.hexdigest()
            total += len(chunk)
            if total > EVIDENCE_READ_MAX_BYTES:       # grew while reading
                return None
            h.update(chunk)
    except (OSError, ValueError):
        return None
    finally:
        if fd is not None:
            os.close(fd)


def problem_kind(problem):
    """Deny kind of a validator problem: the text before `:` when it is a `reg_denied_kinds` member, else `entry`.
    A field-level fault (a missing, unknown, invalid or conflicting field of the entry) is always `entry`: the kinds
    `supersedes` and `addresses` describe the TARGET (not a PASS; no such finding id), never the shape of a field."""
    head = problem.split(":", 1)[0].strip()
    return head if head in schema()["reg_denied_kinds"] else "entry"


def target_of(v):
    """The one reading of a `supersedes` or `ext_ref` target (R18-B-3): a string is stripped, anything else is returned
    as it is. The entry guard, the in-batch repeat check and `entry_to_data` all read targets through it, so the value
    that is checked is the value that is stored and looked up (a padded ` c1 ` is `c1`, never `supersedes_unknown`)."""
    return v.strip() if isinstance(v, str) else v


def validate_claim(claim, root=None, session=None, used_ext_refs=(), cwd=None):
    """Entry-guard shape check (S1 enforces it). Returns a list of problems, empty when valid; `problem_kind` maps
    each to its `reg_denied` kind.

    `root` (repo root) turns on the existing-path check of non-`cmd:` evidence items; `session` (this ledger's
    session id) turns on the `ext_ref` rule that it must name an EARLIER session; `used_ext_refs` (the `ext_ref`
    values this ledger already declared, `Fold.ext_seen`) turns on the one-successor-per-target rule: a second
    declaration naming a used `ext_ref` is refused (kind `ext_ref`), never declared without inheritance."""
    s = schema()
    problems = []
    if not isinstance(claim, dict):
        return ["entry must be an object"]
    known = set(s["claim_fields"]["required"]) | set(s["claim_fields"]["optional"])
    for k in claim:
        if k not in known:
            problems.append(f"unknown field {k}")
    # an entry that names an existing claim by `claim_id` needs no label (R19-A-1): the label is the author-local handle,
    # which main does not know; with neither one the entry names nothing (`label`), and a given label must match (ledger)
    absent = [k for k in s["claim_fields"]["required"] if k not in claim and not (k == "label" and "claim_id" in claim)]
    for k in absent:                                  # an absent label is `label`, like a blank one (one fault, one kind)
        problems.append("label: missing" if k == "label" else f"missing {k}")
    if absent:
        return problems
    text = claim["claim"]
    length = _length_problems(claim)                  # R2-ca1r2-7: the length caps first, so an over-cap claim is never tokenised by UD-1
    over_cap = isinstance(text, str) and len(norm_text(text)) > const("supplement_text_max_chars")
    if not isinstance(text, str) or not norm_text(text) or is_placeholder(text):
        problems.append("claim empty or placeholder")
    elif not over_cap and is_bare_no_claim(text):
        # UD-1: a claim is mandatory and "no claim" is itself a claim; a bare negation states nothing that a reviewer can audit
        problems.append("claim empty or placeholder: a no-claim claim must state what was checked and why no more claims are needed "
                        f"(a text with a negation needs at least {_CONTENT_FLOOR} distinct words of {_CONTENT_MIN_LETTERS} or more letters "
                        "besides negation and filler words)")
    if "label" in claim and (not isinstance(claim["label"], str) or not claim["label"].strip()):
        problems.append("label: empty")                       # a label with a newline is stored collapsed to one line
    elif isinstance(claim.get("label"), str) and re.fullmatch(r"c\d+", claim["label"].strip(), re.I):
        problems.append("label_is_claim_id: label looks like a claim id")   # FA1: `c3` reads as the id of claim 3
    if claim["claim_kind"] not in s["enums"]["claim_kind"]:
        problems.append(f"claim_kind must be one of: {', '.join(s['enums']['claim_kind'])}")
    if claim["criticality"] not in s["enums"]["criticality"]:
        problems.append(f"criticality must be one of: {', '.join(s['enums']['criticality'])}")
    if not isinstance(claim["irreversible_downstream"], bool):
        problems.append("irreversible_downstream must be boolean")
    if claim["downstream_agent"] != "none" and claim["downstream_agent"] not in s["downstream_known"]:
        problems.append("downstream_agent unknown: use `none` when the claim has no downstream agent, else one of the known agent types")
    problems += _evidence_problems(claim["evidence"], root, cwd=cwd)
    problems += length
    if "covers_wp" in claim:
        if claim["downstream_agent"] != "implement":
            problems.append("entry: covers_wp is only allowed when downstream_agent is implement")
        if covers_tokens(claim["covers_wp"]) is None:
            problems.append("entry: covers_wp must be a non-blank comma-separated list of WP tokens without bare *")
        else:
            own = own_brief_evidence(claim.get("evidence"), covers_tokens(claim["covers_wp"]))
            if own:
                problems.append(
                    f"entry: covers_wp claim lists its own WP brief {own} as evidence; citing the claim in that brief's ## Claims edits the brief, "
                    "so the evidence hash drifts and the PASS never stands. Fix: name a file other than the brief as evidence (the file the claim is about).")
    if "dispatches" in claim:                         # hook-written key (the dispatch gate and the hand-back ledger), never author input
        dv = claim["dispatches"]
        try:
            ok_d = isinstance(dv, str) and isinstance(json.loads(dv), list)
        except (ValueError, RecursionError):
            ok_d = False
        if "claim_id" not in claim or not ok_d:
            problems.append("entry: dispatches is written by the claim hooks only; remove the key from the claim file")
    if "claim_id" in claim and (not isinstance(claim["claim_id"], str) or not claim["claim_id"].strip()):
        problems.append("label: claim_id empty")            # a missing or blank claim_id is `label` like a blank label
    sup, ext = target_of(claim.get("supersedes")), target_of(claim.get("ext_ref"))   # padded targets: stripped once (R18-B-3)
    if "claim_id" in claim and (("supersedes" in claim) or ("ext_ref" in claim)):
        problems.append("entry: claim_id and supersedes or ext_ref are exclusive")   # a declaration mints a claim, an id names one
    if "supersedes" in claim and not (isinstance(sup, str) and sup.strip()):
        problems.append("entry: supersedes must be a non-blank string")
    if sup and ext:
        problems.append("entry: supersedes and ext_ref are exclusive")
    rpw = claim.get("reason_pass_wrong")
    if "reason_pass_wrong" in claim and not (isinstance(rpw, str) and rpw.strip()):     # present: a non-blank string, never
        problems.append("entry: reason_pass_wrong must be a non-blank string")          # stringified (5, [x], True are refused)
    elif (sup or ext) and "reason_pass_wrong" not in claim:
        problems.append("entry: reason_pass_wrong required with supersedes or ext_ref")
    if "reason_pass_wrong" in claim and not (sup or ext):
        problems.append("entry: reason_pass_wrong without supersedes or ext_ref")
    if "ext_ref" in claim and not (isinstance(ext, str) and ext.strip()):          # present, so never skipped as falsy
        problems.append("entry: ext_ref must be a non-blank string")                 # a field fault: kind entry, like supersedes
    elif isinstance(ext, str) and not _EXT_REF.match(ext):
        problems.append("ext_ref: format <session>:<claim id>")
    elif ext and session is not None and ext.split(":", 1)[0] == str(session):
        problems.append("ext_ref: names the current session, use supersedes")
    elif ext and ext in set(used_ext_refs or ()):
        problems.append("ext_ref: the target already has a successor in this session")
    if "amendment" in claim and not isinstance(claim["amendment"], dict):
        problems.append("amendment must be an object")
    elif isinstance(claim.get("amendment"), dict):
        am = claim["amendment"]
        for k in am:
            if k not in ("reason", "addresses"):
                problems.append(f"unknown field amendment.{k}")
        if "addresses" in am and not (isinstance(am["addresses"], list)
                                      and all(isinstance(a, str) and a.strip() for a in am["addresses"])):
            problems.append("entry: addresses must be a list of finding ids")
    return problems


DETAIL_MAX_CHARS = 200          # bound of the deny detail line (one line, whatever the problem text holds)


def refusal_kind(problems):
    """The one `reg_denied` kind of a refused call whose guard returned several problems (possibly of several kinds): the
    kind that comes first in the schema list `reg_denied_kinds` (a fault of the entry itself before the batch, the ids and
    the target), so one call always gets one kind. None for no problem."""
    order = schema()["reg_denied_kinds"]
    kinds = [problem_kind(p) for p in problems or []]
    return min(kinds, key=order.index) if kinds else None


def deny_detail(problems, cap=None):
    """The one detail line of a deny message (plan 5.1 and 5.2): which field or id is wrong, from the guard's problem list
    (or the ids a caller names). It states the problems of the winning kind (`refusal_kind`), their text without a leading `entry: `
    (the other heads name the field or the target: `label: empty`, `ext_ref: ...`), joined by `; `, whitespace collapsed to one line (a path or
    id inside a problem cannot add a line) and clipped to `cap` characters (default DETAIL_MAX_CHARS) with `...`.
    Returns "" for no problem."""
    cap = DETAIL_MAX_CHARS if cap is None else cap
    kind = refusal_kind(problems)
    if kind is None:
        return ""
    parts = []
    for p in problems:
        if problem_kind(p) != kind:
            continue
        head, sep, rest = p.partition(":")
        parts.append(norm_text(rest if sep and head.strip() == "entry" else p))       # `entry:` is noise, `label: empty` is not
    text = "; ".join(x for x in parts if x)
    return text if len(text) <= cap else text[:max(0, cap - 3)].rstrip() + "..."


def ext_target_problems(dossier):
    """Guard problems of an `ext_ref` target read from the target session's dossier (the S1 hook reads it; the guard of
    `validate_claim` sees the string only): the target must be a PASS that no `supersedes` of its own session replaced
    (`pass_superseded_by`). A target of another session that a third session replaced is not visible here (residual W19)."""
    if not isinstance(dossier, dict) or dossier.get("state") != "PASS":
        return ["ext_ref: the target is not a PASS"]
    if dossier.get("pass_superseded_by"):
        return ["ext_ref: the target already has a successor"]
    return []


def launch_deny_lines():
    """One line per launch deny kind for the dispatcher agent file (generated block `launch-denies`, R20-C-1): the kind and
    the fix sentence of `deny_text`, the single source (the same sentence the hook sends in the deny)."""
    sch = schema()
    return [f"`{k}`: {sch['deny_text'][k][1]}" for k in sch["launch_denied_kinds"]]


def launcher_of(payload):
    """`(launcher, what)` of a reviewer launch call (plan section 2 step 4): the caller's `agent_type` when it is a
    non-blank string; `main` for a caller with no `agent_id` (main has none); `unknown` with `what = "agent_type"` for a
    subagent whose `agent_type` is absent, blank or not a string (the field is unprobed: the hook records
    `hook_gap(field_unreadable, what=agent_type)`, see `_claim_ledger.unreadable`, and the launch is no vote). `what` is
    None otherwise."""
    p = payload if isinstance(payload, dict) else {}
    at = p.get("agent_type")
    if isinstance(at, str) and at.strip():
        return at.strip(), None
    if not p.get("agent_id"):
        return "main", None
    return "unknown", "agent_type"


def model_of(payload):
    """The `model` a reviewer launch call asked for (`tool_input.model`), or None when absent: the ledger row says
    which seat model the vote came from (CLM-G12)."""
    ti = (payload or {}).get("tool_input") if isinstance(payload, dict) else None
    m = ti.get("model") if isinstance(ti, dict) else None
    return m.strip() if isinstance(m, str) and m.strip() else None


_FENCE = re.compile(r"^```json[ \t]*\r?\n(.*?)\r?\n[ \t]*```", re.S | re.M)


def container_text(payload):
    """The text that holds the entry container of a registration call, and what was unreadable: `(text, None)` when
    readable, `(None, "skill_args")` when a Skill call's `args` is absent or not a string (the Skill `args` field is
    unprobed: the call is then allowed and recorded `hook_gap(field_unreadable, what=skill_args)`, never a counted
    `reg_denied(entry)`), and for an Agent or Task call the `prompt` (a missing prompt is `""`: no array, `entry`)."""
    ti = payload.get("tool_input") if isinstance(payload, dict) else None
    ti = ti if isinstance(ti, dict) else {}
    if isinstance(payload, dict) and payload.get("tool_name") == "Skill":
        a = ti.get("args")
        return (a, None) if isinstance(a, str) else (None, "skill_args")
    p = ti.get("prompt")
    return (p if isinstance(p, str) else ""), None


_YAML_LINE = re.compile(r"^CLAIMS-YAML:[ \t]*(.*?)[ \t]*$", re.M)
YAML_TASKS_DIR = ".laiath/tasks"
YAML_MAX_BYTES = 1024 * 1024                          # the size cap of the register gate (`claim-author-register-gate.py`)


def _yaml_path_text(spec, root):
    """`(text, why)` of the file a `CLAIMS-YAML:` spec names: repo-relative, under `.laiath/tasks/`, no `..` segment, resolved
    (symlinks followed) inside the resolved tasks directory, a regular file of at most `YAML_MAX_BYTES`. `why` is the problem."""
    if root is None:
        return None, "the gate has no repo root to read the path from"
    shown = os.path.realpath(root)               # the root the gate resolves against (the main repo root): a worktree caller passes a path under it
    if not spec or os.path.isabs(spec) or "\\" in spec or ".." in spec.split("/") or not spec.startswith(YAML_TASKS_DIR + "/"):
        return None, f"path must be repo-relative under {shown}/{YAML_TASKS_DIR}/ without `..`: {spec}"
    try:
        base = os.path.realpath(os.path.join(root, YAML_TASKS_DIR))
        full = os.path.realpath(os.path.join(root, spec))
        if not full.startswith(base + os.sep):
            return None, f"path resolves outside {shown}/{YAML_TASKS_DIR}/: {spec}"
        if not stat.S_ISREG(os.stat(full).st_mode):
            return None, f"not a regular file: {spec}"
        with open(full, "rb") as f:
            raw = f.read(YAML_MAX_BYTES + 1)
        if len(raw) > YAML_MAX_BYTES:
            return None, f"file is over {YAML_MAX_BYTES} bytes: {spec}"
        return raw.decode("utf-8"), None
    except (OSError, ValueError, UnicodeError):
        return None, f"not readable under repo root {shown}: {spec}"


def _yaml_path_entries(text, root, why):
    """The path form of the entry container: one line `CLAIMS-YAML: <path>[#<label>,<label>...]` (no JSON array and no fenced json
    block holds the prompt). The claims of the file are the entries (`_claim_register.yaml_entries`), the named labels or all of
    them. Returns `(entries, None)` or `(None, kind)` and appends the problem as `<kind>: <detail>` to `why`."""
    lines = _YAML_LINE.findall(text)
    if not lines:
        return None, "entry"
    if len(lines) > 1:
        why.append("entry: more than one CLAIMS-YAML line")
        return None, "entry"
    spec, _, sel = lines[0].partition("#")
    body, problem = _yaml_path_text(spec.strip(), root)
    if problem:
        why.append("entry: " + problem)
        return None, "entry"
    import _claim_register as R                         # imports this module: a call-time import
    entries, problems = R.yaml_entries(body)
    if problems:
        why.append("entry: " + "; ".join(problems))
        return None, "entry"
    def _entry_keys(e):
        keys = set()
        if isinstance(e.get("label"), str) and norm_text(e.get("label")):
            keys.add(norm_text(e.get("label")))
        if isinstance(e.get("claim_id"), str) and norm_text(e.get("claim_id")):
            keys.add(norm_text(e.get("claim_id")))
        return keys

    names = [norm_text(x) for x in sel.split(",") if x.strip()]
    if names:
        known = set()
        for e in entries:
            known |= _entry_keys(e)
        missing = [n for n in names if n not in known]
        if missing:
            why.append("entry: no claim with the label or claim_id " + ", ".join(missing) + " in " + spec.strip())
            return None, "entry"
        name_set = set(names)
        entries = [e for e in entries if _entry_keys(e) & name_set]
    cap = const("batch_cap")
    if not entries or len(entries) > cap:
        why.append(f"batch: {len(entries)} claims selected from {spec.strip()}; name at most {cap} labels after `#`")
        return None, "batch"
    return entries, None


def parse_entries(text, root=None, why=None):
    """Entry container of an Agent prompt or Skill args (plan 5.1), one rule: the whole text, when it parses as JSON, is
    the array; otherwise the FIRST fenced json block is (an opening line ```json, the closing fence at the start of a
    line, so a fence inside a JSON string cannot end it; text around the block is ignored); otherwise, with a `root`, the
    path form `CLAIMS-YAML: <path>[#<labels>]` (`_yaml_path_entries`). Returns (entries, None) or
    (None, kind) with kind `entry` (no array, bad JSON, non-object items, a path form that cannot be read) or `batch` (empty, or more than `batch_cap`
    items); the list `why`, when given, receives the problem of a refused path form as `<kind>: <detail>`. Any exception of the JSON parse
    (a RecursionError of a text nested deeper than the limit included) is `entry`:
    the parser is total, so the gate never crashes on an author text (R20-A-1)."""
    t = (text or "").strip()
    try:
        arr = json.loads(t)
    except Exception:                                  # ValueError, or RecursionError of a deeply nested text (R20-A-1)
        m = _FENCE.search(t)
        if not m:
            return _yaml_path_entries(t, root, why if why is not None else [])
        try:
            arr = json.loads(m.group(1).strip())
        except Exception:
            return None, "entry"
    if not isinstance(arr, list) or not all(isinstance(x, dict) for x in arr):
        return None, "entry"
    if not arr or len(arr) > const("batch_cap"):
        return None, "batch"
    return arr, None


def batch_kind(entries):
    """`claims` (full entries), `ids` (objects holding only `claim_id`, the second dispatch) or `mixed` (refused)."""
    ids = [set(e) == {"claim_id"} for e in entries]
    return "ids" if all(ids) else "claims" if not any(ids) else "mixed"


def is_guarded(downstream_agent):
    """Guarded downstream types need a listed current PASS (S7 positive gate)."""
    return downstream_agent in schema()["guarded_downstream_set"]


def holds_dispatch(typ):
    """True when an open blocking claim aimed at `typ` holds a dispatch of `typ` (`hold_types` or synthetic test types)."""
    if not isinstance(typ, str) or not typ or typ == "none":
        return False
    s = schema()
    return typ in s["hold_types"] or typ not in s["downstream_known"]


def current_from_dossier(d):
    """The `current` of classify_redeclaration / validate_amendment from a claim dossier: the DECLARED values (what the
    author last submitted, flags raise-only), never the derived `critical` or inherited downstream."""
    cur, dec = d["revisions"][-1], d["declared"]
    out = {"text": cur["text"], "evidence": list(cur["evidence"]), "reason": cur.get("reason") or "",
           "claim_kind": dec["claim_kind"], "criticality": "critical" if dec["critical"] else "routine",
           "irreversible_downstream": bool(dec["irrev"]), "downstream_agent": dec["downstream"] or "none",
           "opened_ever": bool(d.get("opened_ever"))}
    if "covers_wp" in dec:
        out["covers_wp"] = dec["covers_wp"]
    return out


def finding_ids(d):
    """Finding ids of the current entry of a dossier (the ids `amendment.addresses` may name)."""
    return {f["id"] for f in d["revisions"][-1].get("findings") or [] if f.get("id")}


def _amendment(entry):
    """The `amendment` block of an entry when it is an object, else an empty one."""
    am = entry.get("amendment")
    return am if isinstance(am, dict) else {}


def validate_addresses(entry, d):
    """`amendment.addresses` must name finding ids of the revision being amended (the dossier's current entry)."""
    known = finding_ids(d)
    return [f"addresses: unknown finding id {a}" for a in as_list(_amendment(entry).get("addresses"))
            if a not in known]


def _covers_differs(entry, current):
    """True when `entry` carries `covers_wp` and it differs from (or is added to) `current`."""
    if "covers_wp" not in entry:
        return False
    if "covers_wp" not in current:
        return True
    ev, cv = entry.get("covers_wp"), current.get("covers_wp")
    if not isinstance(ev, str) or not isinstance(cv, str):
        return ev != cv
    return norm_text(ev) != norm_text(cv)


def _differences(entry, current):
    """Fields of a re-declaration that differ from the claim's current entry (`current` keys: text, evidence,
    claim_kind, criticality, irreversible_downstream, downstream_agent, optional covers_wp)."""
    out = []
    if norm_text(entry.get("claim")) != norm_text(current.get("text")):
        out.append("claim")
    if [norm_text(x) for x in as_list(entry.get("evidence"))] != [norm_text(x) for x in as_list(current.get("evidence"))]:
        out.append("evidence")
    for k in ("claim_kind", "criticality", "irreversible_downstream", "downstream_agent"):
        if entry.get(k) != current.get(k):
            out.append(k)
    if _covers_differs(entry, current):
        out.append("covers_wp")
    return out


def _material_tokens(text):
    """Normalized word tokens for materiality Jaccard: lowercase, punctuation stripped, whitespace collapsed."""
    return set(re.findall(r"\w+", norm_text(text).casefold()))


def _material_fields(obj):
    if isinstance(obj, dict):
        text = obj["claim"] if "claim" in obj else obj.get("text")
        ev = obj.get("evidence")
        has_eh = "evidence_hash" in obj
        eh = obj.get("evidence_hash") if has_eh else None
        kind = obj.get("claim_kind")
    else:
        text = getattr(obj, "text", None)
        ev = getattr(obj, "evidence", None)
        has_eh = hasattr(obj, "evidence_hash")
        eh = getattr(obj, "evidence_hash", None) if has_eh else None
        kind = getattr(obj, "claim_kind", None)
    return text, ev, has_eh, eh, kind


def is_material(prev, new):
    """True iff `new` makes a material change relative to `prev` (plan §3.14): token Jaccard of normalized texts < 0.9,
    or the evidence set or any `evidence_hash` differs, or `claim_kind` differs. Order, whitespace and `label` never count."""
    p_text, p_ev, p_has_eh, p_eh, p_kind = _material_fields(prev)
    n_text, n_ev, n_has_eh, n_eh, n_kind = _material_fields(new)
    diffs = _differences({"claim": n_text, "evidence": n_ev, "claim_kind": n_kind},
                         {"text": p_text, "evidence": p_ev, "claim_kind": p_kind})
    if "claim_kind" in diffs:
        return True
    if "claim" in diffs:
        ta, tb = _material_tokens(p_text), _material_tokens(n_text)
        if (ta or tb) and (len(ta & tb) / len(ta | tb)) < 0.9:
            return True
    if "evidence" in diffs:
        if {norm_text(x) for x in as_list(p_ev)} != {norm_text(x) for x in as_list(n_ev)}:
            return True
    if p_has_eh and n_has_eh and as_dict(p_eh) != as_dict(n_eh):
        return True
    return False


def _is_judged(obj):
    """True iff a verdict (other than the T2 `NOSEAT` fill) was ever recorded for `obj`."""
    if isinstance(obj, dict):
        if "judged" in obj:
            return bool(obj["judged"])
        if isinstance(obj.get("seats"), dict):
            return any(v != "NOSEAT" for v in obj["seats"].values())
        if isinstance(obj.get("history"), list):
            for h in obj["history"]:
                if isinstance(h, dict) and any(v != "NOSEAT" for v in as_list(h.get("verdicts"))):
                    return True
        return obj.get("state") in ("PASS", "REFUTED")
    if getattr(obj, "judged", False):
        return True
    seats = getattr(obj, "seats", None)
    if isinstance(seats, dict) and any(v != "NOSEAT" for v in seats.values()):
        return True
    for h in getattr(obj, "history", None) or ():
        if isinstance(h, dict) and any(v != "NOSEAT" for v in as_list(h.get("verdicts"))):
            return True
    return False


def _norm_ds(v):
    s = norm_text(v) if v is not None else ""
    return "" if s in ("", "none") else s


def _is_no_claim_exempt(entry):
    """D-11: empty-evidence 'no claim' declarations are exempt from materiality checks."""
    if not isinstance(entry, dict):
        return False
    ev = [x for x in as_list(entry.get("evidence")) if isinstance(x, str) and x.strip()]
    if ev:
        return False
    text = norm_text(entry.get("claim"))
    if not text:
        return False
    toks = _no_claim_tokens(text)
    if is_bare_no_claim(text):
        return True
    return any(w in _NEGATION_WORDS for w in toks) and ("claim" in toks or "claims" in toks)


_CLOSED_STATES = ("PASS", "REFUTED", "DEFERRED", "CORRECTED")


def classify_redeclaration(entry, current=None, peers=None, *, task=None, owner=None, downstream=None, judged=None):
    """Amendment trigger (identical content vs explicit amendment): 'same' (identical content on an open claim: the hook returns
    the id, whether or not the entry carries an `amendment` block), 'not_material' (non-material copy of a judged claim
    of the same task, owner and downstream, closed included; empty-evidence 'no claim' declarations exempt), 'amend'
    (differs and carries a valid amendment block), 'amend_no_reason' (differs without one), or 'new' (when checking a
    new entry against `peers` with no `current`)."""
    exempt = _is_no_claim_exempt(entry)
    if current is not None:
        cur_judged = bool(judged) if judged is not None else _is_judged(current)
        if not _differences(entry, current):
            if current.get("state") in _CLOSED_STATES and cur_judged and not exempt and not is_material(current, entry):
                return "not_material"
            return "same"
        if cur_judged and not exempt and not is_material(current, entry):
            return "not_material"
    if peers is not None and not exempt:
        e_task = task if task is not None else entry.get("task")
        e_task = "" if e_task is None else str(e_task)
        e_owner = owner if owner is not None else entry.get("owner")
        e_ds = _norm_ds(downstream if downstream is not None else entry.get("downstream_agent"))
        e_cid = entry.get("claim_id")
        for p in peers:
            if not _is_judged(p):
                continue
            p_cid = p.get("claim_id") if isinstance(p, dict) else getattr(p, "claim_id", None)
            if current is not None and e_cid and p_cid == e_cid:
                continue
            p_task = p.get("task") if isinstance(p, dict) else getattr(p, "task", None)
            if ("" if p_task is None else str(p_task)) != e_task:
                continue
            p_owner = p.get("owner") if isinstance(p, dict) else getattr(p, "owner", None)
            if e_owner is not None and p_owner != e_owner:
                continue
            p_ds = _norm_ds(p.get("downstream_agent") if isinstance(p, dict) else getattr(p, "downstream", None))
            if p_ds != e_ds:
                continue
            if not is_material(p, entry):
                return "not_material"
    if current is None:
        return "new"
    return "amend" if not validate_amendment(entry, current, _only_reason=True) else "amend_no_reason"


def validate_amendment(entry, current, _only_reason=False):
    """Entry-guard check of an amendment (S1), called for an entry that DIFFERS from the current entry (an identical one
    is `same`, never an amendment). `entry` has an `amendment` {reason} and the full claim fields; `current` is
    `current_from_dossier` (text, evidence, reason, claim_kind, criticality, irreversible_downstream, downstream_agent,
    opened_ever). Empty list when valid; `problem_kind` maps each problem to its deny kind."""
    problems = []
    reason = _amendment(entry).get("reason")
    if not isinstance(reason, str) or not reason.strip() or is_placeholder(reason):
        problems.append("amend_no_reason: amendment.reason empty or placeholder")
    elif norm_text(reason) == norm_text(current.get("reason")):
        problems.append("amend_no_reason: amendment.reason unchanged")
    if _only_reason:
        return problems
    if current.get("criticality") == "critical" and entry.get("criticality") == "routine":
        problems.append("floor_lowered: criticality")
    if current.get("irreversible_downstream") and entry.get("irreversible_downstream") is False:
        problems.append("floor_lowered: irreversible_downstream")
    if _covers_differs(entry, current):
        problems.append("fixed_attribute: covers_wp fixed at registration")
    if current.get("opened_ever"):
        for k in ("claim_kind", "downstream_agent"):
            if entry.get(k) != current.get(k):
                problems.append(f"fixed_attribute: {k} fixed after the first round")
    return problems


def _resolved(resolve, e):
    """The claim id `resolve` gives for an entry, or None (no resolver, no claim, or a resolver fault)."""
    try:
        v = resolve(e) if resolve else None
    except Exception:
        return None
    return v if isinstance(v, str) else None


def batch_problems(entries, resolve=None):
    """Within-batch rules of the registration guard (plan step 2; a batch is validated as a whole, so one problem refuses
    every entry and nothing is written). Entry i is refused `label` when an earlier entry has the same label or the same
    `claim_id` (an id batch included: a repeated id is `label`), `duplicate` when, under another label, it has the same
    normalized claim text and evidence as an earlier entry (the same test the ledger-side `duplicate` applies to
    non-closed claims, successors included), `ext_ref` when an earlier entry names the same `ext_ref` and `supersedes`
    when an earlier entry names the same `supersedes` target (one successor per PASS: the second entry would be declared
    without the inheritance of the first, so it is refused here, as `register_batch` of the model refuses it).
    `resolve(entry)` (optional) returns the claim id an entry names, by `claim_id` or by its label against the ledger; two
    entries that name one claim (a label entry and an id entry, R1-T3) are refused `label` like a repeated label, so one
    call never amends a claim twice. The duplicate key also holds `downstream_agent` (R1-rework-3)."""
    problems, labels, ids, content, targets = [], {}, {}, {}, {"ext_ref": {}, "supersedes": {}}
    named = {}
    for i, e in enumerate(entries, 1):
        if not isinstance(e, dict):
            continue
        label, cid = norm_text(e.get("label")), e.get("claim_id")       # the stored form: `a  b` and `a b` are one label
        ident = _resolved(resolve, e)
        if ident is not None and ident in named:
            problems.append(f"label: entry {i} names the same claim ({ident}) as entry {named[ident]}")
        elif label and label in labels:
            problems.append(f"label: entry {i} repeats the label of entry {labels[label]}")
        elif isinstance(cid, str) and cid.strip() and cid in ids:
            problems.append(f"label: entry {i} repeats the claim_id of entry {ids[cid]}")
        else:
            ds = norm_text(e.get("downstream_agent"))          # R1-rework-3: the downstream agent is part of the key (`none` and absent are one value)
            key = (norm_text(e.get("claim")), tuple(norm_text(x) for x in as_list(e.get("evidence"))), "" if ds in ("", "none") else ds)
            if key in content and norm_text(e.get("claim")):
                problems.append(f"duplicate: entry {i} has the claim text, evidence and downstream agent of entry {content[key]}")
            content.setdefault(key, i)
        for field, seen in targets.items():
            v = target_of(e.get(field))
            if isinstance(v, str) and v:
                if v in seen:
                    problems.append(f"{field}: entry {i} names the same {field} as entry {seen[v]}")
                seen.setdefault(v, i)
        if ident is not None:
            named.setdefault(ident, i)
        labels.setdefault(label, i) if label else None
        if isinstance(cid, str) and cid.strip():
            ids.setdefault(cid, i)
    return problems


def registration_outcome(classification, state=None):
    """Outcome of ONE registration entry against the claim its label names (the one precedence of plan 2.1, R18-C-1):
    an entry that is not identical to that claim is `new` (no such claim), `amend` or `supersede` (the write); an entry
    with IDENTICAL content is `same` first, in every claim state, so it never refuses its siblings (a retry of a partly
    written batch); `same` becomes `same_stuck` only when the claim is not REGISTERED (open round, FAIL, UNRESOLVED,
    AWAITING_MAIN, ORPHANED): nothing in that entry can be dispatched as it is. `classification` is `None` (no claim of
    that label), `supersede` (a valid supersedes or ext_ref entry) or a `classify_redeclaration` result."""
    if classification is None:
        return "new"
    if classification == "supersede":
        return "supersede"
    if classification == "same":
        return "same" if state == "REGISTERED" else "same_stuck"
    return "amend"


def registration_reply(outcomes):
    """Message kind of a registration call that no guard refused (plan 2.1 and 5.2). `outcomes` holds one
    `registration_outcome` per entry: `new`, `amend`, `supersede` (the entry wrote a `declared` or `amended` row),
    `same` (identical content, claim REGISTERED: no row) or `same_stuck` (identical content, claim not REGISTERED: no
    row). An identical entry is a no-op inside a batch whatever its state: its siblings are minted and the reply lists
    its id. The kind is the most specific one written: `superseded`, else `amended`, else `registered`; a call that
    wrote nothing is `unchanged` when some entry is `same`, and `not_registered` (the one counted refusal, a
    `reg_denied` row) when every entry is `same_stuck`: the call brought nothing that can be dispatched."""
    got = set(outcomes)
    for out, kind in (("supersede", "superseded"), ("amend", "amended"), ("new", "registered")):
        if out in got:
            return kind
    if "same" in got:
        return "unchanged"
    return "not_registered" if "same_stuck" in got else None


def dispatch_problems(states):
    """Second dispatch of an id batch, state check (plan step 3, R19-A-2): ONE rule, the whole call or nothing. `states` maps
    each id of the call (identity already checked) to its claim state; every id must name a REGISTERED claim, else the
    call is refused `no_eligible` and nothing is dispatched, so the dispatcher's one prompt never covers an id without an
    open round. The detail names each ineligible id and its state. Empty list when every id is eligible; the model's
    `dispatch_batch` is the mirror (`refused-no-eligible`)."""
    return [f"no_eligible: {cid} is {state}" for cid, state in states.items() if state != "REGISTERED"]


def entry_to_data(entry, kind, evidence_hash=None, task=""):
    """The only producer of event data from an author entry (plan section 5.1 contract).

    kind 'declared' or 'amended'. claim -> text; criticality -> critical (bool); irreversible_downstream -> irrev;
    downstream_agent -> downstream (`none` stays the string `none`: a key present always means a value);
    reason_pass_wrong / amendment.reason -> reason; `task` (always written on `declared`, "" included). Every free-text value
    (label, claim, each evidence item, the reasons) is stored as one line after the whitespace collapse (plan 5.1 `Single line and confinement`)."""
    d = {"text": norm_text(entry["claim"]), "evidence": [norm_text(e) for e in entry["evidence"]],
         "claim_kind": entry["claim_kind"], "critical": entry["criticality"] == "critical",
         "irrev": bool(entry["irreversible_downstream"]), "downstream": entry["downstream_agent"]}
    d["evidence_hash"] = dict(evidence_hash or {})          # always present, an empty map included: the fold replaces whole
    if kind == "declared":
        d["label"] = norm_text(entry.get("label"))
        d["task"] = norm_text(task) if task else ""
        if "covers_wp" in entry:
            d["covers_wp"] = norm_text(entry["covers_wp"])
        for k in ("supersedes", "ext_ref"):
            if target_of(entry.get(k)):
                d[k] = target_of(entry[k])
        if entry.get("reason_pass_wrong"):
            d["reason"] = norm_text(entry["reason_pass_wrong"])
    elif kind == "amended":
        am = _amendment(entry)
        d["reason"] = norm_text(am.get("reason"))
        if as_list(am.get("addresses")):
            d["addresses"] = list(as_list(am["addresses"]))
    else:
        raise ValueError(kind)
    return d


# schema_version upcasters: UPCASTERS[n] converts a row of version n to version n+1 in memory (ledgers are never
# rewritten). A row newer than this reader knows returns None (the fold records `unknown_version`, fails open).
def _v1_to_v2(row):
    """Version 1 to 2 (slice S2): the identity. S2 adds event kinds (`round_complete`, `closed_quorum`, `late_quorum`,
    `orphaned`, `no_seat`, `reconciled`) and the `model` field of `verdict`, all absent from a version 1 row, so a version 1
    row means the same in version 2 and a version 2 row is skipped by a version 1 reader as `unknown_version`. The bump covers
    every event kind and field the matrix lists for S2 to S7 (DR-P-1 option C): a later slice bumps again only for a field
    the matrix does not list."""
    return row


UPCASTERS = {1: _v1_to_v2}


def upcast(row, registry=None):
    """Returns (row, None) or (None, problem): `malformed_row` for a non-int version, `unknown_version` for a row newer
    than this reader, `no_upcaster` for an older row without an upcaster. A missing `v` means version 1."""
    reg = UPCASTERS if registry is None else registry
    cur = schema()["schema_version"]
    v = row.get("v", 1)
    if not isinstance(v, int) or isinstance(v, bool):
        return None, "malformed_row"
    if v > cur:
        return None, "unknown_version"
    while v < cur:
        if v not in reg:
            return None, "no_upcaster"
        row = reg[v](dict(row))
        v += 1
        row["v"] = v
    return row, None


def upcast_row(row, registry=None):
    return upcast(row, registry)[0]


def constants_pin(sch=None):
    """The pin of `constants_version` (plan 6.1): the first 8 hex digits of the sha256 of everything the fold reads from the
    schema file at read time and never stamps in a row: `constants`, `guarded_downstream_set` and the three finding enums
    (their ORDER decides severity, and so the derived floors and blocking of an old ledger). A change of any of them is a
    deploy boundary: bump `constants_version` and add the new hash to the pin test."""
    sch = schema() if sch is None else sch
    enums = {k: sch["enums"][k] for k in ("finding_scope", "finding_impact", "finding_cost")}
    blob = json.dumps({"constants": sch["constants"], "guarded": sch["guarded_downstream_set"], "finding_enums": enums},
                      sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:8]


def combo_proved(caller, tool, env=None):
    """Is deny delivery proved for this (caller type, tool)? `caller` is `main` or `subagent`; `tool` is any tool listed in
    `deny_delivery_proved` of claim_schema.json (`Agent`, whose `Task` alias is read as `Agent` by the S1 gate, or `Skill`; and
    `Bash` and the file tools `Write`, `Edit`, `MultiEdit`, `NotebookEdit`, for the listed combinations, main:Bash included). S1 enforces only the listed combinations (DR-R9-1);
    any other is allowed and recorded once as hook_gap(combo_unproved). The env var `CLAIM_GATE_PROVE=<caller>:<tool>[,...]`
    ADDS combinations (plan 9.1: a canary case proves a deny delivery before the constant gains it); it can only add
    enforcement, never remove it, so an agent that sets it can only make its own calls stricter. A synthetic test/replay dict
    (`isinstance(env, dict) and env is not os.environ` — never live `os.environ`) may pass `_CLAIM_TEST_UNPROVE` to exercise
    the unproved fallback path."""
    is_test_dict = isinstance(env, dict) and env is not os.environ
    env = os.environ if env is None else env
    raw = env.get("CLAIM_GATE_PROVE", "") if hasattr(env, "get") else ""
    named = {x.strip() for x in str(raw).split(",") if x.strip()}
    unproved = {x.strip() for x in str(env.get("_CLAIM_TEST_UNPROVE", "")).split(",") if x.strip()} if is_test_dict else set()
    key = f"{caller}:{tool}"
    if key in unproved and key not in named:
        return False
    return key in schema()["deny_delivery_proved"] or key in named


def updated_input_proved(caller, tool, env=None):
    """Is delivery of the supplement by `updatedInput` proved for this (caller type, tool)? Same key form as `combo_proved`; the schema list
    `updated_input_proved` (initially empty) and the env var `CLAIM_GATE_PROVE_UPDATE=<caller>:<tool>[,...]`, which ADDS combinations for a
    canary case. It switches one delivery from a deny to `updatedInput`: S7's supplement (from the one-time `supplement_fallback` deny); the S1
    registration rewrite has its own key (`registration_update_proved`). It never allows a dispatch the gate denies. The proof is per (caller, tool), covering both guarded types: the plan's per-type clause of C7-3 is
    dropped (DR-S7-16); a combination is added only after the canary showed `updatedInput` reach BOTH `kernel-implement` and
    `kernel-design-impl` beside `inject-subagent-context.py`. Total: a non-mapping env is the process environment's empty reading."""
    env = os.environ if env is None else env
    raw = env.get("CLAIM_GATE_PROVE_UPDATE", "") if hasattr(env, "get") else ""
    named = {x.strip() for x in str(raw).split(",") if x.strip()}
    return f"{caller}:{tool}" in schema()["updated_input_proved"] or f"{caller}:{tool}" in named


def registration_update_proved(caller, tool, env=None):
    """Is delivery of the S1 registration rewrite by `updatedInput` proved for this (caller type, tool)? Same key form as `combo_proved`; the
    schema list `registration_update_proved` and the env var `CLAIM_GATE_PROVE_REG_UPDATE=<caller>:<tool>[,...]`, which ADDS combinations
    (never removes them from live `os.environ`). It switches one delivery: the `registered`, `amended`, `superseded` or `unchanged` reply of a
    registration becomes an allow whose prompt is the id-only dispatch prompt, so one call registers and dispatches. It opens no round (round 1
    opens at the dispatcher's first conforming reviewer launch), so a rewrite that never arrives leaves the claims REGISTERED. A synthetic
    test/replay dict (`isinstance(env, dict) and env is not os.environ`) may pass `_CLAIM_TEST_UNPROVE_REG_UPDATE` to exercise step-1 deny
    fallback. Total: a non-mapping env is the process environment's empty reading."""
    is_test_dict = isinstance(env, dict) and env is not os.environ
    env = os.environ if env is None else env
    raw = env.get("CLAIM_GATE_PROVE_REG_UPDATE", "") if hasattr(env, "get") else ""
    named = {x.strip() for x in str(raw).split(",") if x.strip()}
    unproved = {x.strip() for x in str(env.get("_CLAIM_TEST_UNPROVE_REG_UPDATE", "")).split(",") if x.strip()} if is_test_dict else set()
    key = f"{caller}:{tool}"
    if key in unproved and key not in named:
        return False
    return key in schema()["registration_update_proved"] or key in named


BLOCKS_DIR = ".laiath/.claim-ledger/blocks"         # inside the ledger directory, which `claim-integrity-guard` protects from agent writes
BLOCKS_LINE = re.compile(r"^CLAIM-BLOCKS:[ \t]*(.*?)[ \t]*$", re.M)


def blocks_dir_rel(session):
    """The repo-relative directory of the hook-written claim block files of `session` (`<id>.txt`, the `_claim_render.reviewer_block` of the
    claim's current revision); the session id is sanitised as the ledger file name is (`_claim_ledger._safe`)."""
    s = re.sub(r"[^A-Za-z0-9_.-]", "_", session.strip())[:120] if isinstance(session, str) and session.strip() else "_"
    return BLOCKS_DIR + "/" + s


def blocks_line_dirs(text):
    """The directories named by the `CLAIM-BLOCKS: <dir>` lines of a prompt, in order."""
    return BLOCKS_LINE.findall(text) if isinstance(text, str) else []


def integrity():
    """The `integrity` block of the schema (slice S6: `seal`, `key_path`, `protected`), the empty object when it is absent or no object."""
    b = schema().get("integrity")
    return b if isinstance(b, dict) else {}


def seal_enabled():
    """Is the keyed row seal switched on? Only the schema flag `integrity.seal` set to true switches it (no environment variable does)."""
    return integrity().get("seal") is True


# ---- S4: the dispatch-step deny text and the claim-ids header of a dispatch prompt ------------------------------------------
def step_deny_text(kind):
    """`(cause sentence, fix sentence)` of a dispatch-step deny kind (`step_deny_kinds`), the `{const:}` placeholders already
    resolved: the one source of the five S4 deny texts (the same pair the hook prints as lines 2 and 3)."""
    return tuple(schema()["deny_text"][kind])


# ---- the hook message contract (sections 2 and 3) ---------------
HOOK_FIRST_MAX_BYTES = 1300                        # R4: the first denial of one reason
HOOK_LINE_MAX_BYTES = 400                          # section 7: no line longer than this
HOOK_SYSTEM_MAX_BYTES = 200                        # R4: the one-sentence `systemMessage`
HOOK_STOP = ("a denied call is not retried unchanged; correct it as NEXT says, or report the blocked work to your parent or the user.")
HOOK_STOP_BLOCK = ("a blocked stop is not repeated unchanged; do what NEXT says, or report the blocked work.")


def _cut_bytes(text, limit):
    raw = text.encode("utf-8", "surrogatepass")
    if len(raw) <= limit:
        return text
    return raw[:max(0, limit - 4)].decode("utf-8", "ignore").rsplit(" ", 1)[0].rstrip(",;:") + " ..."


def _chunks(text, limit):
    """`text` as lines of at most `limit` bytes: cut after a sentence end when one fits, else at a word."""
    words, out, cur = " ".join(str(text).split()).split(" "), [], ""
    for w in words:
        if cur and len((cur + " " + w).encode("utf-8", "surrogatepass")) > limit:
            out.append(cur)
            cur = w
        else:
            cur = (cur + " " + w) if cur else w
    return out + ([cur] if cur else [])


def _first_part(text, limit):
    """`(first, rest)`: `first` is the leading sentences of `text` that fit `limit` bytes (a word cut when even the first sentence is longer)."""
    text = " ".join(str(text).split())
    if len(text.encode("utf-8", "surrogatepass")) <= limit:
        return text, ""
    first = ""
    for sent in re.split(r"(?<=[.!?]) ", text):
        if len((first + " " + sent).strip().encode("utf-8", "surrogatepass")) > limit:
            break
        first = (first + " " + sent).strip()
    if not first:
        first = _chunks(text, limit)[0]
    return first, text[len(first):].strip()


def contract_message(hook, verdict, kind, cause, fix, detail=(), payload=(), stop=None, detail_raw=()):
    """The contract message of one deny or block: line 1 `<hook>: <verdict> (<kind>) - <cause>`, line 2 `NEXT: <fix>`, line 3 `STOP:`, then one
    `DETAIL:` line per `detail` entry and the `payload` lines verbatim (an id map, a prompt to send unchanged). A cause or fix too long for a
    400-byte line keeps its leading sentences on line 1 or 2 and the rest moves to `DETAIL:` lines (no fact dropped). Pure; every fact stays
    inline: `fit_message` (the hook shell) moves the DETAIL lines to a file when the message runs long."""
    head0 = "%s: %s (%s) \u2014 " % (hook, verdict, kind)
    c1, c_rest = _first_part(cause, HOOK_LINE_MAX_BYTES - 20 - len(head0.encode("utf-8", "surrogatepass")))
    f1, f_rest = _first_part(fix, HOOK_LINE_MAX_BYTES - 20 - len("NEXT: "))
    extra = [c_rest] if c_rest else []
    extra += [f_rest] if f_rest else []
    extra += [str(d) for d in detail if d]
    if stop is None:
        try:
            quiet = kind in schema()["handback_deny_kinds"]      # the hand-back texts carry their own next action; the generic STOP line is dropped
        except Exception:
            quiet = False
    else:
        quiet = False
    lines = [head0 + c1, "NEXT: " + f1]
    if not quiet:
        lines.append("STOP: " + (stop or (HOOK_STOP if verdict == "denied" else HOOK_STOP_BLOCK)))
    for d in extra:
        lines += ["DETAIL: " + c for c in _chunks(d, HOOK_LINE_MAX_BYTES - 20)]
    lines += ["DETAIL: " + str(x) for x in detail_raw]        # copy-exact lines (a format block): never re-wrapped; `fit_message` moves them to the detail file
    return "\n".join(lines + list(payload))


def contract_system(hook, verdict, kind, fix):
    """The one-sentence `systemMessage` for the user: the same remedy as `NEXT:`, at most `HOOK_SYSTEM_MAX_BYTES`."""
    head = "%s: %s (%s) \u2014 " % (hook, verdict, kind)
    return head + _cut_bytes(" ".join(str(fix).split()), HOOK_SYSTEM_MAX_BYTES - len(head.encode("utf-8", "surrogatepass")))


def fit_message(text, hook, kind, root=None):
    """Playbook R12 in the hook shell: a message over `HOOK_FIRST_MAX_BYTES` (or with a line over `HOOK_LINE_MAX_BYTES`) keeps verdict, NEXT, STOP and
    the payload lines inline and moves its DETAIL lines to `.laiath/.option-pipeline/hook-detail/<hook>-<kind>.md` (`DETAIL: see <path>`). The text
    stays whole when there is no DETAIL line, when the write fails or when `LAIATH_HOOK_DETAIL_INLINE=1`. Never raises."""
    try:
        lines = text.split("\n")
        if (len(text.encode("utf-8", "surrogatepass")) <= HOOK_FIRST_MAX_BYTES and all(len(x.encode("utf-8", "surrogatepass")) <= HOOK_LINE_MAX_BYTES for x in lines)) \
                or os.environ.get("LAIATH_HOOK_DETAIL_INLINE") == "1":
            return text
        idx = [i for i, x in enumerate(lines) if x.startswith("DETAIL: ")]
        if not idx:
            return text
        base = os.path.abspath(root or os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd())
        rel = ".laiath/.option-pipeline/hook-detail/%s-%s.md" % (hook, re.sub(r"[^\w-]", "-", str(kind))[:60])
        full = os.path.join(base, rel)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines[i][len("DETAIL: "):] for i in idx).rstrip("\n") + "\n")
        out = [x for i, x in enumerate(lines) if i not in idx]
        out.insert(idx[0], "DETAIL: see " + rel)
        return "\n".join(out)
    except Exception:
        return text


HEADER_SCAN_CHARS = 2000                           # the part of a prompt the claim-ids header is looked for in
CLAIM_ID_MAX_CHARS = 80                            # the longest id of the header (read by `_header_ids`: the one bound, R4-H-2)
_HEADER_LINE = re.compile(r"^\s*claim_ids\s*:(.*)$")
_HEADER_ID = re.compile(r"[^\s,\[\]\"\x00-\x1f\x7f]+")


def parse_claim_ids_header(prompt, cap=None):
    """`(ids, problem)` of the claim-ids header of a dispatch prompt, the one parser (DR-P-2; S7 reuses it, S4 calls it for nothing).
    The header is the FIRST non-blank line of the first `HEADER_SCAN_CHARS` characters: `claim_ids: c1,c2` or the one-line JSON
    array `claim_ids: ["c1","c2"]`. An id is a token of 1 to 80 characters without whitespace, control character, comma, bracket or double quote. A
    prompt whose first non-blank line is not a header gives `([], "no_header")`; a header that holds a malformed or over-long id, an
    empty item, more than `cap` ids (default `batch_cap`; the dispatch gates pass `cite_cap`, `_claim_cite.cited_ids`), an empty value, a list over several lines or a line cut by the scan window gives
    `([], "bad_header")` (never a silent drop of one id); `claim_ids: []` gives `([], None)`. Total: any value, any text."""
    if not isinstance(prompt, str):
        return [], "no_header"
    head = prompt[:HEADER_SCAN_CHARS]
    lines = head.split("\n")
    for i, raw in enumerate(lines):
        if not raw.strip():
            continue
        m = _HEADER_LINE.match(raw)
        if m is None:
            return [], "no_header"
        if i == len(lines) - 1 and len(prompt) > len(head) and prompt[len(head):len(head) + 1] != "\n":    # no terminator at the window edge: the line is cut, not read half
            return [], "bad_header"
        return _header_ids(m.group(1).strip(), cap)
    return [], "no_header"


def _header_ids(value, cap=None):
    bad = ([], "bad_header")
    if not value:
        return bad
    if value.startswith("["):
        if not value.endswith("]"):
            return bad                                               # a list over several lines
        try:
            items = json.loads(value)
        except (ValueError, RecursionError):
            return bad
        if not isinstance(items, list) or not all(isinstance(x, str) for x in items):
            return bad
    else:
        items = [x.strip() for x in value.split(",")]
    if len(items) > (const("batch_cap") if cap is None else cap) or not all(len(x) <= CLAIM_ID_MAX_CHARS and _HEADER_ID.fullmatch(x) for x in items):
        return bad
    return list(items), None
