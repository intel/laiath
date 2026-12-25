"""Reference implementation of the pinned option-pipeline v2 rules (stdlib only).

This is the executable form of design sections 3 (hint), 5 (classes, S5 regex) and 8
(lineage normalisation). The production library must reproduce its outputs; the golden values
in `golden_lineage.json` and the expectations in the fixtures are verified against it by
`test_option_pipeline_fixtures.py`. It is a specification aid, not production code.
"""
import hashlib
import json
import re
import unicodedata

# ---- lineage normalisation (design section 8, pinned) -------------------------------------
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
SHORT_TOKENS = 3  # fewer unique tokens than this: options text joins the hash


def _stem(seg):
    """Try the suffixes in order; the first whose removal leaves >= 4 characters is removed."""
    for suf in SUFFIXES:
        if seg.endswith(suf) and len(seg) - len(suf) >= MIN_STEM:
            return seg[: -len(suf)]
    return seg


def norm_tokens(text, stopwords=STOPWORDS, use_anchors=True):
    """Return the list of (token, is_anchor) in order of appearance (duplicates kept)."""
    s = unicodedata.normalize("NFKC", text).casefold()
    out = []
    for raw in TOKEN_RE.findall(s):
        for seg in raw.split("/"):
            seg = seg.strip("._-")
            if len(seg) < 2 or seg in stopwords:
                continue
            anchor = use_anchors and any(ch.isdigit() or ch in "_.-" for ch in seg)
            if any(ch.isdigit() or ch in "_.-" for ch in seg):
                out.append((seg, anchor))  # unchanged: never stemmed
            else:
                out.append((_stem(seg), False))
    return out


def token_set(text):
    return sorted({t for t, _ in norm_tokens(text)})


def question_key(header, question, option_labels):
    toks = token_set((header or "") + " " + (question or ""))
    if len(toks) < SHORT_TOKENS:
        toks = sorted(set(toks) | {t for lab in option_labels for t in token_set(lab)})
    return " ".join(toks)


def lineage_id(tool_input):
    """`lq-` plus 16 hex digits, or None when every question has an empty token set."""
    keys = []
    for q in tool_input.get("questions", []):
        labels = [o.get("label", "") for o in q.get("options", [])]
        k = question_key(q.get("header", ""), q.get("question", ""), labels)
        if k:
            keys.append(k)
    if not keys:
        return None
    return "lq-" + hashlib.sha256("\n".join(sorted(keys)).encode("utf-8")).hexdigest()[:16]


def decision_lineage(subject):
    """`ld-` id for a self-decision, computed by the Stop hook from the normalised subject."""
    k = " ".join(token_set(subject))
    return None if not k else "ld-" + hashlib.sha256(k.encode("utf-8")).hexdigest()[:16]


def sentence_key(sentence):
    k = " ".join(token_set(sentence))
    return None if not k else "qs-" + hashlib.sha256(k.encode("utf-8")).hexdigest()[:16]


def _canon_str(s):
    """JSON string literal: quote, backslash and the C0 controls escaped, everything else literal (design 5.3)."""
    short = {0x22: '\\"', 0x5C: "\\\\", 0x08: "\\b", 0x0C: "\\f", 0x0A: "\\n", 0x0D: "\\r", 0x09: "\\t"}
    out = ['"']
    for ch in s:
        o = ord(ch)
        out.append(short[o] if o in short else ("\\u%04x" % o if o < 0x20 else ch))
    out.append('"')
    return "".join(out)


def canonical_json(v):
    """Canonical JSON text of design 5.3 built by hand (objects with keys in code-point order, no spaces, non-ASCII literal);
    it does not call json.dumps, so it is a second construction of the text, pinned by the golden block hashes."""
    if v is None:
        return "null"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if isinstance(v, str):
        return _canon_str(v)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(canonical_json(x) for x in v) + "]"
    return "{" + ",".join(_canon_str(k) + ":" + canonical_json(v[k]) for k in sorted(v)) + "}"


def block_hash8(obj):
    """First 8 hex digits of the SHA-256 (UTF-8) of the canonical JSON text of a decision block, as defined in design 5.3;
    a block that is not JSON is hashed as the JSON string of its raw text. Built from that definition with `canonical_json`
    above and pinned by `block_hashes` in `golden_lineage.json` (values computed with `sha256sum` on the canonical text)."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()[:8]


def record_filename(lineage, record_id):
    return "%s__%s.json" % (lineage or "nolineage", record_id)


# ---- AskUserQuestion classes (design section 5.1) ------------------------------------------
YES_RE = re.compile(r"^(?:yes|approve|confirm|ok)\b", re.I)
NO_RE = re.compile(r"^(?:no|stop|hold|cancel|reject)\b", re.I)
CRED_RE = re.compile(r"\b(?:passwords?|passphrases?|api[ -]?keys?|private keys?|credentials?|secrets?)\b", re.I)
FREE_START_RE = re.compile(r"^(?:enter|provide|paste|supply|type|allow|i(?:'ll| will) (?:paste|provide|enter))\b", re.I)
FREE_ONLY_RE = re.compile(r"^(?:skip|other|none|cancel)\b", re.I)


def _question_class(q):
    labels = [str(o.get("label", "")).strip() for o in q.get("options", [])]
    if len(labels) == 2 and YES_RE.match(labels[0]) and NO_RE.match(labels[1]):
        return "C"
    text = (q.get("header", "") or "") + " " + (q.get("question", "") or "")
    if (CRED_RE.search(text) and labels
            and all(FREE_START_RE.match(x) or FREE_ONLY_RE.match(x) for x in labels)
            and any(FREE_START_RE.match(x) for x in labels)):
        return "U"
    return "D"


def classify(tool_input):
    """The strictest question class (D > C > U). A model-supplied `answers` object is ignored: there is no class P in
    v1 (the field is forgeable by the model, and the platform fills it only through updatedInput)."""
    classes = [_question_class(q) for q in tool_input.get("questions", [])]
    for c in ("D", "C", "U"):
        if c in classes:
            return c
    return "D"


# ---- hint (design section 3): header and option labels only --------------------------------
R2_RE = re.compile(
    r"\b(?:push(?:es|ed|ing)?|force[- ]push\w*|delet(?:e|es|ed|ing|ion)|drop(?:s|ped|ping)?|publish\w*"
    r"|sudo|credentials?|secrets?|spend\w*)\b", re.I)
B3_RE = re.compile(r"settings\.json|\bproduction\b", re.I)


def tier_hint(tool_input):
    """Return ("T1"|"T2", [matched_features]). Never T0."""
    texts = []
    for q in tool_input.get("questions", []):
        texts.append(q.get("header", "") or "")
        texts.extend(str(o.get("label", "")) for o in q.get("options", []))
    blob = " ".join(texts)
    found = []
    for rx in (R2_RE, B3_RE):
        for m in rx.finditer(blob):
            f = "term:" + re.sub(r"[^a-z0-9_.-]", "", m.group(0).lower().replace(" ", "-"))[:42]
            if f not in found:
                found.append(f)
    return ("T2" if found else "T1"), found


# ---- S5 prose question (design section 5.5, exact) ------------------------------------------
S5_FENCE_RE = re.compile(r"```.*?```", re.S)
S5_QLINE_RE = re.compile(r"\?[\s)\]}\"'`*_\u2019\u201d]*$")
S5_CHOICE_RE = re.compile(
    r"\b(?:which|should\s+i|shall\s+i|do\s+you\s+(?:want|prefer|need)|would\s+you\s+(?:like|prefer)"
    r"|(?:may|can|could)\s+i|is\s+it\s+(?:ok|okay|fine)\b"
    r"|how\s+(?:do|would)\s+you\s+(?:want|like)|want\s+me\s+to|let\s+me\s+know|your\s+(?:call|preference|choice)"
    r"|(?:does|do|would|will)\s+the\s+user\s+(?:accept|want|prefer|need)|do\s+they\s+(?:want|prefer)|or\s+do\s+you)\b",
    re.I)
S5_BULLET_RE = re.compile(r"^\s*(?:[>*+-]|\d+[.)])\s+")
S5_TAIL_LINES = 30
# confirmation requests without a question mark count as a prose question too (the negation word before or inside the
# request cancels it); `please` only at the start of a sentence
S5_REQUEST_RE = re.compile(
    r"\byour\s+(?:confirmation|approval|go-ahead|sign-off|decision|answer|input)\s+(?:is\s+|are\s+)?(?:needed|required|requested|awaited)\b"
    r"|\b(?:needed|required)\s+from\s+you\b"
    r"|(?:^|[.:;!]\s+)[*_]*please\s+(?:confirm|approve|decide|choose|advise)\b"
    r"|\bawaiting\s+your\s+(?:confirmation|approval|go-ahead|sign-off|decision|answer|input)\b"
    r"|\bwaiting\s+for\s+your\s+(?:confirmation|approval|go-ahead|decision|answer)\b",
    re.I)
S5_NEG_RE = re.compile(r"\b(?:no|not|never|without|nothing|none)\b|\w+n['\u2019]t\b", re.I)


def _line_hit(sent):
    if S5_QLINE_RE.search(sent) and S5_CHOICE_RE.search(sent):
        return True
    m = S5_REQUEST_RE.search(sent)
    return bool(m) and not S5_NEG_RE.search(sent[:m.end()])


def s5_match(text):
    """First (from the end) of the last 6 non-empty lines that is a prose question: ends with `?` and has a choice word, or
    is a non-negated request for the user's confirmation."""
    lines = [ln for ln in S5_FENCE_RE.sub("", text or "").split("\n") if ln.strip()]
    for ln in reversed(lines[-S5_TAIL_LINES:]):
        sent = S5_BULLET_RE.sub("", ln).strip()
        if _line_hit(sent):
            return sent[:300]
    return None


# ---- fuzzy similarity (appendix A, v1.1 candidate; used by the prototype only) --------------
def weight_map(tool_input, stopwords=STOPWORDS, anchor_w=2, use_options=True):
    m = {}
    for q in tool_input.get("questions", []):
        texts = [q.get("header", "") or "", q.get("question", "") or ""]
        if use_options:
            for o in q.get("options", []):
                texts += [str(o.get("label", "")), str(o.get("description", ""))]
        for t in texts:
            for tok, anchor in norm_tokens(t, stopwords=stopwords, use_anchors=anchor_w != 1):
                w = anchor_w if anchor else 1
                m[tok] = max(m.get(tok, 0), w)
    return m


def overlap(a, b):
    mass = min(sum(a.values()), sum(b.values()))
    if mass == 0:
        return 0.0, 0
    return sum(min(a[t], b[t]) for t in set(a) & set(b)) / mass, mass


if __name__ == "__main__":
    print(json.dumps({"stopwords": len(STOPWORDS), "sha256": STOPWORDS_SHA256}))
