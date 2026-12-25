# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The one claim-citation parser of the dispatch gates (R1-rework-6, CL-9).

A dispatch cites its claims in one of two forms: a first non-blank prompt line `claim_ids: c1,c2` (or a one-line JSON array; parsed
by `_claim_schema.parse_claim_ids_header`), or the `## Claims` section of a wp/ or fix/ brief the prompt names (`brief_claims`). Both
`claim-step-gate` (`_claim_step`) and `claim-pass-gate` (`_claim_pass_gate`) read the citation here, so a dispatch that satisfies one
gate's reading satisfies the other's. At most `cite_cap` ids are cited (a constant of its own, not `batch_cap`, the registration batch).
Also provides WP scope helpers (`brief_wp_keys`, `covers`, `parent_wp`, `read_brief`) for `covers_wp` matching.
This module imports neither gate (no import cycle). Stdlib only.
"""
import fnmatch
import os
import re

import _claim_schema as S

CLAIM_ID_RE = re.compile(r"(?<![\w-])c\d+\b")   # claim id form (ledger: `c<seq>`); not inside a token, so `d-c4-x` and `prefix-c4` cite no claim (DR-F37)
NO_CLAIM_PHRASE_RE = re.compile(r"no\s+claims?\b", re.I)   # a brief section with no claim id that says "no claim ..." (UD-1: not an allow)
BRIEF_PATH_RE = re.compile(r'(?:tasks/[^/\s]+/)?(wp/[^/\s]+\.md|fix/[^/\s]+\.md)')
CLAIMS_SECTION_RE = re.compile(r'(?:^|\n)##\s+Claims\b([^\n]*(?:\n(?!##\s)[^\n]*)*)')
PARENT_WP_RE = re.compile(r'^Parent-WP:\s*([A-Za-z0-9_.-]+)\s*$', re.MULTILINE)
HEADING2_RE = re.compile(r'^##[ \t]', re.MULTILINE)


def _resolve_brief(rel_path, root):
    """Existing file path for `rel_path` under `root` or `root/.laiath`, else None. Total."""
    if not isinstance(rel_path, str) or not rel_path or not isinstance(root, str) or not root:
        return None
    candidates = [
        os.path.join(root, rel_path),
        os.path.join(root, ".laiath", rel_path),
    ]
    return next((p for p in candidates if os.path.exists(p) and os.path.isfile(p)), None)


def read_brief(rel_path, root):
    """Full text of brief `rel_path` under `root` or `root/.laiath`, or "" when missing/unreadable. Total."""
    path = _resolve_brief(rel_path, root)
    if not path:
        return ""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except (OSError, UnicodeError):
        return ""


def parent_wp(text):
    """Value of a `Parent-WP:` header line above the first `## ` heading, else None. Total."""
    if not isinstance(text, str) or not text:
        return None
    m = HEADING2_RE.search(text)
    head = text[:m.start()] if m else text
    pm = PARENT_WP_RE.search(head)
    return pm.group(1) if pm else None


def brief_wp_keys(rel_path, text):
    """WP keys of a brief: the file stem plus the `Parent-WP:` value above the first `## ` heading. Total."""
    keys = []
    if isinstance(rel_path, str) and rel_path:
        base = os.path.basename(rel_path.replace("\\", "/"))
        stem = os.path.splitext(base)[0]
        if stem:
            keys.append(stem)
    parent = parent_wp(text)
    if parent and parent not in keys:
        keys.append(parent)
    return keys


def covers(tokens, keys):
    """True when any `fnmatchcase(k, t)` holds across `tokens` and `keys`. Total."""
    if not tokens or not keys:
        return False
    return any(
        fnmatch.fnmatchcase(k, t)
        for t in tokens if isinstance(t, str)
        for k in keys if isinstance(k, str)
    )


def brief_claims(payload, root):
    """Inspect the dispatch prompt for the work-package or fix briefs it names and parse their `## Claims` sections (G17: every brief path the
    prompt names, and every `## Claims` section of one brief, is read). Returns a list of `(rel_path, status, text)` in prompt order, one per
    brief file that exists: `status` is `missing` (no `## Claims` section), `empty` (every section blank), `negative` (no claim id of the form
    c<number> in the sections and the text is a bare "no claim" statement, `_claim_schema.is_bare_no_claim`, or says "no claim"), else
    `positive`. A brief whose only claim line is a negative text is not an allow (UD-1): the caller denies it with the registration message.
    The list is empty when the prompt names no brief that exists, or `root` is None (no project directory: nothing is read). Total."""
    ti = payload.get("tool_input") if isinstance(payload, dict) else {}
    prompt = ti.get("prompt", "") if isinstance(ti, dict) else ""
    if not isinstance(prompt, str) or not prompt or not isinstance(root, str):
        return []
    out, seen = [], set()
    for m in BRIEF_PATH_RE.finditer(prompt):
        rel_path = m.group(0)
        if rel_path in seen:
            continue
        seen.add(rel_path)
        path = _resolve_brief(rel_path, root)
        if not path:
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
        except (OSError, UnicodeError):                # R2-ca2r2-3: a brief that exists but cannot be read is a brief with no readable `## Claims` section, not an absent one
            out.append((rel_path, "missing", ""))
            continue
        claims_sec = CLAIMS_SECTION_RE.findall(content)
        if not claims_sec:
            out.append((rel_path, "missing", ""))
            continue
        sec_text = "\n".join(x.strip() for x in claims_sec if x.strip())
        if not sec_text:
            out.append((rel_path, "empty", ""))
            continue
        if not CLAIM_ID_RE.search(sec_text) and (S.is_bare_no_claim(sec_text) or NO_CLAIM_PHRASE_RE.search(sec_text)):
            out.append((rel_path, "negative", sec_text))
            continue
        out.append((rel_path, "positive", sec_text))
    return out


def has_header(prompt):
    """True when the prompt's first non-blank line is a `claim_ids:` header (well formed or not): then the header decides the citation
    alone and a brief adds nothing (R1-r6-1). Total."""
    return S.parse_claim_ids_header(prompt, S.const("cite_cap"))[1] != "no_header"


def cited_ids(prompt, briefs):
    """`(ids, problem)` of the claims a dispatch cites: the `claim_ids:` header when the prompt starts with one (it decides alone: a malformed
    header is `bad_header`, never replaced by a brief), else the ids of the `## Claims` sections of the `positive` briefs of `briefs` (the list
    `brief_claims` returns), in order, without repeats. No id in either form: `([], "no_header")`; more than `cite_cap` ids: `([], "bad_header")`.
    Total."""
    cap = S.const("cite_cap")
    ids, problem = S.parse_claim_ids_header(prompt, cap)
    if problem != "no_header":
        return ids, problem
    found = []
    for _rel, status, text in briefs or ():
        if status == "positive":
            found.extend(i for i in CLAIM_ID_RE.findall(text) if i not in found)
    if not found:
        return [], "no_header"
    if len(found) > cap:
        return [], "bad_header"
    return found, None
