#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V03: feature design records (.laiath/acceptance/<feature>.md).

Parametrised by record; a missing record or `_invariants.md` fails.
Files whose name starts with `_` are not records.
"""
import re
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, SCRIPTS_DIR)
REPO = Path(__file__).resolve().parents[3]
import acceptance_catalog as ac  # noqa: E402

REC_DIR = REPO / ".laiath" / "acceptance"
TEN = [
    "thinking", "chat_template", "tokenizer", "eos_stop", "streaming",
    "tool_call", "ar_vs_hf", "smoke", "longbench", "perf",
]
HEADINGS = ["Requirement", "Key technique", "Trade-off", "Catches", "Negative control", "Cases"]
MAX_LINES = 40


def record_files():
    return sorted(p for p in REC_DIR.glob("*.md") if not p.name.startswith("_"))


def sections(path):
    """heading -> body text, for the six fixed '## ' headings."""
    out, cur = {}, None
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"##\s+(.+?)\s*$", line)
        if m:
            cur = m.group(1)
            out[cur] = []
        elif cur is not None:
            out[cur].append(line)
    return {k: "\n".join(v).strip() for k, v in out.items()}


def need(name):
    p = REC_DIR / (name + ".md")
    if not p.exists():
        pytest.fail("record missing: %s" % p)
    return p


OPEN_RE = re.compile(r"External script, OPEN")
OWNER_RE = re.compile(r"external|(?:[\w.-]+/)+[\w.-]+\.\w+", re.I)


def _is_dropped(line):
    s = line.strip()
    return s.startswith("dropped") or bool(re.match(r"`[^`]+`.* is dropped", s))


def mutant_names(body):
    """Names under Negative control, minus dropped and OPEN lines.

    A name is a `mutate_*` token, or a backticked fn on a 'Control test:' line.
    """
    names = []
    for line in body.splitlines():
        if _is_dropped(line) or OPEN_RE.search(line):
            continue
        names += re.findall(r"mutate_[A-Za-z0-9_]+", line)
        if line.startswith("Control test:"):
            names += re.findall(r"`([a-z][a-z0-9_]+)`", line)
    return sorted(set(names))


def open_names(body):
    """(name, line) for every mutate_* name on an 'External script, OPEN' line."""
    out = []
    for line in body.splitlines():
        if OPEN_RE.search(line):
            out += [(n, line) for n in sorted(set(re.findall(r"mutate_[A-Za-z0-9_]+", line)))]
    return out


def case_files(body):
    files = []
    for tok in re.findall(r"`([^`\s]+)`", body):
        if "/" in tok and (REPO / tok).is_file():
            files.append(REPO / tok)
    return files


@pytest.mark.parametrize("name", TEN)
def test_ten_records_with_headings(name):
    p = need(name)
    text = p.read_text(encoding="utf-8")
    assert len(text.splitlines()) <= MAX_LINES, "%s has %d lines (> %d)" % (p.name, len(text.splitlines()), MAX_LINES)
    sec = sections(p)
    for h in HEADINGS:
        assert sec.get(h), "%s: heading '## %s' missing or empty" % (p.name, h)


@pytest.mark.parametrize("name", TEN)
def test_mutant_names_resolve(name):
    p = need(name)
    sec = sections(p)
    files = [f for f in case_files(sec.get("Cases", "")) if f.resolve() != p.resolve()]
    assert files, "%s: Cases names no existing file other than the record itself" % p.name
    corpus = "\n".join(f.read_text(encoding="utf-8", errors="replace") for f in files)
    body = sec.get("Negative control", "")
    for n, line in open_names(body):
        assert OWNER_RE.search(line), "%s: OPEN name %s names no owner (word 'external' or a repo path)" % (p.name, n)
        print("OPEN-NEGCTL %s %s" % (p.name, n))
    names = mutant_names(body)
    assert names or open_names(body), "%s: Negative control names no mutate_* test" % p.name
    for n in names:
        assert n in corpus, "%s: %s not found in %s" % (p.name, n, [str(f.relative_to(REPO)) for f in files])


def test_catalog_design_links():
    recs = {p.stem for p in record_files()}
    unknown = recs - set(TEN)
    assert not unknown, "unexpected records: %s" % sorted(unknown)
    designs = {}
    for e in ac.load_catalog():
        d = e.get("design")
        if d:
            designs[e["id"]] = d
    for eid, d in designs.items():
        m = re.fullmatch(r"\.laiath/acceptance/([a-z0-9_]+)\.md", d)
        assert m, "catalog entry %s design path malformed: %s" % (eid, d)
        assert (REPO / d).is_file(), "catalog entry %s design file missing: %s" % (eid, d)
    referenced = {Path(d).stem for d in designs.values()}
    unref = recs - referenced
    assert not unref, "records referenced by no catalog entry: %s" % sorted(unref)


@pytest.mark.parametrize("name", ["thinking", "tokenizer"])
def test_worked_examples_thinking_tokenizer(name):
    p = need(name)
    sec = sections(p)
    names = mutant_names(sec.get("Negative control", ""))
    assert len(names) >= 2, "%s: needs >= 2 mutant names, found %s" % (p.name, names)
    assert re.search(r"[\w./-]+\.(rs|py|md|json):\d+", sec.get("Requirement", "")), \
        "%s: Requirement cites no file:line" % p.name


INVARIANT_IDS = [
    "T1", "T2", "T3", "R1", "R2", "TH1", "S1", "S2", "S3", "P5", "D1", "F1", "ST1",
    "P1", "P2", "P3", "P4", "N1", "MR", "SM1", "LB1", "RF1", "RF2", "RF3",
]
TESTSET = REPO / ".laiath" / "tasks" / "10-28-tiered-acceptance-tests" / "validation-testset.yaml"


def invariants_text():
    p = REC_DIR / "_invariants.md"
    if not p.exists():
        pytest.fail("_invariants.md missing")
    return p.read_text(encoding="utf-8")


def md_section(text, prefix):
    m = re.search(r"^##\s+%s.*?$(.*?)(?=^##\s|\Z)" % re.escape(prefix), text, re.M | re.S)
    return m.group(1) if m else ""


def v04_v10_patterns():
    """evidence_required patterns of cases V04..V10 (None when no testset file)."""
    if not TESTSET.exists():
        return None
    import yaml
    doc = yaml.safe_load(TESTSET.read_text(encoding="utf-8"))
    pats = []
    for c in doc.get("cases", []):
        if re.fullmatch(r"V(0[4-9]|10)", str(c.get("id", ""))):
            pats += [str(e.get("pattern", "")) for e in c.get("evidence_required", [])]
    return pats


@pytest.mark.parametrize("name", TEN)
def test_record_content_bounds(name):
    p = need(name)
    inv = invariants_text()
    ids = set(re.findall(r"^\|\s*([A-Z]+\d+)\s*\|", inv, re.M))
    sec = sections(p)
    assert any(l.startswith("rejected:") for l in sec.get("Trade-off", "").splitlines()),         "%s: Trade-off has no line starting 'rejected:'" % p.name
    pats = v04_v10_patterns()
    for line in sec.get("Catches", "").splitlines():
        if not line.strip():
            continue
        m = re.match(r"([A-Z]+\d+) @ (A[1-9]|[A-Za-z][\w -]*?):", line)
        assert m, "%s: Catches line not '<invariant id> @ <axis>: ...': %r" % (p.name, line)
        assert m.group(1) in ids, "%s: invariant %s not in _invariants.md" % (p.name, m.group(1))
        if pats is None:
            continue
        for fn in re.findall(r"`([a-z][a-z0-9]*(?:_[a-z0-9]+)+)`", line):
            assert any(fn in pt for pt in pats),                 "%s: Catches test name %s appears in no evidence_required pattern of V04..V10" % (p.name, fn)


def test_invariant_checklist():
    text = invariants_text()
    for ax in ["A%d" % i for i in range(1, 10)]:
        assert re.search(r"\b%s\b" % ax, text), "_invariants.md names no axis %s" % ax
    for i in INVARIANT_IDS:
        assert re.search(r"^\|\s*%s\s*\|" % i, text, re.M), "_invariants.md has no invariant row %s" % i
    matrix = md_section(text, "Appendix")
    rows = [l for l in matrix.splitlines() if l.startswith("|") and not re.match(r"\|\s*-", l)][1:]
    assert rows, "sha-to-invariant matrix has no rows"
    for r in rows:
        assert re.search(r"\b(%s)\b" % "|".join(INVARIANT_IDS), r), "matrix row names no invariant id: %s" % r[:80]
    unc = md_section(text, "Uncovered invariants")
    assert unc.strip() and "owner" in unc, "uncovered-invariants list with owners missing"
    assert "are not reasons for N/A" in text, "anti-waiver sentence missing"
