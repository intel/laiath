# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Rule index (item (c)): every rule of the option-pipeline design is either named by a test, or exempt with a reason.

"Named by a test" is a claim about mapping, not about strength: a manual-map entry or a `rule:` marker only says that a test
is meant to cover the rule. Only the "derived" map carries kill evidence (a mutant of the rule's code that the tests fail on).
The summary therefore reports three disjoint numbers: rules KILLED-BY-MUTATION (derived entry), rules with a MARKER-ONLY or
manual mapping (no kill evidence), and rules EXEMPT (no executable behaviour).

Rules come from the design document `docs/harness/option-pipeline-v2.md`:
  K<n>         the decision rows K1..K<n> of section 12 (all rows present in the design)
  T5.2-<n>     the rows of the section 5.2 table (AskUserQuestion by mode and class)
  T5.6-<n>     the rows of the section 5.6 table (Stop evaluation order, K41)
  R0..R8, R2b  the release rows of the section 6 table
  F<n>         the failure-path rows of the section 6 table
  S1..S6, S3b  the stage rows of the section 9 table (the design has no stage S0)
  CONST:<NAME> the constants of the section 6 constants line
  P<sec>-<x>   prose rules (sections 5.1, 5.3 to 5.6, 6, 7, 8) listed in `rule_registry.json` with a verbatim anchor phrase
               that must occur in the design (the index fails when a design edit removes or rewrites an anchor)
A rule is covered by a test id (`<file stem>.<Class>.<method>`) listed in `rule_map.json` ("manual" and "derived" maps) or
by a marker in the test source: a comment or docstring line `rule: K31 R5 S3b` inside the test function.
`rule_map.json` "exempt" lists rules that have no executable behaviour, each with its reason.

  python selfcheck_rules.py check                     # exit 1 on uncovered rules, dangling markers or map entries, anchor drift
  python selfcheck_rules.py report [--out FILE]       # the coverage table (markdown)
  python selfcheck_rules.py suggest                   # candidate tests per uncovered rule (names, docstrings and bodies)
  python selfcheck_rules.py derive --json FILE        # fold the kill evidence of a mutation run into the "derived" map
Stdlib only.
"""
from __future__ import annotations

import argparse
import ast
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.dirname(HERE)
REPO = os.path.normpath(os.path.join(HERE, "..", "..", "..", "..", ".."))
DESIGN = os.path.join(REPO, "docs", "harness", "option-pipeline-v2.md")
REGISTRY = os.path.join(HERE, "rule_registry.json")
RULE_MAP = os.path.join(HERE, "rule_map.json")
MARK_RE = re.compile(r"(?:#|^|\s)rule:\s*([^\n\"']+)", re.I)


def _read(p):
    with open(p, encoding="utf-8") as f:
        return f.read()


def _cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _section(text, start_pat, end_pat):
    m = re.search(start_pat, text, re.M)
    if not m:
        return ""
    rest = text[m.end():]
    e = re.search(end_pat, rest, re.M)
    return rest[:e.start()] if e else rest


def _read_design(path):
    parts = [_read(path)]
    if os.path.basename(path) == "option-pipeline-v2.md":
        mod_glob = os.path.join(os.path.dirname(path), "modules", "option-pipeline-v2-*.md")
        parts.extend(_read(m) for m in sorted(glob.glob(mod_glob)))
    return "\n\n".join(parts)


def parse_design(path=DESIGN, registry=REGISTRY):
    """{rule id: {"kind", "section", "text"}} and the list of registry anchors missing from the design."""
    text = _read_design(path)
    rules, drift = {}, []
    for m in re.finditer(r"^\| (K\d+) \| (.*?) \|", text, re.M):
        rules[m.group(1)] = {"kind": "K", "section": "12", "text": m.group(2)}
    sec52 = _section(text, r"^### 5\.2 .*$", r"^### ")
    n = 0
    for ln in sec52.split("\n"):
        if ln.startswith("|") and not ln.startswith("| :--") and not ln.startswith("| Mode"):
            n += 1
            c = _cells(ln)
            rules["T5.2-%d" % n] = {"kind": "table", "section": "5.2", "text": "%s / %s: %s" % (c[0], c[1], c[2])}
    sec56 = _section(text, r"^### 5\.6 .*$", r"^### ")
    n = 0
    for ln in sec56.split("\n"):
        if ln.startswith("|") and not ln.startswith("| :--") and not ln.startswith("| Order"):
            n += 1
            c = _cells(ln)
            rules["T5.6-%d" % n] = {"kind": "table56", "section": "5.6", "text": "%s %s: %s" % (c[0], c[1], c[2])}
    sec6 = _section(text, r"^## 6\. .*$", r"^## 7\. ")
    for m in re.finditer(r"^\| (R\d+b?) \| (.*?) \| (.*?) \|\s*$", sec6, re.M):
        rules[m.group(1)] = {"kind": "release", "section": "6", "text": "%s -> %s" % (m.group(2), m.group(3))}
    fm = re.search(r"^\| Failure path \|.*$\n\| :--.*$\n((?:\|.*\n)+)", sec6, re.M)
    if fm:
        for i, ln in enumerate([x for x in fm.group(1).split("\n") if x.startswith("|")], 1):
            c = _cells(ln)
            rules["F%d" % i] = {"kind": "failure", "section": "6", "text": "%s -> %s" % (c[0], c[1])}
    for m in re.finditer(r"^\| (S\d+b?) \| (AUQ|Stop) \| (.*?) \| (.*?) \|\s*$", text, re.M):
        rules[m.group(1)] = {"kind": "stage", "section": "9", "text": "%s: %s -> %s" % (m.group(2), m.group(3), m.group(4))}
    cm = re.search(r"^Constants \(library\):(.*)$", sec6, re.M)
    if cm:
        for m in re.finditer(r"`([A-Z_]+) = ([^`]+)`", cm.group(1)):
            rules["CONST:" + m.group(1)] = {"kind": "constant", "section": "6", "text": "%s = %s" % (m.group(1), m.group(2))}
    if os.path.exists(registry):
        for r in json.loads(_read(registry))["rules"]:
            rules[r["id"]] = {"kind": "prose", "section": r["section"], "text": r["anchor"]}
            if r["anchor"] not in text:
                drift.append(r["id"])
    return rules, drift


def collect_tests(tests_dir=TESTS):
    """({test id: file}, {test id: [marker rule tokens]}) over every test file under tests/option_pipeline."""
    ids, marks = {}, {}
    files = sorted(glob.glob(os.path.join(tests_dir, "**", "test_*.py"), recursive=True)
                   + glob.glob(os.path.join(tests_dir, "**", "smoke_*.py"), recursive=True))
    for f in files:
        try:
            src = _read(f)
            tree = ast.parse(src)
        except (OSError, SyntaxError):
            continue
        stem = os.path.splitext(os.path.basename(f))[0]
        for c in tree.body:
            if not isinstance(c, ast.ClassDef):
                continue
            for fn in c.body:
                if isinstance(fn, ast.FunctionDef) and fn.name.startswith("test"):
                    tid = "%s.%s.%s" % (stem, c.name, fn.name)
                    ids[tid] = os.path.relpath(f, tests_dir)
                    seg = ast.get_source_segment(src, fn) or ""
                    toks = []
                    for m in MARK_RE.finditer(seg):
                        # Rule ids start with an upper-case letter. The first token that does not (a lower-case word or a
                        # parenthesis) ends the list: the rest of the line is prose. A typo such as K999 is still a token.
                        for t in (x for x in re.split(r"[\s,;]+", m.group(1).strip()) if x):
                            if not t[0].isupper():
                                break
                            toks.append(t)
                    if toks:
                        marks[tid] = toks
    return ids, marks


def load_map(path=RULE_MAP):
    if not os.path.exists(path):
        return {"manual": {}, "derived": {}, "exempt": {}, "tags": {}}
    d = json.loads(_read(path))
    for k in ("manual", "derived", "exempt", "tags"):
        d.setdefault(k, {})
    return d


def norm_rule(tok, rules):
    if tok in rules:
        return tok
    if "CONST:" + tok in rules:
        return "CONST:" + tok
    return tok


def coverage(rules=None, tests=None, rmap=None):
    """(table, problems): table[rule] = {"tests": [...], "exempt": reason|None}; problems is a list of strings."""
    if rules is None:
        rules, drift = parse_design()
    else:
        drift = []
    ids, marks = tests or collect_tests()
    rmap = rmap or load_map()
    table = {r: {"tests": [], "exempt": rmap["exempt"].get(r), "killed": bool(rmap["derived"].get(r))} for r in rules}
    problems = ["anchor drift: %s" % r for r in drift]
    for src in ("manual", "derived"):
        for r, tl in rmap[src].items():
            if r not in rules:
                problems.append("rule_map %s names an unknown rule: %s" % (src, r))
                continue
            for t in tl:
                if t not in ids:
                    problems.append("rule_map %s: %s names a test that does not exist: %s" % (src, r, t))
                elif t not in table[r]["tests"]:
                    table[r]["tests"].append(t)
    for t, toks in marks.items():
        for tok in toks:
            r = norm_rule(tok, rules)
            if r not in rules:
                problems.append("marker in %s points to a rule that does not exist: %s" % (t, tok))
            elif t not in table[r]["tests"]:
                table[r]["tests"].append(t)
    for r in rmap["exempt"]:
        if r not in rules:
            problems.append("exempt names an unknown rule: %s" % r)
    for r, v in table.items():
        if not v["tests"] and not v["exempt"]:
            problems.append("rule has no test: %s (%s)" % (r, rules[r]["text"][:70]))
    return table, problems


def tally(rules, table):
    """Disjoint counts: killed by a mutant, mapped or marked only (no kill evidence), exempt, uncovered."""
    killed = sum(1 for r in rules if table[r]["tests"] and table[r]["killed"])
    marker = sum(1 for r in rules if table[r]["tests"] and not table[r]["killed"])
    exempt = sum(1 for r in rules if not table[r]["tests"] and table[r]["exempt"])
    return killed, marker, exempt, len(rules) - killed - marker - exempt


def report(rules, table):
    kinds = {}
    for r, v in rules.items():
        k = kinds.setdefault(v["kind"], [0, 0, 0])
        k[0] += 1
        if v["kind"] and table[r]["tests"]:
            k[1] += 1
        elif table[r]["exempt"]:
            k[2] += 1
    killed, marker, exempt, uncovered = tally(rules, table)
    lines = ["# Rule index", "", "%d rules: %d killed by a mutant, %d marker-or-map only (no kill evidence), %d exempt (no executable "
             "behaviour), %d uncovered." % (len(rules), killed, marker, exempt, uncovered), "",
        "| kind | rules | covered | exempt |", "|---|---|---|---|"]
    for k, (n, c, e) in sorted(kinds.items()):
        lines.append("| %s | %d | %d | %d |" % (k, n, c, e))
    lines += ["", "| rule | kind | section | rule text | tests | first tests / exemption |", "|---|---|---|---|---|---|"]

    def key(r):
        return (rules[r]["kind"], [(0, int(t), "") if t.isdigit() else (1, 0, t) for t in re.split(r"(\d+)", r) if t])
    for r in sorted(rules, key=key):
        v, t = rules[r], table[r]
        tail = ", ".join(x.split(".", 1)[1] if x.count(".") == 2 else x for x in t["tests"][:3]) if t["tests"] else (
            "EXEMPT: " + t["exempt"] if t["exempt"] else "**UNCOVERED**")
        lines.append("| %s | %s | %s | %s | %d | %s |" % (r, v["kind"], v["section"], v["text"].replace("|", "/")[:90], len(t["tests"]), tail))
    return "\n".join(lines) + "\n"


def suggest(rules, table, tests_dir=TESTS):
    """Candidate tests for uncovered rules: tests whose source mentions the rule id or its main words."""
    ids, _m = collect_tests(tests_dir)
    srcs = {}
    for tid, f in ids.items():
        stem, cls, fn = tid.split(".")
        p = os.path.join(tests_dir, f)
        text = _read(p)
        tree = ast.parse(text)
        for c in tree.body:
            if isinstance(c, ast.ClassDef) and c.name == cls:
                for x in c.body:
                    if isinstance(x, ast.FunctionDef) and x.name == fn:
                        srcs[tid] = ast.get_source_segment(text, x) or ""
    out = {}
    for r, v in table.items():
        if v["tests"] or v["exempt"]:
            continue
        key = r.split(":")[-1]
        pat = re.compile(r"\b%s\b" % re.escape(key)) if re.match(r"^[A-Za-z0-9_]+$", key) else None
        hits = [t for t, s in srcs.items() if (pat and pat.search(s)) or (pat and pat.search(t))][:6]
        out[r] = hits
    return out


MODEL_TEST = "test_option_pipeline_selfcheck_model.ModelAgainstHooks.test_seeds_0_to_43_match_real_hooks"


def derive(rmap, mutation_jsons, tags=None):
    """Fold kill evidence into rmap["derived"]: a test that failed on a mutant of rule X covers X. A mutant killed by the model
    stage is credited to the model test (seeds 0..43 are exactly the seeds of that stage)."""
    rows = {}
    for f in mutation_jsons:
        for r in json.loads(_read(f))["results"]:
            rows[r["id"]] = r
    rules, _d = parse_design()
    tags = tags if tags is not None else rmap["tags"]
    der = {}
    for r in rows.values():
        if not r.get("killed_by"):
            continue
        tests = [MODEL_TEST] if r["killed_by"] == "model" else [t for t in r.get("fail_ids", []) if t.count(".") == 2]
        for tag in r["rules"]:
            targets = list(tags.get(tag, []))
            if norm_rule(tag, rules) in rules:
                targets.append(norm_rule(tag, rules))
            for rule in targets:
                if rule in rules:
                    for t in tests:
                        der.setdefault(rule, [])
                        if t not in der[rule]:
                            der[rule].append(t)
    ids, _m = collect_tests()
    rmap["derived"] = {r: [t for t in tl if t in ids][:6] for r, tl in sorted(der.items())}
    return rmap


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("check")
    r = sp.add_parser("report")
    r.add_argument("--out")
    sp.add_parser("suggest")
    d = sp.add_parser("derive")
    d.add_argument("--json", nargs="+", required=True)
    a = ap.parse_args(argv)
    rules, drift = parse_design()
    rmap = load_map()
    if a.cmd == "derive":
        rmap = derive(rmap, a.json)
        with open(RULE_MAP, "w", encoding="utf-8") as f:
            json.dump(rmap, f, indent=1, sort_keys=True)
            f.write("\n")
        print("derived entries for %d rules" % len(rmap["derived"]))
        return 0
    table, problems = coverage(rules, collect_tests(), rmap)
    problems = ["anchor drift: %s" % x for x in drift] + [p for p in problems if not p.startswith("anchor drift")]
    if a.cmd == "report":
        text = report(rules, table)
        if a.out:
            with open(a.out, "w", encoding="utf-8") as f:
                f.write(text)
        print(text[:2500])
        return 1 if problems else 0
    if a.cmd == "suggest":
        for rule, hits in suggest(rules, table).items():
            print(rule, "|", rules[rule]["text"][:60], "|", ", ".join(hits))
        return 0
    for p in problems:
        print("PROBLEM:", p)
    k, m, e, u = tally(rules, table)
    print("%d rules, %d problems; killed-by-mutation %d, marker-only %d, exempt %d, uncovered %d" % (len(rules), len(problems), k, m, e, u))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
