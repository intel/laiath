#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Docs-contract checks for the S-591 validation-ladder harness surfaces
(plan.md `09-28-validation-ladder-debug-roi` WP4, cases V11/V12).

Run directly; exits non-zero on failure, prints `DOCS CONTRACT OK` on
success. This intentionally reads the DOCS, not just the code, so a doc
that drifts from `validation_lint.RULES` or drops a required anchor fails
loudly instead of silently.

Checks:
  1. `validation-testset.md` §7d rule-id table == `validation_lint.RULES` keys.
  2. `memory-formula.md` has a `## Non-interactive mode` section and its
     fenced `server:` example lints with zero `S*` errors.
  3. `.claude/agents/debug.md` schema lists layer/technique/est_cost_min/
     covers/expected_info.
  4. `.claude/agents/plan.md` contains a `Traceability` anchor.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import yaml

if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).parent
SCRIPTS_DIR = (HERE / "..").resolve()
REPO_ROOT = (HERE / ".." / ".." / "..").resolve()
sys.path.insert(0, str(SCRIPTS_DIR))

from validation_lint import GGUF_ANALYSIS_ANCHORS, RULES, lint_testset  # noqa: E402
from validation_status import _redteam_parse, _self_skip_reason  # noqa: E402

TESTSET_MD = REPO_ROOT / ".claude" / "commands" / "laiath" / "validation-testset.md"
MEMORY_FORMULA_MD = REPO_ROOT / ".claude" / "commands" / "laiath" / "memory-formula.md"
DEBUG_MD = REPO_ROOT / ".claude" / "agents" / "debug.md"
PLAN_MD = REPO_ROOT / ".claude" / "agents" / "plan.md"

RULE_ROW_RE = re.compile(r"^\|\s*([A-Z]\d+|[a-z][a-z0-9]*(?:-[a-z0-9]+)+)\s*\|")


def _read_doc(p: Path) -> str:
    parts = [p.read_text(encoding="utf-8")]
    refs_dir = p.parent / "references"
    if p.parent.name in ("laiath", "agents") and refs_dir.is_dir():
        for ref in sorted(refs_dir.glob(f"{p.stem}-*.md")):
            parts.append(ref.read_text(encoding="utf-8"))
    return "\n\n".join(parts)


def expect(cond: bool, msg: str) -> None:
    if not cond:
        print(f"FAIL: {msg}", file=sys.stderr)
        sys.exit(1)
    print(f"PASS: {msg}")


def _section(text: str, heading: str) -> str:
    """Slice `text` from a `### <heading>` (or `## <heading>`) line to the
    next `##`/`---` line."""
    lines = text.splitlines()
    start = None
    for i, line in enumerate(lines):
        if re.match(rf"^#{{1,4}}\s+{re.escape(heading)}", line):
            start = i + 1
            break
    expect(start is not None, f"{heading!r} heading found in {TESTSET_MD.name}")
    end = len(lines)
    for j in range(start, len(lines)):
        if lines[j].startswith("## ") or lines[j].strip() == "---":
            end = j
            break
    return "\n".join(lines[start:end])


def check_rule_table() -> None:
    text = _read_doc(TESTSET_MD)
    section = _section(text, "7d. Lint rules")
    doc_ids = {m.group(1) for line in section.splitlines() if (m := RULE_ROW_RE.match(line))}
    expect(bool(doc_ids), "§7d rule table has >=1 row")
    missing_in_doc = set(RULES.keys()) - doc_ids
    extra_in_doc = doc_ids - set(RULES.keys())
    expect(
        not missing_in_doc and not extra_in_doc,
        f"§7d rule ids == validation_lint.RULES keys "
        f"(missing_in_doc={sorted(missing_in_doc)}, extra_in_doc={sorted(extra_in_doc)})",
    )


def check_memory_formula() -> None:
    text = _read_doc(MEMORY_FORMULA_MD)
    expect(
        re.search(r"^##\s+Non-interactive mode", text, re.M) is not None,
        "memory-formula.md has a '## Non-interactive mode' section",
    )

    yaml_blocks = re.findall(r"```yaml\n(.*?)```", text, re.S)
    server_blocks = []
    for block in yaml_blocks:
        try:
            parsed = yaml.safe_load(block)
        except yaml.YAMLError:
            continue
        if isinstance(parsed, dict) and "server" in parsed:
            server_blocks.append(parsed["server"])
    expect(bool(server_blocks), "memory-formula.md has >=1 fenced `server:` yaml example")

    for server in server_blocks:
        testset = {
            "schema": "validation-testset/v2",
            "task_type": ["FE"],
            "cases": [
                {
                    "id": "DOC1",
                    "tier": "smoke",
                    "est_min": 1,
                    "new": False,
                    "run": {"cmd": "true"},
                    "pass": "n/a",
                    "server": server,
                }
            ],
        }
        errors, _warnings = lint_testset(testset)
        s_errors = [e for e in errors if e[0].startswith("S")]
        expect(
            not s_errors,
            f"memory-formula.md server: example lints with zero S* errors (got {s_errors})",
        )


def check_debug_md() -> None:
    text = _read_doc(DEBUG_MD)
    for field in ("layer", "technique", "est_cost_min", "covers", "expected_info"):
        expect(field in text, f"debug.md schema mentions `{field}`")


def check_plan_md() -> None:
    text = _read_doc(PLAN_MD)
    expect("Traceability" in text, "plan.md agent contains a `Traceability` anchor")
    for needle in ("Step 0: GGUF analysis", "gguf-analysis.md", "feature_gguf", "modelenable-tier-run.md",
                   "new-model-enable-conformance.md", "INDEX-kernel.md", "the doc only assesses impact"
                   ) + GGUF_ANALYSIS_ANCHORS + ("never ask for extra runs",
                   "Design-alignment checklist", "Name symbols, not line numbers", "design-alignment.md"):
        expect(needle in text, f"plan.md agent contains `{needle}`")


def check_newtest7_docs() -> None:
    claude = (REPO_ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    check = _read_doc(REPO_ROOT / ".claude" / "agents" / "check.md")
    blob = "\n".join(
        _read_doc(p) for p in (TESTSET_MD, PLAN_MD, REPO_ROOT / "CLAUDE.md")
    )
    for needle in ("validation_status.py probe", "--at-base", "bin-without-build",
                   "formula_ref", "probe: skip", "Re-estimate (final)"):
        expect(needle in blob, f"newtest7_docs_name_probe_lint: names `{needle}`")
    for needle in ("plan.md", "wp/", "contract-wrong", "after the last plan",
                   "DA-<n> OK <evidence>", "missing-alignment-checklist", "design-alignment.md"):
        expect(needle in check, f"check_agent_plan_targeted: check.md names `{needle}`")
    for needle in ("changes a plan §contract", "plan deviation"):
        expect(needle in claude, f"reaudit_conditional_wording: CLAUDE.md names `{needle}`")
    # summary lines the V07 evidence patterns match (printed last so `tail` keeps them)
    for name in ("newtest7_docs_name_probe_lint", "check_agent_plan_targeted", "reaudit_conditional_wording"):
        print(f"{name} ... ok")


ROUND6_FILES = (
    ".claude/commands/laiath/validation-testset.md",
    ".claude/agents/plan.md",
    ".claude/agents/red-team.md",
    ".claude/agents/check.md",
    ".claude/agents/debug.md",
    "CLAUDE.md",
    ".claude/hooks/protected-path-gate.py",
    ".claude/hooks/hook-compile-check.py",
    ".claude/hooks/implement-dispatch-gate.py",
    ".claude/hooks/post-testset-lint.py",
    ".claude/hooks/plan-write-gate.py",
    ".claude/hooks/inject-subagent-context.py",
    ".claude/agents/task-done-audit.md",
    ".laiath/scripts/tests/_test_validation_lint.py",
    ".laiath/scripts/tests/_test_validation_status.py",
    ".laiath/scripts/tests/_test_harness_docs_contract.py",
)
ROUND6_FIXTURE_DIRS = (
    ".laiath/scripts/tests/fixtures/round6",
    ".claude/hooks/tests/fixtures/round6",
    ".laiath/scripts/tests/fixtures/round7",
)
FORBIDDEN_HASHES = HERE / "fixtures" / "round6" / "forbidden_tokens.sha256"
TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{3,}")


def check_round6_docs() -> None:
    check = _read_doc(REPO_ROOT / ".claude" / "agents" / "check.md")
    debug = _read_doc(DEBUG_MD)
    claude = (REPO_ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    skill = _read_doc(TESTSET_MD)
    redteam = _read_doc(REPO_ROOT / ".claude" / "agents" / "red-team.md")
    for needle in ("CHECK-MODE: review", "CHECK-MODE: gate", "gate_clear", "GUARD-EDITED",
                   "REDTEAM-MISSING", "VALIDATION_FAIL", "check-findings.md", "integrity",
                   "R12 gate checklist", "LEAK-HITS 0", "GATE-REVIEW-CLEAR", "gate-results:", "with no sweep running"):
        expect(needle in check, f"check.md names `{needle}`")
    for needle in ("TESTSET-WRONG", "CANNOT-FIX"):
        expect(needle in debug, f"debug.md names `{needle}`")
    for needle in ("REDTEAM-FAILED", "CHECK-MODE: gate", "integrity", "goes to `debug` first",
                   "nothing else running", "Never TaskStop a sweep", "gate-results:"):
        expect(needle in claude, f"CLAUDE.md names `{needle}`")
    expect("TaskStop the background" not in claude, "CLAUDE.md no longer TaskStops a sweep")
    expect(re.search(r"^## 5b\. Adversarial coverage checklist", skill, re.M) is not None,
           "validation-testset.md has the §5b header")
    for needle in ("DEMAND", "ASSUMPTION", "REDTEAM-FAILED", "C-RT"):
        expect(needle in skill, f"validation-testset.md names C-RT keyword `{needle}`")
    expect("REDTEAM-FAILED" in redteam, "red-team.md names `REDTEAM-FAILED`")
    for needle in ("PLANNED", "UNPLANNED", "Scope additions:", "--accept path:", "`baseline` field"):
        expect(needle in check, f"check.md names planned-path `{needle}`")
    vs_src = (HERE.parent / "validation_status.py").read_text(encoding="utf-8")
    block = re.search(r"^_GUARD_PATHS = \((.*?)^\)", vs_src, re.M | re.S)
    guard_paths = re.findall(r"\"([^\"]+)\"", block.group(1)) if block else []
    expect(len(guard_paths) >= 1, "validation_status.py _GUARD_PATHS parsed")
    for gp in guard_paths:
        expect(gp in check, "check.md lists every _GUARD_PATHS entry")
    pm = re.search(r"^_PROTECTED_PREFIXES = \((.*?)\)", vs_src, re.M | re.S)
    prot_prefixes = re.findall(r"\"([^\"]+)\"", pm.group(1)) if pm else []
    expect(len(prot_prefixes) >= 1, "validation_status.py _PROTECTED_PREFIXES parsed")
    for pp in prot_prefixes:
        expect(pp in check, "check.md lists every _PROTECTED_PREFIXES entry")
    expect("Cargo.toml" in check, "check.md names `Cargo.toml` as protected")
    print("DOC planned-path-rule OK")


def check_no_retro_leak() -> None:
    """R11: no retro-specific engine symbol/knob in round-6 tracked files (hashed list)."""
    forbidden = {ln.strip() for ln in FORBIDDEN_HASHES.read_text(encoding="utf-8").splitlines() if ln.strip()}
    expect(bool(forbidden), "forbidden-token hash list is non-empty")
    files = [REPO_ROOT / f for f in ROUND6_FILES if (REPO_ROOT / f).is_file()]
    for extra_glob in (
        (REPO_ROOT / ".claude" / "commands" / "laiath" / "references").glob("validation-testset-*.md"),
        (REPO_ROOT / ".claude" / "agents" / "references").glob("*.md"),
        (REPO_ROOT / ".claude" / "rules").glob("*.md"),
    ):
        files += [p for p in sorted(extra_glob) if p.is_file()]
    for d in ROUND6_FIXTURE_DIRS:
        files += [p for p in (REPO_ROOT / d).rglob("*") if p.is_file() and p != FORBIDDEN_HASHES
                   and "__pycache__" not in p.parts]
    hits = 0
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        for tok in set(TOKEN_RE.findall(text)):
            if hashlib.sha256(tok.lower().encode()).hexdigest() in forbidden:
                hits += 1
                print(f"LEAK {path.relative_to(REPO_ROOT)}: forbidden token hash match (token withheld)",
                      file=sys.stderr)
    print(f"LEAK-SCAN files={len(files)} hits={hits}")
    selftest = os.environ.get("LAIATH_LEAK_SELFTEST_DIR")
    if selftest:
        sdir = Path(selftest)
        sfiles = [p for p in sdir.rglob("*") if p.is_file()] if sdir.is_dir() else []
        clean = 0
        for path in sfiles:
            text = path.read_text(encoding="utf-8", errors="replace")
            if not any(hashlib.sha256(t.lower().encode()).hexdigest() in forbidden for t in set(TOKEN_RE.findall(text))):
                clean += 1
        print(f"LEAK-SELFTEST files={len(sfiles)} clean_files={clean}")
    expect(hits == 0, "test_no_retro_leak: zero forbidden-token hits")


def test_no_retro_leak() -> None:
    check_no_retro_leak()


def check_hook_error_docs() -> None:
    agents = REPO_ROOT / ".claude" / "agents"
    check = _read_doc(agents / "check.md")
    audit = _read_doc(agents / "task-done-audit.md")
    for needle in ("HOOK-ERROR", "VALIDATION_FAIL hooks", "replay", "hook-replay.jsonl"):
        expect(needle in check, f"check.md names hook-error `{needle}`")
    for needle in ("Hook errors", "CONDITIONAL", "hook:"):
        expect(needle in audit, f"task-done-audit.md names `{needle}`")
    print("DOC hook-error-adjudication OK")


def check_low_standard() -> None:
    agents = REPO_ROOT / ".claude" / "agents"
    claude_md = (REPO_ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    check = _read_doc(agents / "check.md")
    audit = _read_doc(agents / "task-done-audit.md")
    for needle in ("LOW findings", "DEFERRED <class>", "own-round", "out-of-scope", "blocked"):
        expect(needle in claude_md, f"CLAUDE.md names LOW standard `{needle}`")
    expect("CLAUDE.md §8 *LOW findings*" in check, "check.md cites the LOW standard")
    for needle in ("CLAUDE.md §8 *LOW findings*", "LOW-DEFERRED", "check-findings.md"):
        expect(needle in audit, f"task-done-audit.md names LOW standard `{needle}`")
    print("DOC low-standard OK")


def test_low_standard() -> None:
    check_low_standard()


def check_round7_docs() -> None:
    agents = REPO_ROOT / ".claude" / "agents"
    check = _read_doc(agents / "check.md")
    redteam = _read_doc(agents / "red-team.md")
    debug = _read_doc(DEBUG_MD)
    plan = _read_doc(agents / "plan.md")
    implement = _read_doc(agents / "implement.md")
    skill = _read_doc(TESTSET_MD)
    claude_md = (REPO_ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    needles = (
        (check, "check.md", ("RT-CLEARED", "redteam <task> --verify", "CHECK-MODE: gate", "New-case landing",
                             "tests_catalog.csv", "landing_reason", "todo-nightly", "pr_todo.py", "NIGHTLY-TODO",
                             "Scope: <from>..<sha>", "## integrity <sha>", "FIX-READY")),
        # 2e1b23b78 moved recorded runs + promote out of check/implement: main promotes (CLAUDE.md fix loop),
        # runner makes the recorded runs (runner.md, checked below); implement ends a FIX brief with FIX-READY.
        (claude_md, "CLAUDE.md", ("first FAIL", "wp/FIX<n>.md", "LINT-TESTSET", "promote <task> --target")),
        (redteam, "red-team.md", ("VERDICT:", "RT-")),
        (debug, "debug.md", ("ENV-MISSING", "Recorded verification", "passes: 2", "passes_reason", "FAIL-FINAL", "no tie-break run", "passed vacuously")),
        (implement, "implement.md", ("Build+ULT stage", "FIX-READY", "Never `validation_status.py run`",
                                     "validation_status.py lint", "LINT-TESTSET")),
        (plan, "plan.md", ("--check-briefs", "L2-RT", "never recorded as a tolerated failure", "WP-BRIEF", "coverage map", "required_by",
                         "latency_reason", "todo-nightly", "Write each fact once", "never one whole-directory dep", "deps-catch-all")),
        (skill, "validation-testset.md", ("driver-without-selftest", "testset-over-budget", "reserve_rt",
                                          "extend V", "http_client_ref.py", "required_by", "case-without-required-by",
                                          "case-text-verbose", "lands_at", "new-case-without-landing",
                                          "Recorded verification", "passes: 2", "passes_reason", "pass_policy: explicit",
                                          "passes-invalid", "passes-signal-single", "passes-legacy-testset",
                                          "deterministic-deprecated", "sampling", "concurrency", "perf",
                                          "known-flaky", "cache-reuse", "external-service",
                                          "FAIL-FINAL", "no tie-break run", "latency_reason", "todo-nightly",
                                          "a path/counter/flag field the fallback cannot produce",
                                          "the refresh never stales a GPU case",
                                          "deps-catch-all", "test-only:", "gitignored", "arm-level")),
        ((REPO_ROOT / ".laiath" / "workflow.md").read_text(encoding="utf-8"), "workflow.md", ("pr_todo.py",)),
    )
    for text, name, items in needles:
        for needle in items:
            expect(needle in text, f"{name} names round-7 `{needle}`")
    runner = _read_doc(agents / "runner.md")
    expect("deterministic: true" not in debug + implement + skill, "no `deterministic: true` in debug/implement/skill docs")
    for text, name in ((runner, "runner.md"),):
        for needle in ("FAIL-FINAL", "no tie-break run", "passes_needed", "passes: 2", "passes_reason"):
            expect(needle in text, f"{name} names `{needle}`")
    expect(re.search(r"\bone\b[^\n]{0,80}research|research[^\n]{0,80}\bone\b", plan, re.I) is not None,
           "plan.md states the one-research rule")
    tmpl = {}
    for name, text in (("red-team.md", redteam), ("validation-testset.md", skill)):
        lines = [ln for ln in text.splitlines() if ln.startswith("DEMAND <")]
        expect(len(lines) == 1, f"{name} has exactly one DEMAND template line")
        tmpl[name] = lines[0]
        row = lines[0].replace("<category>", "back-compat").replace("<BLOCK|HIGH|MED|LOW>", "BLOCK").replace("RT-<id>", "RT-T1")
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "testset-redteam.md").write_text(row + "\n", encoding="utf-8")
            rows = _redteam_parse(Path(tmp))
        expect(len(rows) == 1 and rows[0]["id"] == "RT-T1" and rows[0]["sev"] == "BLOCK"
               and rows[0]["cat"] == "back-compat" and rows[0]["bucket"] == "dispose",
               f"{name} C-RT DEMAND template parses (category sev id)")
    expect(tmpl["red-team.md"] == tmpl["validation-testset.md"], "C-RT DEMAND template lines are equal")
    print("DOC round7 OK")


def check_infra_target() -> None:
    agents = REPO_ROOT / ".claude" / "agents"
    runner = _read_doc(agents / "runner.md")
    debug = _read_doc(DEBUG_MD)
    claude = (REPO_ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    testset = _read_doc(TESTSET_MD)
    for needle in ("INFRA-ABORT", "INFRA recovering", "timeout: 600000",
                   "re-run the same command once", "sleep-poll"):
        expect(needle in " ".join(runner.split()), f"runner.md has {needle!r}")
    for needle in ("target-down", "NEXT: run <same command>"):
        expect(needle in debug, f"debug.md has {needle!r}")
    sentence = [ln for ln in claude.splitlines() if "INCONCLUSIVE(target-down)" in ln]
    expect(len(sentence) == 1 and "--remaining" in sentence[0],
           "CLAUDE.md INCONCLUSIVE(target-down) sentence names --remaining")
    expect("target-down" in testset, "validation-testset.md lists target-down")
    expect("re-probe a down target" not in runner, "runner.md has no 're-probe a down target'")
    for name, text in (("runner.md", runner), ("debug.md", debug), ("CLAUDE.md", claude), ("validation-testset.md", testset)):
        for ln in text.splitlines():
            if "never be restarted" in ln:
                expect("built-in recovery" in ln, f"{name} restart rule carries the built-in-recovery qualifier")
    print("DOC infra-target OK")


def check_key_pending_docs() -> None:
    agents = REPO_ROOT / ".claude" / "agents"
    docs = {
        "CLAUDE.md": (REPO_ROOT / "CLAUDE.md").read_text(encoding="utf-8"),
        "runner.md": _read_doc(agents / "runner.md"),
        "debug.md": _read_doc(DEBUG_MD),
        "check.md": _read_doc(agents / "check.md"),
        "validation-testset.md": _read_doc(TESTSET_MD),
    }
    needles = (
        ("CLAUDE.md", ("reason=", "promote first", "KEY-REVIEW:", "key review first", "driver:", "def:",
                       "does not use up that once")),
        ("runner.md", ("(uncommitted: pending)", "reason=", "promote first", "key review first",
                       "report the line verbatim to main")),
        ("debug.md", ("(uncommitted: pending)", "reason=")),
        ("check.md", ("KEY-REVIEW:", "key review first", "driver:", "def:", "driver-snapshots",
                      "testset-edited", "driver-edited", "## integrity <sha>")),
        ("validation-testset.md", ("(uncommitted: pending)", "reason=", "validation-keys.json", "key_edits",
                                   "pending_reason", "other-key", "PROMOTED-KEYS", "promote first",
                                   "KEY-REVIEW:", "key review first", "driver:", "def:", "driver-snapshots",
                                   "testset-edited", "driver-edited")),
    )
    for name, items in needles:
        for needle in items:
            expect(needle in docs[name], f"{name} names key-pending `{needle}`")
    claude = docs["CLAUDE.md"]
    sent = [x for x in re.split(r"(?<=[.;])\s", claude) if "does not use up that once" in x]
    expect(any("--remaining" in x for x in sent), "CLAUDE.md `does not use up that once` sentence names --remaining")
    integ = [ln for ln in claude.splitlines() if "Integrity:" in ln]
    expect(any("driver:" in ln and "def:" in ln for ln in integ), "CLAUDE.md Integrity sentence names driver:/def:")
    key_para = [p for p in docs["check.md"].split("\n\n") if "Key review" in p]
    expect(any("testset-edited" in p and "driver-edited" in p and "## integrity <sha>" in p for p in key_para),
           "check.md Key review paragraph names testset-edited, driver-edited, ## integrity <sha>")
    for name, text in docs.items():
        # "nothing staged = no pin and no code gate" (CLAUDE.md fix loop) is the current rule, not the superseded one.
        expect("no code gate" not in text.replace("= no pin and no code gate", ""), f"{name} lacks superseded `no code gate`")
    print("DOC key-pending OK")


def _bullet_blocks(text: str, prefix: str) -> list[str]:
    """Return top-level bullets starting with `prefix`, joining `'  '`-indented continuation lines."""
    lines = text.splitlines()
    blocks: list[str] = []
    for idx, ln in enumerate(lines):
        if ln.startswith(prefix):
            parts = [ln.strip()]
            for cont in lines[idx + 1:]:
                if not cont.startswith("  "):
                    break
                parts.append(cont.strip())
            blocks.append(" ".join(parts))
    return blocks


def check_scope_flow() -> None:
    claude = (REPO_ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    agents_md = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    workflow = (REPO_ROOT / ".laiath" / "workflow.md").read_text(encoding="utf-8")
    kdoc = REPO_ROOT / "docs" / "harness" / "scope-stage.md"
    expect(kdoc.is_file(), "docs/harness/scope-stage.md exists")
    lines = [ln for ln in claude.splitlines() if "expensive): SCOPE" in ln]
    expect(len(lines) == 1, "CLAUDE.md has one standing-directive line starting with SCOPE")
    tiered = _bullet_blocks(claude, "- **Tiered model routing**")
    expect(len(tiered) == 1 and "expensive): SCOPE" in tiered[0], "CLAUDE.md has Tiered model routing block")
    ln = tiered[0][tiered[0].index("expensive): SCOPE"):]
    for needle in ("`scope` agent (opus)", "scope/scope.json", "laiath.scope/v2", "scope_validate.py", "plan L1 is gated"):
        expect(needle in ln, f"CLAUDE.md SCOPE line names `{needle}`")
    expect(ln.index("SCOPE") < ln.index("DESIGN"), "CLAUDE.md names SCOPE before DESIGN")
    phases = _bullet_blocks(agents_md, "- **Phases**")
    expect(len(phases) == 1 and "Scope" in phases[0] and phases[0].index("Scope") < phases[0].index("Design"),
           "AGENTS.md Phases names Scope before Design")
    cat = _bullet_blocks(agents_md, "- **Subagent Category**")
    expect(len(cat) == 1 and "`scope`" in cat[0], "AGENTS.md Subagent Category lists `scope`")
    expect("scope.json" in phases[0], "AGENTS.md Phases names scope.json")
    wf_norm = " ".join(workflow.split())
    expect("Scope — scope agent" in wf_norm and "scope.json" in wf_norm and "scope_validate.py" in wf_norm,
           "workflow.md Task Development Flow has a Scope step naming scope.json")
    expect(workflow.index("Scope — scope agent") < workflow.index("2. Design — plan agent"),
           "workflow.md Scope step precedes Design")
    print("docs-contract scope-flow ok")


def check_scope_duties() -> None:
    agents = REPO_ROOT / ".claude" / "agents"
    plan = _read_doc(PLAN_MD)
    redteam = _read_doc(agents / "red-team.md")
    check = _read_doc(agents / "check.md")
    skill = _read_doc(TESTSET_MD)
    needles = (
        (plan, "plan.md", ("scope.json", "C<n>", "scope-decision-flipped", "Reference borrow", "Reference conclusion", "scope-revision", "config_candidates.py")),
        (redteam, "red-team.md", ("scope.json", "scope:D<n>", "scope:C<n>", "scope:REF", "not built")),
        (check, "check.md", ("scope.json", "scope_validate.py", "--landed", "scope-conformance", "config_candidates.py <task> --diff", "FINDING config-matrix")),
    )
    for text, name, items in needles:
        for needle in items:
            expect(needle in text, f"{name} names scope duty `{needle}`")
    sec = _section(skill, "5b.")
    expect("config_dimensions" not in plan, "plan.md no longer names config_dimensions")
    expect("config_candidates.py" in sec, "validation-testset.md 5b reads dimensions from config_candidates.py")
    for tok in ("TQ", "SWA", "MTP", "UMA", "GDN"):
        expect(re.search(rf"{tok}", sec) is None, f"validation-testset.md 5b has no `{tok}` feature list")
    print("docs-contract scope-duties ok")

    scope = _read_doc(agents / "scope.md")
    for needle in ("title line", "requires", "never the deliverable itself", "line 1 `# <task",
                   "never put it in `non_requirement_lines`"):
        expect(needle in scope, f"scope.md names title/requires duty `{needle}`")
    expect("one component" in scope.lower() or "ONE component" in scope, "scope.md: parts that need each other share one component")
    expect("scope:D<n>" in redteam and "`requires` analysis" in redteam, "red-team.md scope:D<n> judges requires")
    expect("is not `done`" in redteam and "title-sourced deliverable whose `what` spans more than one title part is `DEMAND scope`" in redteam,
           "red-team.md judges every non-done research decision and multi-part title deliverables")
    for needle in ("when red-team failed (`REDTEAM-FAILED`), also judge each include deliverable's `requires` analysis",
                   "any title-sourced deliverable whose `what` spans more than one title part"):
        expect(needle in check, f"check.md fallback names `{needle[:60]}`")
    print("docs-contract scope-title-deps ok")

    implement = _read_doc(agents / "implement.md")
    expect("mechanically checkable" in plan and "print condition" in plan, "plan.md names a mechanically checkable why")
    expect("evidence-condition-weakened" in check and "never DEFERRED" in check, "check.md names evidence-condition-weakened, never DEFERRED")
    expect("never resolve it by loosening a driver" in implement, "implement.md names never loosening a driver or fixture")
    print("docs-contract evidence-condition ok")

    claude = (REPO_ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    agents_md = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    workflow = (REPO_ROOT / ".laiath" / "workflow.md").read_text(encoding="utf-8")
    stage = (REPO_ROOT / "docs" / "harness" / "scope-stage.md").read_text(encoding="utf-8")
    for name, text in (("CLAUDE.md", claude), ("workflow.md", workflow), ("scope-stage.md", stage)):
        low = text.lower()
        expect("heavy types (model-enable, feature-enable, untyped) always run scope" in low
               and "a light type has no scope stage" in low
               and "the recorded task type is the reason, not a skip line" in low,
               f"{name} states the task-type scope rule")
    for name, text in (("CLAUDE.md", claude), ("workflow.md", workflow), ("scope-stage.md", stage), ("scope.md", scope)):
        expect("scope/request.md" in text, f"{name} names scope/request.md for a task without prd.md")
    for needle in ("`done`", "`none-found`", "`not-needed`", "reason"):
        expect(needle in scope, f"scope.md names research decision {needle}")
    for name, text in (("CLAUDE.md", claude), ("AGENTS.md", agents_md), ("workflow.md", workflow),
                       ("scope-stage.md", stage), ("scope.md", scope)):
        expect("SCOPE-SKIP" not in text, f"{name} has no SCOPE-SKIP")
    print("docs-contract scope-mandatory ok")


def check_ref_repos() -> None:
    scope = _read_doc(REPO_ROOT / ".claude" / "agents" / "scope.md")
    stage = (REPO_ROOT / "docs" / "harness" / "scope-stage.md").read_text(encoding="utf-8")
    for needle in ('"registry": "missing"', "REF-REPOS-MISSING", "ref_repos.py init", "--pin <task>/scope/reference-repos.json"):
        expect(needle in scope, f"scope.md step 5 names `{needle}`")
    step6 = scope.split("5. **Reference repos.**", 1)[-1].split("6. **ref_research", 1)[0]
    expect("write the line `REF-REPOS-MISSING:" in step6, "scope.md step 5 tells scope to write REF-REPOS-MISSING itself")
    expect("init` with no links" in step6, "scope.md step 5 runs init with no links")
    expect("re-dispatches scope" in step6, "scope.md step 5 names main's re-dispatch")
    expect('"repos": []' in scope and "`skipped`" in scope, "scope.md step 6 skipped text names `\"repos\": []`")
    for needle in ("reference-repos.example.json", "gitignore", "<task>/scope/reference-repos.json"):
        expect(needle in stage, f"scope-stage.md names `{needle}`")
    for name, text in (("scope.md", scope), ("scope-stage.md", stage)):
        expect(re.search(r"llama\.cpp|sglang|vllm", text) is None, f"{name} names no real repo id")
    print("docs-contract ref-repos ok")


def check_no_feature_tokens() -> None:
    reg = yaml.safe_load((REPO_ROOT / "docs" / "features" / "feature-registry.yaml").read_text(encoding="utf-8"))
    rows = reg if isinstance(reg, list) else next((v for v in reg.values() if isinstance(v, list)), [])
    ids = {r["feature_id"] for r in rows if isinstance(r, dict) and r.get("feature_id")}
    props = json.loads((REPO_ROOT / "docs" / "features" / "platform-properties.json").read_text(encoding="utf-8"))
    ids |= {p["id"] for p in props.get("properties", [])}
    expect(ids, "registry/property ids loaded")
    files = [REPO_ROOT / ".claude" / "agents" / n for n in ("scope.md", "plan.md", "red-team.md", "check.md")]
    files += [REPO_ROOT / "docs" / "harness" / "scope-stage.md"]
    files += [TESTSET_MD] + [REPO_ROOT / ".laiath" / "scripts" / n for n in ("scope_validate.py", "validation_lint.py", "validation_status.py")]
    for f in files:
        text = _read_doc(f)
        for fid in sorted(ids):
            expect(re.search(r"[`\"']" + re.escape(fid) + r"[`\"']", text) is None, f"{f.name} hardcodes feature/property id `{fid}`")
    print("docs-contract no-feature-tokens ok")


def check_scope_conclusions() -> None:
    scope = _read_doc(REPO_ROOT / ".claude" / "agents" / "scope.md")
    stage = (REPO_ROOT / "docs" / "harness" / "scope-stage.md").read_text(encoding="utf-8")
    for needle in ("conclusions chapter", "laiath.scope/v2", "must_do", "not_done", "no_dependency", "reference",
                   "assumptions", "deferred", "never left to a later stage", "auto-decide.md",
                   "missing", "why_user_only", "options", "default", "--seal", "property_ids", "platform-properties.json"):
        expect(needle in scope, f"scope.md names conclusions duty `{needle}`")
    retired = "config-dimensions" + ".json"
    expect(retired not in scope, "scope.md does not name the retired dimension file")
    expect("Config dimensions" not in scope, "scope.md has no Config dimensions step")
    expect("write no route-user item" in scope, "scope.md: headless writes no route-user item")
    print("docs-contract scope-conclusions ok")
    expect("config-dimensions" + ".json" not in stage, "scope-stage.md does not name the retired dimension file")
    expect("platform-properties.json" in stage, "scope-stage.md names platform-properties.json")
    print("docs-contract scope-stage-doc ok")


def check_machine_facts_docs() -> None:
    scope = _read_doc(REPO_ROOT / ".claude" / "agents" / "scope.md")
    plan = _read_doc(PLAN_MD)
    step0 = scope.split("0. **Machine facts.**", 1)[1].split("\n", 1)[0] if "0. **Machine facts.**" in scope else ""
    expect(bool(step0), "scope.md has step 0 `0. **Machine facts.**`")
    for needle in ("machine_facts.py", "--parent", "--owner scope"):
        expect(needle in step0, f"scope.md step 0 line names `{needle}`")
    expect("0. **Machine facts.**" in scope and "1. **Read" in scope
           and scope.index("0. **Machine facts.**") < scope.index("1. **Read"),
           "scope.md step 0 comes before step 1")
    for needle in ("## Machine facts", "machine-facts"):
        expect(needle in plan, f"plan.md names machine facts duty `{needle}`")
    print("docs-contract machine-facts ok")


def check_deferred_route() -> None:
    agents = REPO_ROOT / ".claude" / "agents"
    plan = _read_doc(agents / "plan.md")
    check = _read_doc(agents / "check.md")
    scope = _read_doc(agents / "scope.md")
    stage = (REPO_ROOT / "docs" / "harness" / "scope-stage.md").read_text(encoding="utf-8")
    for needle in ("Deferred decisions", "plan_decision", "by: auto-decide", "ask-user", "auto-decide.md",
                   "only through Edit", "LAIATH_HEADLESS_GOAL=1", "scope default", "append-only"):
        expect(needle in plan, f"plan.md names deferred duty `{needle}`")
    for needle in ("scope-sealed-changed", "scope-seal-missing", "FINDING scope-conformance", "--headless", "never re-judged"):
        expect(needle in check, f"check.md names `{needle}`")
    for needle in ("conclusions.deferred", "missing", "why_scope_cannot", "design_will_have", "why_user_only", "--seal"):
        expect(needle in scope, f"scope.md names `{needle}`")
    for needle in ("conclusions.deferred", "scope.seal.json"):
        expect(needle in stage, f"scope-stage.md names `{needle}`")
    print("docs-contract deferred-route ok")


def check_deferred_route_main() -> None:
    wf = (REPO_ROOT / ".laiath" / "workflow.md").read_text(encoding="utf-8")
    claude = (REPO_ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    m = re.search(r"^1b\..*?(?=^\s*-->|\n\n)", wf, re.M | re.S)
    expect(m is not None, "workflow.md has step 1b")
    b = re.search(r"\*\*Tiered model routing\*\*.*?(?=^- \*\*|\Z)", claude, re.M | re.S)
    expect(b is not None, "CLAUDE.md has the Tiered model routing bullet")
    for name, text in (("workflow.md step 1b", " ".join(m.group(0).split())),
                       ("CLAUDE.md Tiered model routing", " ".join(b.group(0).split()))):
        for needle in ("never answers or auto-decides a deferred scope item", "do not block plan L1", "verbatim"):
            expect(needle in text, f"{name} names `{needle}`")
    print("docs-contract deferred-route-main ok")


def check_deferred_review() -> None:
    rt = _read_doc(REPO_ROOT / ".claude" / "agents" / "red-team.md")
    check = _read_doc(REPO_ROOT / ".claude" / "agents" / "check.md")
    for needle in ("scope:Q<n>", "deferral reason", "exclude", "prd.md"):
        expect(needle in rt, f"red-team.md names `{needle}`")
    expect("never re-judged" in check, "check.md: a plan_decision is never re-judged")
    print("docs-contract deferred-review ok")


def check_fixture_safety() -> None:
    """Design-, review- and writer-time fixture-safety rule (V08 rows docs:fixture-safety-*)."""
    agents = REPO_ROOT / ".claude" / "agents"
    docs = {
        "validation-testset.md": _read_doc(TESTSET_MD),
        "check.md": _read_doc(agents / "check.md"),
        "implement.md": _read_doc(agents / "implement.md"),
    }

    def line_of(name: str, start: str | None = None, contains: str | None = None) -> str:
        lines = docs[name].splitlines()
        for idx, ln in enumerate(lines):
            s = ln.strip()
            if s.startswith("- "):
                s = s[2:]
            if (start is not None and s.startswith(start)) or (contains is not None and contains in ln):
                start_i = idx
                while start_i > 0 and lines[start_i - 1].strip() and not re.match(r"^\s*(?:[-*]|\d+\.)\s", lines[start_i]):
                    start_i -= 1
                end_i = idx + 1
                while end_i < len(lines) and lines[end_i].strip() and not re.match(r"^\s*(?:[-*]|\d+\.|#{1,6})\s", lines[end_i]):
                    end_i += 1
                return " ".join(x.strip() for x in lines[start_i:end_i])
        expect(False, f"{name}: rule line ({start or contains}) found")
        return ""

    design = line_of("validation-testset.md", start="**fixture-safety:**")
    review = line_of("check.md", start="**fixture-safety:**")
    spawn_rule = line_of("validation-testset.md", contains="Driver spawn rule")
    writer = {
        "validation-testset.md": design,
        "check.md": review,
        "implement.md": line_of("implement.md", contains="terminate by construction"),
    }
    expect("terminate by construction" in docs["implement.md"], "implement.md carries `terminate by construction`")
    for name, text in docs.items():
        expect("PROC-CAP" not in text, f"{name}: no `PROC-CAP`")

    design_ok = all(t in design for t in ("GPU box", "by construction", "fork error", "timeout"))
    expect(design_ok, "validation-testset.md fixture-safety line has GPU box/by construction/fork error/timeout")
    review_ok = all(t in review for t in ("FINDING HIGH", "mutual", "spawn loop", "BASH_SOURCE", "__file__",
                                          "<task>/scenarios", "untracked"))
    expect(review_ok, "check.md fixture-safety line has its review tokens")
    wr = list(writer.values())
    writer_ok = all("terminate by construction" in w and "mutual" in w and "spawn loop" in w for w in wr)
    writer_ok = writer_ok and "before the first run" in writer["implement.md"]
    writer_ok = writer_ok and all("small cap" not in w for w in wr + [spawn_rule])
    expect(writer_ok, "writer rule lines: tokens present, no `small cap`")

    tail = review.split("Regex set (Python re):", 1)
    expect(len(tail) == 2, "check.md fixture-safety line carries `Regex set (Python re):`")
    spans = re.findall(r"`([^`]+)`", tail[1])
    expect(len(spans) == 5, f"regex set has exactly five spans (got {len(spans)})")
    pats = [re.compile(s) for s in spans]
    pos = ['bash $0 a', 'exec "$0"', 'bash "${BASH_SOURCE[0]}" x', 'subprocess.run([sys.executable, __file__])',
           '& $PSCommandPath', 'call %~f0']
    neg = ['cd "$(dirname "$BASH_SOURCE")"', 'echo usage: $0', 'cd %~dp0']
    expect(all(any(p.search(x) for p in pats) for x in pos), "regex union matches every positive corpus line")
    expect(not any(p.search(x) for p in pats for x in neg), "regex union matches no negative corpus line")

    print("ROW docs:fixture-safety-design OK")
    print("ROW docs:fixture-safety-review OK")
    print("ROW docs:fixture-safety-writer OK")
    print("ROW docs:fixture-safety-regex OK")
    print("V08-OK")


def check_gguf_plan_md() -> None:
    text = _read_doc(PLAN_MD)
    for needle in ("### Step 0: GGUF analysis", "GGUF-ANALYSIS: .laiath/tasks/<task>", "read and cite",
                   "never rewrite", "fills only the missing headings", "omit a heading",
                   "a [PLAN BUDGET] deny means: write gguf-analysis.md with what you have and return", "never writes plan.md",
                   "by path", "-GGUF", "older tasks: ME or feature_gguf"):
        expect(needle in text, f"plan.md names gguf phrase `{needle}`")
    print("docs-contract gguf-plan-md ok")


def check_gguf_scope_md() -> None:
    text = _read_doc(REPO_ROOT / ".claude" / "agents" / "scope.md")
    for needle in ("gguf-analysis.md", "gguf_analysis", "GGUF-ANALYSIS-NEEDED",
                   "an ME task or an FE that loads its own weights", 'gguf_analysis: "none"'):
        expect(needle in text, f"scope.md names gguf phrase `{needle}`")
    print("docs-contract gguf-scope-md ok")


def check_gguf_mirrors() -> None:
    claude = (REPO_ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    agents = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    workflow = (REPO_ROOT / ".laiath" / "workflow.md").read_text(encoding="utf-8")
    stage = (REPO_ROOT / "docs" / "harness" / "scope-stage.md").read_text(encoding="utf-8")
    for name, text, needle in (
            ("CLAUDE.md", claude, "GGUF ANALYSIS → `plan` agent (opus) in GGUF-analysis mode"),
            ("CLAUDE.md", claude, "main never writes"),
            ("CLAUDE.md", claude, "SCOPE → `scope` agent (opus)"),
            ("AGENTS.md", agents, "GGUF analysis → Scope"),
            ("workflow.md", workflow, "GGUF analysis stage runs first"),
            ("scope-stage.md", stage, "after the GGUF analysis stage")):
        expect(needle in text, f"{name} names gguf phrase `{needle}`")
    expect("before GGUF Step 0" not in stage, "scope-stage.md no longer says `before GGUF Step 0`")
    print("docs-contract gguf-mirrors ok")


def check_research_flow_mirrors() -> None:
    claude = (REPO_ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    agents = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    workflow = (REPO_ROOT / ".laiath" / "workflow.md").read_text(encoding="utf-8")
    flow = (REPO_ROOT / ".claude" / "commands" / "laiath" / "research-flow.md").read_text(encoding="utf-8")
    research = (REPO_ROOT / ".claude" / "agents" / "research.md").read_text(encoding="utf-8")
    audit = (REPO_ROOT / ".claude" / "agents" / "task-done-audit.md").read_text(encoding="utf-8")
    expect("### Research Flow (research-only tasks)" in workflow, "workflow.md has the Research Flow heading")
    lines = workflow.splitlines()
    for name in ("Frame", "Synthesize", "Read", "Check", "Review", "Promote"):
        expect(any(re.match(r"R[1-6] " + name + r"\s", ln) for ln in lines), f"workflow.md has phase line `{name}`")
    for key, needle in (("R5", "logs the R4 verdict"), ("R6", "type: report")):
        expect(any(ln.startswith(key + " ") and needle in ln for ln in lines),
               f"workflow.md {key} line contains `{needle}`")
    for needle in ("RESEARCH-RECON:", "RESEARCH-READ:", "RESEARCH-SYNTH:", "one question at a time",
                   "interactive only", "LAIATH_HEADLESS_GOAL", "research-brief.md", "research-report.md",
                   "task-done-audit", "Skill/Knowledge Audit", "docs/models/", "task.py start", "type: report",
                   "Explicitly asked: judge, compare and recommend.",
                   "re-dispatch RESEARCH-SYNTH with the gaps"):
        expect(needle in flow, f"research-flow.md contains `{needle}`")
    expect("/laiath:research-flow" in claude, "CLAUDE.md points to /laiath:research-flow")
    expect("/laiath:research-flow" in agents, "AGENTS.md points to /laiath:research-flow")
    expect("Research-task mode" in research, "research.md contains `Research-task mode`")
    expect("EXEMPT (research task: no code change)" in audit,
           "task-done-audit.md contains the EXEMPT research line")
    print("docs-contract research-flow-mirrors ok")


def check_gguf_stale() -> None:
    scope = _read_doc(REPO_ROOT / ".claude" / "agents" / "scope.md")
    stage = (REPO_ROOT / "docs" / "harness" / "scope-stage.md").read_text(encoding="utf-8")
    expect("GGUF-ANALYSIS-STALE" in scope, "scope.md names `GGUF-ANALYSIS-STALE`")
    expect("delete gguf-analysis.md" in stage, "scope-stage.md names `delete gguf-analysis.md`")
    print("docs-contract gguf-stale ok")


def check_r8_build_ult_docs() -> None:
    agents = REPO_ROOT / ".claude" / "agents"
    claude = (REPO_ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    workflow = (REPO_ROOT / ".laiath" / "workflow.md").read_text(encoding="utf-8")
    implement = _read_doc(agents / "implement.md")
    debug = _read_doc(DEBUG_MD)
    check = _read_doc(agents / "check.md")
    skill = _read_doc(TESTSET_MD)
    plan = _read_doc(PLAN_MD)
    positive = (
        (claude, "CLAUDE.md", (
            "loop Build+ULT stage: after every fix (a `debug` patch or a FIX brief's `FIX-READY:`) and before fix-verify, main reopens the task's Build+ULT item",
            "green -> fix-verify;",
            "the regression sweep runs e2e testset cases only; ULT regression is the loop Build+ULT",
            "implement on a WP or `wp/FIX<n>.md` brief writes code and its `## ULT` rows and runs no test and no lint",
            "comes back from the stage as `NOT-MINE: FAIL -> debug <log>`",
            "a ULT failure's fix proof is the stage re-run",
            "the Build+ULT stage reports a testset-side finding as `LINT-TESTSET <id> <rule>` for the next `plan` spawn",
            "the plan spawn that writes a testset clears `validation_status.py lint`",
            "(debug, or the exec agent with `FIX-VERIFY:`)",
            "fix-verify stage: run the fixed case alone",
        )),
        (workflow, "workflow.md", (
            "main reopens the stage item (`subtasks.py set <tN> pending`)",
            "implement `FIX-READY: <ids>` -> loop Build+ULT (a doc-only fix skips the loop Build+ULT) -> main dispatches the execution agent with `FIX-VERIFY: <ids>`",  # R9 T14 inserts the parenthesis
            "main dispatches ONE `implement` on `wp/WP-BUILD-ULT.md`",
            "When the stage is green main commits the WP work",
        )),
        (implement, "implement.md", (
            "no build, no test and no lint on a WP or FIX brief",
            "On the loop Build+ULT",
            # superseded by R11+R12 (ULT selection)
            "**Build+ULT stage.** On `wp/WP-BUILD-ULT.md`",
        )),
        (debug, "debug.md", ("**Loop Build+ULT first.**", "NEXT: build-ult <stage brief>")),
        (check, "check.md", ("implement runs none; `FIX-READY: <ids>`, then the loop Build+ULT runs them",)),
        (skill, "validation-testset.md", ("loop Build+ULT", "`run --stale` selects e2e testset cases only")),
        (plan, "plan.md", ("Drivers are linted by the Build+ULT stage",)),
    )
    negative = (
        (claude, "CLAUDE.md", ("a row it cannot get green comes back as", "keeps the fix-loop runs",
                               "the row's command run directly", "(debug, or implement on a FIX brief)",
                               "`implement` reports a testset-side finding")),
        (workflow, "workflow.md", ("once as a new item",)),
    )
    for text, name, needles in positive:
        norm_text = " ".join(text.split())
        for n in needles:
            if " ".join(n.split()) not in norm_text:
                print(f"R8 DOCS FAIL {name}: missing {n!r}", file=sys.stderr)
                sys.exit(1)
    for text, name, needles in negative:
        norm_text = " ".join(text.split())
        for n in needles:
            if " ".join(n.split()) in norm_text:
                print(f"R8 DOCS FAIL {name}: stale text present {n!r}", file=sys.stderr)
                sys.exit(1)


def check_r9_doc_only_skip_docs() -> None:
    agents = REPO_ROOT / ".claude" / "agents"
    claude = (REPO_ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    workflow = (REPO_ROOT / ".laiath" / "workflow.md").read_text(encoding="utf-8")
    debug = _read_doc(DEBUG_MD)
    check = _read_doc(agents / "check.md")
    skill = _read_doc(TESTSET_MD)
    positive = (
        (claude, "CLAUDE.md", (
            "doc-only skip (main row and loop): when every file the change touches",
            "is an added or modified `.md` file outside `laiath/`, `.claude/`, `.laiath/`, `skills/` and `.harness/`, is not `CLAUDE.md` or `AGENTS.md`, and is named in no `## ULT` row command of the task's briefs, main dispatches no Build+ULT stage",
            "(a report with no file list is not doc-only)",
            "--note \"doc-only: <files>\"",
            "in the loop it does not reopen the item and goes to fix-verify",
            "(a stage item cancelled `doc-only:` counts as closed)",
        )),
        (workflow, "workflow.md", (
            "A doc-only change (CLAUDE.md `doc-only skip`) gets no stage: main cancels the stage item with `doc-only: <files>` and commits the WP work.",
            "(a doc-only fix skips the loop Build+ULT)",
        )),
        (debug, "debug.md", ("A doc-only patch (CLAUDE.md `doc-only skip`) skips this step: go straight to the proof runs below.",)),
        (check, "check.md", ("whose reviewed delta touches a file outside CLAUDE.md's `doc-only skip` is a FINDING HIGH",)),
        (skill, "validation-testset.md", ("none for a doc-only fix, CLAUDE.md `doc-only skip`",)),
    )
    for text, name, needles in positive:
        norm_text = " ".join(text.split())
        for n in needles:
            if " ".join(n.split()) not in norm_text:
                print(f"R9 DOCS FAIL {name}: missing {n!r}", file=sys.stderr)
                sys.exit(1)


def check_scope_capabilities() -> None:
    text = _read_doc(REPO_ROOT / ".claude" / "agents" / "scope.md")
    for needle in ("Decide n/a vs include from evidence", "thinking and tool_calling are required",
                   "Never invent `excluded`", "Platforms are never pre-filled", "No numeric limits in scope",
                   "ME tasks write the capabilities table",
                   "Scope proposes the roadmap and asks the user to confirm it once"):
        expect(needle in text, f"scope.md names capability rule `{needle}`")
    print("scope-md capabilities-rules ok")


def check_capability_rules_exist() -> None:
    import scope_validate
    text = _read_doc(REPO_ROOT / ".claude" / "agents" / "scope.md")
    names = set(re.findall(r"scope-(?:capability|roadmap)-[a-z]+", text))
    expect(len(names) >= 1, "scope.md quotes at least one capability/roadmap rule name")
    for name in sorted(names):
        expect(name in scope_validate.RULES, f"scope.md rule name `{name}` is a key of scope_validate.RULES")
    print("docs-contract capability-rules-exist ok")


def check_epic_split_docs() -> None:
    plan = _read_doc(PLAN_MD)
    scope = _read_doc(REPO_ROOT / ".claude" / "agents" / "scope.md")
    for needle in ("epic-parent-mode", "stage-mode", "epic-invariant-da", "shared-decision-wrong",
                   "parent-plan-thick", "LAIATH_VALIDATION_BASE=", "meta.base_commit", "Stage mode"):
        expect(needle in plan, f"plan.md names epic split anchor `{needle}`")
    expect("--baseline" not in plan, "plan.md stage mode text has no --baseline")
    expect("stage-projection" in scope, "scope.md names `stage-projection`")
    print("docs-contract epic-split ok")


def check_staged_enable_agent_text() -> None:
    plan = _read_doc(PLAN_MD)
    scope = _read_doc(REPO_ROOT / ".claude" / "agents" / "scope.md")
    for needle in ("typed-task-mode", "task_types.default_mode", "task_types.orchestration", "analysis-summary.md",
                   "epic.py summary", "model_intake.py", "--converter-cmd", "exits 3", "expert_used_count",
                   "scope-directions", "capabilities.directions()", "conclusions.reference",
                   "acceptance_catalog.feature_entry", "acceptance_catalog.select", "`user_tests`", "user_quote",
                   "a target os other than windows or linux is refused"):
        expect(needle in scope, f"scope.md names staged-enable anchor `{needle}`")
    for needle in ("stage-prd-acceptance", "roofline-from-platform", "roofline_basis.py", "platform-derived.json",
                   "acceptance_catalog.select", "stage-io", "stage_io.py check", "orchestration-mode",
                   "task_types.orchestration", "expert_used_count", "60%"):
        expect(needle in plan, f"plan.md names staged-enable anchor `{needle}`")
    print("docs-contract staged-enable-agent-text ok")


def check_staged_enable_docs() -> None:
    cm = (REPO_ROOT / "docs" / "architecture" / "capability-model.md").read_text(encoding="utf-8")
    es = (REPO_ROOT / "docs" / "architecture" / "epic-summary.md").read_text(encoding="utf-8")
    for needle in ("17 nodes", "moe_expert_offload", "chunk_prefill", "cascaded_decode", "scheduler",
                   "api_gated: false", "Directions", "platform_profile.py", "ExecTarget", "trusted: false",
                   "a target os other than windows or linux is refused", "exits 3", "expert_used_count", "60%"):
        expect(needle in cm, f"capability-model.md names `{needle}`")
    expect("13 nodes" not in cm, "capability-model.md has no stale 13-node count")
    for needle in ("direct", "epic", "scope", "task_types.orchestration", "analysis-summary.md", "epic.py summary",
                   "stage_io.py check", "stage-io.json", "STAGE-IO", "exit 3", "expert_used_count", "60%", "S10"):
        expect(needle in es, f"epic-summary.md names `{needle}`")
    idx = (REPO_ROOT / ".harness" / "INDEX.md").read_text(encoding="utf-8")
    for name in ("staged-enable-tools", "platform-profile"):
        expect(f"tooling/{name}.yaml" in idx, f"INDEX.md lists {name}")
        expect((REPO_ROOT / ".harness" / "skills" / "definitions" / "tooling" / f"{name}.yaml").is_file(),
               f"{name}.yaml exists")
    sc = _read_doc(REPO_ROOT / ".claude" / "agents" / "scope.md")
    pl = _read_doc(REPO_ROOT / ".claude" / "agents" / "plan.md") + " " + _read_doc(REPO_ROOT / ".claude" / "agents" / "references" / "plan-epic-and-stage-modes.md")  # epic/stage detail lives in the plan reference card
    expect("perf_session_quote" in sc and "scope-perf-skip-noquote" in sc, "scope.md names the perf-session flag rule")
    for needle in ("perf-targets.yaml", "PERF_RATIO", "default_mode(scope.json)", "epic.py waive"):
        expect(needle in pl, f"plan.md names `{needle}`")
    expect("Two sessions per stage" in es, "epic-summary.md has the Two sessions per stage section")
    print("docs-contract staged-enable-docs ok")


def check_merged_mode_docs() -> None:
    plan = _read_doc(PLAN_MD) + " " + _read_doc(REPO_ROOT / ".claude" / "agents" / "references" / "plan-epic-and-stage-modes.md")  # epic/stage detail lives in the plan reference card
    es = (REPO_ROOT / "docs" / "architecture" / "epic-summary.md").read_text(encoding="utf-8")
    for needle in ("merged-mode", "session-merge.json", "merged-prd.md", "epic.py merge <task> first",
                   "default_mode(scope.json)"):
        expect(needle in plan, f"plan.md names merged-mode anchor `{needle}`")
    for needle in ("S5m", "epic.py merge"):
        expect(needle in es, f"epic-summary.md names `{needle}`")
    print("docs-contract merged-mode ok")


def check_r11_r12_docs() -> None:
    agents = REPO_ROOT / ".claude" / "agents"
    claude = (REPO_ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    workflow = (REPO_ROOT / ".laiath" / "workflow.md").read_text(encoding="utf-8")
    implement = _read_doc(agents / "implement.md")
    debug = _read_doc(DEBUG_MD)
    check = _read_doc(agents / "check.md")
    skill = _read_doc(TESTSET_MD)
    plan = _read_doc(PLAN_MD)
    rows = (
        ("T28", skill, "validation-testset.md", (
            "**ULT selection (every Build+ULT run, the first included).**",
            "a heavy case is never the first case that can catch a basic problem",
            "An existing test measured or estimated over 2 min is never a candidate",
            "total <= 5 min (U1 excluded)",
            "`none: <reason>`",
            "`ULT-SLOW <key> <s>s`",
            "covered_early_by:",
        ), ("the whole tier sums to at most 5 min",)),
        ("T29", skill, "validation-testset.md", (
            "tier0 case est_min > 5",
            "no tier-total cap for tier0, tier1 or tier2",
            "budget: {max_cases, reserve_rt}",
        ), (
            "Overrun is a **hard lint error** (rule B1/B2",
            "budget_min",
            "smoke_min",
            "B1/B2",
            "| B1 |",
            "| B2 |",
            "smoke budget",
            "smoke-budget",
        )),
        ("T30", skill, "validation-testset.md", ("(U1 + the ULT-ROWS rows + lint;",), ("(every ULT row + lint;",)),
        ("T31", claude, "CLAUDE.md", (
            "the Build+ULT stage runs U1 and the selected ULT rows (validation-testset §5c",
            "proves the fix on a light repro (<= 2 min) first",
        ), ("the Build+ULT stage runs its rows and",)),
        ("T32", claude, "CLAUDE.md", (
            "which runs U1, the rows of the dispatch's `ULT-ROWS:` line and",
        ), ("every stage row, every `## ULT` row of each",)),
        ("T33", workflow, "workflow.md", (
            "runs U1 and the ULT rows selected for the change (validation-testset §5c `ULT selection`)",
            "On the loop it runs U1 and the rows of the dispatch's `ULT-ROWS:` line",
        ), (
            "runs every WP's `## ULT` rows",
            "The stage also runs every `## ULT` row of each",
        )),
        ("T34", implement, "implement.md", (
            "one final pass re-runs every selected row",
            "`ULT-SLOW <key> <s>s`",
            "its rows are U1 plus the rows of the dispatch's `ULT-ROWS:` line",
            "`<stem>-U<n>`",
            "the loop Build+ULT runs them (`ULT-ROWS: FIX<n>`)",
        ), (
            "plus every `## ULT` row of each",
            "runs every `## ULT` row of each `wp/FIX<n>.md` brief",
            "then every row as written",
        )),
        ("T35", debug, "debug.md", (
            "**Heavy FAIL: light repro first.**",
            "NEXT: build-ult <stage brief> rows <tokens>",
            "REPRO-SMOKE",
            "REPRO: none",
        ), ("(every `## ULT` row of the WP and FIX briefs)",)),
        ("T36", check, "check.md", (
            "Its `## ULT` table is the fix's ULT selection",
            "fix every `ULT-*` warning on the FIX briefs",
        ), ()),
        ("T37", plan, "agents/plan.md", (
            "the rows are the WP's ULT selection (validation-testset §5c `ULT selection`)",
            "then the WPs' selected ULT rows copied, deduplicated;",
            "fix every `EST>50` problem and `ULT-*` finding",
        ), (
            "then the WPs' ULT rows copied;",
            "fix every `EST>50` and `ULT-LONG`.",
        )),
        ("T38", skill, "validation-testset.md", (
            "**Coverage-driven.**",
            "covers every pass criterion and every must-do scope item",
            "One case may cover several pass criteria or scope items",
            "A criterion's run-time need (short, or needs a long run) is one input to the tier0-vs-tier1/tier2 choice",
        ), ()),
    )
    for t, text, name, positive, negative in rows:
        norm_text = " ".join(text.split())
        for n in positive:
            expect(" ".join(n.split()) in norm_text, f"{name} names R11+R12 {t} `{n}`")
        for n in negative:
            expect(" ".join(n.split()) not in norm_text, f"{name} drops R11+R12 {t} `{n}`")


def check_runtime_assumptions_docs() -> None:
    """The RA duty anchors are present in the five docs. Anchors only: no token
    list and no hash fixture; "no item text in the duty" is bound by the human
    read of check review (design-alignment DA-8)."""
    agents = REPO_ROOT / ".claude" / "agents"
    docs = [agents / "plan.md", agents / "red-team.md", agents / "runner.md", REPO_ROOT / "CLAUDE.md", TESTSET_MD]
    texts = {}
    for f in docs:
        text = _read_doc(f)
        texts[f.name] = text
        expect("## Runtime assumptions" in text, f"{f.name} carries the `## Runtime assumptions` anchor")
        expect("RT-OPEN RA-" in text, f"{f.name} carries the `RT-OPEN RA-` anchor")
        expect(re.search(r"(?<![A-Za-z0-9_])ra:", text) is not None, f"{f.name} carries the `ra:` anchor")
    expect("RT-OPEN RA-FORM" in texts["plan.md"], "plan.md carries `RT-OPEN RA-FORM`")
    fallback = _section(texts[TESTSET_MD.name], "Fallback rule")
    expect("RT-OPEN RA-FORM" in fallback, "validation-testset.md Fallback rule carries `RT-OPEN RA-FORM`")
    expect("tool error denies" in fallback, "validation-testset.md Fallback rule states the RA tool-error exception")
    print("docs-contract runtime-assumptions ok")


def check_prep_docs() -> None:
    """The prep-stage rule text: skill, CLAUDE.md and AGENTS.md carry the order, the
    one-shot rule and the dispatch sentence. WP4b adds the plan/check/red-team/runner rows."""
    skill = _read_doc(TESTSET_MD)
    ladder = _section(skill, "5c. Test tiers and methodology")
    expect("- `prep` = a one-shot e2e measurement" in skill, "skill tier ladder names tier `prep`")
    expect("ULT -> prep -> tier0 -> tier1 -> tier2" in skill, "skill carries the order `ULT -> prep -> tier0 -> tier1 -> tier2`")
    expect("ULT -> tier0 -> tier1 -> tier2" not in skill and "ULT → tier0 → tier1 → tier2" not in skill, "skill has no order without prep")
    expect("It is one-shot: one PASS record at any commit satisfies it" in skill, "skill states the prep one-shot rule")
    expect("`wp/WP-BUILD-ULT-<k>.md`" in ladder, "skill §5c names the per-phase Build+ULT stage brief")
    for rule in ("prep-wp", "prep-after"):
        expect(f"| {rule} | error" in skill, f"skill lint table has the `{rule}` row")
    expect("is not counted tier0-red" not in skill, "skill has no stale `is not counted tier0-red` wording")
    print("docs-contract prep-skill ok")

    claude = " ".join((REPO_ROOT / "CLAUDE.md").read_text(encoding="utf-8").split())
    sentence = (
        "a case that proves an earlier implement phase before the tier0 sweep is `tier: prep` with `wp:`; "
        "once that phase's WPs are completed, main dispatches that phase's Build+ULT stage (`wp/WP-BUILD-ULT-<k>.md`) "
        "and then the exec agent for `run <task> --tier prep` (no `AD-HOC-SWEEP:` line) on the working tree; "
        "a prep PASS is one-shot: it stands at any later commit, is never stale or re-run, and the result gate accepts it"
    )
    expect("ULT -> prep -> tier0 -> tier1 -> tier2" in claude, "CLAUDE.md carries the order with prep")
    expect("ULT -> tier0 -> tier1 -> tier2" not in claude, "CLAUDE.md has no order without prep")
    expect(sentence in claude, "CLAUDE.md carries the prep dispatch sentence")
    expect("`run <task> --tier prep` is exempt and needs no such line" in claude, "CLAUDE.md exempts `--tier prep` from AD-HOC-SWEEP")
    expect("(`ra`, `probe`, `run --at-base`, `run <task> --tier prep`)" in claude, "CLAUDE.md Round-6 allow list gains `run <task> --tier prep`")
    expect("is not counted tier0-red" not in claude, "CLAUDE.md has no stale `is not counted tier0-red` wording")
    print("docs-contract prep-claude ok")

    agents_md = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    phases = _bullet_blocks(agents_md, "- **Phases**")
    expect(len(phases) == 1, "AGENTS.md has one Phases line")
    expect("Validate (prep -> tier0 -> tier1 -> tier2)" in phases[0], "AGENTS.md Validate phase lists prep before tier0")
    print("docs-contract prep-agents ok")

    agents = REPO_ROOT / ".claude" / "agents"
    plan_txt = _read_doc(agents / "plan.md")
    for needle in (
        "every case that must run before the tier0 sweep",
        "`tier: prep` with `wp:`",
        "`wp/WP-BUILD-ULT-<k>.md`",
        "`run <task> --tier prep`",
        "A WP that is registered after the sweeps owns no tier0 case",
    ):
        expect(needle in plan_txt, f"plan.md names `{needle}`")
    print("docs-contract prep-plan ok")

    check_txt = _read_doc(agents / "check.md")
    for needle in (
        "runs before tier0 but is not tier: prep",
        "tier-methodology",
        "its PASS record from an earlier commit (`one_shot` in its status entry) is gate-ready",
    ):
        expect(needle in check_txt, f"check.md names `{needle}`")
    print("docs-contract prep-check ok")

    rt_txt = _read_doc(agents / "red-team.md")
    for needle in (
        "**Prep tier.**",
        "is scheduled before tier0 but not tier: prep",
        "`DEMAND tier-methodology HIGH RT-<id>",
    ):
        expect(needle in rt_txt, f"red-team.md names `{needle}`")
    print("docs-contract prep-redteam ok")

    runner_txt = _read_doc(agents / "runner.md")
    for needle in (
        "`validation_status.py run <task-dir> --tier prep`",
        "needs no `AD-HOC-SWEEP:` line",
        "reported like `--tier tier0`",
    ):
        expect(needle in runner_txt, f"runner.md names `{needle}`")
    print("docs-contract prep-runner ok")


def check_feature_paths_docs() -> None:
    import scope_validate
    scope = _read_doc(REPO_ROOT / ".claude" / "agents" / "scope.md")
    plan = _read_doc(PLAN_MD)
    for needle in ("path_parts", "feature_modules", "paths_dropped", "never split a feature by module",
                   "AR -> spec_solo -> batch", "docs/architecture/feature-enable-paths.md",
                   "scope-path-form", "scope-path-cover", "scope-path-order", "8-row"):
        expect(needle in scope, f"scope.md names `{needle}`")
    for needle in ("parts=<stage path_parts>", "feature modules", "basis: ratio", "passes: 2",
                   "epic.py context", "N x M", "equivalence"):
        expect(needle in plan, f"plan.md names `{needle}`")
    for name in ("scope-path-form", "scope-path-cover", "scope-path-order"):
        expect(name in scope_validate.RULES, f"`{name}` is a key of scope_validate.RULES")
    doc = (REPO_ROOT / "docs" / "architecture" / "feature-enable-paths.md").read_text(encoding="utf-8")
    for part in ("ar", "spec_solo", "cb_ar", "cb_spec"):
        expect(re.search(rf"^## {part}\s*$", doc, re.M) is not None, f"feature-enable-paths.md has heading `## {part}`")
    expect("The user's feature scoring table is the reference" in doc, "feature-enable-paths.md has the score-source sentence")
    expect("fe-path-registry" in doc, "feature-enable-paths.md names `fe-path-registry`")
    print("docs-contract feature-paths ok")


def check_fe_path_mode_docs() -> None:
    """FE single-session path mode (task 12-08-fe-single-session, WP4a): docs name the tool surface."""
    docs = {rel: _read_doc(REPO_ROOT / rel) for rel in (
        "docs/architecture/feature-enable-paths.md",
        "docs/architecture/epic-summary.md",
        ".claude/agents/scope.md",
        ".claude/commands/laiath/validation-testset.md",
    )}
    paths_doc = docs["docs/architecture/feature-enable-paths.md"]
    es = docs["docs/architecture/epic-summary.md"]
    scope = docs[".claude/agents/scope.md"]
    skill = docs[".claude/commands/laiath/validation-testset.md"]
    for needle in ("epic.py path-start", "--rebuild", "--mode", "path-handoff.json", "PATH-DONE", "fe-path-ar"):
        expect(needle in paths_doc, f"feature-enable-paths.md names `{needle}`")
    for needle in ("S5p", "S6p", "S10p", "path-handoff.json", "--mode", "chosen_mode"):
        expect(needle in es, f"epic-summary.md names `{needle}`")
    for needle in ("parts_dropped", "scope-path-drop-evidence", "scope-path-perf-skip-noquote", "epic.py path-start"):
        expect(needle in scope, f"scope.md names `{needle}`")
    expect("path-future-case" in skill, "validation-testset reference names `path-future-case`")
    moved = [ln for ln in paths_doc.splitlines() if "fe-path-spec-solo-speedup" in ln and "quality" in ln]
    expect(any("passes: 2" in ln for ln in moved), "feature-enable-paths.md: ratio entries moved to quality stay `passes: 2` on the same line")
    expect("passes: 2" in es, "epic-summary.md names `passes: 2` for the moved ratio entries")
    expect("always has a path roadmap" in paths_doc or "FE scope always has a path roadmap" in paths_doc,
           "feature-enable-paths.md keeps the always-a-roadmap sentence")
    for name, text in (("feature-enable-paths.md", paths_doc), ("epic-summary.md", es), ("scope.md", scope)):
        expect("FE always epic" not in text and "never skips its perf session" not in text,
               f"{name} has no stale FE-always-epic / path-never-skips-perf sentence")
    card = _read_doc(REPO_ROOT / ".claude/agents/references/plan-epic-and-stage-modes.md")
    for needle in ("path-session-mode", "chosen_mode", "PATH-SESSION:", "path-case-unowned", "WP-BUILD-ULT-<sid>p"):
        expect(needle in card, f"plan-epic-and-stage-modes.md names `{needle}`")
    expect("LAIATH_VALIDATION_BASE" in card and "Never export `LAIATH_VALIDATION_BASE` in path mode" in card,
           "plan card says never export LAIATH_VALIDATION_BASE in path mode")
    agents_md = _read_doc(REPO_ROOT / "AGENTS.md")
    expect("path-mode task whose cursor is a perf session (`task_types.session_of == perf`)" in agents_md,
           "AGENTS.md perf-ready exception names the path-mode cursor perf session")
    expect("epic.py perf-followup <task>" in agents_md, "AGENTS.md names the path form `epic.py perf-followup <task>`")
    exc = "path-mode task whose cursor is a perf session (`task_types.session_of == perf`)"
    for rel in (".claude/agents/profiling.md", ".claude/agents/kernel-perf-optimization.md"):
        expect(exc in _read_doc(REPO_ROOT / rel), f"{rel} perf-ready exception names the path-mode cursor perf session")
    expect(exc in _read_doc(REPO_ROOT / ".claude/agents/kernel-perf-optimization.md").split("**Exception:**")[0],
           "kernel-perf-optimization.md header exception names the path-mode cursor perf session")
    debug_md = _read_doc(REPO_ROOT / ".claude/agents/debug.md")
    expect("in a path-mode task, for a case owned by a perf session" in debug_md,
           "debug.md at-base lift is keyed on a case owned by a perf session in path mode")
    print("docs-contract fe-path-mode ok")


def check_preflight_docs() -> None:
    for rel, needles in (
        (".claude/agents/scope.md", ("host-ready.json", "host_ready.py", "weights-fit.json", "weights_fit.py",
                                       "scope-fit-unsettled", "scope-roadmap-deviation", "deviation_reason", "measure first",
                                       "scope-device-unknown", "gpu_model", "machine_facts.py")),
        (".laiath/workflow.md", ("host_ready.py", "S0b", "exec_adapter.py")),
        (".claude/agents/runner.md", ("exec_adapter.py",)),
        ("docs/architecture/epic-summary.md", ("S0b",)),
        ("skills/pipeline/remote-build-test.md", ("exec_target.py",)),
    ):
        text = _read_doc(REPO_ROOT / rel)
        for needle in needles:
            expect(needle in text, f"{rel} names `{needle}`")
    print("docs-contract preflight ok")


def check_perf_offer_docs() -> None:
    kernel_agents = (".claude/agents/profiling.md", ".claude/agents/kernel-perf-optimization.md")
    needles = (
        ("an epic perf child whose quality child completed", ("AGENTS.md",) + kernel_agents),
        (
            "epic.py perf-followup",
            ("AGENTS.md", ".claude/agents/plan.md") + kernel_agents
            + ("docs/architecture/feature-enable-paths.md", "docs/architecture/epic-summary.md"),
        ),
        (
            "perf.followup",
            (".claude/agents/plan.md", ".claude/agents/kernel-perf-optimization.md",
             "docs/architecture/feature-enable-paths.md", "docs/architecture/epic-summary.md"),
        ),
        ("--run-result", (".claude/agents/kernel-perf-optimization.md", "docs/architecture/epic-summary.md")),
        ("HOTSPOT-TABLE:", (".claude/agents/profiling.md",)),
        ("PROFILE-TARGET", (".claude/agents/profiling.md",)),
        ("laiath/crates/laiath-kernels/", (".claude/agents/plan.md",)),
        # HOOK-CHANGE-TRIAGE 2026-12-19 perf-session run answer is the Workflow() request (AGENTS.md (a)) verdict: HOOK-WRONG
        ("no separate confirmation", ("docs/architecture/epic-summary.md",)),
        (
            "(a) confirms the user has explicitly asked to run the `kernel_optimizer` workflow before calling `Workflow()`",
            ("AGENTS.md",),
        ),
        ("never route a kernel-enablement, new-model, or new-feature task to either of them", ("AGENTS.md",)),
        ("new-model", kernel_agents),
        # no base-commit run in a perf session, per-case loop (DA-7)
        ("perf-hotspots-<metric>.md", (".claude/agents/profiling.md",)),
        # H4 / H5 (plan nonflop_roofline_1205): class breakdown, ceiling lines, decode launch track, unmodeled ops
        ("CEILING <metric>: gemm+attn at 100% -> X% of roofline", (".claude/agents/profiling.md",)),
        ("unmodeled", (".claude/agents/profiling.md",)),
        ("Step 0c — Track check", (".claude/agents/kernel-perf-optimization.md",)),
        (
            "perf.followup.rounds",
            (".claude/agents/kernel-perf-optimization.md", ".claude/agents/plan.md",
             "docs/architecture/epic-summary.md"),
        ),
        (
            "runs no",
            (".claude/agents/plan.md", ".laiath/scripts/epic.py", ".claude/commands/laiath/validation-testset.md",
             "docs/architecture/feature-enable-paths.md", "docs/architecture/epic-summary.md"),
        ),
        (
            "--at-base",
            (".claude/agents/plan.md", ".laiath/scripts/epic.py", ".claude/commands/laiath/validation-testset.md",
             "docs/architecture/feature-enable-paths.md", "CLAUDE.md"),
        ),
        ("none in an epic perf session", ("CLAUDE.md",)),
        (
            "first perf measurement before the first optimization round",
            (".laiath/scripts/epic.py", "docs/architecture/epic-summary.md"),
        ),
        (
            "--experiment",
            (".claude/agents/runner.md", ".claude/agents/debug.md", ".claude/commands/laiath/validation-testset.md"),
        ),
    )
    for needle, rels in needles:
        norm_needle = " ".join(needle.split())
        for rel in rels:
            text = " ".join(_read_doc(REPO_ROOT / rel).split())
            expect(norm_needle in text, f"{rel} names `{needle}`")
    print("docs-contract perf-offer ok")


def check_guard_key_points_step() -> None:
    text = _read_doc(REPO_ROOT / ".claude" / "agents" / "plan.md")
    m = re.search(r"^### Step 3b:.*?(?=^### Step )", text, re.M | re.S)
    expect(m is not None, "plan.md has a Step 3b section")
    sec = m.group(0)
    for needle in ("acceptance_catalog.py guards", "Guard key points", "Key point (guard", "file:line", "none found: read"):
        expect(needle in sec, f"Step 3b names `{needle}`")
    for bad in ("guard_baseline", "guard-baseline", "--at-base", "tier: prep"):
        expect(bad not in sec, f"Step 3b does not contain `{bad}`")
    print("docs-contract guard-key-points ok")


def test_guard_key_points_step() -> None:
    check_guard_key_points_step()


def check_no_deleted_guard_rule_leftovers() -> None:
    import subprocess

    needles = (
        "scope-guard-", "guard-chapter-missing", "guard-scope-mismatch", "guards chapter", "guards-chapter",
        "scope.json guards", "test_guard_scope_mismatch", "test_guard_chapter_required_after_cutoff",
    )
    out = subprocess.run(
        ["git", "ls-files", ".claude/", ".laiath/*.json", ".laiath/scripts/*.py", "laiath/crates/laiath-test-macros/docs/"],
        cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=60, check=True,
    ).stdout.splitlines()
    hits = []
    for rel in out:
        if rel.startswith(".laiath/scripts/tests/") or rel.startswith(".laiath/tasks/"):
            continue
        p = REPO_ROOT / rel
        if not p.is_file():
            continue
        body = p.read_text(encoding="utf-8", errors="replace")
        hits += [f"{rel}: {n}" for n in needles if n in body]
    expect(not hits, f"no deleted guard rule leftovers: {hits[:5]}")
    print("docs-contract no-guard-leftovers ok")


def test_no_deleted_guard_rule_leftovers() -> None:
    check_no_deleted_guard_rule_leftovers()


def check_ext_pin_docs() -> None:
    """The checkout-pin rule, the summary keys, the stale line and the refusal detail are written down
    where agents read them (task 11-08-validation-jci-consistency, requirement R7)."""
    skill = _read_doc(TESTSET_MD)
    gate = (REPO_ROOT / "docs" / "harness" / "repo-wide-ult-gate.md").read_text(encoding="utf-8")
    for needle in ("ABS-DEPS-UNPINNED", "file_current", "SUMMARY-FILE-OUTDATED", "gate_ready_now",
                   "STALE-NOT-SELECTED"):
        expect(needle in skill, f"validation-testset.md names ext-pin `{needle}`")
    for needle in ("blocking:", "recomputed gate_ready"):
        expect(needle in gate, f"repo-wide-ult-gate.md names ext-pin `{needle}`")
    print("docs-contract ext-pin ok")


def _claude_md_sentences() -> list[str]:
    text = (REPO_ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    return [" ".join(s.split()) for s in re.split(r"(?<=\.)\s+", text)]


def check_claude_md_task_reminder() -> None:
    """Row docs:claude-md-names-task-reminder."""
    reminder = [s for s in _claude_md_sentences()
                if "`subtasks.py`" in s and "CLI" in s and "task-tool reminder" in s]
    expect(bool(reminder), "CLAUDE.md has a sentence naming `subtasks.py` and the CLI task-tool reminder")
    print("ROW docs:claude-md-names-task-reminder OK")


def check_claude_md_posix_option_forms() -> None:
    """Row docs:claude-md-posix-option-forms."""
    rule = [s for s in _claude_md_sentences()
            if "uutils" in s and "`tail -n N`" in s and "`head -n N`" in s and "obsolete" in s]
    expect(bool(rule), "CLAUDE.md has a sentence that names uutils and the POSIX forms `tail -n N` and `head -n N`")
    print("ROW docs:claude-md-posix-option-forms OK")


def check_claude_md_rt_open_new_dispatch() -> None:
    """Row docs:claude-md-rt-open-new-dispatch: the text main loads tells main to dispatch a delta red-team on RT-OPEN NEW."""
    rule = [s for s in _claude_md_sentences()
            if "RT-OPEN NEW" in s and "red-team" in s and "delta" in s and "dispatch" in s and "before" in s]
    expect(bool(rule), "CLAUDE.md has a sentence telling main to dispatch a delta red-team on `RT-OPEN NEW` before implement")
    print("ROW docs:claude-md-rt-open-new-dispatch OK")


def check_replan_size_single_owner() -> None:
    """Row docs:replan-size-single-owner: CLAUDE.md owns the Re-plan size rule, level-2 additions included; plan.md points at it."""
    owner = [s for s in _claude_md_sentences() if "Re-plan size" in s or "level-2 addition" in s]
    expect(any("level-2 addition" in s and "delta red-team" in s for s in owner),
           "CLAUDE.md Re-plan size states that a level-2 addition of a case or WP brief waits for a delta red-team")
    plan = _read_doc(REPO_ROOT / ".claude/agents/plan.md")
    expect("goes straight back to `implement`" not in plan,
           "plan.md does not restate the small re-plan rule owned by CLAUDE.md")
    expect("**Re-plan size.** `CLAUDE.md` (Re-plan size) owns the rule" in plan, "plan.md Re-plan size points at CLAUDE.md")
    print("ROW docs:replan-size-single-owner OK")


def check_skill_skip_line_form_parses() -> None:
    """Row docs:skill-skip-line-form-parses: every SKIP token the cards tell a driver to print is read as a self-skip."""
    docs = ("skills/test/modelenable-tier-run.md", ".claude/agents/red-team.md", ".claude/agents/scope.md")
    tokens = set()
    for rel in docs:
        text = _read_doc(REPO_ROOT / rel)
        tokens |= set(re.findall(r"\bSKIP(?:_[A-Z]+)*\b", text))
    expect("SKIP_REASON" in tokens, "the cards name the line form SKIP_REASON")
    for tok in sorted(tokens):
        expect(_self_skip_reason(tok + ": /x") is not None,
               f"validation_status reads a `{tok}: <path>` line as a self-skip")
    print("ROW docs:skill-skip-line-form-parses OK")


WAIT_MAX_RE = re.compile(r"\bwait\b[^`\n]*--max[ =](\d+)")


def check_no_wait_max_above_cap() -> None:
    """Row docs:no-wait-max-above-cap: no card, doc or hook text tells an agent to call `wait --max N` above the cap."""
    import validation_status as vs
    cap = getattr(vs, "WAIT_MAX_CAP", None)
    expect(isinstance(cap, int), "validation_status defines WAIT_MAX_CAP")
    files = ("CLAUDE.md", ".claude/agents/runner.md", ".claude/agents/debug.md",
             ".claude/commands/laiath/validation-testset.md", ".laiath/workflow.md",
             "docs/harness/long-validation-runs.md", "docs/harness/repo-wide-ult-gate.md",
             ".claude/hooks/headless-goal-guard.py", ".claude/hooks/inject-validation-status.py",
             "docs/harness/waiting-time-playbook.md")
    for rel in files:
        text = _read_doc(REPO_ROOT / rel)
        over = [m.group(0) for m in WAIT_MAX_RE.finditer(text) if int(m.group(1)) > cap]
        expect(not over, f"{rel} has no `wait --max` above {cap} (found {over[:2]})")
    print("ROW docs:no-wait-max-above-cap OK")


_BANNED_ENV_VAR = "LAIATH_BEN" + "CH_DIR"  # split so the token does not appear in clear text
ME_SKILL_BANNED = (
    _BANNED_ENV_VAR, "sanity_smoke", "compare_layers", "run_longbench_lite",
    "run_mcq_regression", "run_quality_tripwire", "t2m_parity_report", "longbench", "sanity_results.json",
    "mcq_regression_report",
)
ME_SKILL_FILES = ("skills/test/modelenable-tier-run.md",
                  ".harness/skills/definitions/tooling/modelenable-tier-run.yaml")


def check_me_skill_new_tiers_and_no_banned_name() -> None:
    """Row docs:me-skill-no-banned-name: the S-590 skill states the new tiers and holds no banned name."""
    skill = _read_doc(REPO_ROOT / ME_SKILL_FILES[0])
    for needle in ("2b-1", "2b-2", "reference level", "SKIP_REASON", "PROXY:", "baseline"):
        expect(needle in skill, f"S-590 skill contains `{needle}`")
    for rel in ME_SKILL_FILES:
        text = _read_doc(REPO_ROOT / rel).lower()
        hits = [b for b in ME_SKILL_BANNED if b.lower() in text]
        expect(not hits, f"{rel} holds no banned name (found {hits})")
    planted = [b for b in ME_SKILL_BANNED if b.lower() in (skill + " " + _BANNED_ENV_VAR).lower()]
    expect(planted == [_BANNED_ENV_VAR], "the banned-name scan detects a planted name")
    print("ROW docs:me-skill-no-banned-name OK")


def main() -> None:
    check_me_skill_new_tiers_and_no_banned_name()
    check_guard_key_points_step()
    check_no_deleted_guard_rule_leftovers()
    check_rule_table()
    check_memory_formula()
    check_debug_md()
    check_plan_md()
    check_newtest7_docs()
    check_round6_docs()
    check_round7_docs()
    check_r8_build_ult_docs()
    check_r9_doc_only_skip_docs()
    check_r11_r12_docs()
    check_key_pending_docs()
    check_no_retro_leak()
    check_hook_error_docs()
    check_low_standard()
    check_infra_target()
    check_scope_flow()
    check_scope_duties()
    check_ref_repos()
    check_scope_conclusions()
    check_machine_facts_docs()
    check_deferred_route()
    check_deferred_route_main()
    check_deferred_review()
    check_no_feature_tokens()
    check_fixture_safety()
    check_gguf_plan_md()
    check_gguf_scope_md()
    check_gguf_mirrors()
    check_gguf_stale()
    check_scope_capabilities()
    check_capability_rules_exist()
    check_epic_split_docs()
    check_staged_enable_agent_text()
    check_staged_enable_docs()
    check_merged_mode_docs()
    check_feature_paths_docs()
    check_fe_path_mode_docs()
    check_research_flow_mirrors()
    check_runtime_assumptions_docs()
    check_prep_docs()
    check_preflight_docs()
    check_perf_offer_docs()
    check_ext_pin_docs()
    check_claude_md_task_reminder()
    check_claude_md_posix_option_forms()
    check_claude_md_rt_open_new_dispatch()
    check_replan_size_single_owner()
    check_skill_skip_line_form_parses()
    check_no_wait_max_above_cap()
    print("DOCS CONTRACT OK")
    print("SUITE docs-contract OK")


if __name__ == "__main__":
    main()
