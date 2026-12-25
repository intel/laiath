#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Restrictive-wording lint: wording that reads as "load nothing else" must not creep back into agent cards, commands,
hook sources or the harness docs (design: docs/architecture/jit-doc-loading.md, section 4).

The scan covers `.claude/agents`, `.claude/commands`, non-test `.claude/hooks/*.py`, `.laiath/workflow.md`,
`CLAUDE.md`, `AGENTS.md` and `docs/harness` for the pattern set below (case-insensitive). Every hit must match an
ALLOWLIST row `(path, snippet, reason)`: the line contains `snippet`. A snippet of `None` allows every hit in that
path; no hook source or harness doc may use it (each hit line has its own snippet row).
Rows for the legitimate doc-loading restrictions are listed first. A row that matches no line is dead and fails `test_every_allowlist_row_matches_a_line`.

Gap: this scans tracked source text only. It does not scan the hook's assembled prompt output, and the phrase the
user remembers ("beyond the above, never read other instruction files") is not in tracked text; it may come from an
untracked or user-global prompt.

Positive control: `test_injected_hit_fails` runs the same scan over a fixture holding a new restrictive line and
requires a violation.
"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]

PATTERN = re.compile(r"never (read|load)|load nothing else|only .* files|no other (file|doc)|load only", re.I)

SCAN_DIRS = (".claude/agents", ".claude/commands", "docs/harness")
SCAN_FILES = (".laiath/workflow.md", "CLAUDE.md", "AGENTS.md")

# (path, snippet-or-None, reason)
ALLOWLIST = (
    # --- legitimate doc-loading restrictions (design section 4) ---
    (".claude/agents/claim-audit-dispatcher.md", "Read only the block files", "independent audit seat isolation; the card says it binds the audit round only"),
    (".claude/agents/claim-audit-dispatcher.md", "Never read any other file", "independent audit seat isolation; binds the audit round only"),
    (".claude/agents/claim-audit-dispatcher.md", "You never read the claim", "audit seat isolation"),
    (".claude/agents/claim-audit-dispatcher.md", "only the claims in the task's claim files", "hold-type description, not doc loading"),
    (".claude/agents/kernel-implement.md", "Edit only the doc's target files", "write scope of a mechanical translator, not doc loading"),
    (".claude/agents/runner.md", "Never load planning/design skills", "skill selection for a runner"),
    (".claude/agents/debug.md", "load only the branch file", "debug decision-tree routing: walks one branch file at a time, other docs stay searchable"),
    (".claude/agents/kernel-implement.md", "Load only doc-named skills", "mechanical translator: skill selection by the design doc's S-IDs, not a bar on other repo docs"),
    (".claude/agents/runner.md", "Load only execution/tooling skills", "skill selection for a runner"),
    ("docs/harness/harness-monitor-artifacts.md", "load only from the single-version view", "UI file-loading behaviour, not agent doc loading"),
    (".laiath/workflow.md", "scope's mark pass", "procedure of the scope agent, not doc loading"),
    # --- hits about output, procedure, git or write scope, not doc loading ---
    (".claude/agents/claim-reviewer.md", "is never read", "claim example text"),
    (".claude/agents/claim-reviewer.md", "never `cd C:", "shell path rule"),
    (".claude/agents/check.md", "List changed files", "git diff comment"),
    (".claude/agents/check.md", "not only protected paths", "scope check wording"),
    (".claude/agents/check.md", "shows only shared files changed", "integrity wording"),
    (".claude/agents/check.md", "Parent-WP", "brief field wording"),
    (".claude/agents/check.md", "rename-only", "MAINT line wording"),
    (".claude/agents/red-team.md", "only a forced mode", "gated-path finding wording"),
    (".claude/agents/plan-lite.md", "never the default laiath-api build", "build row wording"),
    (".claude/agents/task-done-audit.md", "rename-only", "MAINT line wording"),
    (".claude/agents/kernel-perf-optimization.md", "tracked files restored", "git tree wording"),
    (".claude/agents/scope.md", "may read the header range", "header-only GGUF read is procedure wording"),
    (".claude/agents/implement.md", "Write only paths named", "write scope, not doc loading"),
    (".claude/agents/plan.md", "In-repo feature precedents", "plan procedure wording"),
    (".claude/agents/plan.md", "unit/integration tests implement writes", "plan procedure wording"),
    (".claude/agents/references/plan-epic-and-stage-modes.md", "Create no handoff", "write scope of a mode"),
    (".claude/agents/references/check-pr-review-and-adjudication.md", "git diff --name-only", "git wording"),
    (".claude/commands/laiath/pr-review.md", "files under `<task>/scenarios/**` only", "write scope of drivers"),
    (".claude/commands/laiath/validation-testset.md", "Legacy read only", "legacy name wording"),
    (".claude/commands/laiath/validation-testset.md", "MAINT** refactor", "table row wording"),
    (".claude/commands/laiath/telemetry-audit.md", "write-hashes", "tool flag wording"),
    (".claude/commands/laiath/references/pr-review-r7-fix-round.md", "PR-FIX", "dispatch wording"),
    (".claude/commands/laiath/references/validation-testset-c-execution-and-gate.md", "Integrity guard", "testset wording"),
    (".claude/commands/laiath/references/validation-testset-c-execution-and-gate.md", "summary.gate_ready", "gate wording"),
    (".claude/commands/laiath/references/validation-testset-b-schema-and-lints.md", "guard-uncovered", "lint table wording"),
    ("CLAUDE.md", "Prefix equals caller", "claim file prefix rule"),
    ("CLAUDE.md", "never `cat`/`sed` whole files", "main tool-call economy, not doc loading"),
    ("AGENTS.md", "plan-write-gate", "write allowlist of the plan agent"),
    (".claude/hooks/inject-subagent-context.py", "Only read .md files", "directory listing filter in code, not a prompt restriction"),
    # --- hook sources and hook-internals docs: one row per hit line (a snippet row, never a whole-file row) ---
    ('.claude/hooks/stop-gate.py', 'th needs it: a Stop never loads it', 'code comment'),
    ('.claude/hooks/_claim_step.py', '* the prompt is never read for the BLOCKER dec', 'code comment'),
    ('.claude/hooks/_claim_step.py', 'cess directory). It never reads CLAUDE_PROJECT_DIR', 'code comment'),
    ('.claude/hooks/_claim_step.py', 'scalar consumed are never read as entries. R2-w7re', 'code comment'),
    ('.claude/hooks/_claim_step.py', 'he payload cwd that never reads CLAUDE_PROJECT_DIR', 'code comment'),
    ('.claude/hooks/claim-author-register-gate.py', '. The transcript is never read for it: the platfor', 'code comment'),
    ('.claude/hooks/_claim_ledger.py', 'ne, never moved and never read', 'code comment'),
    ('.claude/hooks/_claim_ledger.py', 'own rows); the fold never reads these', 'code comment'),
    ('.claude/hooks/implement-dispatch-gate.py', '-review task writes only drivers: a `wp/WP-V*.md` brief whose `## Files` all lie under the', 'write scope of pr-review implement'),
    ('.claude/hooks/implement-dispatch-gate.py', 's: implement writes only validation drivers (a `wp/WP-V*.md` brief, `## Files` all under %s)."', 'write scope of pr-review implement'),
    ('.claude/hooks/plan-write-gate.py', 'te claim files only under `.laiath/tasks/<task>/claims/<agent>-<slug>.', 'write allowlists of agents'),
    ('.claude/hooks/plan-write-gate.py', 'may Edit/Write ONLY `.laiath/tasks/<task>/wp/<name>.md`, `paper-notes.', 'write allowlists of agents'),
    ('.claude/hooks/plan-write-gate.py', 'may Edit/Write ONLY `.laiath/tasks/<task>/testset-redteam*.md`, `.laia', 'write allowlists of agents'),
    ('.claude/hooks/plan-write-gate.py', 'gent may Edit/Write ONLY `.laiath/tasks/<task>/scope/*.{json,md}` or its own claim files.', 'write allowlists of agents'),
    ('.claude/hooks/plan-write-gate.py', 'gent may Edit/Write ONLY its own claim files.', 'write allowlists of agents'),
    ('.claude/hooks/plan-write-gate.py', 'PATH_NEXT = ("write only .md, .yaml or .yml files under .laiath/tasks', 'write allowlists of agents'),
    ('.claude/hooks/plan-write-gate.py', '"research may only fill a brief\'s Facts section, write paper-notes or', 'write allowlists of agents'),
    ('.claude/hooks/plan-write-gate.py', '"red-team may only write those files",', 'write allowlists of agents'),
    ('.claude/hooks/plan-write-gate.py', 'g>.yaml); scope may only write its scope/ directory or its own claim files",', 'write allowlists of agents'),
    ('.claude/hooks/plan-write-gate.py', 'aml); profiling may only Write its own claim files",', 'write allowlists of agents'),
    ('.claude/hooks/_claim_schema.py', '_BYTES` read, so it never reads more than a seat d', 'code comment'),
    ('.claude/hooks/test-suite-gate.py', '# Only run if source files changed', 'code comment'),
    ('.claude/hooks/_claim_integrity.py', '`) is scanned flat, never read as no launch, and m', 'code comment'),
    ('.claude/hooks/check-gate-enforcer.py', 'Handback text is never read.', 'code comment'),
    ('.claude/hooks/_claim_stop.py', 'It never reads `prompt_id` and co', 'code comment'),
    ('.claude/hooks/_handback.py', 'is refused at once, never read). A transcript of A', 'code comment'),
    ('.claude/hooks/kernel-validation-gate.py', '- Scans ONLY those changed files for FFI kernel func', 'code comment'),
    ('.claude/hooks/_hook_errors.py', 'growing; the reader never reads more than this (R3', 'code comment'),
    ('.claude/hooks/_claim_pass_gate.py', "tate is S4's and is never read here (W4: both gate", 'code comment'),
    ('docs/harness/claim-audit-hook-gate-mechanism.md', '>.yaml` is the only claim path (prefix equals caller, `_claim_register', 'hook mechanism doc'),
    ('docs/harness/claim-audit-hook-gate-mechanism.md', 'ay is accepted only as a parser input and, when the call names its tas', 'hook mechanism doc'),
    ('docs/harness/claim-audit-hook-gate-mechanism.md', '7 (round opens only on a launched reviewer), 2ecbd5d1e (deny telemetry', 'hook mechanism doc'),
    ('docs/harness/gap-recording-guidance.md', 'md`. It is the only file the fix agent is told to read first, and it m', 'README handoff wording'),
    ('docs/harness/repo-wide-ult-gate.md', 'md is an input only when a file under `laiath/` names its basename: th', 'gate doc'),
    ('docs/harness/harness-monitor-artifacts.md', '.** The three files load only from the single-ver', 'UI doc'),
    ('docs/harness/harness-monitor-artifacts.md', 'nly; a `.json` view never loads marked and vice ve', 'UI doc'),
    ('docs/harness/claim-update-canary.md', 'E_REG_UPDATE` keys (never read from live `os.envir', 'gate doc'),
    ('docs/harness/subtask-ledger.md', 'Never read/write `subtasks.jso', 'ledger CLI rule'),
    ('docs/harness/design-alignment-lessons.md', 'flow (80k tokens) | Never read agent output files', 'tool output rule'),
    ('docs/harness/option-pipeline-v2.md', 'ESSION_CAP` 5 (only the event field `session_ceiling`, K52). The rubri', 'decision tier wording'),
    ('docs/harness/claim-authoring-unified.md', 'ay is accepted only as a parser input and, when the call names its tas', 'claim file rules'),
    ('docs/harness/claim-authoring-unified.md', 'may create or edit only claim files whose prefix is its', 'claim file rules'),
    ('docs/harness/scope-stage.md', 'Written only by the `scope` agent; validated by `.laiath/script', 'scope write rule'),
    ('docs/harness/modules/option-pipeline-v2-state-and-decisions.md', 'row. It checks only a T0 row that names no file, against the files of', 'hook state doc'),
    ('docs/harness/modules/option-pipeline-v2-state-and-decisions.md', '.`, probe P3). Only the dispatch (`Agent` or `Task` call and its resul', 'hook state doc'),
    ('docs/harness/modules/option-pipeline-v2-state-and-decisions.md', 'join pipelines only when the text holds no spelled-out owned name, F-4', 'hook state doc'),
    ('docs/harness/modules/option-pipeline-v2-state-and-decisions.md', 'd write denies only when not self-repair. Round 4: a 25 KB `cd a;` pad', 'hook state doc'),
    ('docs/harness/modules/option-pipeline-v2-state-and-decisions.md', 'counts directories only (root files are files). A release by the', 'hook state doc'),
    ('docs/harness/modules/option-pipeline-v2-state-and-decisions.md', 'p is a counter that never reads time, so the row w', 'hook state doc'),
    ('docs/harness/modules/option-pipeline-v2-state-and-decisions.md', 'e_total`; read only at Stop from the transcripts, no registration, no', 'hook state doc'),
)


def collect_files(root=ROOT):
    out = []
    for d in SCAN_DIRS:
        base = root / d
        if base.is_dir():
            out += [p for p in base.rglob("*") if p.is_file()]
    out += [p for p in (root.joinpath(".claude", "hooks")).glob("*.py") if not p.name.startswith("test_")]
    out += [root / f for f in SCAN_FILES if (root / f).is_file()]
    return out


def scan(items, allowlist=ALLOWLIST):
    """items: iterable of (repo-relative path, text). Returns the list of violating (path, line no, line)."""
    bad = []
    for rel, text in items:
        for no, line in enumerate(text.splitlines(), 1):
            if not PATTERN.search(line):
                continue
            if any(rel == p and (snip is None or snip in line) for p, snip, _ in allowlist):
                continue
            bad.append((rel, no, line.strip()[:160]))
    return bad


def dead_rows(items, allowlist=ALLOWLIST):
    """Rows whose path has no hit line containing the snippet (a None row needs any hit in the path)."""
    hits = {}
    for rel, text in items:
        hits[rel] = [ln for ln in text.splitlines() if PATTERN.search(ln)]
    return [row for row in allowlist
            if not any(row[1] is None or row[1] in ln for ln in hits.get(row[0], ()))]


def tree_items(root=ROOT):
    for p in collect_files(root):
        try:
            yield p.relative_to(root).as_posix(), p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue


class RestrictiveWordingLint(unittest.TestCase):
    def test_tree_has_no_unallowlisted_hit(self):
        bad = scan(tree_items())
        self.assertEqual(bad, [], "new restrictive wording (add a scoped reword, or an ALLOWLIST row with a reason):\n"
                        + "\n".join("%s:%d: %s" % b for b in bad))

    def test_injected_hit_fails(self):
        # positive control: the same scan over a fixture with a new restrictive line must report it
        items = [(".claude/agents/new-card.md", "Load nothing else beyond the list above.\n")]
        self.assertEqual(len(scan(items)), 1)
        for line in ("Never read other instruction files.", "There is no other doc to open.", "Reads only the listed files.",
                     "(load only `.harness/INDEX-kernel.md`, no git commit)"):
            self.assertEqual(len(scan([(".claude/agents/x.md", line)])), 1, line)

    def test_allowlist_row_is_scoped(self):
        # an allowlisted snippet does not allow a different line in the same path
        path = ".claude/agents/runner.md"
        self.assertEqual(scan([(path, "Never load planning/design skills.")]), [])
        self.assertEqual(len(scan([(path, "Never load any other doc.")])), 1)
        # "load only" rows are scoped too: a new "load only" line in an allowlisted file is still a hit
        self.assertEqual(scan([(".claude/agents/runner.md", "Load only execution/tooling skills from the index")]), [])
        self.assertEqual(len(scan([(".claude/agents/runner.md", "Load only the files named above.")])), 1)

    def test_every_allowlist_row_matches_a_line(self):
        # a dead row (file gone, or its snippet no longer on a hit line) fails
        self.assertEqual(dead_rows(tree_items()), [], "dead ALLOWLIST rows (remove or fix them)")

    def test_dead_row_positive_control(self):
        items = [("a.md", "Never read the other file.\n")]
        rows = (("a.md", "Never read the other", "live"), ("a.md", "gone snippet", "dead"), ("b.md", None, "file absent"))
        self.assertEqual([r[2] for r in dead_rows(items, rows)], ["dead", "file absent"])

    def test_no_none_row_for_hook_or_harness_doc(self):
        # hooks build agent-visible deny/stop text and the harness docs are scanned: both need snippet rows
        none_rows = [p for p, snip, _ in ALLOWLIST
                     if snip is None and (p.startswith(".claude/hooks/") or p.startswith("docs/harness/"))]
        self.assertEqual(none_rows, [])
        # positive control: a new restrictive deny line in a hook is reported once its None row is absent
        self.assertEqual(len(scan([(".claude/hooks/stop-gate.py", '_deny("never read the other docs")')])), 1)


if __name__ == "__main__":
    unittest.main()
