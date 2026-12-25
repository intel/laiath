#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Drift guard for `run_tests.py`'s MANIFEST.

Verifies:
  1. Every discovered `test_*.py`/`smoke_*.py` file (excluding this directory
     itself) has a MANIFEST entry, and vice versa.
  2. Every `covers` entry in MANIFEST points at a file that actually exists.
  3. Every `.claude/hooks/*.py` is either covered by some MANIFEST entry or
     explicitly listed in `UNTESTED_HOOKS`.

This prevents the MANIFEST from silently drifting out of sync as test files
move or hooks get added/removed -- the exact failure mode a hand-maintained
dict is prone to.

Run with:
    python3 .claude/hooks/tests/meta/test_runner_manifest.py -v
    python3 .claude/hooks/tests/run_tests.py --file meta/test_runner_manifest.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import ast
import glob
import importlib.util
import io
import os
import re
import subprocess
import sys
import tokenize
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
REPO_ROOT = os.path.abspath(os.path.join(TESTS_DIR, "..", "..", ".."))
# The LIVE hooks dir, computed the same way `_hookharness.LIVE_HOOKS_DIR` is.
# Deliberately NOT imported from `_hookharness`: importing it takes a full
# `.claude/hooks/` snapshot as a side effect, and this file only needs the
# live tree (it audits the manifest/sources, it never loads a hook).
LIVE_HOOKS_DIR = os.path.normpath(os.path.join(TESTS_DIR, ".."))


def _load_run_tests():
    path = os.path.join(TESTS_DIR, "run_tests.py")
    spec = importlib.util.spec_from_file_location("run_tests", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RT = _load_run_tests()


# --- snapshot-bypass detector (see test_no_test_file_bypasses_...) ----------

# Harness modules that legitimately own the live/snapshot hooks paths.
_HARNESS_MODULES = {"_hookharness.py", "_hooksnapshot.py", "run_tests.py"}

# Scratch-repo fixtures that legitimately build a `.claude/hooks` path under a
# THROWAWAY temp root they created themselves (never the live tree). Still
# flagged if the base is `REPO_ROOT`.
_SCRATCH_FIXTURE_ALLOWLIST = {
    "meta/test_snapshot_settle.py",
    # copies session-start.py from the snapshot HOOKS_DIR into its own temp project
    "core_gates/test_session_start_size.py",
    # copies session-start.py from the snapshot HOOKS_DIR into its own temp project (state migration probe)
    "core_gates/test_session_start_migration.py",
    # links the snapshot HOOKS_DIR into its own temp project as .claude/hooks
    "core_gates/test_silent_pass.py",
    # builds synthetic temp repo roots with .claude/hooks stubs for negative guard tests
    "core_gates/test_context_injection_limits.py",
}

# Files allowed to reference `_hookharness.LIVE_HOOKS_DIR` (genuine live-tree
# truth, e.g. existence checks). Add an entry + reason when needed.
# `meta/test_snapshot_settle.py` patches `run_tests.LIVE_HOOKS_DIR` to point
# at its own throwaway temp repo -- it never reads the live tree.
# `claim_audit/test_claim_step_gate*.py` read two live files that a snapshot cannot hold: `.claude/hooks/README.md` (the snapshot copies
# no README) and `implement-dispatch-gate.py` run from its own place (it finds `.laiath/scripts` relative to itself, D02); read only.
# `claim_audit/test_claim_integrity_{decision,hook}.py` (S6) read live files a snapshot does not hold: the settings files (the registration pin: the
# guard is in neither), `.claude/hooks/README.md` and the hook directory listing; read only.
# `test_ralph_loop_dispatched_dir.py` and `option_pipeline/test_stop_ready_items_and_item_binding.py` run `ralph-loop.py` / `subtask-run-bind.py` /
# `subtask-autoclose.py` from their own place: each finds `.laiath/scripts` relative to itself, which a snapshot dir under
# `.laiath/tmp/run/` cannot satisfy (snapshot run: `check_verdict` / the run ledger are not found, 9 failures); read only.
_LIVE_HOOKS_DIR_ALLOWLIST: set = {"meta/test_snapshot_settle.py", "claim_audit/test_claim_step_gate.py",
                                  "test_ralph_loop_dispatched_dir.py", "option_pipeline/test_stop_ready_items_and_item_binding.py",
                                  "claim_audit/test_claim_step_gate_hook.py",
                                  "claim_audit/test_claim_pass_gate_decision.py", "claim_audit/test_claim_pass_gate_hook.py",
                                  "claim_audit/test_claim_integrity_decision.py", "claim_audit/test_claim_integrity_hook.py"}

_Q = "[\"']"
# `.claude` then `hooks` as separate path components: join args (any nesting,
# across newlines), pathlib `/`, or one combined `.claude/hooks` literal.
_CLAUDE_HOOKS = (r"\.claude(?:" + _Q + r"\s*[,/]\s*" + _Q
                 + r"|[/\\]+)hooks\b")
_BYPASS_PATTERNS = (
    ("own HOOKS_DIR assignment", re.compile(
        r"^[ \t]*(?:[\w \t]+,[ \t]*)*HOOKS?_DIR[ \t]*(?::[^=\n]*)?=(?!=)",
        re.M)),
    ("own load_hook", re.compile(r"\bdef\s+load_hook\b")),
    ("`..`-relative path to a hook file", re.compile(
        _Q + r"\.\." + _Q + r"\s*,\s*(?:" + _Q + r"\.\." + _Q
        + r"\s*,\s*)*" + _Q + r"[\w.-]+\.py" + _Q
        + "|" + _Q + r"(?:\.\./)+[\w.-]+\.py" + _Q)),
    ("TESTS_DIR parent (= the live hooks dir)", re.compile(
        r"\bTESTS_DIR\s*,\s*" + _Q + r"\.\." + _Q + r"\s*\)"
        r"|dirname\(\s*TESTS_DIR\s*\)")),
    ("pathlib ancestor walk into the hooks dir", re.compile(
        r"\.parents\[\s*[12]\s*\]|(?:\.parent){3,}\b")),
)
_LIVE_ROOT_HOOKS = re.compile(
    r"\bREPO_ROOT\b\s*\)?\s*[,/]\s*" + _Q + _CLAUDE_HOOKS)
_ANY_CLAUDE_HOOKS_PATH = re.compile(
    r"(?:os\.path\.join|Path)\s*\((?:[^()]|\([^()]*\))*?" + _Q
    + _CLAUDE_HOOKS
    + "|" + _Q + r"\.claude" + _Q + r"\s*/\s*" + _Q + r"hooks\b"
    + "|" + r"/\s*" + _Q + r"\.claude[/\\]+hooks\b")
_LIVE_HOOKS_DIR_REF = re.compile(r"\bLIVE_HOOKS_DIR\b")

# Flat tests that predate the snapshot harness and still reach the live
# `.claude/hooks/` tree directly (own `..`-relative / `parents[N]` paths).
# Grandfathered so the detector can be enforced for everything else: this set
# may only SHRINK -- convert a file to `_hookharness` (`HOOKS_DIR`/`load_hook`)
# and delete its entry; never add a new file here. Every entry must still
# exist and still trip the detector (`test_legacy_live_tree_list_is_current`).
LEGACY_LIVE_TREE_TESTS = frozenset({
    "test_check_gate_enforcer.py",
    "test_headless_goal_guard.py",
    "test_headless_main_gate.py",
    "test_hook_compile_check.py",
    "test_hook_errors.py",
    "test_implement_dispatch_gate.py",
    "test_implement_dispatch_gate_replay.py",
    "test_implement_tests_gate.py",
    "test_kernel_routing_gate.py",
    "test_plan_explore_budget.py",
    "test_post_reminder_hooks.py",
    "test_post_testset_lint.py",
    "test_protected_path_gate.py",
    "test_ralph_loop_gate_clear.py",
    "test_session_start_ref_repos.py",
    "test_subtask_autoclose.py",
    "test_debug_graph_autoflip.py",
    "test_verdict_corpus.py",
})


def _strip_comments(text):
    """`text` with `#` comments blanked (via tokenize, so `#` inside string
    literals survives); falls back to the raw text if it doesn't tokenize."""
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return text
    lines = text.splitlines(keepends=True)
    for tok in reversed(toks):
        if tok.type == tokenize.COMMENT:
            (r, c0), (_, c1) = tok.start, tok.end
            line = lines[r - 1]
            lines[r - 1] = line[:c0] + " " * (c1 - c0) + line[c1:]
    return "".join(lines)


def _snapshot_bypass_violations(relpath, text):
    """`relpath:line: reason` for every way `text` (a file under `tests/`)
    reaches the live `.claude/hooks/` tree instead of `_hookharness`'s
    snapshot. Best-effort lint against ACCIDENTAL bypasses, not a sandbox:
    deliberately obfuscated paths (string concatenation, `chr()`...) are out
    of scope."""
    code = _strip_comments(text)
    hits = []

    def add(m, why):
        hits.append("{}:{}: {}".format(
            relpath, code.count("\n", 0, m.start()) + 1, why))

    for why, rx in _BYPASS_PATTERNS:
        for m in rx.finditer(code):
            add(m, why)
    for m in _LIVE_ROOT_HOOKS.finditer(code):
        add(m, "`.claude/hooks` path built off the live REPO_ROOT")
    if relpath not in _SCRATCH_FIXTURE_ALLOWLIST:
        for m in _ANY_CLAUDE_HOOKS_PATH.finditer(code):
            add(m, "freshly-built `.claude/hooks` path")
    if relpath not in _LIVE_HOOKS_DIR_ALLOWLIST:
        for m in _LIVE_HOOKS_DIR_REF.finditer(code):
            add(m, "un-allowlisted LIVE_HOOKS_DIR use")
    return sorted(set(hits))


def _scanned_test_sources():
    """Every `.py` under `tests/` except the harness modules themselves --
    wider than `RT.discover()`, so shared helper modules are covered too."""
    out = set()
    for p in glob.glob(os.path.join(TESTS_DIR, "**", "*.py"), recursive=True):
        rel = os.path.relpath(p, TESTS_DIR).replace(os.sep, "/")
        if "__pycache__" in rel.split("/") or rel in _HARNESS_MODULES:
            continue
        out.add(rel)
    return out


class ManifestDriftGuardTests(unittest.TestCase):

    def test_discovered_files_match_manifest_keys(self):
        found = RT.discover()
        manifest_keys = set(RT.MANIFEST)
        self.assertEqual(
            found, manifest_keys,
            "discovered test files and MANIFEST keys differ -- "
            f"only on disk: {sorted(found - manifest_keys)}; "
            f"only in MANIFEST: {sorted(manifest_keys - found)}")

    def test_every_covers_entry_points_at_an_existing_file(self):
        missing = []
        for f, meta in RT.MANIFEST.items():
            for c in meta["covers"]:
                if not os.path.isfile(os.path.join(REPO_ROOT, c)):
                    missing.append((f, c))
        self.assertEqual(missing, [],
                         "MANIFEST `covers` entries pointing at nonexistent "
                         "files: {}".format(missing))

    # ---- covers must be reachable from the test -------------------------------------------------------------
    @staticmethod
    def _local_modules():
        """{module name: path} of the python files a test can import: the test folders, the live hooks, the laiath scripts."""
        out = {}
        dirs = [TESTS_DIR, LIVE_HOOKS_DIR, os.path.join(REPO_ROOT, ".laiath", "scripts"),
                os.path.join(TESTS_DIR, "claim_audit"), os.path.join(TESTS_DIR, "fixtures", "claim_audit")]
        for d in dirs:
            for p in glob.glob(os.path.join(d, "*.py")):
                out.setdefault(os.path.splitext(os.path.basename(p))[0], p)
        return out

    _PARSED = {}        # (path, mtime_ns, size) -> (source, imported module names): each file is read and walked once per process

    @classmethod
    def _parsed(cls, p):
        """`(source, imported module names)` of file `p`; `_closure` is called for ~150 files that share most of their modules,
        and re-parsing + walking every module's AST per call took ~100 s of this file's runtime."""
        st = os.stat(p)
        key = (p, st.st_mtime_ns, st.st_size)
        hit = cls._PARSED.get(key)
        if hit is None:
            with io.open(p, encoding="utf-8") as fh:
                src = fh.read()
            names = []
            try:
                tree = ast.parse(src)
            except SyntaxError:
                tree = None
            if tree is not None:
                for n in ast.walk(tree):
                    names += ([a.name for a in n.names] if isinstance(n, ast.Import)
                              else [n.module] if isinstance(n, ast.ImportFrom) and n.module else [])
            hit = cls._PARSED[key] = (src, tuple(names))
        return hit

    @classmethod
    def _closure(cls, path):
        """The test file plus every local module it imports, transitively: [(path, source)]."""
        mods, seen, todo, out = cls._local_modules(), set(), [path], []
        while todo:
            p = todo.pop()
            if p in seen:
                continue
            seen.add(p)
            src, names = cls._parsed(p)
            out.append((p, src))
            todo += [mods[x.split(".")[0]] for x in names if x.split(".")[0] in mods]
        return out

    @classmethod
    def covers_unreachable(cls, rel, covers):
        """The `covers` of test file `rel` that its test neither names (its own text) nor reaches by imports (module closure)."""
        test_path = os.path.join(TESTS_DIR, rel)
        files = cls._closure(test_path)
        own = files[0][1]
        for base in sorted(set(re.findall(r"[\w\-]+\.py", own))):      # a hook or script the test RUNS (subprocess) runs its imports
            for d in (LIVE_HOOKS_DIR, os.path.join(REPO_ROOT, ".laiath", "scripts")):
                if os.path.isfile(os.path.join(d, base)):
                    files += [x for x in cls._closure(os.path.join(d, base)) if x[0] not in {y[0] for y in files}]                           # the test file itself: a docstring of a library that names a file is no proof
        text = "\n".join(src for _p, src in files)
        mods = {os.path.splitext(os.path.basename(p))[0] for p, _s in files}
        bad = []
        for c in covers:
            base = os.path.basename(c)
            stem = os.path.splitext(base)[0]
            if base.endswith(".py"):
                ok = base in own or (stem.isidentifier() and stem in mods)
            else:
                ok = base in text                   # a data file (schema json, settings) is read by a module the test imports
            if not ok:
                bad.append(c)
        return bad

    def test_every_covers_entry_of_the_claim_audit_tests_is_reachable_from_its_test(self):
        """A `covers` entry is a claim that the test runs that file: it must be named by the test or a module it imports
        (transitively). The claim-audit entries (and the S2 hostile-record test) are held to it; the older entries predate the
        rule and are not checked here (R0-F-2)."""
        bad = []
        for f, meta in RT.MANIFEST.items():
            if f.startswith("claim_audit/") or f == "test_handback_hostile_records.py":
                bad += [(f, c) for c in self.covers_unreachable(f, meta["covers"])]
        self.assertEqual(bad, [], "covers entries the test cannot reach: {}".format(bad))

    S5_TESTS = ("claim_audit/test_claim_main_stop", "claim_audit/test_claim_stop_", "claim_audit/test_claim_ladder", "claim_audit/test_claim_s5_")
    S4_TESTS = ("claim_audit/test_claim_step_", "claim_audit/test_claim_stdin_")

    def test_the_covers_of_the_author_and_s5_tests_name_every_claim_module_their_test_reaches(self):
        """The inverse of the reachability check ( the S5 tests the S4 tests of the S4 review): a `_claim_*` module the test imports
        (transitively) is run by it, so a change to that module must select the test; the entry has to list it."""
        bad = []
        for f, meta in RT.MANIFEST.items():
            if f.startswith("claim_audit/test_claim_author_") or f.startswith(self.S5_TESTS + self.S4_TESTS):
                for path, _src in self._closure(os.path.join(TESTS_DIR, f)):
                    base = os.path.basename(path)
                    if os.path.dirname(os.path.abspath(path)) == os.path.abspath(LIVE_HOOKS_DIR) and base.startswith("_claim_"):
                        if ".claude/hooks/" + base not in meta["covers"]:
                            bad.append((f, base))
        self.assertEqual(bad, [], "claim modules a test reaches that its covers omit: {}".format(bad))

    @classmethod
    def reached_claim_files(cls, rel):
        """Every live claim module, hook and the funnel a test reaches: its imports (transitively) plus the hooks and scripts it
        names by file name, which it runs as subprocesses, with their imports."""
        files = cls._closure(os.path.join(TESTS_DIR, rel))
        seen = {p for p, _s in files}
        for base in sorted(set(re.findall(r"[\w\-]+\.py", files[0][1]))):
            for d in (LIVE_HOOKS_DIR, os.path.join(REPO_ROOT, ".laiath", "scripts")):
                if os.path.isfile(os.path.join(d, base)):
                    for x in cls._closure(os.path.join(d, base)):
                        if x[0] not in seen:
                            files.append(x)
                            seen.add(x[0])
        out = set()
        for path, _src in files:
            base = os.path.basename(path)
            if os.path.dirname(os.path.abspath(path)) == os.path.abspath(LIVE_HOOKS_DIR) and base.startswith(("_claim_", "claim-")):
                out.add(".claude/hooks/" + base)
            if base == "claim_funnel.py":
                out.add(".laiath/scripts/claim_funnel.py")
        return out

    def test_the_covers_of_every_claim_audit_test_name_every_claim_file_it_reaches_or_runs(self):
        """the claim_audit tests run hooks and the funnel as subprocesses and import the claim modules the funnel replays; the import-only
        inverse check cannot see those. Every claim module, hook and the funnel such a test imports or runs must be in its covers: the check covers
        every `claim_audit/` entry, not the S7 prefixes only (24 of 55 entries omitted a reached file when it was widened)."""
        bad = []
        for f, meta in RT.MANIFEST.items():
            if f.startswith("claim_audit/"):
                bad += [(f, c) for c in sorted(self.reached_claim_files(f) - set(meta["covers"]))]
        self.assertEqual(bad, [], "claim files a test reaches or runs that its covers omit: {}".format(bad))

    def test_the_s7_inverse_check_sees_an_omitted_cover(self):
        reached = self.reached_claim_files("claim_audit/test_claim_pass_gate_hook.py")
        self.assertIn(".claude/hooks/claim-step-gate.py", reached)
        self.assertIn(".claude/hooks/claim-pass-gate.py", reached)
        self.assertIn(".claude/hooks/claim-pass-gate.py", self.reached_claim_files("claim_audit/test_claim_stdin_cap.py"))

    def test_the_covers_check_sees_an_unreachable_entry(self):
        self.assertEqual(self.covers_unreachable("claim_audit/test_claim_record_decision.py",
                                                 (".claude/hooks/_claim_record.py",)), [])
        self.assertEqual(self.covers_unreachable("claim_audit/test_claim_record_decision.py",
                                                 (".claude/hooks/claim-verdict-recorder.py",
                                                  ".laiath/scripts/claim_funnel.py")),
                         [".claude/hooks/claim-verdict-recorder.py", ".laiath/scripts/claim_funnel.py"])

    def test_every_hook_is_covered_or_declared_untested(self):
        covered = set()
        for meta in RT.MANIFEST.values():
            covered.update(meta["covers"])
        untested = set(RT.UNTESTED_HOOKS)
        overlap = covered & untested
        self.assertEqual(
            overlap, set(),
            "these are in BOTH covered and UNTESTED_HOOKS -- remove from "
            "UNTESTED_HOOKS: {}".format(sorted(overlap)))

        all_hooks = {
            ".claude/hooks/" + os.path.basename(p)
            for p in glob.glob(os.path.join(LIVE_HOOKS_DIR, "*.py"))
        }
        unaccounted = all_hooks - covered - untested
        self.assertEqual(
            unaccounted, set(),
            "these hooks are neither covered by any MANIFEST entry nor "
            "declared in UNTESTED_HOOKS: {}".format(sorted(unaccounted)))

    def test_changed_selector_maps_non_code_pins_to_their_tests(self):
        """CLAUDE.md, settings.json and .md files named in a `covers` select that entry under --changed/--since;
        an uncovered .md is skipped without forcing a full run."""
        pinned = [p for p in ("CLAUDE.md", ".claude/settings.json", ".claude/agents/debug.md")
                  if any(p in m["covers"] for m in RT.MANIFEST.values())]
        self.assertTrue(pinned, "no non-code pin in any covers")
        for p in pinned:
            sel = RT.select_by_source_paths([p])
            want = {f for f, m in RT.MANIFEST.items() if p in m["covers"]}
            self.assertEqual(sel, want, p)
        self.assertEqual(RT.select_by_source_paths(["docs/no-such-note-for-hg088.md"]), set())

    def test_untested_hooks_still_exist(self):
        missing = [h for h in RT.UNTESTED_HOOKS
                  if not os.path.isfile(os.path.join(REPO_ROOT, h))]
        self.assertEqual(missing, [],
                         "UNTESTED_HOOKS lists file(s) that no longer exist "
                         "-- stale allowlist entries: {}".format(missing))

    def test_child_env_drops_the_session_id_variables(self):
        names = ("CLAUDE_CODE_SESSION_ID", "CLAUDE_SESSION_ID", "LAIATH_SESSION_ID")
        saved = {n: os.environ.get(n) for n in names}
        try:
            for n in names:
                os.environ[n] = "x"
            env = RT.child_env()
        finally:
            for n, v in saved.items():
                if v is None:
                    os.environ.pop(n, None)
                else:
                    os.environ[n] = v
        self.assertEqual([n for n in names if n in env], [])

    def test_protected_path_gate_has_a_long_timeout(self):
        self.assertGreaterEqual(RT.MANIFEST["test_protected_path_gate.py"].get("timeout_s", 0), 300)

    def test_result_line_carries_the_verdict(self):
        ok = [{"ok": True}, {"ok": True}]
        bad = [{"ok": True}, {"ok": False}]
        self.assertEqual(RT.result_line(ok), "RUN-TESTS RESULT: PASS 2/2 files")
        self.assertEqual(RT.result_line(bad),
                         "RUN-TESTS RESULT: FAIL 1 of 2 files failed (exit 1)")
        self.assertTrue(RT.result_line(ok, failed=True).startswith("RUN-TESTS RESULT: FAIL"))

    def test_finish_prints_the_result_line_on_both_paths(self):
        src = open(os.path.join(TESTS_DIR, "run_tests.py"), encoding="utf-8").read()
        body = src[src.index("def _finish("):src.index("def main(")]
        self.assertEqual(body.count("print(result_line("), 2)

    def test_every_file_est_s_within_its_budget(self):
        """T-only enforcement (no test-count condition): every MANIFEST
        file's `est_s` must be <= its `BUDGET_EXCEPTIONS` ceiling if it has
        one, else <= `FILE_BUDGET_S`. Reports every violation, not just the
        first."""
        violations = []
        for f, meta in RT.MANIFEST.items():
            ceiling, _ = RT.BUDGET_EXCEPTIONS.get(f, (RT.FILE_BUDGET_S, None))
            if meta["est_s"] > ceiling:
                violations.append((f, meta["est_s"], ceiling))
        self.assertEqual(
            violations, [],
            "file(s) exceed their runtime budget (est_s > ceiling): {}"
            .format(violations))

    def test_budget_exceptions_are_live_and_justified(self):
        """Every `BUDGET_EXCEPTIONS` entry must still be in MANIFEST, have a
        non-empty reason, and have est_s > FILE_BUDGET_S -- catches a file
        that's since been fixed/split but left in the exception list."""
        problems = []
        for f, (ceiling, reason) in RT.BUDGET_EXCEPTIONS.items():
            if f not in RT.MANIFEST:
                problems.append((f, "not in MANIFEST"))
                continue
            if not reason or not reason.strip():
                problems.append((f, "empty reason"))
            if RT.MANIFEST[f]["est_s"] <= RT.FILE_BUDGET_S:
                problems.append(
                    (f, "est_s {} <= FILE_BUDGET_S {} -- exception no "
                        "longer needed".format(RT.MANIFEST[f]["est_s"],
                                               RT.FILE_BUDGET_S)))
        self.assertEqual(problems, [],
                         "stale/invalid BUDGET_EXCEPTIONS entries: {}"
                         .format(problems))

    def test_every_kind_is_valid_and_consistent_with_the_file(self):
        """`kind` must be one of `RT.KINDS`; `smoke_*` files are scripts;
        a `unittest` file must have a `unittest.main(` entry point (otherwise
        the runner would wait for a summary line that never comes)."""
        problems = []
        for f in RT.MANIFEST:
            kind = RT.file_kind(f)
            if kind not in RT.KINDS:
                problems.append((f, "unknown kind %r" % kind))
                continue
            is_smoke = os.path.basename(f).startswith("smoke_")
            if is_smoke != (kind == "script"):
                problems.append((f, "smoke_ prefix and kind=script must agree"))
            with open(os.path.join(TESTS_DIR, f), encoding="utf-8") as fh:
                has_main = "unittest.main(" in fh.read()
            if kind == "unittest" and not has_main:
                problems.append((f, "kind=unittest but no unittest.main("))
            if kind == "pytest" and has_main:
                problems.append((f, "kind=pytest but has unittest.main("))
        self.assertEqual(problems, [])

    def test_xfail_entries_carry_a_reason(self):
        bad = [f for f, meta in RT.MANIFEST.items()
               if "xfail" in meta and not (
                   isinstance(meta["xfail"], str) and meta["xfail"].strip())]
        self.assertEqual(bad, [])

    def test_est_s_is_a_positive_int(self):
        bad = [f for f, m in RT.MANIFEST.items()
               if not isinstance(m["est_s"], int) or m["est_s"] < 1]
        self.assertEqual(bad, [])

    def test_legacy_live_tree_list_is_current(self):
        """Every grandfathered file exists and still trips the detector, so a
        converted file cannot linger in the list."""
        stale = []
        for rel in sorted(LEGACY_LIVE_TREE_TESTS):
            path = os.path.join(TESTS_DIR, rel)
            if not os.path.isfile(path):
                stale.append((rel, "missing"))
                continue
            with open(path, encoding="utf-8") as fh:
                text = fh.read()
            if not _snapshot_bypass_violations(rel, text):
                stale.append((rel, "no longer bypasses -- remove from list"))
        self.assertEqual(stale, [])

    def test_no_test_file_bypasses_the_hook_snapshot_harness(self):
        """Anti-regression for the `_hooksnapshot.py`/`_hookharness.py`
        snapshot-isolation harness: a file under `tests/` that redefines its
        own `HOOKS_DIR =` / `def load_hook`, or builds its own path into the
        hooks dir, reads the LIVE (possibly concurrently-edited)
        `.claude/hooks/` tree directly, silently opting itself out of the
        snapshot isolation every other file in this tree relies on. See
        `_snapshot_bypass_violations` for the exact patterns."""
        self_relpath = os.path.relpath(
            os.path.abspath(__file__), TESTS_DIR).replace(os.sep, "/")
        violations = []
        for relpath in sorted(_scanned_test_sources()):
            if relpath == self_relpath:
                continue  # this file's own patterns would match themselves
            if relpath in LEGACY_LIVE_TREE_TESTS:
                continue  # grandfathered; see LEGACY_LIVE_TREE_TESTS
            with open(os.path.join(TESTS_DIR, relpath), encoding="utf-8") as f:
                text = f.read()
            violations.extend(_snapshot_bypass_violations(relpath, text))
        self.assertEqual(
            violations, [],
            "file(s) bypassing the _hookharness snapshot isolation (own "
            "HOOKS_DIR=/load_hook, a freshly-built .claude/hooks path, a "
            "`..`-relative path into the hooks dir, or an un-allowlisted "
            "LIVE_HOOKS_DIR use): {}".format(violations))

    def test_snapshot_bypass_detector_catches_known_spellings(self):
        """The detector above is the only thing enforcing the isolation, so
        pin its recall: each of these spellings reads the live hooks tree
        and must be flagged (in a NON-allowlisted file)."""
        bad = [
            'HOOKS_DIR = os.path.join(HERE, "..")',
            'HOOKS_DIR: str = os.path.join(HERE, "..")',
            'HERE, HOOKS_DIR = a, b',
            'HOOK_DIR = "x"',
            'def load_hook(name):',
            'p = os.path.join(REPO_ROOT, ".claude", "hooks", "x.py")',
            'p = os.path.join(os.path.dirname(REPO_ROOT), ".claude", "hooks")',
            'p = os.path.join(\n    REPO_ROOT,\n    ".claude",\n    "hooks")',
            'p = os.path.join(REPO_ROOT, ".claude/hooks")',
            "p = os.path.join(REPO_ROOT, '.claude\\\\hooks')",
            'p = Path(REPO_ROOT) / ".claude" / "hooks"',
            'p = Path(REPO_ROOT) / ".claude/hooks/x.py"',
            'p = Path(REPO_ROOT, ".claude", "hooks")',
            'p = os.path.join(TESTS_DIR, "..", "protected-path-gate.py")',
            'p = os.path.join(HERE, "..", "..", "protected-path-gate.py")',
            'p = os.path.join(HERE, "../../protected-path-gate.py")',
            'p = os.path.join(TESTS_DIR, "..")',
            'p = os.path.dirname(TESTS_DIR)',
            'p = Path(__file__).resolve().parents[2]',
            'p = Path(__file__).parent.parent.parent',
            'from _hookharness import LIVE_HOOKS_DIR',
        ]
        for snippet in bad:
            with self.subTest(snippet=snippet):
                self.assertTrue(
                    _snapshot_bypass_violations("x/test_probe.py", snippet),
                    "detector missed a live-tree spelling: " + snippet)
        ok = [
            'from _hookharness import HOOKS_DIR, load_hook',
            'p = os.path.join(HOOKS_DIR, "x.py")',
            'cmd = "cat .claude/hooks/protected-path-gate.py"',
            '# os.path.join(REPO_ROOT, ".claude", "hooks")',
            'REPO_ROOT = os.path.abspath(os.path.join(TESTS_DIR, "..", "..", ".."))',
            's = os.path.join(REPO_ROOT, ".claude", "settings.json")',
        ]
        for snippet in ok:
            with self.subTest(snippet=snippet):
                self.assertEqual(
                    _snapshot_bypass_violations("x/test_probe.py", snippet), [])
        # Allowlisted scratch fixtures may build `<tmp>/.claude/hooks`, but
        # still never off the live `REPO_ROOT`.
        allow = next(iter(_SCRATCH_FIXTURE_ALLOWLIST))
        self.assertEqual(_snapshot_bypass_violations(
            allow, 'h = os.path.join(root, ".claude", "hooks")'), [])
        self.assertTrue(_snapshot_bypass_violations(
            allow, 'h = os.path.join(REPO_ROOT, ".claude", "hooks")'))


class IgnoreFlagTests(unittest.TestCase):
    """`run_tests.py --ignore PATH`, driven through `--list` (no snapshot, no
    test run) in a subprocess from REPO_ROOT."""

    KEY = "plan_gates/test_plan_write_gate_scratch.py"
    REPO_FORM = ".claude/hooks/tests/" + KEY

    def _run(self, *argv):
        proc = subprocess.run(
            [sys.executable, os.path.join(TESTS_DIR, "run_tests.py"), *argv],
            cwd=REPO_ROOT, capture_output=True, encoding="utf-8",
            errors="replace", timeout=60)
        return proc.returncode, proc.stdout + "\n" + proc.stderr

    def _listed(self, out):
        return [ln.strip().split()[0] for ln in out.splitlines()
                if ln.startswith("  ") and ln.strip().endswith("s)")]

    def _assert_ignored_selection(self, form):
        rc, out = self._run("--list", "--ignore", form)
        self.assertEqual(rc, 0, out)
        self.assertIn("IGNORED (--ignore): " + self.KEY, out)
        self.assertIn("{} file(s) selected".format(len(RT.MANIFEST) - 1), out)
        self.assertNotIn(self.KEY, self._listed(out))
        self.assertEqual(len(self._listed(out)), len(RT.MANIFEST) - 1, out)

    def test_repo_relative_path(self):
        self._assert_ignored_selection(self.REPO_FORM)

    def test_tests_relative_and_backslash_forms(self):
        self._assert_ignored_selection(self.KEY)
        self._assert_ignored_selection(self.REPO_FORM.replace("/", "\\"))
        self._assert_ignored_selection("./" + self.REPO_FORM)

    def test_default_run_selects_every_manifest_file(self):
        rc, out = self._run("--list")
        self.assertEqual(rc, 0, out)
        self.assertIn("{} file(s) selected".format(len(RT.MANIFEST)), out)
        self.assertNotIn("IGNORED", out)

    def test_unknown_file_is_refused(self):
        rc, out = self._run("--list", "--ignore", "plan_gates/no_such_file.py")
        self.assertNotEqual(rc, 0, out)
        self.assertIn("plan_gates/no_such_file.py", out)
        self.assertNotIn("file(s) selected", out)

    def test_basename_only_is_refused(self):
        rc, out = self._run("--list", "--ignore",
                            "test_plan_write_gate_scratch.py")
        self.assertNotEqual(rc, 0, out)
        self.assertNotIn("file(s) selected", out)

    def test_empty_selection_is_refused(self):
        rc, out = self._run("--list", "--file", self.KEY, "--ignore", self.KEY)
        self.assertNotEqual(rc, 0, out)
        self.assertIn("left no file selected", out)
        self.assertNotIn("file(s) selected", out)

    def test_ignore_with_pytest_is_refused(self):
        rc, out = self._run("--pytest", "--ignore", self.KEY)
        self.assertNotEqual(rc, 0, out)
        self.assertIn("--ignore does not apply to --pytest", out)

    def test_ignore_outside_narrowed_selection_still_prints(self):
        rc, out = self._run("--list", "--file", "meta/test_runner_manifest.py",
                            "--ignore", self.KEY)
        self.assertEqual(rc, 0, out)
        self.assertIn("IGNORED (--ignore): " + self.KEY, out)
        self.assertIn("1 file(s) selected", out)

    def test_file_with_hook_is_a_usage_error(self):
        """`--file` used to win silently over `--hook`; giving both is a parser error (exit 2)."""
        rc, out = self._run("--list", "--file", "meta/test_runner_manifest.py", "--hook", "protected-path-gate.py")
        self.assertEqual(rc, 2, out)
        self.assertIn("--file and --hook are mutually exclusive", out)
        self.assertNotIn("file(s) selected", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
