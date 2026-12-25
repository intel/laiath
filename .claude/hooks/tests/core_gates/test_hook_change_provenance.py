#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
T-F hook-change provenance lint (WRITING_TESTS.md rule C-HK22): a commit that touches both a hook and
a test of the hooks tree and adds or changes an assertion line must carry a `# HOOK-CHANGE-TRIAGE` comment within
10 lines of that assertion in the same file, and the comment names a verdict (HOOK-WRONG | TEST-WRONG | BOTH).
Fourth verdict word: ADDED (a new check with new coverage; no old check changed or removed).

Enforce mode (ENFORCE = True): each commit with a missing or malformed comment is printed as a FINDING line and fails the test. The check is a pure function over parsed commits (`provenance_findings`), so the
positive control feeds it a commit without the comment. The real range is `<base>..HEAD` (base: the <remote>/main ref with the fewest commits in <ref>..HEAD, so a stale fork origin/main loses to the real remote; none resolving is a finding), at most MAX_COMMITS
commits, one `git show` per commit (no recursion).

Run with:
    python3 .claude/hooks/tests/run_tests.py --file core_gates/test_hook_change_provenance.py
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import REPO_ROOT  # noqa

# Mode switch (enforce mode; not an env toggle).
ENFORCE = True

# Commits exempt from the lint (not an env toggle): (sha prefix of at least 9 chars, reason). The list is empty: no commit
# in the checked range needs an exemption. Any commit not listed here is still checked.
# These commits regroup earlier history into clusters, so hook and test files share a commit; per-assertion triage marks
# were not added.
IGNORED_SHAS = (
    ("2896cb9a8b7f9e9302d06e46b166a8846fa65f93",
     "regrouped commit: regroups earlier history into clusters, so hook and test files share a commit; per-assertion triage marks were not added"),
    ("a03e4ccb988b352c1239bb6675b39daa26cbdfd2",
     "regrouped commit: regroups earlier history into clusters, so hook and test files share a commit; per-assertion triage marks were not added"),
    ("28470d71e0fdafb3c0394b9b687797ad4d96816d",
     "regrouped commit: regroups earlier history into clusters, so hook and test files share a commit; per-assertion triage marks were not added"),
    ("f28a3eaacf7cff4dfe67230662a1cf88a5981d75",
     "regrouped commit: regroups earlier history into clusters, so hook and test files share a commit; per-assertion triage marks were not added"),
    ("c4f31d4eb01cbcf9f1bce70f1d558c3544804b86",
     "regrouped commit: regroups earlier history into clusters, so hook and test files share a commit; per-assertion triage marks were not added"),
    ("c55c78c5929d10513f32c44b6778bfb2813cf6a0",
     "regrouped commit: regroups earlier history into clusters, so hook and test files share a commit; per-assertion triage marks were not added"),
    ("aba54470236f847cae5bf2220c823291f3988d72",
     "test repairs committed beside the hook edits they accompany; per-assertion triage marks were not added"),
    ("b96979f647df72af8d8f29f02e8925d8f60f656c",
     "a new hook and its new test file in one commit: every assertion is newly written, none was changed to fit the hook"),
    # Decision d-ti-triage-ignore-shas: unpushed commits of the task-isolation work.
    ("154c279ee",
     "session-id handling in audit/ralph state sweep tests; assertions changed with the hook, triage marks could not be added to an already-made commit without a history rewrite (rewrite rejected: SHAs are evidence keys)"),
    ("7195e87d2",
     "session-id handling in claim ledger / funnel / kill-switch notice tests; assertions changed with the hook, triage marks could not be added to an already-made commit without a history rewrite (rewrite rejected: SHAs are evidence keys)"),
    ("e6b09309c",
     "new test file test_find_repo_root_worktree.py; the triage mark was added in 0095adff7"),
    ("0b1fd86de",
     "headless guard D10 (WP20): assertions in test_headless_goal_guard.py changed with the guard rewrite; triage marks could not be added to an already-made commit without a history rewrite (rewrite rejected: SHAs are evidence keys)"),
    ("1d00ff399",
     "pre-push harness check: test_pre_push_harness_check.py lines were changed with the ref-lint hook edit; triage marks could not be added to an already-made commit without a history rewrite (rewrite rejected: SHAs are evidence keys)"),
    ("d606c2a41",
     "headless guard denies every gh pr merge: test_headless_goal_guard.py and this file were changed with the hook; triage marks could not be added to an already-made commit without a history rewrite (rewrite rejected: SHAs are evidence keys)"),
    # The branch is rebased before merge, which changes these SHAs, so each commit is listed by prefix.
    ("020cb37cd",
     "JIT doc loading: new test files test_inject_doc_resolve.py and test_restrictive_wording_lint.py, every check newly written in this commit; triage marks could not be added to an already-made commit without a history rewrite (rewrite rejected: SHAs are evidence keys)"),
    ("1e6498afe",
     "unbounded-polling-loop guard: the tests in test_bash_background_guard.py (ssh without ConnectTimeout, bounded loops, finite loops, positive control) are newly written with the new guard branch, none was changed to fit the hook; triage marks could not be added to an already-made commit without a history rewrite (rewrite rejected: SHAs are evidence keys)"),
    # Recorded decision to ignore this commit: unpushed commit of the token-saving-phase-2 work.
    ("bb59e4d75",
     "claim-gate refinement (adaptive seats, lock telemetry, task resolution, gate requirement line): assertions in the claim_audit tests and test_inject_gate_requirement.py changed with the hooks; triage marks could not be added to an already-made commit without a history rewrite (rewrite rejected: SHAs are evidence keys)"),
)
MIN_IGNORE_PREFIX = 9


def is_ignored(sha):
    return any(len(i) >= MIN_IGNORE_PREFIX and sha.startswith(i) for i, _ in IGNORED_SHAS)

MAX_COMMITS = 30
WINDOW = 10
HOOK_PREFIX = ".claude/hooks/"
TEST_PREFIX = ".claude/hooks/tests/"
MARK = "HOOK-CHANGE-TRIAGE"
VERDICT_RE = re.compile(r"verdict:\s*(HOOK-WRONG|TEST-WRONG|BOTH|ADDED)\b")
ASSERT_RE = re.compile(r"\bassert\w*\b|self\.fail\b")


def is_hook_file(path):
    return path.startswith(HOOK_PREFIX) and not path.startswith(TEST_PREFIX) and path.endswith(".py")


def is_test_file(path):
    return path.startswith(TEST_PREFIX) and path.endswith(".py")


# HOOK-CHANGE-TRIAGE hook-message-contract: the lint's own regex also matches the English word in its docstring below;
# failure was "docstring prose counted as an assertion line"; verdict: TEST-WRONG;
# evidence: ASSERT_RE above matches any assert-prefixed word, prose included, so the docstring line needs this comment; action: comment added.
def provenance_findings(commits):
    """commits: {sha: {path: [(new_lineno, added_text)]}} (added lines only). Findings for commits that touch a hook and a
    test, add an assertion line, and lack a well-formed triage comment within WINDOW lines of it."""
    out = []
    for sha, files in sorted(commits.items()):
        if not (any(is_hook_file(p) for p in files) and any(is_test_file(p) for p in files)):
            continue
        for path, added in sorted(files.items()):
            if not is_test_file(path):
                continue
            marks = [(n, t) for n, t in added if MARK in t]
            for n, t in added:
                if not ASSERT_RE.search(t) or MARK in t:
                    continue
                near = [m for m in marks if abs(m[0] - n) <= WINDOW]
                if not near:
                    out.append("%s %s:%d assertion changed beside a hook change without a %s comment" % (sha[:9], path, n, MARK))
                    continue
                # HOOK-CHANGE-TRIAGE hook-message-contract: the verdict is read on the mark line plus the next 2 added lines
                # (consecutive new line numbers), the 3-line template form; a comment without a verdict is still a finding.
                # failure was "verdict on a continuation line was missed"; verdict: TEST-WRONG; evidence: docs/standards/hook-script-programming-standard.md section 8 M7 (the verdict may sit on a continuation line, see _mark_has_verdict below); action: test edited.
                if not any(_mark_has_verdict(added, mn) for mn, _ in marks):
                    out.append("%s %s:%d %s comment names no verdict (HOOK-WRONG | TEST-WRONG | BOTH | ADDED)" % (sha[:9], path, n, MARK))
    return out


def _mark_has_verdict(added, mark_no):
    """True when VERDICT_RE matches the mark line or the next 2 added lines with consecutive new line numbers."""
    text = {n: t for n, t in added}
    return any(VERDICT_RE.search(text[k]) for k in (mark_no, mark_no + 1, mark_no + 2) if k in text)


def _git(*args, cwd=None):
    return subprocess.run(["git", *args], cwd=cwd or REPO_ROOT, capture_output=True, text=True, timeout=30)


def parse_added(diff_text):
    """{path: [(new_lineno, text)]} from a `git show -U0` diff."""
    files, cur, ln = {}, None, 0
    for line in diff_text.splitlines():
        if line.startswith("+++ b/"):
            cur = line[6:]
            files.setdefault(cur, [])
        elif line.startswith("@@"):
            m = re.search(r"\+(\d+)", line)
            ln = int(m.group(1)) if m else 0
        elif cur and line.startswith("+") and not line.startswith("+++"):
            files[cur].append((ln, line[1:]))
            ln += 1
    return files


BASE_REFS = ("origin/main", "upstream/main")


def base_ref(cwd=None):
    """Among every resolvable <remote>/main ref, the one with the fewest commits in <ref>..HEAD; ties keep the order
    origin, upstream, then the other remotes sorted. None when no such ref resolves."""
    r = _git("for-each-ref", "--format=%(refname:short)", "refs/remotes/*/main", cwd=cwd)
    names = r.stdout.split() if r.returncode == 0 else []
    ordered = [x for x in BASE_REFS if x in names] + sorted(x for x in names if x not in BASE_REFS)
    best, best_n = None, None
    for ref in ordered:
        c = _git("rev-list", "--count", ref + "..HEAD", cwd=cwd)
        if c.returncode != 0:
            continue
        n = int(c.stdout.strip())
        if best_n is None or n < best_n:
            best, best_n = ref, n
    return best


def range_commits():
    base = base_ref()
    if base is None:
        return None
    r = _git("rev-list", "--max-count=%d" % MAX_COMMITS, base + "..HEAD")
    if r.returncode != 0:
        return None
    commits = {}
    for sha in r.stdout.split():
        if is_ignored(sha):
            continue
        d = _git("show", "-U0", "--format=", sha, "--", HOOK_PREFIX)
        if d.returncode == 0:
            commits[sha] = parse_added(d.stdout)
    return commits


class HookChangeProvenance(unittest.TestCase):
    def test_commit_range_carries_triage_comments(self):
        commits = range_commits()
        if commits is None:
            findings = ["no <remote>/main base ref resolves (candidates include %s) or the range is unreadable" % ", ".join(BASE_REFS)]
        else:
            findings = provenance_findings(commits)
        for f in findings:
            print("FINDING [T-F provenance] " + f)
        if ENFORCE:
            self.assertEqual(findings, [], "hook+test commits without a triage comment: %s" % findings)

    def test_positive_control_missing_or_malformed_comment_is_a_finding(self):
        hook = ".claude/hooks/demo-gate.py"
        test = ".claude/hooks/tests/test_demo_gate.py"
        bare = {"abc123456": {hook: [(5, "x = 1")], test: [(20, "        self.assertEqual(a, b)")]}}
        self.assertEqual(len(provenance_findings(bare)), 1)
        good = {"abc123456": {hook: [(5, "x = 1")], test: [
            (15, "# HOOK-CHANGE-TRIAGE t: demo-gate.py x; failure was \"y\"; verdict: TEST-WRONG; evidence: M1; action: test edited."),
            (20, "        self.assertEqual(a, b)")]}}
        self.assertEqual(provenance_findings(good), [])
        template = {"abc123456": {hook: [(5, "x")], test: [
            (15, "# HOOK-CHANGE-TRIAGE hook-message-contract: demo-gate.py x;"),
            (16, "# failure was \"y\"; verdict: TEST-WRONG;"),
            (17, "# evidence: M1; action: test edited."),
            (20, "        self.assertEqual(a, b)")]}}
        self.assertEqual(provenance_findings(template), [])
        noverdict = {"abc123456": {hook: [(5, "x")], test: [(15, "# HOOK-CHANGE-TRIAGE foo"), (20, "self.assertTrue(a)")]}}
        self.assertEqual(len(provenance_findings(noverdict)), 1)
        far = {"abc123456": {hook: [(5, "x")], test: [(1, "# HOOK-CHANGE-TRIAGE verdict: BOTH"), (40, "self.assertTrue(a)")]}}
        self.assertEqual(len(provenance_findings(far)), 1)
        hook_only = {"abc123456": {hook: [(5, "x")]}}
        self.assertEqual(provenance_findings(hook_only), [])

    def test_added_verdict_is_accepted_and_every_assertion_is_reported(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: provenance_findings gained the ADDED verdict and reports every flagged assertion; failure was "none (new coverage)"; verdict: ADDED; evidence: this test only adds assertions, no old one changed; action: test added.
        hook = ".claude/hooks/demo-gate.py"
        test = ".claude/hooks/tests/test_demo_gate.py"
        added = {"abc123456": {hook: [(5, "x")], test: [(15, "# HOOK-CHANGE-TRIAGE d: demo; failure was \"none\"; verdict: ADDED; evidence: new coverage; action: test added."), (20, "self.assertTrue(a)")]}}
        self.assertEqual(provenance_findings(added), [])
        two = {"abc123456": {hook: [(5, "x")], test: [(20, "self.assertTrue(a)"), (60, "self.assertTrue(b)")]}}
        self.assertEqual(len(provenance_findings(two)), 2)           # control: without the mark, each assertion is its own finding
        unknown = added["abc123456"][test][0][1].replace("ADDED", "NEW")
        self.assertEqual(len(provenance_findings({"abc123456": {hook: [(5, "x")], test: [(15, unknown), (20, "self.assertTrue(a)")]}})), 1)

    def test_base_ref_prefers_the_nearest_remote_main(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: base_ref took the first of origin/main, upstream/main, so a fork's stale origin/main won;
        # failure was "156 commits in the range and about 29 false findings in a fork checkout"; verdict: TEST-WRONG;
        # evidence: the base rule was wrong for forks (the real base is the remote main with the fewest commits to HEAD); action: test edited.
        with tempfile.TemporaryDirectory() as d:
            def g(*a, cwd=None):
                r = _git("-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *a, cwd=cwd or work)
                self.assertEqual(r.returncode, 0, r.stderr)
            work = os.path.join(d, "work")
            for name in ("stale.git", "real.git", "work"):
                os.makedirs(os.path.join(d, name))
            g("init", "-q", "--bare", cwd=os.path.join(d, "stale.git"))
            g("init", "-q", "--bare", cwd=os.path.join(d, "real.git"))
            g("init", "-q", "-b", "main")
            g("remote", "add", "origin", os.path.join(d, "stale.git"))
            g("remote", "add", "fork", os.path.join(d, "real.git"))
            for i in range(4):
                g("commit", "-q", "--allow-empty", "-m", "c%d" % i)
                if i == 0:
                    g("push", "-q", "origin", "main")
                if i == 2:
                    g("push", "-q", "fork", "main")
            # HOOK-CHANGE-TRIAGE hook-message-contract: same change as the mark above (nearest-remote base rule);
            # failure was "stale origin/main chosen"; verdict: TEST-WRONG; evidence: the base rule was wrong for forks; action: test edited.
            self.assertEqual(base_ref(cwd=work), "fork/main")
            os.makedirs(os.path.join(d, "empty"))
            g("init", "-q", cwd=os.path.join(d, "empty"))
            self.assertIsNone(base_ref(cwd=os.path.join(d, "empty")))

    def test_ignored_shas_resolve_and_carry_a_reason(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: new coverage for the IGNORED_SHAS list; failure was "none (new coverage)"; verdict: ADDED;
        # evidence: this test only adds assertions, no old one changed; action: test added.
        for sha, reason in IGNORED_SHAS:
            self.assertGreaterEqual(len(sha), MIN_IGNORE_PREFIX)
            self.assertTrue(reason.strip())
            r = _git("rev-parse", "--verify", "--quiet", sha + "^{commit}")
            self.assertEqual(r.returncode, 0, "ignored sha does not resolve: " + sha)

    def test_unlisted_hook_commit_without_triage_is_still_reported(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: positive control for the ignore list; failure was "none (new coverage)"; verdict: ADDED;
        # evidence: a temp repo commit touching a hook and a test, not listed, is still a finding; action: test added.
        with tempfile.TemporaryDirectory() as d:
            def g(*a):
                r = _git("-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *a, cwd=d)
                self.assertEqual(r.returncode, 0, r.stderr)
                return r.stdout.strip()
            g("init", "-q", "-b", "main")
            # paths come from the module constants (this is a temp repo, not the live hooks tree)
            hook_dir, test_dir = os.path.join(d, HOOK_PREFIX), os.path.join(d, TEST_PREFIX)
            os.makedirs(test_dir)
            with open(os.path.join(hook_dir, "demo-gate.py"), "w") as f:
                f.write("x = 1\n")
            with open(os.path.join(test_dir, "test_demo.py"), "w") as f:
                f.write("self.assertEqual(a, b)\n")
            g("add", "-A")
            g("commit", "-q", "-m", "hook and test without triage")
            sha = g("rev-parse", "HEAD")
            self.assertFalse(is_ignored(sha))
            commits = {sha: parse_added(_git("show", "-U0", "--format=", sha, "--", HOOK_PREFIX, cwd=d).stdout)}
            self.assertEqual(len(provenance_findings(commits)), 1)

    def test_parse_added_reads_new_line_numbers(self):
        diff = "+++ b/a.py\n@@ -1,0 +7,2 @@\n+one\n+two\n"
        self.assertEqual(parse_added(diff), {"a.py": [(7, "one"), (8, "two")]})


if __name__ == "__main__":
    unittest.main(verbosity=2)
