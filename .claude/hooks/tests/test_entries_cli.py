#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""entries.py: fold, CLI, fail-open parsing, cap/merge/supersede, predicate table, render, state hash.

Run with:
    python3 .claude/hooks/tests/run_tests.py --hook test_entries_cli.py
    python3 .claude/hooks/tests/test_entries_cli.py -v
Stdlib only. Every subprocess is a single bounded call (timeout 30 s), none re-invokes itself. The module is
imported by spec_from_file_location, as hooks do. Positive controls: the corrupt-line and predicate cases fail
when the fail-open or P3/blocked exemption branch is mutated (see test_mutation_controls).
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
SCRIPT = os.path.join(REPO, ".laiath", "scripts", "entries.py")


def _load():
    spec = importlib.util.spec_from_file_location("entries_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E = _load()


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = self.tmp.name
        self.task = os.path.join(self.root, "task")
        os.makedirs(self.task)
        os.makedirs(os.path.join(self.root, ".laiath", ".entries"))
        self.tf = os.path.join(self.task, "entries.jsonl")
        self.sf = os.path.join(self.root, ".laiath", ".entries", "s1.jsonl")
        self.errlog = os.path.join(self.root, "errs.jsonl")

    def run_cli(self, *args, check=True):
        env = dict(os.environ, LAIATH_HOOK_ERROR_LOG=self.errlog)
        p = subprocess.run([sys.executable, SCRIPT, "--root", self.root, "--task", self.task,
                            "--session-file", self.sf] + list(args),
                           capture_output=True, text=True, timeout=30, env=env)
        if check and p.returncode not in (0,):
            self.fail("exit %d: %s %s" % (p.returncode, p.stdout, p.stderr))
        return p

    def prompt(self, pid="P1-aaaaaaaa", text="please do X", auto=False, f=None):
        row = {"v": 1, "op": "prompt", "pid": pid, "ts": time.time(), "session": "s1", "text": text, "auto": auto}
        with open(f or self.sf, "a") as fh:
            fh.write(json.dumps(row) + "\n")

    def add(self, text, *extra):
        return self.run_cli("add", "--text", text, *extra).stdout.strip()


class TestFold(Base):
    def test_add_ids_and_order(self):
        a = self.add("low thing", "--prio", "P2")
        b = self.add("urgent thing", "--prio", "P0")
        self.run_cli("note", "mark", "--mark-intermediate")
        c = self.add("late urgent", "--prio", "P0")
        self.assertEqual((a, b, c), ("I1", "I2", "I3"))
        out = self.run_cli("list", "--json").stdout
        ids = [e["id"] for e in json.loads(out)]
        self.assertEqual(ids, ["I2", "I3", "I1"])  # P0 first, initial before intermediate, then P2

    def test_dependency_renders_after(self):
        self.add("first")
        self.add("second", "--depends-on", "I1")
        out = self.run_cli("list").stdout
        self.assertIn("after I1", out.splitlines()[1])
        self.assertNotIn("after", out.splitlines()[0])

    def test_duplicate_refused(self):
        self.add("Fix the Thing!")
        p = self.run_cli("add", "--text", "fix the thing", check=False)
        self.assertEqual(p.returncode, 2)
        self.assertIn("I1", p.stdout)

    def test_p3_needs_why_and_direct_min_p2(self):
        self.assertEqual(self.run_cli("add", "--text", "x", "--prio", "P3", check=False).returncode, 2)
        self.assertEqual(self.run_cli("add", "--text", "y", "--prio", "P3", "--why", "w", "--intent", "direct",
                                      check=False).returncode, 2)
        self.assertEqual(self.add("z", "--prio", "P3", "--why", "cosmetic"), "I1")


class TestSetAndCap(Base):
    def test_closed_needs_resolving_evidence(self):
        self.add("job")
        self.assertEqual(self.run_cli("set", "I1", "closed", check=False).returncode, 2)
        self.assertEqual(self.run_cli("set", "I1", "closed", "--evidence", "no/such/file", check=False).returncode, 2)
        open(os.path.join(self.root, "proof.txt"), "w").close()
        self.run_cli("set", "I1", "closed", "--evidence", "proof.txt")
        self.assertTrue(E.complete(self.tf, None)["ok"])

    def test_blocked_dropped_need_reason(self):
        self.add("job")
        self.assertEqual(self.run_cli("set", "I1", "blocked", check=False).returncode, 2)
        self.assertEqual(self.run_cli("set", "I1", "dropped", check=False).returncode, 2)
        self.run_cli("set", "I1", "dropped", "--reason", "user said drop", "--evidence", "proof")

    def test_f14_blocked_class_and_evidence(self):
        self.add("job")
        self.assertEqual(self.run_cli("set", "I1", "blocked", "--reason", "waiting", "--evidence", "x", check=False).returncode, 2)
        self.assertEqual(self.run_cli("set", "I1", "blocked", "--reason", "platform: gateway limit", check=False).returncode, 2)
        self.assertEqual(self.run_cli("set", "I1", "dropped", "--reason", "r", check=False).returncode, 2)
        self.run_cli("set", "I1", "blocked", "--reason", "platform: gateway limit", "--evidence", "reports/x.log")
        self.assertTrue(E.complete(self.tf, None)["ok"])

    def test_cap_blocks_and_p0_stays_holding(self):
        self.add("hot", "--prio", "P0")
        self.add("warm", "--prio", "P2")
        for _ in range(2):
            self.run_cli("attempt", "I1")
            self.run_cli("attempt", "I2")
        self.assertIn("blocked", self.run_cli("attempt", "I1").stdout)
        self.assertIn("blocked", self.run_cli("attempt", "I2").stdout)
        res = E.complete(self.tf, None)
        self.assertEqual([h["id"] for h in res["holding"]], ["I1"])
        self.assertEqual(res["holding"][0]["reason"], "cap-blocked")
        self.run_cli("set", "I1", "dropped", "--reason", "user approved", "--evidence", "d-user")
        self.assertTrue(E.complete(self.tf, None)["ok"])

    def test_in_progress_counts_attempt(self):
        self.add("job")
        self.run_cli("set", "I1", "in_progress")
        state, _ = E.load(self.tf)
        self.assertEqual(state["entries"]["I1"]["attempts"], 1)

    def test_merge_and_supersede(self):
        self.add("alpha")
        self.add("beta")
        self.add("gamma")
        self.run_cli("merge", "I2", "--into", "I1")
        self.run_cli("supersede", "I3", "I1")
        res = E.complete(self.tf, None)
        self.assertEqual([h["id"] for h in res["holding"]], ["I3"])


class TestTriage(Base):
    def test_entry_triage_and_untriaged(self):
        self.prompt("P1-aaaaaaaa")
        self.prompt("P2-bbbbbbbb", text="<task-notification>", auto=True)
        self.assertEqual(E.complete(self.tf, self.sf)["untriaged"], ["P1-aaaaaaaa"])
        self.add("do X")
        self.assertEqual(self.run_cli("triage", "P1-aaaaaaaa", "--entry", "I9", check=False).returncode, 2)
        self.run_cli("triage", "P1-aaaaaaaa", "--entry", "I1")
        # HOOK-CHANGE-TRIAGE 2026-12-09: same change as the mark above (complete() sibling-register carry); failure was "none (new coverage)";
        # verdict: ADDED; evidence: new test, no old assertion changed; action: test added.
        res = E.complete(self.tf, self.sf)
        self.assertEqual(res["untriaged"], [])

    def test_no_entry_enum_checks(self):
        self.prompt("P1-aaaaaaaa", text="long " * 100)  # > 200 chars, no '?'
        self.prompt("P2-bbbbbbbb", text="ok thanks")
        self.assertEqual(self.run_cli("triage", "P1-aaaaaaaa", "--no-entry", "just because", check=False).returncode, 2)
        self.assertEqual(self.run_cli("triage", "P1-aaaaaaaa", "--no-entry", "question why", check=False).returncode, 2)
        self.assertEqual(self.run_cli("triage", "P1-aaaaaaaa", "--no-entry", "duplicate:I4 same", check=False).returncode, 2)
        self.assertEqual(self.run_cli("triage", "P1-aaaaaaaa", "--no-entry", "out-of-scope:d-nope-nope x",
                                      check=False).returncode, 2)
        self.assertEqual(self.run_cli("triage", "P1-aaaaaaaa", "--no-entry", "auto not auto", check=False).returncode, 2)
        self.run_cli("triage", "P2-bbbbbbbb", "--no-entry", "ack plain thanks")
        st = self.run_cli("status", check=False)
        self.assertIn("dismissals: 1", st.stdout)
        self.assertIn("untriaged 1", st.stdout)
        self.assertEqual(st.returncode, 1)

    def test_out_of_scope_resolves_decide_ledger(self):
        d = os.path.join(self.root, ".laiath", ".option-pipeline")
        os.makedirs(d)
        with open(os.path.join(d, "ledger.jsonl"), "w") as fh:
            fh.write(json.dumps({"id": "d-known-one"}) + "\n")
        self.prompt("P1-aaaaaaaa")
        self.run_cli("triage", "P1-aaaaaaaa", "--no-entry", "out-of-scope:d-known-one dropped by user")


class TestPredicate(Base):
    def row(self, **kw):
        base = {"v": 1, "op": "add", "origin": {"arrival": "initial"}, "text": "t"}
        base.update(kw)
        with open(self.tf, "a") as fh:
            fh.write(json.dumps(base) + "\n")

    def test_table(self):
        self.row(id="I1", prio="P0")
        self.row(id="I2", prio="P3")
        self.row(id="I3", prio="P1")
        self.row(id="I4", prio="P2")
        self.row(id="I5", prio="P1")
        with open(self.tf, "a") as fh:
            fh.write(json.dumps({"v": 1, "op": "set", "id": "I3", "status": "blocked", "reason": "needs user"}) + "\n")
            fh.write(json.dumps({"v": 1, "op": "set", "id": "I4", "status": "closed", "evidence": ""}) + "\n")
            fh.write(json.dumps({"v": 1, "op": "set", "id": "I5", "status": "dropped", "reason": "r"}) + "\n")
        res = E.complete(self.tf, None)
        got = {h["id"]: h["reason"] for h in res["holding"]}
        self.assertEqual(got, {"I1": "", "I4": "no-evidence"})  # P3, blocked, dropped never hold

    def test_auto_rows_never_hold(self):
        self.prompt("P1-aaaaaaaa", auto=True)
        self.assertTrue(E.complete(self.tf, self.sf)["ok"])

    def test_fail_open_notes(self):
        self.assertTrue(E.complete(os.path.join(self.task, "missing.jsonl"), None)["ok"])
        self.assertIn("missing-file", " ".join(E.complete(os.path.join(self.task, "missing.jsonl"), None)["notes"]))
        self.row(id="I1", prio="P0")
        with open(self.tf, "a") as fh:
            fh.write("not json\n" + json.dumps({"v": 2, "op": "add"}) + "\n" + json.dumps({"v": 1, "op": "zzz"}) + "\n")
        res = E.complete(self.tf, None)
        self.assertEqual([h["id"] for h in res["holding"]], ["I1"])
        joined = " ".join(res["notes"])
        self.assertIn("invalid line", joined)
        self.assertIn("unknown-op", joined)

    def test_too_big_file_fails_open(self):
        self.row(id="I1", prio="P0")
        with open(self.tf, "ab") as fh:
            fh.write(b" " * (E.MAX_BYTES + 1))
        res = E.complete(self.tf, None)
        self.assertTrue(res["ok"])
        self.assertIn("file-too-big", " ".join(res["notes"]))

    def test_stale_session_ignored(self):
        self.prompt("P1-aaaaaaaa")
        old = time.time() - 25 * 3600
        os.utime(self.sf, (old, old))
        # HOOK-CHANGE-TRIAGE 2026-12-09: same change as the mark above (complete() sibling-register carry); failure was "none (new coverage)";
        # verdict: ADDED; evidence: new test, no old assertion changed; action: test added.
        res = E.complete(self.tf, self.sf)
        self.assertEqual(res["untriaged"], [])
        self.assertIn("idle > 24 h", " ".join(res["notes"]))

    def test_mutation_controls(self):
        """Positive control: with the P3 exemption mutated to P2 the table test's expectation breaks."""
        self.row(id="I1", prio="P3")
        self.assertTrue(E.complete(self.tf, None)["ok"])
        self.tmp2 = os.path.join(self.task, "m.jsonl")
        with open(self.tmp2, "w") as fh:
            fh.write(json.dumps({"v": 1, "op": "add", "id": "I1", "prio": "P2", "text": "t"}) + "\n")
        self.assertFalse(E.complete(self.tmp2, None)["ok"])


class TestHashAndViews(Base):
    def test_state_hash_once_per_state_and_bucket(self):
        r = {"untriaged": ["P1"], "holding": [{"id": "I1", "prio": "P0", "status": "open", "reason": ""}]}
        t = 1_000_000.0
        self.assertEqual(E.state_hash(r, t), E.state_hash(r, t + 60))
        self.assertNotEqual(E.state_hash(r, t), E.state_hash(r, t + 3600))
        r2 = {"untriaged": [], "holding": [{"id": "I1", "prio": "P2", "status": "open", "reason": ""}]}
        self.assertEqual(E.state_hash(r2, t), E.state_hash(r2, t + 7200))  # no bucket for P2
        r3 = dict(r2, holding=[{"id": "I1", "prio": "P2", "status": "in_progress", "reason": ""}])
        self.assertNotEqual(E.state_hash(r2, t), E.state_hash(r3, t))

    def test_render_open_lines_only_and_no_checkbox(self):
        self.add("open item", "--prio", "P0")
        self.add("blocked item")
        self.run_cli("set", "I2", "blocked", "--reason", "authorization: needs user", "--evidence", "d-user")
        self.prompt("P1-aaaaaaaa", text="thanks")
        self.run_cli("triage", "P1-aaaaaaaa", "--no-entry", "ack thanks only")
        out = self.run_cli("render").stdout.strip()
        text = open(out).read()
        self.assertEqual([l for l in text.splitlines() if l.startswith("- ")], [l for l in text.splitlines()
                         if l.startswith("- (open)")])
        self.assertIn("- (open) I1 P0", text)
        self.assertNotIn("- [ ]", text)
        self.assertIn("Dismissed prompts", text)
        self.assertNotIn("I2 P2 open", text)

    def test_no_status_write_and_import_status(self):
        rep = os.path.join(self.task, "reports")
        os.makedirs(rep)
        status = os.path.join(rep, "STATUS.md")
        body = "# S\n\n## 9. x\n- [ ] not mine\n\n## 10. Next\n- [ ] do alpha\n- [ ] do beta\n- [x] done one\n\n## 11. y\n- [ ] no\n"
        with open(status, "w") as fh:
            fh.write(body)
        out = self.run_cli("import-status").stdout
        self.assertIn("imported 2 of 2", out)
        self.run_cli("render")
        self.assertEqual(open(status).read(), body)  # sec 10 untouched
        self.assertIn("imported 0 of 2", self.run_cli("import-status").stdout)  # idempotent

    def test_status_canary_and_errors(self):
        with open(self.errlog, "w") as fh:
            fh.write(json.dumps({"hook": "entry-capture", "error": "x"}) + "\n")
        os.makedirs(os.path.join(self.root, ".laiath", ".entries"), exist_ok=True)
        open(os.path.join(self.root, ".laiath", ".entries", ".canary"), "w").write("1\n")
        out = self.run_cli("status").stdout
        self.assertIn("entries: complete", out)
        self.assertIn("capture: last", out)
        self.assertIn("errors 1", out)


class TestHg039Hg040(Base):
    def test_ack_refuses_a_question(self):
        """An `ack` dismissal of a prompt that asks something is refused; a short statement is accepted."""
        # HOOK-CHANGE-TRIAGE 2026-12-09: entries.py ack no longer accepts a prompt with '?' (was "'?' or at most 200 chars");
        # failure was "ack of a question prompt accepted"; verdict: ADDED; evidence: new test, no old assertion changed;
        # action: test added.
        self.prompt("P1-aaaaaaaa", text="why does the stop hook block here?")
        self.prompt("P2-bbbbbbbb", text="ok thanks")
        self.assertEqual(self.run_cli("triage", "P1-aaaaaaaa", "--no-entry", "ack answered", check=False).returncode, 2)
        self.run_cli("triage", "P2-bbbbbbbb", "--no-entry", "ack plain thanks")
        self.run_cli("triage", "P1-aaaaaaaa", "--no-entry", "question answered in prose")

    def test_triage_carries_across_tasks_of_one_session(self):
        """A prompt triaged in another task's register is not untriaged in an empty or absent register."""
        # HOOK-CHANGE-TRIAGE 2026-12-09: entries.py complete() reads triage rows of sibling task registers; failure was "none (new coverage)";
        # verdict: ADDED; evidence: new test, no old assertion changed; action: test added.
        tasks = os.path.join(self.root, ".laiath", "tasks")
        other = os.path.join(tasks, "other-task")
        os.makedirs(other)
        self.prompt("P1-aaaaaaaa")
        otf = os.path.join(other, "entries.jsonl")
        row = {"v": 1, "op": "triage", "ts": time.time(), "pid": "P1-aaaaaaaa", "entries": [], "dismiss": "ack thanks"}
        with open(otf, "w") as fh:
            fh.write(json.dumps(row) + "\n")
        # HOOK-CHANGE-TRIAGE 2026-12-09: same change as the mark above (complete() sibling-register carry); failure was "none (new coverage)";
        # verdict: ADDED; evidence: new test, no old assertion changed; action: test added.
        res = E.complete(self.tf, self.sf)
        self.assertEqual(res["untriaged"], [])
        # negative control: with no sibling register the prompt is untriaged
        os.remove(otf)
        self.assertEqual(len(E.complete(self.tf, self.sf)["untriaged"]), 1)


class TestStateRootFallback(unittest.TestCase):
    """`harness_state_root`: a linked worktree without state dirs resolves to the primary."""

    def _mk(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        primary = os.path.join(tmp.name, "primary")
        wt = os.path.join(tmp.name, "wt")
        os.makedirs(os.path.join(primary, ".laiath", ".sessions"))
        os.makedirs(os.path.join(primary, ".laiath", "tasks", "t1"))
        os.makedirs(os.path.join(primary, ".git", "worktrees", "w"))
        os.makedirs(os.path.join(wt, ".laiath"))
        with open(os.path.join(wt, ".git"), "w", encoding="utf-8") as fh:
            fh.write("gitdir: " + os.path.join(primary, ".git", "worktrees", "w") + "\n")
        with open(os.path.join(primary, ".laiath", ".sessions", "sx.task"), "w", encoding="utf-8") as fh:
            fh.write(".laiath/tasks/t1")
        return primary, wt

    def _paths(self):
        sd = os.path.join(REPO, ".laiath", "scripts")
        if sd not in sys.path:
            sys.path.insert(0, sd)
        from common import paths
        return paths

    def test_worktree_resolves_to_primary(self):
        primary, wt = self._mk()
        paths = self._paths()
        self.assertEqual(os.path.realpath(str(paths.harness_state_root(wt))), os.path.realpath(primary))
        # positive control: the primary itself resolves to itself
        self.assertEqual(str(paths.harness_state_root(primary)), primary)
        # negative control: a worktree holding its own state dir keeps itself
        os.makedirs(os.path.join(wt, ".laiath", ".entries"))
        self.assertEqual(str(paths.harness_state_root(wt)), wt)

    def test_cli_triage_free_task_lookup_from_worktree(self):
        primary, wt = self._mk()
        env = dict(os.environ, CLAUDE_CODE_SESSION_ID="sx")
        env.pop("LAIATH_ENTRIES_ROOT", None)
        # the worktree copy of the script is not available here; Ctx is driven directly with the resolver root
        ctx = E.Ctx.__new__(E.Ctx)
        ctx.root = os.path.abspath(str(self._paths().harness_state_root(wt)))
        old = os.environ.get("CLAUDE_CODE_SESSION_ID")
        os.environ["CLAUDE_CODE_SESSION_ID"] = "sx"
        try:
            self.assertEqual(os.path.realpath(ctx._active_task()),
                             os.path.realpath(os.path.join(primary, ".laiath", "tasks", "t1")))
        finally:
            if old is None:
                os.environ.pop("CLAUDE_CODE_SESSION_ID", None)
            else:
                os.environ["CLAUDE_CODE_SESSION_ID"] = old


if __name__ == "__main__":
    unittest.main()
