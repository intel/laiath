# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import check_verdict as cv  # noqa: E402
import repo_ult  # noqa: E402

_RU_MOD = repo_ult  # TestCli.repo_ult (a method) shadows the module name inside the class body

REASON = "open FINDING F1 unresolved"


def git(cwd, *a):
    return subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


class Base(unittest.TestCase):
    def setUp(self):
        env = mock.patch.dict(os.environ)  # interactive by default, also under a headless CI shell
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("LAIATH_HEADLESS_GOAL", None)
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        git(self.root, "init", "-q")
        git(self.root, "config", "user.email", "t@t")
        git(self.root, "config", "user.name", "t")
        (self.root / "a.txt").write_text("x")
        git(self.root, "add", ".")
        git(self.root, "commit", "-qm", "c1")
        self.sha = git(self.root, "rev-parse", "HEAD")
        self.task = self.root / "task"
        (self.task / "wp").mkdir(parents=True)
        (self.task / "wp" / "FIX1.md").write_text("f")

    def tearDown(self):
        self.tmp.cleanup()

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = cv.main(list(args))
        return code, out.getvalue() + err.getvalue()

    def rec(self, verdict, mode="review", *extra, sha=None):
        return self.run_cli("record", str(self.task), "--mode", mode, "--sha", sha or self.sha,
                            "--verdict", verdict, *extra)

    def nc(self, mode="review"):
        return self.rec("not_clear", mode, "--reason", REASON)


class TestCli(Base):
    def test_exit_codes_and_refusals(self):
        t = str(self.task)
        self.assertEqual(self.run_cli("record", t, "--mode", "review", "--sha", "deadbeef" * 5,
                                      "--verdict", "clear")[0], 2)
        self.assertEqual(self.rec("not_clear")[0], 2)
        self.assertEqual(self.rec("not_clear", "review", "--reason", "short")[0], 2)
        self.assertEqual(self.rec("escalate")[0], 2)
        self.assertEqual(self.rec("not_clear", "review", "--reason", REASON, "--fix", "wp/NOPE.md")[0], 2)
        self.assertEqual(self.run_cli("record", t, "--mode", "bogus", "--sha", self.sha,
                                      "--verdict", "clear")[0], 2)
        self.assertEqual(self.run_cli("record", str(self.root / "missing"), "--mode", "review",
                                      "--sha", self.sha, "--verdict", "clear")[0], 2)
        code, out = self.rec("clear", "review", "--fix", str(self.task / "wp" / "FIX1.md"))
        self.assertEqual(code, 6)
        self.assertIn("REFUSED clear-with-fix", out)
        code, out = self.rec("clear")
        self.assertEqual((code, out.strip()), (0, f"VERDICT-RECORDED review {self.sha[:12]} clear"))
        r = cv.latest(self.task)
        self.assertIsNone(r["gate_clear"])
        self.assertEqual(len(r["sha"]), 40)
        code, out = self.run_cli("show", t)
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["verdict"], "clear")
        self.assertEqual(self.run_cli("show", t, "--mode", "gate"), (3, "NO-VERDICT\n"))

    @mock.patch.object(repo_ult, "REPO_ULT_SKIPPED", False)
    def test_pr_review_mode_skips_gate_only_checks(self):
        # a testset exists but no repo-ult / validation-status files: gate would refuse, pr-review must not
        (self.task / "validation-testset.yaml").write_text("x")
        self.assertEqual(self.rec("clear", "gate")[0], 6)
        code, out = self.rec("clear", "pr-review")
        self.assertEqual((code, out.strip()), (0, f"VERDICT-RECORDED pr-review {self.sha[:12]} clear"))
        code, out = self.run_cli("show", str(self.task), "--mode", "pr-review")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["mode"], "pr-review")
        self.assertEqual(self.run_cli("show", str(self.task), "--mode", "review"), (3, "NO-VERDICT\n"))

    def test_gate_clear_refusal(self):
        status = self.task / "validation-status.json"
        (self.task / "validation-testset.yaml").write_text("x")
        self.repo_ult("green")
        code, out = self.rec("clear", "gate")
        self.assertEqual(code, 6)
        self.assertIn("REFUSED gate-clear-not-green", out)
        st = {"head_commit": "0" * 40, "summary": {"gate_clear": True}}
        status.write_text(json.dumps(st))
        self.assertEqual(self.rec("clear", "gate")[0], 6)
        st["head_commit"] = self.sha
        st["summary"]["gate_clear"] = False
        status.write_text(json.dumps(st))
        self.assertEqual(self.rec("clear", "gate")[0], 6)
        self.assertEqual(self.rec("clear", "review")[0], 0)
        self.assertIs(cv.latest(self.task)["gate_clear"], False)
        st["summary"]["gate_clear"] = True
        status.write_text(json.dumps(st))
        self.assertEqual(self.rec("clear", "gate")[0], 0)
        self.assertIs(cv.latest(self.task)["gate_clear"], True)

    def repo_ult(self, outcome, kind="full"):
        with open(self.task / "repo-ult-runs.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"schema": "laiath.repo-ult/v1", "head": self.sha, "kind": kind,
                                "outcome": outcome}) + "\n")

    def test_repo_ult_skipped_allows_gate_clear(self):
        (self.task / "validation-testset.yaml").write_text("task_type: [FE]\ncases: []\n")
        (self.task / "validation-status.json").write_text(
            json.dumps({"head_commit": self.sha, "summary": {"gate_clear": True}}))
        with mock.patch.object(repo_ult, "REPO_ULT_SKIPPED", True):
            self.assertEqual(self.rec("clear", "gate")[0], 0)

    @mock.patch.object(_RU_MOD, "REPO_ULT_SKIPPED", False)
    def test_repo_ult_refusal_reads_record_file(self):
        (self.task / "validation-testset.yaml").write_text("x")
        # status json says gate_clear true, but the record file decides
        (self.task / "validation-status.json").write_text(
            json.dumps({"head_commit": self.sha, "summary": {"gate_clear": True}}))
        f = self.task / cv.FILE
        code, out = self.rec("clear", "gate")
        self.assertEqual(code, 6)
        self.assertIn("REFUSED repo-ult-not-green", out)
        self.assertIn("missing", out)
        self.assertFalse(f.exists())
        self.repo_ult("fail")
        code, out = self.rec("clear", "gate")
        self.assertEqual(code, 6)
        self.assertIn("has fail", out)
        self.repo_ult("not_green")
        self.assertEqual(self.rec("clear", "gate")[0], 6)
        # non-gate modes and not_clear verdicts are unaffected
        self.assertEqual(self.rec("clear", "review")[0], 0)
        self.assertEqual(self.nc("gate")[0], 0)
        # green passes; exempt passes
        self.repo_ult("green")
        self.assertEqual(self.rec("clear", "gate")[0], 0)
        (self.task / "repo-ult-runs.jsonl").unlink()
        self.repo_ult("exempt", kind="exempt")
        self.assertEqual(self.rec("clear", "gate")[0], 0)

    @mock.patch.object(_RU_MOD, "REPO_ULT_SKIPPED", False)
    def test_repo_ult_not_required_for_lite_testset(self):
        (self.task / "validation-status.json").write_text(
            json.dumps({"head_commit": self.sha, "summary": {"gate_clear": True}}))
        for tok, ok in (("FL", True), ("DL", True), ("FE", False)):
            (self.task / "validation-testset.yaml").write_text(f"task_type: [{tok}]\ncases: []\n")
            code, out = self.rec("clear", "gate")
            if ok:
                self.assertEqual(code, 0, out)
            else:
                self.assertEqual(code, 6)
                self.assertIn("REFUSED repo-ult-not-green", out)

    def test_repo_ult_not_required_without_testset(self):
        self.assertEqual(self.rec("clear", "gate")[0], 0)

    def test_streak_cap(self):
        self.assertEqual(self.nc()[0], 0)
        self.assertEqual(self.nc("gate")[0], 0)  # review + gate share one streak
        self.assertEqual(cv.not_clear_streak(self.task), 2)
        code, out = self.nc()
        self.assertEqual(code, 6)
        self.assertIn("REFUSED fix-loop-cap", out)
        self.assertIn("--verdict escalate", out)
        self.assertEqual(cv.not_clear_streak(self.task), 2)
        self.assertEqual(self.rec("escalate", "review", "--reason", REASON)[0], 0)
        self.assertEqual(cv.not_clear_streak(self.task), 0)
        # a not_clear after an unresolved escalate is refused by design (plan.md D2 step 3)
        code, out = self.nc()
        self.assertEqual(code, 6)
        self.assertIn("escalate-unresolved", out)
        ts = cv.latest(self.task)["ts"]
        # a post-cutover escalate is closed only by a plan `resolve` record (FIX2), not a bare plan.md line
        (self.task / "wp" / "FIX1.md").write_text("## ULT\n| U1 | r | d | 1 | c |\n", encoding="utf-8")
        self.assertEqual(self.run_cli("resolve", str(self.task), "--escalate-ts", ts, "--fix",
                                      str(self.task / "wp" / "FIX1.md"), "--reason", REASON)[0], 0)
        self.assertEqual(self.nc()[0], 0)
        self.assertEqual(self.nc()[0], 0)
        self.assertEqual(self.rec("clear")[0], 0)
        self.assertEqual(self.nc()[0], 0)
        self.assertEqual(cv.not_clear_streak(self.task), 1)

    def test_append_after_truncated_last_line(self):
        partial = '{"ts": "2026-10-15T00:00:00Z", "mode": "review", "verdict": "not_cl'
        (self.task / cv.FILE).write_text(partial, encoding="utf-8")
        code, out = self.rec("clear")
        self.assertEqual(code, 0, out)
        self.assertEqual(len(cv.load(self.task)), 1)
        self.assertEqual(cv.latest(self.task)["verdict"], "clear")
        self.assertEqual((self.task / cv.FILE).read_text(encoding="utf-8").splitlines()[0], partial)

    def test_refusals_leave_file_byte_identical(self):
        f = self.task / cv.FILE
        self.assertEqual(self.rec("clear")[0], 0)
        fix = str(self.task / "wp" / "FIX1.md")
        cases = [
            (2, lambda: self.rec("clear", sha="deadbeef" * 5)),
            (2, lambda: self.rec("not_clear")),
            (2, lambda: self.rec("not_clear", "review", "--reason", "short")),
            (6, lambda: self.rec("clear", "review", "--fix", fix)),
            (6, lambda: (self.task / "validation-testset.yaml").write_text("x") and None
             or self.rec("clear", "gate")),  # repo-ult-not-green (no record)
        ]
        for want, call in cases:
            before = f.read_bytes()
            self.assertEqual(call()[0], want)
            self.assertEqual(f.read_bytes(), before)
        self.assertEqual(self.nc()[0], 0)
        self.assertEqual(self.nc()[0], 0)
        before = f.read_bytes()
        code, out = self.nc()
        self.assertEqual(code, 6)
        self.assertIn("REFUSED fix-loop-cap", out)
        self.assertEqual(f.read_bytes(), before)

    def test_fix_path_recorded(self):
        code, _ = self.rec("not_clear", "review", "--reason", REASON, "--fix", str(self.task / "wp" / "FIX1.md"))
        self.assertEqual(code, 0)
        self.assertEqual(len(cv.latest(self.task)["fix"]), 1)

    def test_fix_multi_value_recorded(self):
        (self.task / "wp" / "FIX2.md").write_text("f")
        code, out = self.rec("not_clear", "review", "--reason", REASON,
                             "--fix", "wp/FIX1.md", "wp/FIX2.md")
        self.assertEqual(code, 0, out)
        self.assertEqual([Path(x).name for x in cv.latest(self.task)["fix"]], ["FIX1.md", "FIX2.md"])

    def test_fix_paths_stored_repo_relative(self):
        t = self.root / ".laiath" / "tasks" / "t1"
        (t / "wp").mkdir(parents=True)
        fx = t / "wp" / "FIX1.md"
        fx.write_text("f")
        want = ".laiath/tasks/t1/wp/FIX1.md"
        for form in ("wp/FIX1.md", want, want.replace("/", "\\"), str(fx)):
            with self.subTest(form=form):
                code, out = self.run_cli("record", str(t), "--mode", "review", "--sha", self.sha,
                                         "--verdict", "not_clear", "--reason", REASON, "--fix", form)
                self.assertEqual(code, 0, out)
                last = (t / cv.FILE).read_text().splitlines()[-1]
                self.assertEqual(json.loads(last)["fix"], [want])
                (t / cv.FILE).unlink()  # keep the fix-loop streak out of this table
        with tempfile.TemporaryDirectory() as other:
            outside = Path(other) / "FIX9.md"
            outside.write_text("f")
            code, out = self.run_cli("record", str(t), "--mode", "review", "--sha", self.sha,
                                     "--verdict", "not_clear", "--reason", REASON, "--fix", str(outside))
            self.assertEqual(code, 2)
            self.assertIn("outside the repository", out)

    def test_code_gate_pin_commit_tree(self):
        def rc(*a):
            return subprocess.run(["git", *a], cwd=self.root, capture_output=True, text=True).returncode

        def pin(msg="fix"):
            return git(self.root, "commit-tree", git(self.root, "write-tree"), "-p", "HEAD", "-m", msg)

        def names(*a):
            return git(self.root, "diff", "--name-only", *a).splitlines()

        for n in ("f.txt", "t.txt"):
            (self.root / n).write_text("old")
        git(self.root, "add", ".")
        git(self.root, "commit", "-qm", "c2")
        head0 = git(self.root, "rev-parse", "HEAD")
        # nothing staged: no pin (a testset/driver-only fix)
        self.assertEqual(rc("diff", "--cached", "--quiet"), 0)
        (self.root / "f.txt").write_text("new")
        (self.root / "u.txt").write_text("u")
        git(self.root, "add", "f.txt", "u.txt")
        (self.root / "t.txt").write_text("dirty")  # modified, unstaged
        index0 = git(self.root, "write-tree")
        self.assertEqual(rc("diff", "--cached", "--quiet"), 1)
        s = pin()
        # the pin is recordable and the full sha is stored
        code, out = self.rec("clear", sha=s)
        self.assertEqual((code, out.strip()), (0, f"VERDICT-RECORDED review {s[:12]} clear"))
        self.assertEqual(cv.latest(self.task)["sha"], s)
        # pin tree: F and U new, T old; HEAD, index, working tree untouched
        self.assertEqual(git(self.root, "show", f"{s}:f.txt"), "new")
        self.assertEqual(git(self.root, "show", f"{s}:u.txt"), "u")
        self.assertEqual(git(self.root, "show", f"{s}:t.txt"), "old")
        self.assertEqual(git(self.root, "rev-parse", "HEAD"), head0)
        self.assertEqual(git(self.root, "write-tree"), index0)
        self.assertEqual((self.root / "t.txt").read_text(), "dirty")
        # a file staged after the pin is the unreviewed delta
        (self.root / "x.txt").write_text("x")
        git(self.root, "add", "x.txt")
        git(self.root, "commit", "-qm", "land")
        self.assertEqual(rc("merge-base", "--is-ancestor", s, "HEAD"), 1)
        self.assertEqual(rc("merge-base", "--is-ancestor", f"{s}^", "HEAD"), 0)
        self.assertEqual(names(s, "HEAD"), ["x.txt"])
        # a commit of exactly the pinned index: empty delta
        (self.root / "f.txt").write_text("new2")
        git(self.root, "add", "f.txt")
        s0 = pin()
        git(self.root, "commit", "-qm", "land2")
        self.assertEqual(rc("diff", "--quiet", s0, "HEAD"), 0)
        self.assertEqual(rc("merge-base", "--is-ancestor", s0, "HEAD"), 1)
        # FIX re-pin: S2 is a new pin from the same HEAD, delta = the re-edited file
        (self.root / "f.txt").write_text("new3")
        git(self.root, "add", "f.txt")
        s1 = pin()
        (self.root / "u.txt").write_text("u2")
        git(self.root, "add", "u.txt")
        s2 = pin()
        self.assertEqual(rc("merge-base", "--is-ancestor", f"{s1}^", s2), 0)
        self.assertEqual(names(s1, s2), ["u.txt"])


class TestLibrary(Base):
    def test_latest_filters_and_malformed(self):
        now = datetime.now(timezone.utc)

        def line(ts, mode, sha, v):
            return json.dumps({"ts": ts.strftime("%Y-%m-%dT%H:%M:%SZ"), "mode": mode, "sha": sha,
                               "verdict": v, "reason": "", "fix": [], "gate_clear": None, "dirty": False})
        old = now - timedelta(hours=2)
        lines = [line(old, "review", "a" * 40, "clear"), "not json{", '{"verdict": "weird"}', "",
                 line(now, "gate", "b" * 40, "not_clear")]
        (self.task / cv.FILE).write_text("\n".join(lines) + "\n")
        self.assertEqual(len(cv.load(self.task)), 2)
        self.assertEqual(cv.latest(self.task)["mode"], "gate")
        self.assertEqual(cv.latest(self.task, mode="review")["sha"], "a" * 40)
        self.assertEqual(cv.latest(self.task, sha="aaaa")["mode"], "review")
        self.assertEqual(cv.latest(self.task, sha="a" * 40 + "ff")["mode"], "review")
        self.assertIsNone(cv.latest(self.task, sha="cccc"))
        self.assertIsNone(cv.latest(self.task, mode="review", since=now - timedelta(hours=1)))
        self.assertEqual(cv.latest(self.task, since=now - timedelta(seconds=30))["mode"], "gate")
        self.assertIsNone(cv.latest(self.task / "nope"))
        self.assertEqual(self.run_cli("show", str(self.task), "--since", "garbage")[0], 2)

class TestInvariantDeferred(Base):
    DEF = "FINDING LOW plan-deviation foo | DEFERRED out-of-scope\n"

    def setUp(self):
        super().setUp()
        self.f = self.task / "check-findings.md"

    def test_deferred_plan_deviation_refuses_clear(self):
        self.f.write_text("x\n" + self.DEF)
        for mode in ("review", "gate"):
            code, out = self.rec("clear", mode)
            self.assertEqual(code, 6)
            self.assertIn("REFUSED invariant-deferred: check-findings.md:2", out)
        self.assertFalse((self.task / cv.FILE).exists())

    def test_deferred_evidence_condition_refuses_clear(self):
        self.f.write_text("x\nFINDING MED drv.py:9 evidence-condition-weakened foo | DEFERRED own-round\n")
        code, out = self.rec("clear")
        self.assertEqual(code, 6)
        self.assertIn("REFUSED invariant-deferred: check-findings.md:2", out)
        self.assertFalse((self.task / cv.FILE).exists())

    def test_refusal_independent_of_sha(self):
        self.f.write_text(self.DEF)
        self.assertEqual(self.rec("clear", sha="deadbeef" * 5)[0], 6)

    def test_fixed_and_other_verdicts_record(self):
        self.f.write_text("FINDING LOW plan-deviation foo | FIXED: done\n")
        self.assertEqual(self.rec("clear")[0], 0)
        self.f.write_text(self.DEF)
        self.assertEqual(self.rec("not_clear", "review", "--reason", REASON)[0], 0)
        self.assertEqual(self.rec("escalate", "review", "--reason", REASON)[0], 0)

    def test_invariant_da(self):
        (self.task / "design-alignment.md").write_text(
            "| DA-3 | [invariant] keep x | y |\n| DA-4 | plain | y |\n")
        self.f.write_text("- FINDING LOW x DA-3 y | DEFERRED own-round\n")
        code, out = self.rec("clear")
        self.assertEqual(code, 6)
        self.assertIn("invariant-deferred", out)
        self.f.write_text("- FINDING LOW x DA-4 y | DEFERRED own-round\n")
        self.assertEqual(self.rec("clear")[0], 0)

    def test_ordinary_deferred_low_records(self):
        self.f.write_text("FINDING LOW style nit | DEFERRED own-round\n")
        self.assertEqual(self.rec("clear")[0], 0)


class TestEscalateRoute(Base):
    E1 = "2026-11-01T10:00:00Z"
    E2 = "2026-11-01T12:00:00Z"
    ULT = "\n## ULT\n| U<n> | req | design | est_min | command |\n|---|---|---|---|---|\n| U1 | r | d | 1 | c |\n"

    def setUp(self):
        super().setUp()
        self._since = cv.RESOLUTIONS_SINCE
        cv.RESOLUTIONS_SINCE = "2026-10-01T00:00:00Z"  # E1/E2 below are after the cutover

    def tearDown(self):
        cv.RESOLUTIONS_SINCE = self._since
        super().tearDown()

    def write_recs(self, *recs):
        lines = [json.dumps({"ts": ts, "mode": mode, "sha": self.sha, "verdict": v, "reason": REASON,
                             "fix": fix, "gate_clear": None, "dirty": False}) for ts, mode, v, fix in recs]
        (self.task / cv.FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")

    def plan(self, text):
        (self.task / "plan.md").write_text(text, encoding="utf-8")

    def brief(self, name="FIX9", text=None):
        p = self.task / "wp" / f"{name}.md"
        p.write_text(self.ULT if text is None else text, encoding="utf-8")
        return p

    def rel(self, name="FIX9"):
        return f"task/wp/{name}.md"

    def resolve(self, ts, *names, reason=REASON):
        return self.run_cli("resolve", str(self.task), "--escalate-ts", ts,
                            "--fix", *[str(self.task / "wp" / f"{n}.md") for n in names], "--reason", reason)

    def answer(self, ts, quote="go ahead with one more round"):
        return self.run_cli("user-answer", str(self.task), "--escalate-ts", ts, "--quote", quote)

    def ledger(self):
        return [json.loads(x) for x in (self.task / cv.ESC_FILE).read_text().splitlines()]

    def test_escalate_unresolved_refuses_not_clear(self):
        self.assertEqual(self.rec("escalate", "gate", "--reason", REASON)[0], 0)
        for mode in ("review", "gate"):
            code, out = self.nc(mode)
            self.assertEqual(code, 6)
            # HOOK-CHANGE-TRIAGE hook-message-contract: check_verdict.py cmd_record now prints `check_verdict: refused (escalate-unresolved) - ...` with a NEXT: line for this refusal; failure was "REFUSED escalate-unresolved not in output"; verdict: TEST-WRONG; evidence: the refusal moved to the message-contract shape and keeps the old reason id inside the parentheses; action: assertion follows the new first line.
            self.assertIn("refused (escalate-unresolved)", out)
            self.assertIn("\nNEXT:", out)
            # HOOK-CHANGE-TRIAGE: the NEXT line of this refusal changed from "spawn plan" to a return to the parent, because the check agent that reads it cannot spawn an agent; verdict: TEST-WRONG; action: the assertion pins the new imperative and that no spawn is asked.
            self.assertIn("NEXT: return the open escalate (", out)
            self.assertIn("to your parent so the plan agent writes the FIX briefs and runs check_verdict.py resolve; "
                          "record no verdict meanwhile", out)
            self.assertNotIn("spawn", out)
        self.assertEqual(len(cv.load(self.task)), 1)
        ts = cv.open_escalate(self.task)["ts"]
        self.plan(f"ESCALATION-RESOLVED {ts}\n")  # a bare plan.md line no longer resolves it
        self.assertIsNotNone(cv.open_escalate(self.task))
        self.assertEqual(self.nc()[0], 6)
        self.brief()
        self.assertEqual(self.resolve(ts, "FIX9")[0], 0)
        self.assertIsNone(cv.open_escalate(self.task))
        self.assertEqual(self.nc()[0], 0)

    def test_bookkeeping_clear_does_not_reopen_route(self):
        self.assertEqual(self.rec("escalate", "review", "--reason", REASON)[0], 0)
        self.assertEqual(self.rec("clear")[0], 0)
        self.assertIsNotNone(cv.open_escalate(self.task))
        self.assertEqual(self.nc()[0], 6)

    def test_resolve_records_hashes(self):
        self.write_recs((self.E1, "review", "escalate", []))
        p = self.brief("FIX9")
        self.brief("FIX10", self.ULT + "x\nnone: nothing\n")
        code, out = self.resolve(self.E1, "FIX9", "FIX10")
        self.assertEqual((code, out.strip()), (0, f"RESOLUTION-RECORDED {self.E1} 2 briefs"))
        r = self.ledger()[0]
        self.assertEqual((r["kind"], r["escalate_ts"], r["reason"]), ("resolution", self.E1, REASON))
        self.assertEqual(r["fix"][0], {"path": self.rel("FIX9"),
                                       "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
        self.assertEqual(r["fix"][1]["path"], self.rel("FIX10"))
        self.assertIsNone(cv.open_escalate(self.task))
        self.assertEqual(cv.route_brief(self.task, self.rel("FIX9"), p.read_bytes()), (True, "ok"))
        self.assertEqual(cv.route_brief(self.task, self.rel("FIX8"), b"x"), (False, "not-listed"))
        # a brief with a none: line and no table row
        self.brief("FIX11", "## ULT\nnone: doc only\n")
        self.write_recs((self.E1, "review", "escalate", []), (self.E2, "gate", "escalate", []))
        self.answer(self.E2)
        self.assertEqual(self.resolve(self.E2, "FIX11")[0], 0)

    def test_resolve_refuses_not_newest_and_second(self):
        self.write_recs((self.E1, "review", "escalate", []))
        self.brief("FIX9")
        self.brief("FIX8", "## Goal\nno rows\n")
        code, out = self.resolve("2026-11-01T09:00:00Z", "FIX9")
        self.assertEqual(code, 6)
        self.assertIn("REFUSED not-newest-escalate", out)
        code, out = self.resolve(self.E1, "FIX7")
        self.assertIn("REFUSED brief-missing", out)
        code, out = self.resolve(self.E1, "FIX8")
        self.assertIn("REFUSED brief-no-ult", out)
        (self.task / "wp" / "FIX6.md").write_text(self.ULT)
        outside = self.root / "a.txt"
        code, out = self.run_cli("resolve", str(self.task), "--escalate-ts", self.E1, "--fix", str(outside),
                                 "--reason", REASON)
        self.assertEqual(code, 6)
        self.assertIn("REFUSED brief-missing", out)
        self.assertFalse((self.task / cv.ESC_FILE).exists())
        self.assertEqual(self.resolve(self.E1, "FIX9")[0], 0)
        code, out = self.resolve(self.E1, "FIX9")
        self.assertEqual(code, 6)
        self.assertIn("REFUSED already-resolved", out)
        self.assertEqual(len(self.ledger()), 1)
        # an older escalate cannot be resolved once a newer one exists
        self.write_recs((self.E1, "review", "escalate", []), (self.E2, "gate", "escalate", []))
        self.assertIn("REFUSED not-newest-escalate", self.resolve(self.E1, "FIX6")[1])
        self.assertEqual(self.answer("2026-11-01T11:00:00Z")[0], 6)  # not an escalate ts

    def resolve_no_fix(self, ts, reason=REASON):
        return self.run_cli("resolve", str(self.task), "--escalate-ts", ts, "--no-fix", "--reason", reason)

    def test_resolve_no_fix_records_empty(self):
        self.write_recs((self.E1, "review", "escalate", []))
        code, out = self.resolve_no_fix(self.E1)
        self.assertEqual((code, out.strip()), (0, f"RESOLUTION-RECORDED {self.E1} 0 briefs"))
        r = self.ledger()[0]
        self.assertEqual((r["kind"], r["escalate_ts"], r["fix"]), ("resolution", self.E1, []))
        self.assertIsNone(cv.open_escalate(self.task))
        p = self.brief("FIX9")
        self.assertEqual(cv.route_brief(self.task, self.rel("FIX9"), p.read_bytes()), (False, "not-listed"))

    def test_resolve_no_fix_second_escalate_needs_user_answer(self):
        self.write_recs((self.E1, "review", "escalate", []), (self.E2, "gate", "escalate", []))
        code, out = self.resolve_no_fix(self.E2)
        self.assertEqual(code, 6)
        self.assertIn("REFUSED plan-limit-reached", out)
        self.assertFalse((self.task / cv.ESC_FILE).exists())
        self.assertEqual(self.answer(self.E2)[0], 0)
        self.assertEqual(self.resolve_no_fix(self.E2)[0], 0)
        self.assertIsNone(cv.open_escalate(self.task))

    def test_headless_resolve_closes_second_escalate(self):
        # headless has no user: plan's resolve alone closes the 2nd escalate; interactive still needs the answer
        self.write_recs((self.E1, "review", "escalate", []), (self.E2, "gate", "escalate", []))
        with mock.patch.dict(os.environ, {"LAIATH_HEADLESS_GOAL": "1"}):
            self.assertIsNone(cv.plan_limit())
            self.assertEqual(self.resolve_no_fix(self.E2)[0], 0)
            self.assertIsNone(cv.open_escalate(self.task))
        with mock.patch.dict(os.environ, {"LAIATH_HEADLESS_GOAL": ""}):
            self.assertEqual(cv.plan_limit(), 1)
            self.assertIsNotNone(cv.open_escalate(self.task))

    def test_headless_no_escalate_after_cap(self):
        # after HEADLESS_ESCALATE_MAX escalates a headless run records and forces no further escalate
        self.write_recs((self.E1, "review", "escalate", []), (self.E2, "gate", "escalate", []))
        with mock.patch.dict(os.environ, {"LAIATH_HEADLESS_GOAL": "1"}):
            self.assertTrue(cv.headless_escalates_done(self.task))
            self.assertEqual(cv.headless_cap_notice(self.task), cv.HEADLESS_CAP_NOTICE)
            self.assertEqual(self.resolve_no_fix(self.E2)[0], 0)
            code, out = self.rec("escalate", "review", "--reason", REASON)
            self.assertEqual(code, 6)
            # HOOK-CHANGE-TRIAGE hook-message-contract: check_verdict.py cmd_record now prints `check_verdict: refused (headless-escalate-cap) - ...` with a NEXT: line for this refusal; failure was "REFUSED headless-escalate-cap not in output"; verdict: TEST-WRONG; evidence: the refusal moved to the message-contract shape and keeps the old reason id inside the parentheses; action: assertion follows the new first line.
            self.assertIn("refused (headless-escalate-cap)", out)
            # HOOK-CHANGE-TRIAGE: line 1 of this refusal now names only the detected cap value and no longer repeats the notice sentence; verdict: TEST-WRONG; action: the assertion pins the new first line.
            self.assertEqual(out.splitlines()[0], "check_verdict: refused (headless-escalate-cap) - a headless escalate "
                             f"is refused after {cv.HEADLESS_ESCALATE_MAX} resolved escalates")
            self.assertIn("\nNEXT:", out)
            self.assertNotIn(cv.HEADLESS_CAP_NOTICE, out)
            for _ in range(cv.NOT_CLEAR_CEILING + 1):  # neither fix-loop-cap nor the ceiling forces an escalate
                self.assertEqual(self.nc()[0], 0)
        with mock.patch.dict(os.environ, {"LAIATH_HEADLESS_GOAL": ""}):
            self.assertFalse(cv.headless_escalates_done(self.task))
            self.assertIsNone(cv.headless_cap_notice(self.task))

    def test_resolve_requires_fix_or_no_fix(self):
        self.write_recs((self.E1, "review", "escalate", []))
        self.brief("FIX9")
        code, _ = self.run_cli("resolve", str(self.task), "--escalate-ts", self.E1, "--reason", REASON)
        self.assertEqual(code, 2)
        code, _ = self.run_cli("resolve", str(self.task), "--escalate-ts", self.E1, "--no-fix",
                               "--fix", str(self.task / "wp" / "FIX9.md"), "--reason", REASON)
        self.assertEqual(code, 2)
        self.assertFalse((self.task / cv.ESC_FILE).exists())

    def test_resolve_ult_section_rule(self):
        self.write_recs((self.E1, "review", "escalate", []))
        bad = {
            "FIX5": "## ULT\nnone:\n",
            "FIX6": "none: x\n## ULT\n",
            "FIX7": "## ULT\n\n## Acceptance\n| U1 | r | d | 1 | c |\n",
        }
        for name, text in bad.items():
            self.brief(name, text)
            code, out = self.resolve(self.E1, name)
            self.assertEqual(code, 6, name)
            self.assertIn("REFUSED brief-no-ult", out, name)
        self.assertFalse((self.task / cv.ESC_FILE).exists())
        self.brief("FIX8", "## ULT\nnone: doc only\n")
        self.assertEqual(self.resolve(self.E1, "FIX8")[0], 0)

    def test_second_escalate_needs_user_answer(self):
        # repro A: a bare resolution of the 2nd escalate, by any path, leaves it open
        self.write_recs((self.E1, "review", "escalate", []), (self.E2, "gate", "escalate", []))
        self.brief("FIX9")
        code, out = self.resolve(self.E2, "FIX9")
        self.assertEqual(code, 6)
        self.assertIn("REFUSED plan-limit-reached", out)
        self.plan(f"ESCALATION-RESOLVED {self.E2}\nESCALATION-RESOLVED {self.E2} fix: wp/FIX9.md\n")
        self.assertIsNotNone(cv.open_escalate(self.task))
        # a resolution line written straight into the ledger, no user answer: still open on every path
        (self.task / cv.ESC_FILE).write_text(json.dumps(
            {"kind": "resolution", "escalate_ts": self.E2,
             "fix": [{"path": self.rel(), "sha256": hashlib.sha256((self.task / "wp/FIX9.md").read_bytes()).hexdigest()}],
             "reason": REASON, "ts": self.E2}) + "\n")
        self.assertIsNotNone(cv.open_escalate(self.task))
        self.assertEqual(cv.route_brief(self.task, self.rel(), (self.task / "wp/FIX9.md").read_bytes()),
                         (False, "escalate-open"))
        self.assertEqual(self.rec("not_clear", "review", "--reason", REASON)[0], 6)
        (self.task / cv.ESC_FILE).unlink()
        self.assertEqual(self.answer(self.E2, "short")[0], 2)
        self.assertEqual(self.answer(self.E2)[0], 0)
        self.assertIsNotNone(cv.open_escalate(self.task))  # an answer alone does not resolve
        self.assertEqual(self.resolve(self.E2, "FIX9")[0], 0)
        self.assertIsNone(cv.open_escalate(self.task))
        self.assertEqual(cv.ESCALATE_PLAN_LIMIT, 1)
        # the first escalate needs no user answer
        self.write_recs((self.E1, "review", "escalate", []))
        (self.task / cv.ESC_FILE).unlink()
        self.assertEqual(self.resolve(self.E1, "FIX9")[0], 0)

    def test_helper_escalates_since_resolve(self):
        e = lambda ts: {"ts": ts, "verdict": "escalate", "mode": "review"}
        res = lambda ts: {"kind": "resolution", "escalate_ts": ts, "ts": ts}
        rows = [e(self.E1), e(self.E2)]
        self.assertEqual(cv.escalates_since_resolve(rows, []), rows)  # no resolve row: all of them
        self.assertEqual(cv.escalates_since_resolve([], [res(self.E1)]), [])
        self.assertEqual(cv.escalates_since_resolve(rows, [res(self.E1)]), rows[1:])
        # a resolution of the newest escalate itself is ignored: the count that applied when it was recorded
        self.assertEqual(cv.escalates_since_resolve(rows, [res(self.E2)]), rows)
        self.assertEqual(cv.escalates_since_resolve(rows, [{"kind": "user-answer", "escalate_ts": self.E1}]), rows)
        # positive control: counting every escalate (the old rule) differs from the helper once a resolve row exists
        self.assertNotEqual(len(rows), len(cv.escalates_since_resolve(rows, [res(self.E1)])))

    def test_resolved_escalate_does_not_hit_plan_limit_later(self):
        self.write_recs((self.E1, "review", "escalate", []))
        self.assertEqual(self.resolve_no_fix(self.E1)[0], 0)
        self.write_recs((self.E1, "review", "escalate", []), (self.E2, "gate", "escalate", []))
        self.assertEqual(self.resolve_no_fix(self.E2)[0], 0)  # the 2nd escalate of the task, the 1st of its loop
        self.assertIsNone(cv.open_escalate(self.task))
        self.assertEqual(len(cv.escalates(self.task)), 2)

    def test_two_escalates_without_resolve_keep_plan_limit(self):
        self.write_recs((self.E1, "review", "escalate", []), (self.E2, "gate", "escalate", []))
        code, out = self.resolve_no_fix(self.E2)
        self.assertEqual(code, 6)
        self.assertIn("REFUSED plan-limit-reached", out)
        self.assertIn("(ESCALATE_PLAN_LIMIT 1)", out)
        self.assertEqual(len(cv.escalates_since_resolve(cv.escalates(self.task), cv.esc_records(self.task))), 2)

    def test_plan_limit_text_names_no_user_decision(self):
        self.write_recs((self.E1, "review", "escalate", []), (self.E2, "gate", "escalate", []))
        code, out = self.resolve_no_fix(self.E2)
        self.assertEqual(code, 6)
        for old in ("needs-user" + "-answer", "verbatim" + " answer", "needs the user"):
            self.assertNotIn(old, out + cv.RECORD_HINT)
        for kind in ("credential", "secret", "resource-access", "authorization", "section-4 condition",
                     "option pipeline", "decide.py record"):
            self.assertIn(kind, out)
        self.assertLessEqual(max(len(ln.encode()) for ln in out.splitlines()), 400)
        self.assertLessEqual(len(out.encode()), 1300)

    def test_resolve_row_leaves_other_readers_on_full_count(self):
        self.write_recs((self.E1, "review", "escalate", []))
        self.assertEqual(self.resolve_no_fix(self.E1)[0], 0)
        # ceiling: 3 not_clear since the escalate (clears between) refuse the 4th, resolve row or not
        self.write_recs((self.E1, "review", "escalate", []),
                        ("2026-11-01T11:00:00Z", "review", "not_clear", []), ("2026-11-01T11:10:00Z", "review", "clear", []),
                        ("2026-11-01T11:20:00Z", "gate", "not_clear", []), ("2026-11-01T11:30:00Z", "review", "clear", []),
                        ("2026-11-01T11:40:00Z", "review", "not_clear", []), ("2026-11-01T11:50:00Z", "review", "clear", []))
        code, out = self.nc()
        self.assertEqual(code, 6)
        self.assertIn("REFUSED fix-loop-ceiling", out)
        with mock.patch.dict(os.environ, {"LAIATH_HEADLESS_GOAL": "1"}):
            self.assertFalse(cv.headless_escalates_done(self.task))  # 1 escalate < HEADLESS_ESCALATE_MAX
        # a 2nd escalate, resolved after the 1st: headless cap and route_brief read the full per-task count
        self.write_recs((self.E1, "review", "escalate", []), (self.E2, "gate", "escalate", []))
        p = self.brief("FIX9")
        self.assertEqual(self.resolve(self.E2, "FIX9")[0], 0)
        self.assertEqual(len(cv.escalates(self.task)), 2)
        self.assertEqual(cv.route_brief(self.task, self.rel("FIX9"), p.read_bytes()), (True, "ok"))
        with mock.patch.dict(os.environ, {"LAIATH_HEADLESS_GOAL": "1"}):
            self.assertTrue(cv.headless_escalates_done(self.task))
            self.assertEqual(cv.headless_cap_notice(self.task), cv.HEADLESS_CAP_NOTICE)
            self.assertIsNone(cv.plan_limit())
        with mock.patch.dict(os.environ, {"LAIATH_HEADLESS_GOAL": ""}):
            self.assertEqual(cv.plan_limit(), cv.ESCALATE_PLAN_LIMIT)

    def test_plan_md_line_does_not_resolve_new_escalate(self):
        # repro B: ledger / plan.md / mtime forging has no effect on an escalate after the cutover
        self.write_recs((self.E1, "review", "escalate", []))
        p = self.brief("FIX3")
        self.plan(f"ESCALATION-RESOLVED {self.E1} fix: wp/FIX3.md\n")
        self.assertIsNotNone(cv.open_escalate(self.task))
        self.assertEqual(cv.route_brief(self.task, self.rel("FIX3"), p.read_bytes()), (False, "escalate-open"))
        self.assertEqual(self.nc()[0], 6)
        # a forged bookkeeping not_clear listing the brief, with a plan-owned subtasks item, changes nothing
        self.write_recs((self.E1, "review", "escalate", []),
                        ("2026-11-01T10:30:00Z", "review", "not_clear", [self.rel("FIX3")]))
        self.assertEqual(cv.route_brief(self.task, self.rel("FIX3"), p.read_bytes()), (False, "escalate-open"))
        self.assertEqual(self.resolve(self.E1, "FIX3")[0], 0)  # only the resolve tool opens the route
        self.assertEqual(cv.route_brief(self.task, self.rel("FIX3"), p.read_bytes()), (True, "ok"))
        self.assertEqual(cv.route_brief(self.task, self.rel("FIX4"), b"x"), (False, "not-listed"))

    def test_route_brief_hash_mismatch(self):
        # repro C: the brief changes after resolve
        self.write_recs((self.E1, "review", "escalate", []))
        p = self.brief("FIX9")
        self.assertEqual(self.resolve(self.E1, "FIX9")[0], 0)
        good = p.read_bytes()
        self.assertEqual(cv.route_brief(self.task, self.rel(), good), (True, "ok"))
        self.assertEqual(cv.route_brief(self.task, self.rel(), good + b"\nedit\n"), (False, "hash-mismatch"))
        # a later escalate closes the route for the old resolution
        self.write_recs((self.E1, "review", "escalate", []), (self.E2, "gate", "escalate", []))
        self.assertEqual(cv.route_brief(self.task, self.rel(), good), (False, "escalate-open"))
        # fail closed on garbage
        self.assertEqual(cv.route_brief(self.task, self.rel(), "not-bytes")[0], False)

    def test_legacy_plan_line_before_cutover(self):
        cv.RESOLUTIONS_SINCE = "2026-12-01T00:00:00Z"
        self.write_recs((self.E1, "review", "escalate", []))
        self.assertIsNotNone(cv.open_escalate(self.task))
        self.plan(f"ESCALATION-RESOLVED `{self.E1}` fix: `wp/FIX1.md`\n")
        self.assertIsNone(cv.open_escalate(self.task))
        # a second escalate before the cutover is closed by its bare line as well (legacy only)
        self.write_recs((self.E1, "review", "escalate", []), (self.E2, "gate", "escalate", []))
        self.assertIsNotNone(cv.open_escalate(self.task))
        self.plan(f"ESCALATION-RESOLVED {self.E2}\n")
        self.assertIsNone(cv.open_escalate(self.task))
        # after the cutover the same line does not
        cv.RESOLUTIONS_SINCE = "2026-10-01T00:00:00Z"
        self.assertIsNotNone(cv.open_escalate(self.task))
        # an undecodable plan.md is read with replacement, not an error
        cv.RESOLUTIONS_SINCE = "2026-12-01T00:00:00Z"
        (self.task / "plan.md").write_bytes(b"\xff\xfe\x80\nESCALATION-RESOLVED " + self.E2.encode() + b"\n")
        self.assertIsNone(cv.open_escalate(self.task))

    def test_not_clear_ceiling_across_clears(self):
        self.assertEqual(cv.NOT_CLEAR_CEILING, 4)
        for mode in ("review", "gate", "review"):
            self.assertEqual(self.nc(mode)[0], 0)
            self.assertEqual(self.rec("clear")[0], 0)  # a clear resets the streak but not the count
        code, out = self.nc()
        self.assertEqual(code, 6)
        self.assertIn("REFUSED fix-loop-ceiling", out)
        self.assertIn("--verdict escalate", out)
        self.assertEqual(len(cv.load(self.task)), 6)
        # negative control: with the ceiling off the same 4th not_clear is recorded
        cv.NOT_CLEAR_CEILING = None
        try:
            self.assertEqual(self.nc()[0], 0)
        finally:
            cv.NOT_CLEAR_CEILING = 4
        # an escalate resets the count (once resolved)
        self.assertEqual(self.rec("escalate", "gate", "--reason", REASON)[0], 0)
        ts = cv.open_escalate(self.task)["ts"]
        self.brief()
        self.assertEqual(self.resolve(ts, "FIX9")[0], 0)
        self.assertEqual(self.nc()[0], 0)

    def test_esc_records_unreadable_empty(self):
        self.assertEqual(cv.esc_records(self.task), [])  # missing
        (self.task / cv.ESC_FILE).mkdir()
        self.assertEqual(cv.esc_records(self.task), [])  # a directory
        (self.task / cv.ESC_FILE).rmdir()
        good = json.dumps({"kind": "user-answer", "escalate_ts": self.E1, "quote": "q" * 15, "ts": self.E1})
        (self.task / cv.ESC_FILE).write_bytes(b"\xff\xfe\x80\nnot json\n[1]\n" + b'{"kind":"other"}\n'
                                              + good.encode() + b"\n")
        self.assertEqual([r["kind"] for r in cv.esc_records(self.task)], ["user-answer"])

    def test_pr_review_mode_unaffected(self):
        self.assertEqual(self.rec("escalate", "pr-review", "--reason", REASON)[0], 0)
        self.assertIsNone(cv.open_escalate(self.task))
        self.assertEqual(cv.escalates(self.task), [])
        self.assertEqual(self.nc("pr-review")[0], 0)
        self.assertEqual(self.nc("pr-review")[0], 0)
        self.assertEqual(self.nc("pr-review")[0], 6)  # cap, not escalate-unresolved
        self.assertEqual(cv.route_brief(self.task, "x", b""), (False, "route-closed"))

    def test_non_escalate_path_unchanged(self):
        self.assertIsNone(cv.open_escalate(self.task))
        self.assertEqual(self.nc()[0], 0)
        self.assertEqual(self.rec("clear")[0], 0)
        self.assertEqual(self.nc("gate")[0], 0)
        self.assertEqual(self.nc()[0], 0)
        code, out = self.nc()
        self.assertEqual(code, 6)
        self.assertIn("REFUSED fix-loop-cap", out)
        self.assertNotIn("escalate-unresolved", out)


class TestHint(unittest.TestCase):
    def test_record_hint_needles(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: RECORD_HINT now names the refusal as `is refused (escalate-unresolved)` like the refusal line itself; failure was "REFUSED escalate-unresolved not in RECORD_HINT"; verdict: TEST-WRONG; evidence: check_verdict.py RECORD_HINT escalate sentence follows the new refusal shape; action: needle follows the new wording.
        need = ["check_verdict.py record", "--mode review|gate", "--verdict clear|not_clear|escalate",
                "--fix wp/FIX<n>.md", "--reason", "summary.gate_clear", "after 2 consecutive not_clear",
                "fix-loop-cap", "record escalate", "hooks read only the record", "repo-ult-not-green",
                "repo-ult-runs.jsonl", "is refused (escalate-unresolved)", "check_verdict.py resolve", "user-answer",
                "fix-loop-ceiling"]
        self.assertEqual([n for n in need if n not in cv.RECORD_HINT], [])
        self.assertEqual(cv.CAP, 2)


class TestSupersede(Base):
    """`record --supersede <id>`: the retired record leaves the effective view, the history row stays."""

    def test_ids_are_positional_and_shown(self):
        self.assertEqual(self.rec("clear")[0], 0)
        self.assertEqual(self.nc()[0], 0)
        self.assertEqual([r["id"] for r in cv.load(self.task)], ["v1", "v2"])
        self.assertEqual(json.loads(self.run_cli("show", str(self.task))[1])["id"], "v2")
        # a legacy row without an id gets the same positional id
        with open(self.task / cv.FILE, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"ts": "2026-01-01T00:00:00Z", "mode": "review", "verdict": "clear", "sha": self.sha}) + "\n")
        self.assertEqual(cv.load(self.task)[-1]["id"], "v3")

    def test_superseded_record_drops_out_of_effective_view(self):
        self.assertEqual(self.nc()[0], 0)
        self.assertEqual(cv.latest(self.task)["verdict"], "not_clear")
        code, out = self.rec("clear", "review", "--supersede", "v1")
        self.assertEqual(code, 0, out)
        self.assertIn("(supersedes v1)", out)
        eff = cv.load(self.task)
        self.assertEqual([(r["id"], r["verdict"]) for r in eff], [("v2", "clear")])
        self.assertEqual(eff[0]["supersedes"], "v1")
        self.assertEqual(cv.not_clear_streak(self.task), 0)
        # history keeps both rows (append-only)
        self.assertEqual([r["verdict"] for r in cv.load_all(self.task)], ["not_clear", "clear"])
        self.assertEqual(len((self.task / cv.FILE).read_text(encoding="utf-8").splitlines()), 2)

    def test_unsuperseded_behaviour_unchanged(self):
        self.assertEqual(self.nc()[0], 0)
        self.assertEqual(self.nc()[0], 0)
        self.assertEqual(cv.not_clear_streak(self.task), 2)
        code, out = self.nc()
        self.assertEqual(code, 6)
        self.assertIn("REFUSED fix-loop-cap", out)
        self.assertNotIn("supersedes", out)
        self.assertEqual(len(cv.load(self.task)), 2)

    def test_unknown_or_already_superseded_id_refused(self):
        self.assertEqual(self.nc()[0], 0)
        for bad in ("v9", "nope"):
            code, out = self.rec("clear", "review", "--supersede", bad)
            self.assertEqual(code, 6)
            self.assertIn("REFUSED unknown-supersede", out)
        self.assertEqual(len(cv.load_all(self.task)), 1)
        self.assertEqual(self.rec("clear", "review", "--supersede", "v1")[0], 0)
        code, out = self.rec("clear", "review", "--supersede", "v1")
        self.assertEqual(code, 6)
        self.assertIn("REFUSED unknown-supersede", out)
        self.assertEqual(len(cv.load_all(self.task)), 2)

    def test_replacement_is_checked_as_if_retired_record_were_absent(self):
        self.assertEqual(self.nc()[0], 0)
        self.assertEqual(self.nc()[0], 0)
        # at the cap a plain not_clear is refused, a not_clear that retires one of the two is not
        code, out = self.rec("not_clear", "review", "--reason", REASON, "--supersede", "v2")
        self.assertEqual(code, 0, out)
        self.assertEqual([r["id"] for r in cv.load(self.task)], ["v1", "v3"])
        self.assertEqual(cv.not_clear_streak(self.task), 2)
        self.assertEqual(cv._DROP, set())
        code, out = self.nc()
        self.assertEqual(code, 6)
        self.assertIn("REFUSED fix-loop-cap", out)

    def test_hint_names_supersede(self):
        self.assertIn("--supersede", cv.RECORD_HINT)
        self.assertIn("unknown-supersede", cv.RECORD_HINT)


class TestFailVerdict(unittest.TestCase):
    """`fail` gate verdict (WP3): refusals are judged from a recompute (status_now), never validation-status.json."""

    def setUp(self):
        import os
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cwd = os.getcwd()
        self.addCleanup(os.chdir, self.cwd)

    def go(self, repo, task, *extra, mode="gate", reason="VALIDATION_FAIL V15: engine bug", sha=None):
        import os
        os.chdir(repo)
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = cv.main(["record", str(task), "--mode", mode, "--sha", sha or git(repo, "rev-parse", "HEAD"),
                            "--verdict", "fail", "--reason", reason, *extra])
        return code, out.getvalue() + err.getvalue()

    def prep(self, **kw):
        import _model_limit_fixture as fx
        self.fx = fx
        return fx.prepare(Path(self.tmp.name), **kw)

    def test_fail_verdict_records_in_gate(self):
        repo, task = self.prep()
        head = git(repo, "rev-parse", "HEAD")
        code, out = self.go(repo, task)
        self.assertEqual((code, out.strip()), (0, f"VALIDATION-FAIL {head[:12]} V15"))
        recs = cv.load(task)
        self.assertEqual([(r["mode"], r["verdict"]) for r in recs], [("gate", "fail")])

    def test_fail_verdict_refusals(self):
        repo, task = self.prep()
        self.assertEqual(self.go(repo, task, mode="review")[0], 2)
        self.assertEqual(self.go(repo, task, reason="engine bug")[0], 2)
        # no testset
        ts = task / "validation-testset.yaml"
        body = ts.read_text(encoding="utf-8")
        ts.unlink()
        code, out = self.go(repo, task)
        self.assertEqual(code, 6)
        self.assertIn("REFUSED fail-no-testset", out)
        ts.write_text(body, encoding="utf-8")
        # id not fail-final
        code, out = self.go(repo, task, reason="VALIDATION_FAIL V10: x")
        self.assertEqual(code, 6)
        self.assertIn("REFUSED fail-not-fail-final V10", out)
        # not HEAD
        (repo / "a.txt").write_text("2", encoding="utf-8")
        git(repo, "add", "-A")
        git(repo, "commit", "-qm", "c2")
        code, out = self.go(repo, task, sha=git(repo, "rev-parse", "HEAD~1"))
        self.assertEqual(code, 6)
        self.assertIn("REFUSED fail-not-head", out)
        # gate clear (status recomputed is patched: reaching a real clear needs a green repo-ult)
        import validation_status as vs
        from unittest import mock
        with mock.patch.object(vs, "status_now", return_value={"summary": {"gate_clear": True}, "taxonomy": {}}):
            code, out = self.go(repo, task)
        self.assertEqual(code, 6)
        self.assertIn("REFUSED fail-gate-clear", out)
        self.assertEqual(cv.load(task), [])

    def test_fail_verdict_model_limit_refused(self):
        repo, task = self.prep()
        rc, out, err = self.fx.accept(repo, task)
        self.assertEqual(rc, 0, (out, err))
        code, out = self.go(repo, task)
        self.assertEqual(code, 6)
        self.assertIn("REFUSED fail-model-limit V15", out)

    def test_fail_verdict_ignores_status_file(self):
        repo, task = self.prep(variants={"c": "pass"}, expect_fail=False, do_oracle=False)
        head = git(repo, "rev-parse", "HEAD")
        (task / "validation-status.json").write_text(json.dumps({
            "head_commit": head, "summary": {"gate_clear": False},
            "taxonomy": {"x": {"y": [{"id": "V15", "state": "fresh", "fail_final": True}]}}}), encoding="utf-8")
        code, out = self.go(repo, task)
        self.assertEqual(code, 6)
        self.assertIn("REFUSED fail-not-fail-final V15", out)

    def test_enforcer_terminal_fail_final_passes(self):
        import importlib.util
        import os
        repo, task = self.prep()
        st = self.fx.status(repo, task)
        head = git(repo, "rev-parse", "HEAD")
        mod = self.fx.SCRIPTS.parent.parent / ".claude" / "hooks" / "check-gate-enforcer.py"
        spec = importlib.util.spec_from_file_location("check_gate_enforcer_wp3", mod)
        hook = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(hook)
        self.assertFalse(st["summary"]["gate_ready"])
        self.assertFalse(hook._gate_ready_at(task, head))
        hook._task_dir = lambda: task
        hook._head = lambda: head
        old_in, old_env = sys.stdin, os.environ.get("LAIATH_HEADLESS_GOAL")
        sys.stdin = io.StringIO(json.dumps({"hook_event_name": "Stop"}))
        os.environ["LAIATH_HEADLESS_GOAL"] = "1"
        buf = io.StringIO()
        try:
            with redirect_stdout(buf):
                with self.assertRaises(SystemExit) as cm:
                    hook.main()
        finally:
            sys.stdin = old_in
            if old_env is None:
                os.environ.pop("LAIATH_HEADLESS_GOAL", None)
            else:
                os.environ["LAIATH_HEADLESS_GOAL"] = old_env
        self.assertIn(cm.exception.code, (0, None))
        self.assertEqual(buf.getvalue().strip(), "")


if __name__ == "__main__":
    unittest.main()
