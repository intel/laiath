# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for .laiath/scripts/repo_ult.py (plan.md C-1..C-4, C-9). No bat, no GPU, no cargo:
the in-repo stages module (repo_ult._stages) is replaced by a stub module; run_stages / partial_cmds and the partial subprocess runner are stubbed."""
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS))
import validation_status  # noqa: E402,F401  (pre-import: first import under redirect_stdout breaks stream rewrap on win32)
import repo_ult  # noqa: E402

repo_ult_stages = types.ModuleType("repo_ult_stages_stub")
repo_ult_stages.run_stages = lambda ws, logs_dir, log_cb, **kw: {}
repo_ult_stages.partial_cmds = lambda stage, failed, ws=None: []
repo_ult_stages.child_note = lambda pid, phase: None
repo_ult_stages.CHILD_NOTE = None

_REAL_STAGES = repo_ult._stages  # captured before Base.setUp mocks it
_REAL_GATE_READY = repo_ult._gate_ready  # captured before Base.setUp mocks it

OLD1 = "2020-01-01T00:00:00Z"
OLD2 = "2020-02-01T00:00:00Z"
CREATED = "2020-06-01T00:00:00Z"


def git(cwd, *a, env=None):
    e = dict(os.environ)
    e.update(env or {})
    return subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True, check=True, env=e).stdout.strip()


def counts(**kw):
    c = {"selected": 5, "results": 5, "missing": 0, "passed": 5, "failed": 0, "xfail": 0, "ignored": 0,
         "quarantined": 0, "unmarked": 0}
    c.update(kw)
    return c


def stage(result="pass", reason="", failed_tests=(), quarantined_tests=(), exit_=0, **cnt):
    return {"result": result, "exit": exit_, "reason": reason, "wall_s": 3, "counts": counts(**cnt),
            "failed_tests": list(failed_tests), "quarantined_tests": list(quarantined_tests), "log": "runs/x/s.log"}


def result(t1=None, kult=None, gpu="yes", impl="in-repo/1"):
    return {"stages": {"t1": t1 or stage(), "kult": kult or stage()}, "gpu": gpu, "impl": impl}


class Base(unittest.TestCase):
    def setUp(self):
        self._env = mock.patch.dict(os.environ)
        self._env.start()
        os.environ.pop("LAIATH_VALIDATION_BASE", None)
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        git(self.root, "init", "-q", "-b", "main")
        git(self.root, "config", "user.email", "t@t")
        git(self.root, "config", "user.name", "t")
        self.c1 = self.commit("a.txt", "x", "c1", OLD1)
        self.c2 = self.commit("laiath/x.rs", "fn x(){}", "c2", OLD2)
        self.task = self.root / ".laiath" / "tasks" / "t"
        self.task.mkdir(parents=True)
        (self.task / "validation-testset.yaml").write_text("cases: []\n")
        (self.task / "task.json").write_text(json.dumps({"base_branch": "main", "createdTs": CREATED}))
        self.commit(".laiath/tasks/t/task.json", json.dumps({"base_branch": "main", "createdTs": CREATED}), "task", "2020-07-01T00:00:00Z")
        self.ready = True
        self.rebuilds = []
        self._p = [
            mock.patch.object(repo_ult, "_stages", lambda: (repo_ult_stages, "")),
            mock.patch.object(repo_ult, "_gate_ready", lambda td, repo: self.ready),
            mock.patch.object(repo_ult, "_rebuild", lambda td: self.rebuilds.append(td)),
        ]
        for p in self._p:
            p.start()

    def tearDown(self):
        for p in self._p:
            p.stop()
        self._env.stop()
        self.tmp.cleanup()

    def commit(self, rel, content, msg, date=None):
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        git(self.root, "add", rel)
        env = {"GIT_COMMITTER_DATE": date, "GIT_AUTHOR_DATE": date} if date else None
        git(self.root, "commit", "-qm", msg, env=env)
        return git(self.root, "rev-parse", "HEAD")

    @property
    def head(self):
        return git(self.root, "rev-parse", "HEAD")

    def rec_file(self):
        p = self.task / repo_ult.RECORD_FILE
        return p.read_bytes() if p.exists() else None

    def write_rec(self, kind="full", outcome="green", head=None, **kw):
        rec = {"schema": repo_ult.SCHEMA, "kind": kind, "outcome": outcome, "head": head or self.head, "stages": {}}
        rec.update(kw)
        with open(self.task / repo_ult.RECORD_FILE, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = repo_ult.main([str(self.task), *args])
        return code, out.getvalue()

    def need_full(self):
        """A committed laiath change after createdTs: applicability is full."""
        self.commit("laiath/y.rs", "fn y(){}", "c3")

    def records(self):
        return [json.loads(l) for l in (self.task / repo_ult.RECORD_FILE).read_text().splitlines() if l.strip()]


class ChildNoteAdapterTests(unittest.TestCase):
    def test_adapts_three_arg_note_child_to_the_stage_surface_hg011(self):
        calls = []
        mod = types.ModuleType("fake_main")
        mod._note_child = lambda pid, start, phase: calls.append((pid, start, phase))
        mod._proc_start = lambda pid: "S"
        fn = repo_ult._child_note_from(mod)
        fn(5, "t1")
        fn(0, "t1")
        self.assertEqual(calls, [(5, "S", "t1"), (0, "", "t1")])

    def test_module_without_note_child_gives_none(self):
        self.assertIsNone(repo_ult._child_note_from(types.ModuleType("bare")))
        self.assertIsNone(repo_ult._child_note_from(None))


class ReaderTests(Base):
    def test_state_table(self):
        self.assertEqual(repo_ult.state_at(self.task, self.head), "missing")
        self.assertIsNone(repo_ult.latest_at(self.task, self.head))
        self.write_rec("full", "green")
        self.assertEqual(repo_ult.state_at(self.task, self.head), "green")
        self.assertEqual(repo_ult.state_at(self.task, self.head[:12]), "green")

    def test_later_full_wins_and_full_over_exempt(self):
        self.write_rec("full", "fail")
        self.write_rec("full", "not_green")
        self.assertEqual(repo_ult.state_at(self.task, self.head), "not_green")
        self.write_rec("exempt", "exempt")
        self.assertEqual(repo_ult.state_at(self.task, self.head), "not_green")  # RT-03

    def test_exempt_only_and_last_exempt(self):
        self.write_rec("exempt", "exempt", reason="a")
        self.write_rec("exempt", "exempt", reason="b")
        self.assertEqual(repo_ult.latest_at(self.task, self.head)["reason"], "b")

    def test_old_head_missing_and_bad_heads(self):
        old = self.head
        self.write_rec("full", "green")
        self.commit("laiath/a2.txt", "y", "c-next")  # an input-path delta: no carry (WP-CLOSE-1 C2)
        self.assertEqual(repo_ult.state_at(self.task, self.head), "missing")  # HEAD~1 record
        self.assertEqual(repo_ult.state_at(self.task, old), "green")
        self.write_rec("full", "green", head="4")
        self.write_rec("full", "green", head=self.head[:12])  # not 40 hex
        self.assertEqual(repo_ult.state_at(self.task, "4"), "missing")
        self.assertEqual(repo_ult.state_at(self.task, self.head), "missing")

    def test_unparsable_and_wrong_schema_skipped(self):
        with open(self.task / repo_ult.RECORD_FILE, "w", encoding="utf-8") as fh:
            fh.write("not json\n")
            fh.write(json.dumps({"schema": "other", "kind": "full", "outcome": "green", "head": self.head}) + "\n")
        self.assertEqual(repo_ult.state_at(self.task, self.head), "missing")

    def test_missing_dir_and_no_side_effect_import(self):
        self.assertEqual(repo_ult.state_at(self.root / "nodir", self.head), "missing")
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import repo_ult; "
                "assert 'validation_status' not in sys.modules and 'repo_ult_stages_local' not in sys.modules; print('ok')")
        r = subprocess.run([sys.executable, "-I", "-c", code, str(SCRIPTS)], capture_output=True, text=True)
        self.assertEqual(r.stdout.strip(), "ok", r.stderr)


class OutcomeTests(Base):
    def test_outcome_table(self):
        P, F = stage(), stage("fail", exit_=1)
        for stages, run_reason, want in [
            ({"t1": P, "kult": P}, "", "green"),
            ({"t1": P, "kult": stage("not-run", "no-gpu:x", exit_=None)}, "", "not_green"),
            ({"t1": F, "kult": P}, "", "fail"),
            ({"t1": P, "kult": F}, "", "fail"),
            ({"t1": F, "kult": stage("not-run")}, "", "fail"),
            ({"t1": stage("fallback"), "kult": P}, "", "not_green"),
            ({"t1": stage("incomplete"), "kult": P}, "", "not_green"),
            ({"t1": stage("env-error"), "kult": P}, "", "not_green"),
            ({"t1": P, "kult": P}, "tree-moved:head:a", "not_green"),
            ({"t1": P}, "", "not_green"),
            ({"t1": P, "kult": stage("exempt", "exempt:x", exit_=None)}, "", "green"),
            ({"t1": F, "kult": stage("exempt", "exempt:x", exit_=None)}, "", "fail"),
            ({"t1": stage("exempt"), "kult": P}, "", "not_green"),  # only the kult stage can be exempt
        ]:
            self.assertEqual(repo_ult._outcome(stages, run_reason), want, (stages, run_reason))

    def _kult_arg(self, res):
        seen = {}

        def fake(ws, logs, cb, **kw):
            seen.update(kw)
            return res
        with mock.patch.object(repo_ult_stages, "run_stages", fake):
            code, out = self.run_cli()
        return code, out, seen.get("kult_exempt")

    def test_kult_exempt_without_laiath_change(self):
        # a workloads/** (non-md) change needs T1 but not the Kernel ULT: kult is exempt and the record is green
        self.commit("workloads/sel.json", "{}", "w")
        res = result(kult=stage("exempt", "exempt:x", exit_=None, selected=0, results=0, passed=0), gpu="n/a")
        code, out, arg = self._kult_arg(res)
        self.assertEqual(arg, f"exempt:no Kernel ULT input change vs {self.c2[:12]} (created)")
        self.assertEqual(code, 0, out)
        self.assertIn("kind=full gpu=n/a reason= record=", out)
        rec = self.records()[-1]
        self.assertEqual((rec["outcome"], rec["reason"], rec["stages"]["kult"]["result"]), ("green", "", "exempt"))
        self.assertEqual(repo_ult.state_at(self.task, self.head), "green")

    def test_kult_required_with_laiath_change(self):
        self.commit("workloads/sel.json", "{}", "w")
        self.need_full()
        self.assertEqual(self._kult_arg(result())[2], "")

    def test_kult_required_without_base(self):
        self.commit("workloads/sel.json", "{}", "w")
        (self.task / "task.json").unlink()  # no base: the kult stage is never exempt
        self.assertEqual(self._kult_arg(result())[2], "")

    def test_kult_not_run_exit5_and_t1_recorded(self):
        self.need_full()
        res = result(kult=stage("not-run", "no-gpu:none", exit_=None, selected=0, results=0, passed=0))
        with mock.patch.object(repo_ult_stages, "run_stages", lambda ws, logs, cb, **kw: res):
            code, out = self.run_cli()
        self.assertEqual(code, 5)
        self.assertIn("REPO-ULT not_green", out)
        rec = self.records()[-1]
        self.assertEqual(rec["stages"]["t1"]["counts"]["passed"], 5)
        self.assertEqual(rec["reason"], "no-gpu:none")
        self.assertEqual(rec["head"], self.head)

    def test_logs_dir_is_task_relative(self):
        self.need_full()
        with mock.patch.object(repo_ult_stages, "run_stages", lambda ws, logs, cb, **kw: result()):
            self.run_cli()
        ld = self.records()[-1]["logs_dir"]
        self.assertRegex(ld, r"^runs/repo-ult-\d{8}T\d{6}Z/$")
        self.assertTrue((self.task / ld).is_dir())

    def test_run_reasons_and_green_and_fail(self):
        self.need_full()
        cases = [
            (result(), 0, "green", ""),
            (result(t1=stage("fail", "failed:1", failed_tests=[{"binary": "b", "name": "n"}], exit_=1, failed=1)), 1, "fail", "failed:1"),
        ]
        for res, want_code, want_out, want_reason in cases:
            head = self.head
            with self.subTest(want_out=want_out), mock.patch.object(repo_ult_stages, "run_stages", lambda ws, logs, cb, r=res, **kw: r):
                # clear any earlier record so no FRESH / fail-final applies
                (self.task / repo_ult.RECORD_FILE).unlink(missing_ok=True)
                code, out = self.run_cli()
            self.assertEqual(code, want_code, out)
            self.assertIn(f"REPO-ULT {want_out} head={head[:12]} kind=full", out)
            self.assertEqual(self.records()[-1]["reason"], want_reason)
        self.assertTrue(self.rebuilds)


class StageLineTests(Base):
    def test_stage_failed_quarantined_lines(self):
        self.need_full()
        res = result(t1=stage("fail", "failed:1", exit_=1, failed=1,
                              quarantined_tests=[{"binary": "b1", "name": "q", "status": "blocked", "reason": "marker f.rs:3"}]),
                     kult=stage("pass"))
        res["stages"]["t1"]["failed_tests"] = [{"binary": "b2", "name": "bad"}]
        with mock.patch.object(repo_ult_stages, "run_stages", lambda ws, logs, cb, **kw: res):
            _, out = self.run_cli()
        self.assertIn("REPO-ULT-STAGE t1 result=fail exit=1 selected=5", out)
        self.assertIn("REPO-ULT-QUARANTINED t1 b1::q status=blocked reason=marker f.rs:3", out)
        self.assertIn("REPO-ULT-FAILED t1 b2::bad", out)

    def test_stage_counts_read_the_local_key_names(self):
        self.need_full()
        res = result(t1=stage("fail", "failed:2", exit_=1))
        res["stages"]["t1"]["counts"] = {"total": 7, "pass": 5, "fail": 2, "skip": 0}
        with mock.patch.object(repo_ult_stages, "run_stages", lambda ws, logs, cb, **kw: res):
            _, out = self.run_cli()
        line = [ln for ln in out.splitlines() if ln.startswith("REPO-ULT-STAGE t1 ")][0]
        self.assertIn("selected=7", line)
        self.assertIn("passed=5", line)
        self.assertIn("failed=2", line)

    def test_string_failed_tests_print_and_record(self):
        # repo_ult_stages_local emits failed_tests as "crate::test" strings (its partial_cmds reads them)
        self.need_full()
        res = result(t1=stage("fail", "failed:2", exit_=1, failed=2,
                              failed_tests=["laiath_diag::lint::registered_names_only", "laiath_model::x::y"]))
        with mock.patch.object(repo_ult_stages, "run_stages", lambda ws, logs, cb, **kw: res):
            code, out = self.run_cli()
        self.assertEqual(code, 1, out)
        self.assertIn("REPO-ULT-FAILED t1 laiath_diag::lint::registered_names_only", out)
        self.assertIn("REPO-ULT-FAILED t1 laiath_model::x::y", out)
        self.assertIn(f"REPO-ULT fail head={self.head[:12]} kind=full", out)
        self.assertEqual(self.records()[-1]["outcome"], "fail")


class RefusalTests(Base):
    def refused(self, token, *args):
        before = self.rec_file()
        code, out = self.run_cli(*args)
        self.assertEqual(code, 6, out)
        self.assertIn(f"REPO-ULT-REFUSED {token}:", out)
        self.assertEqual(self.rec_file(), before)  # record file byte-identical
        return out

    def test_no_testset(self):
        (self.task / "validation-testset.yaml").unlink()
        self.refused("no-testset")
        self.refused("no-testset", "--partial")

    def test_not_gate_ready(self):
        self.need_full()
        self.ready = False
        self.refused("not-gate-ready")

    @staticmethod
    def _entry(cid, state, **kw):
        e = {"id": cid, "state": state, "stale_reasons": [], "passes_needed": 1, "fresh_pass_count": 0}
        e.update(kw)
        return e

    def test_not_ready_detail_text(self):
        self.assertEqual(repo_ult._not_ready_detail(None), "")
        E = self._entry
        status = {
            "taxonomy": {"g": {"p": [
                E("V01", "stale", stale_reasons=["code"], last_outcome="PASS"),
                E("V02", "not_run"),
                E("V03", "fresh", last_outcome="FAIL"),
                E("V04", "fresh", last_outcome="PASS", passes_needed=2, fresh_pass_count=1),
                E("V05", "fresh", last_outcome="PASS", fresh_pass_count=1),  # not blocking
            ] + [E(f"V{n:02d}", "not_run") for n in range(6, 13)]}},
            "lint_errors": [{"rule": "G4"}, {"rule": "G5"}],
            "summary": {"key_edits": ["V02", "V03"]},
        }
        d = repo_ult._not_ready_detail(status)
        # 11 blocking items (V01-V04, V06-V12): the first 8 are named, then the remainder is counted
        self.assertIn("; blocking: V01 stale(code), V02 not_run, V03 FAIL, V04 passes 1/2, V06 not_run,", d)
        self.assertIn("V09 not_run, +3 more", d)
        self.assertNotIn("V05", d)
        self.assertNotIn("V10 not_run", d)
        self.assertIn("; lint_errors=2", d)
        self.assertIn("; key_edits=V02,V03", d)
        self.assertTrue(d.endswith("; key_edits=V02,V03"), d)
        self.assertNotIn("\n", d)
        # ten blocking items -> `+2 more`
        status["taxonomy"]["g"]["p"] = [E(f"W{n:02d}", "not_run") for n in range(10)]
        status["lint_errors"], status["summary"]["key_edits"] = [], []
        d = repo_ult._not_ready_detail(status)
        self.assertEqual(d, "; blocking: " + ", ".join(f"W{n:02d} not_run" for n in range(8)) + ", +2 more")

    def test_not_gate_ready_names_cases(self):
        self.need_full()
        status = {
            "taxonomy": {"g": {"p": [self._entry("V01", "stale", stale_reasons=["code"], last_outcome="PASS")]}},
        }

        def fake(td, repo):
            repo_ult._LAST_GATE_STATUS = status
            return False

        with mock.patch.object(repo_ult, "_gate_ready", fake):
            out = self.refused("not-gate-ready")
        self.assertTrue(out.startswith("REPO-ULT-REFUSED not-gate-ready:"), out)
        self.assertIn("recomputed gate_ready is false", out)
        self.assertIn("V01 stale(code)", out)
        self.assertEqual(len(out.strip().splitlines()), 1, out)

    def test_not_gate_ready_unmocked(self):
        """RT-2: the real `_gate_ready` (not the Base mock) feeds the refusal text; the summary file says true."""
        self.need_full()
        (self.task / "validation-testset.yaml").write_text(
            "schema: validation-testset/v1\n"
            "task: t\n"
            "task_type: [MAINT]\n"
            "target: {model: n/a, gguf: n/a, profiles: []}\n"
            "deps: []\n"
            "deps_exclude: []\n"
            "coverage: []\n"
            "mandatory: {}\n"
            "cases:\n"
            "  - id: V01\n"
            "    title: t\n"
            "    provenance: {pool: new, pid: \"harness/unit/V01\", anchors: []}\n"
            "    new: true\n"
            "    prompt_source: \"new - test fixture\"\n"
            "    tier: smoke\n"
            "    est_min: 1\n"
            "    run: {cmd: \"echo ok\"}\n"
            "    pass: \"exit 0\"\n"
            "    deps: [\"a.txt\"]\n",
            encoding="utf-8",
        )
        (self.task / "validation-status.json").write_text(
            json.dumps({"head_commit": self.head, "summary": {"gate_ready": True}}), encoding="utf-8")
        os.environ["JCI"] = str(self.root / "no-such-jci")
        os.environ["BENCH"] = str(self.root / "no-such-bench")
        with mock.patch.object(repo_ult, "_gate_ready", _REAL_GATE_READY):
            out = self.refused("not-gate-ready")
        self.assertIn("V01 not_run", out)
        self.assertIn("summary file: gate_ready=True", out)
        self.assertIn(f"file_head={self.head[:12]}", out)

    def test_fail_final_before_gate_ready(self):
        self.need_full()
        self.write_rec("full", "fail")
        self.write_rec("full", "fail")
        self.ready = False
        self.refused("fail-final")

    def test_c10_rerun_table(self):
        """C-10 (DA-6a): counted same-HEAD re-run after a fail."""
        self.need_full()
        P, F = result(), result(t1=stage("fail", "failed:1", exit_=1, failed=1))
        CP = "confirm-pending:after-fail"
        # (prior records, stubbed result or None = refused, want code, want outcome, want reason, want RERUN echo)
        rows = [
            ([("fail", "")], P, 5, "not_green", CP, True),
            ([("fail", "")], F, 1, "fail", "failed:1", True),
            ([("fail", ""), ("fail", "")], None, 6, None, None, False),
            ([("fail", ""), ("not_green", "env-error:x")], P, 5, "not_green", CP, True),
            ([("fail", ""), ("not_green", "env-error:x")], F, 1, "fail", "failed:1", True),
            ([("fail", ""), ("not_green", CP)], P, 0, "green", "", True),
            ([("fail", ""), ("not_green", CP)], F, 1, "fail", "failed:1", True),
            ([("fail", ""), ("not_green", CP), ("fail", "")], None, 6, None, None, False),
            ([], P, 0, "green", "", False),
        ]
        for prior, res, want_code, want_out, want_reason, want_echo in rows:
            with self.subTest(prior=prior, res=bool(res)):
                (self.task / repo_ult.RECORD_FILE).unlink(missing_ok=True)
                for outcome, reason in prior:
                    self.write_rec("full", outcome, reason=reason)
                before = self.rec_file()
                stub = (lambda ws, logs, cb, r=res, **kw: r) if res else (lambda ws, logs, cb, **kw: self.fail("stages must not run"))
                with mock.patch.object(repo_ult_stages, "run_stages", stub):
                    code, out = self.run_cli()
                self.assertEqual(code, want_code, out)
                self.assertEqual(f"REPO-ULT-RERUN head={self.head[:12]} fails=1" in out, want_echo, out)
                if res is None:
                    self.assertIn("REPO-ULT-REFUSED fail-final:", out)
                    self.assertEqual(self.rec_file(), before)
                else:
                    rec = self.records()[-1]
                    self.assertEqual((rec["outcome"], rec["reason"]), (want_out, want_reason))

    def test_fresh(self):
        self.need_full()
        self.write_rec("full", "green")
        code, out = self.run_cli()
        self.assertEqual(code, 0)
        self.assertIn(f"REPO-ULT-FRESH green head={self.head[:12]}", out)
        (self.task / repo_ult.RECORD_FILE).write_text("")
        self.write_rec("exempt", "exempt")
        code, out = self.run_cli()
        self.assertIn("REPO-ULT-FRESH exempt", out)

    def test_exempt_after_full(self):
        # md-only change -> applicability exempt, but a not_green full record exists at HEAD
        self.commit("notes.md", "doc", "md")
        self.write_rec("full", "not_green")
        out = self.refused("exempt-after-full")
        self.assertNotIn("FRESH", out)

    def test_dirty_tree_untracked_laiath(self):
        self.need_full()
        (self.root / "laiath").joinpath("new_untracked.rs").write_text("x")
        out = self.refused("dirty-tree")
        self.assertIn("new_untracked.rs", out)

    def test_dirty_tree_modified_workloads(self):
        self.need_full()
        self.commit("workloads/w.py", "a", "w")
        (self.root / "workloads" / "w.py").write_text("b")
        self.refused("dirty-tree")

    def test_repo_busy(self):
        self.need_full()
        fd = repo_ult._take_lock(self.root)
        self.assertIsNotNone(fd)
        try:
            with mock.patch.object(repo_ult_stages, "run_stages", side_effect=AssertionError("must not run")):
                self.refused("repo-busy")
        finally:
            repo_ult._unlock(fd)
        with mock.patch.object(repo_ult_stages, "run_stages", lambda ws, logs, cb, **kw: result()):
            code, _ = self.run_cli()
        self.assertEqual(code, 0)

    def test_order_gate_ready_before_dirty(self):
        self.need_full()
        (self.root / "laiath" / "u.rs").write_text("x")
        self.ready = False
        self.refused("not-gate-ready")

    def test_staged_foreign_laiath_file_still_exempt(self):
        self.commit("docs.md", "d", "docs")
        (self.root / "laiath" / "foreign.rs").write_text("x")
        git(self.root, "add", "laiath/foreign.rs")
        code, out = self.run_cli()
        self.assertEqual(code, 0, out)
        self.assertIn("REPO-ULT exempt", out)
        self.assertEqual(self.records()[-1]["kind"], "exempt")


class ExemptTests(Base):
    def test_exempt_record_and_rebuild(self):
        self.commit("notes.md", "doc", "md-only")
        code, out = self.run_cli()
        self.assertEqual(code, 0, out)
        rec = self.records()[-1]
        self.assertEqual((rec["kind"], rec["outcome"], rec["gpu"], rec["stages"], rec["changed"]), ("exempt", "exempt", "n/a", {}, []))
        self.assertEqual(rec["base"], self.c2)
        self.assertEqual(rec["base_src"], "created")
        self.assertIn(f"no laiath/** or workloads/** change vs {self.c2[:12]} (created)", rec["reason"])
        self.assertRegex(out.strip().splitlines()[-1], r"^REPO-ULT exempt head=[0-9a-f]{12} kind=exempt gpu=n/a reason=.* record=.*repo-ult-runs\.jsonl$")
        self.assertEqual(len(self.rebuilds), 1)
        self.assertEqual(repo_ult.state_at(self.task, self.head), "exempt")


class BaseTests(Base):
    def show(self):
        _, out = self.run_cli("--show-base")
        return out.splitlines()

    def test_created_no_changes(self):
        self.assertEqual(self.show()[0], f"REPO-ULT-BASE {self.c2} src=created changed=0 applicability=exempt")

    def test_created_committed_change_is_full(self):
        self.need_full()
        lines = self.show()
        self.assertEqual(lines[0], f"REPO-ULT-BASE {self.c2} src=created changed=1 applicability=full")
        self.assertEqual(lines[1], "REPO-ULT-CHANGED laiath/y.rs")
        self.assertEqual(lines[-2], "REPO-ULT-KULT required")  # REPO-ULT-CARRY follows (C3)

    def test_workloads_only_change_kult_exempt(self):
        self.commit("workloads/sel.json", "{}", "w")
        lines = self.show()
        self.assertEqual(lines[0], f"REPO-ULT-BASE {self.c2} src=created changed=1 applicability=full")
        self.assertEqual(lines[-2], "REPO-ULT-KULT exempt")

    def test_markers_change_kult_required(self):
        self.commit("workloads/test_markers.yaml", "version: 1\n", "m")
        self.assertEqual(self.show()[-2], "REPO-ULT-KULT required")

    def test_merge_base(self):
        git(self.root, "checkout", "-qb", "feat")
        self.need_full()
        main_tip = git(self.root, "rev-parse", "main")
        self.assertEqual(self.show()[0], f"REPO-ULT-BASE {main_tip} src=merge-base changed=1 applicability=full")

    def test_env_widens(self):
        self.need_full()
        os.environ["LAIATH_VALIDATION_BASE"] = self.c1
        self.assertEqual(self.show()[0], f"REPO-ULT-BASE {self.c1} src=env changed=2 applicability=full")

    def test_env_narrowing_ignored(self):
        self.need_full()
        os.environ["LAIATH_VALIDATION_BASE"] = self.head  # newer than derived
        self.assertEqual(self.show()[0].split()[1:3], [self.c2, "src=created"])

    def test_env_invalid_ignored(self):
        os.environ["LAIATH_VALIDATION_BASE"] = "deadbeefnotasha"
        self.assertEqual(self.show()[0].split()[2], "src=created")

    def test_none_is_full(self):
        (self.task / "task.json").unlink()
        self.assertEqual(self.show()[0], "REPO-ULT-BASE none src=none changed=0 applicability=full")

    def test_none_when_no_commit_before_created(self):
        (self.task / "task.json").write_text(json.dumps({"base_branch": "main", "createdTs": "2000-01-01T00:00:00Z"}))
        self.assertEqual(self.show()[0], "REPO-ULT-BASE none src=none changed=0 applicability=full")

    def test_committed_only_staged_file_ignored(self):
        self.commit("notes.md", "d", "md")
        (self.root / "laiath" / "s.rs").write_text("x")
        git(self.root, "add", "laiath/s.rs")
        self.assertIn("applicability=exempt", self.show()[0])

    def test_show_base_no_refusal_no_record(self):
        (self.task / "validation-testset.yaml").unlink()
        self.ready = False
        before = self.rec_file()
        code, out = self.run_cli("--show-base")
        self.assertEqual(code, 0)
        self.assertEqual(self.rec_file(), before)
        self.assertEqual(self.rebuilds, [])


class CarryTests(Base):
    """HG-114a: a green full record of an ancestor carries over a delta that touches no repo-ult input."""

    def test_task_doc_delta_carries(self):
        self.need_full()
        anc = self.head
        self.write_rec("full", "green")
        self.commit(".laiath/tasks/t/plan.md", "p", "doc")
        rec = repo_ult.latest_at(self.task, self.head)
        self.assertIsNotNone(rec)
        self.assertEqual((rec["carried_from"], rec["head"], rec["outcome"]), (anc, anc, "green"))
        self.assertEqual(repo_ult.state_at(self.task, self.head), "green")
        self.assertEqual(len(self.records()), 1)  # no record written

    def _no_carry(self, rel):
        self.need_full()
        self.write_rec("full", "green")
        self.commit(rel, "x", "delta")
        self.assertIsNone(repo_ult.latest_at(self.task, self.head))
        self.assertEqual(repo_ult.state_at(self.task, self.head), "missing")

    def test_engine_delta_no_carry(self):
        self._no_carry("laiath/crates/a.rs")

    def test_laiath_md_delta_no_carry(self):
        self._no_carry("laiath/crates/laiath-diag/env-registry.md")

    def test_docs_delta_no_carry(self):
        self.commit("laiath/x.rs", "// capability-gates.md", "name it")  # a laiath file names the md
        self._no_carry("docs/architecture/capability-gates.md")

    def test_docs_md_unnamed_carries(self):
        self.need_full()
        anc = self.head
        self.write_rec("full", "green")
        self.commit("docs/architecture/unnamed-note.md", "x", "doc")
        rec = repo_ult.latest_at(self.task, self.head)
        self.assertEqual(rec["carried_from"], anc)
        _, out = self.run_cli("--show-base")
        self.assertIn("REPO-ULT-UNREAD docs/architecture/unnamed-note.md", out.splitlines())

    def test_applicability_docs_md_unnamed_exempt(self):
        # base..HEAD holds only an md no laiath file names (need_full's laiath change would make it full)
        self.commit("docs/architecture/unnamed-note.md", "x", "doc")
        self.assertEqual(repo_ult.applicability(self.root, self.task)["applicability"], "exempt")

    def test_docs_md_rename_no_carry(self):
        # RT-150: a rename of a named md is a delete + add; the new name is unnamed, the old one is gone
        self.need_full()
        self.commit("laiath/x.rs", "// old-name.md", "name it")
        self.commit("docs/old-name.md", "x", "md")
        self.write_rec("full", "green")
        git(self.root, "mv", "docs/old-name.md", "docs/new-name.md")
        git(self.root, "commit", "-qam", "rename")
        self.assertIsNone(repo_ult.latest_at(self.task, self.head))
        self.assertEqual(repo_ult.applicability(self.root, self.task)["applicability"], "full")

    def test_docs_json_no_carry(self):
        self._no_carry("docs/architecture/x.json")

    def test_tools_delta_no_carry(self):
        self._no_carry("tools/tok-conformance/x.json")  # RT-143

    def test_fail_and_not_green_never_carry(self):
        self.need_full()
        for outcome in ("fail", "not_green"):
            (self.task / repo_ult.RECORD_FILE).write_text("")
            self.write_rec("full", outcome)
            self.commit(f".laiath/tasks/t/{outcome}.md", "p", "doc")
            self.assertIsNone(repo_ult.latest_at(self.task, self.head))

    def test_non_ancestor_no_carry(self):
        self.need_full()
        git(self.root, "checkout", "-qb", "other")
        self.commit("laiath/o.rs", "o", "o")
        self.write_rec("full", "green")
        git(self.root, "checkout", "-q", "main")
        self.commit(".laiath/tasks/t/plan.md", "p", "doc")
        self.assertIsNone(repo_ult.latest_at(self.task, self.head))

    def test_pr_review_no_carry(self):
        self.need_full()
        self.write_rec("full", "green")
        self.commit(".laiath/tasks/t/plan.md", "p", "doc")
        with mock.patch.object(repo_ult, "_is_pr_review", lambda td: True):
            self.assertIsNone(repo_ult.latest_at(self.task, self.head))

    def test_record_at_head_wins(self):
        self.need_full()
        self.write_rec("full", "green")
        self.commit(".laiath/tasks/t/plan.md", "p", "doc")
        self.write_rec("full", "fail")
        rec = repo_ult.latest_at(self.task, self.head)
        self.assertEqual(rec["outcome"], "fail")
        self.assertNotIn("carried_from", rec)

    def test_show_base_carry_lines(self):
        self.need_full()
        anc = self.head
        self.write_rec("full", "green")
        self.commit(".laiath/tasks/t/plan.md", "p", "doc")
        _, out = self.run_cli("--show-base")
        self.assertIn(f"REPO-ULT-CARRY from={anc[:12]} to={self.head[:12]}", out.splitlines())
        self.commit("laiath/z.rs", "z", "z")
        _, out = self.run_cli("--show-base")
        self.assertEqual(out.splitlines()[-1], "REPO-ULT-CARRY none")

    def test_applicability_input_set(self):
        # RT-145: md under laiath/ and files under docs/ are inputs; kult stays exempt for md
        self.commit("laiath/notes.md", "d", "md")
        a = repo_ult.applicability(self.root, self.task)
        self.assertEqual((a["applicability"], a["kult"]), ("full", "exempt"))

    def test_applicability_docs_json_full(self):
        self.commit("docs/x.json", "d", "json")
        self.assertEqual(repo_ult.applicability(self.root, self.task)["applicability"], "full")

    def test_applicability_root_md_exempt(self):
        self.commit("notes.md", "d", "md")
        self.assertEqual(repo_ult.applicability(self.root, self.task)["applicability"], "exempt")


class RecordedBaseTests(Base):
    """plan.md 7.5: a task.json base_commit record wins over the base_branch merge-base."""

    def record(self, sha, branch="feat"):
        (self.task / "task.json").write_text(json.dumps(
            {"base_branch": "main", "createdTs": CREATED,
             "base_commit": {"sha": sha, "how": "create", "branch": branch}}))

    def show(self):
        _, out = self.run_cli("--show-base")
        return out.splitlines()

    def test_recorded_base_wins_over_stale_main(self):
        git(self.root, "checkout", "-qb", "feat")
        self.record(self.c2)
        self.need_full()
        git(self.root, "branch", "-f", "main", self.c1)  # stale main: its merge-base would add laiath/x.rs
        self.assertEqual(self.show()[0], f"REPO-ULT-BASE {self.c2} src=recorded:create changed=1 applicability=full")

    def test_recorded_base_stop_is_full_run(self):
        git(self.root, "checkout", "-qb", "feat")
        self.record("0" * 40)  # not in this clone -> BASE-STOP missing-sha
        self.assertEqual(self.show()[0], "REPO-ULT-BASE none src=stop changed=0 applicability=full")
        os.environ["LAIATH_VALIDATION_BASE"] = self.c1
        self.assertEqual(self.show()[0].split()[1:3], [self.c1, "src=env"])

    def test_recorded_base_env_widens_only(self):
        git(self.root, "checkout", "-qb", "feat")
        self.record(self.c2)
        self.need_full()
        os.environ["LAIATH_VALIDATION_BASE"] = self.head  # newer than the recorded base: ignored
        self.assertEqual(self.show()[0].split()[1:3], [self.c2, "src=recorded:create"])
        os.environ["LAIATH_VALIDATION_BASE"] = self.c1  # older: widens
        self.assertEqual(self.show()[0].split()[1:3], [self.c1, "src=env"])


class TreeMovedTests(Base):
    def run_moving(self, action):
        self.need_full()
        head0 = self.head

        def fake(ws, logs, cb, **kw):
            action()
            return result()

        with mock.patch.object(repo_ult_stages, "run_stages", fake):
            code, out = self.run_cli()
        self.assertEqual(code, 5, out)
        rec = self.records()[-1]
        self.assertEqual((rec["outcome"], rec["head"]), ("not_green", head0))
        return rec["reason"]

    def test_stub_commits(self):
        r = self.run_moving(lambda: self.commit("laiath/z.rs", "z", "moved"))
        self.assertEqual(r, "tree-moved:head:laiath/z.rs")

    def test_stub_edits_tracked(self):
        r = self.run_moving(lambda: (self.root / "laiath" / "y.rs").write_text("changed"))
        self.assertEqual(r, "tree-moved:dirty:laiath/y.rs")

    def test_stub_adds_file(self):
        r = self.run_moving(lambda: (self.root / "workloads").mkdir(exist_ok=True) or (self.root / "workloads" / "n.py").write_text("n"))
        self.assertEqual(r, "tree-moved:dirty:workloads/n.py")

    def test_stub_raises_is_not_green(self):
        self.need_full()

        def boom(ws, logs, cb, **kw):
            raise RuntimeError("bat missing")

        with mock.patch.object(repo_ult_stages, "run_stages", boom):
            code, _ = self.run_cli()
        self.assertEqual(code, 5)
        self.assertTrue(self.records()[-1]["reason"].startswith("harness-error:RuntimeError"))


class PartialTests(Base):
    def fail_rec(self, failed):
        self.write_rec("full", "fail", stages={"t1": stage("fail", exit_=1, failed_tests=failed), "kult": stage("pass")})

    def test_no_fail_refused(self):
        self.write_rec("full", "green")
        before = self.rec_file()
        code, out = self.run_cli("--partial")
        self.assertEqual(code, 6)
        self.assertIn("REPO-ULT-REFUSED partial-no-fail:", out)
        self.assertEqual(self.rec_file(), before)

    def test_repo_busy(self):
        self.fail_rec([{"binary": "b", "name": "n"}])
        fd = repo_ult._take_lock(self.root)
        try:
            code, out = self.run_cli("--partial")
        finally:
            repo_ult._unlock(fd)
        self.assertEqual(code, 6)
        self.assertIn("REPO-ULT-REFUSED repo-busy:", out)

    def test_partial_runs_crates_no_record(self):
        self.fail_rec([{"binary": "b", "name": "n"}])
        before = self.rec_file()
        seen = []

        def pc(stage_name, failed, **kw):
            seen.append((stage_name, failed, kw))
            self.assertIn("ws", kw)
            return [{"crate": "laiath-x", "argv": ["cargo", "test"], "cwd": str(self.root), "env": {}}]

        for rc, want, exit_want in ((0, "REPO-ULT-PARTIAL-DONE pass", 0), (1, "REPO-ULT-PARTIAL-DONE fail", 1)):
            with mock.patch.object(repo_ult_stages, "partial_cmds", pc), \
                    mock.patch.object(repo_ult, "_run_cmd", lambda cmd, log, td, rc=rc: rc):
                code, out = self.run_cli("--partial")
            self.assertEqual(code, exit_want, out)
            self.assertIn("REPO-ULT-PARTIAL stage=t1 crate=laiath-x exit=%d" % rc, out)
            self.assertEqual(out.strip().splitlines()[-1], want)
        self.assertEqual(seen[0][:2], ("t1", [{"binary": "b", "name": "n"}]))
        self.assertEqual(self.rec_file(), before)
        self.assertEqual(self.rebuilds, [])

    def test_run_cmd_notes_child_pid_then_zero(self):
        seen = []
        with mock.patch.object(repo_ult_stages, "child_note", lambda pid, phase: seen.append((pid, phase))):
            rc = repo_ult._run_cmd({"argv": [sys.executable, "-c", "pass"]}, self.root / "p.log", self.root)
        self.assertEqual(rc, 0)
        self.assertEqual(len(seen), 2)
        self.assertGreater(seen[0][0], 0)
        self.assertEqual(seen[0][1], "partial")
        self.assertEqual(seen[1], (0, ""))

    def test_no_failed_tests(self):
        self.fail_rec([])
        with mock.patch.object(repo_ult_stages, "partial_cmds", side_effect=AssertionError("none")):
            code, out = self.run_cli("--partial")
        self.assertEqual(code, 1)
        self.assertEqual(out.strip().splitlines()[-1], "REPO-ULT-PARTIAL-DONE fail reason=no-failed-tests")

    def test_partial_ignores_dirty_tree(self):
        self.fail_rec([{"binary": "b", "name": "n"}])
        (self.root / "laiath" / "wip.rs").write_text("x")
        with mock.patch.object(repo_ult_stages, "partial_cmds", lambda s, f, **kw: [{"crate": "c", "argv": ["x"], "cwd": ".", "env": {}}]), \
                mock.patch.object(repo_ult, "_run_cmd", lambda cmd, log, td: 0):
            code, out = self.run_cli("--partial")
        self.assertEqual(code, 0, out)


class PartialBoxTests(Base):
    """WP4 P1/P2: a kult partial reruns a failed stem on the box whose shard ran it."""
    BOX2 = {"LAIATH_GPU_EXEC": "python x/remote_test.py --box ops@b2 --workdir /w --", "LAIATH_GPU_SYNC": "S2"}

    def fail_rec(self, **kw):
        shards = [{"box": "primary", "stems": ["s_a"]}, {"box": "lnl", "stems": ["s_b"]}, {"box": "-", "stems": ["s_c"]}]
        kult = stage("fail", exit_=1, failed_tests=["s_a::t1", "s_b::t2", "s_c::t3"])
        kult["shards"] = shards
        self.write_rec("full", "fail", stages={"t1": stage("pass"), "kult": kult}, **kw)

    def register(self, with_lnl=True):
        boxes = {"lnl": self.BOX2} if with_lnl else {}
        doc = {"schema": "laiath.gpu-target/v1", "boxes": boxes, "env": {"LAIATH_GPU_EXEC": "python x/remote_test.py --box ops@b1 --workdir /w --"}}
        (self.task / "gpu-target.json").write_text(json.dumps(doc), encoding="utf-8")

    def run_partial(self):
        seen = []

        def pc(stage_name, failed, **kw):
            if stage_name != "kult":
                return []
            return [{"crate": st, "argv": ["x"], "cwd": ".", "env": {}} for st in ("s_a", "s_b", "s_c")]

        with mock.patch.object(repo_ult_stages, "partial_cmds", pc), \
                mock.patch.object(repo_ult, "_run_cmd", lambda cmd, log, td: seen.append(cmd) or 0):
            code, out = self.run_cli("--partial")
        self.assertEqual(code, 0, out)
        return {c["crate"]: c for c in seen}, out

    def test_p1_stem_runs_on_its_shard_box(self):
        import gpu_target
        self.register()
        self.fail_rec(kult_boxes=["primary", "lnl"])
        cmds, out = self.run_partial()
        self.assertEqual(cmds["s_b"]["env"], {k: self.BOX2.get(k, "") for k in gpu_target.KEYS})
        self.assertEqual(cmds["s_b"]["env"]["LAIATH_GPU_SELECTOR"], "")
        self.assertIn("REPO-ULT-PARTIAL-BOX stem=s_b box=lnl\n", out)
        self.assertEqual(cmds["s_c"]["env"], {})  # the `-` shard: no overlay
        self.assertNotIn("stem=s_c", out)

    def test_p2_unregistered_box_runs_on_primary(self):
        self.register(with_lnl=False)
        self.fail_rec(kult_boxes=["primary", "lnl"])
        cmds, out = self.run_partial()
        self.assertEqual(cmds["s_b"]["env"], {})
        self.assertIn("REPO-ULT-PARTIAL-BOX stem=s_b box=lnl unregistered -> primary", out)

    def test_p2_record_without_kult_boxes_unchanged(self):
        self.register()
        self.fail_rec()
        cmds, out = self.run_partial()
        self.assertTrue(all(c["env"] == {} for c in cmds.values()))
        self.assertNotIn("REPO-ULT-PARTIAL-BOX", out)


class StagesTests(Base):
    def test_stages_is_in_repo_module(self):
        mod, why = _REAL_STAGES()
        self.assertEqual(why, "")
        self.assertEqual(mod.__name__, "repo_ult_stages_local")
        self.assertTrue(callable(mod.run_stages) and callable(mod.partial_cmds))

    def test_full_record_carries_stages_impl(self):
        self.need_full()
        with mock.patch.object(repo_ult_stages, "run_stages", lambda ws, logs, cb, **kw: result()):
            code, out = self.run_cli()
        self.assertEqual(code, 0, out)
        rec = self.records()[-1]
        self.assertEqual(rec["stages_impl"]["impl"], "in-repo/1")
        self.assertNotIn("provider", rec)


class AtBaseTests(Base):
    """FIX6: `--at-base` records a full run at the merge-base; a pr-review head run skips the gate and the exempt shortcut."""

    def setUp(self):
        super().setUp()
        self.need_full()
        self.base = self.c2  # createdTs falls between c2 and the task commit
        self.wt = self.root.parent / (self.root.name + "-basewt")
        git(self.root, "worktree", "add", "-q", "--detach", str(self.wt), self.base)
        self.wt_rc = 0
        real_run = subprocess.run

        def fake_run(argv, *a, **kw):
            if isinstance(argv, list) and any(str(x).endswith("baseline_worktree.py") for x in argv):
                out = f"BASELINE_WORKTREE={self.wt}\nBASELINE_SHA={self.base}\n" if self.wt_rc == 0 else ""
                return subprocess.CompletedProcess(argv, self.wt_rc, out, "boom: cannot build" if self.wt_rc else "")
            return real_run(argv, *a, **kw)

        self.stage_calls = []

        def fake_stages(ws, logs, cb, **kw):
            self.stage_calls.append(Path(ws))
            return result(t1=stage("fail", reason="t1:1-failed", failed_tests=[{"binary": "b", "name": "n"}], failed=1, passed=4))

        def no_gate(td, repo):
            raise AssertionError("_gate_ready must not run at base")

        self._q = [mock.patch.object(repo_ult.subprocess, "run", fake_run),
                   mock.patch.object(repo_ult_stages, "run_stages", fake_stages),
                   mock.patch.object(repo_ult, "_gate_ready", no_gate)]
        for q in self._q:
            q.start()
            self.addCleanup(q.stop)

    def tearDown(self):
        # the worktree must go before Base.tearDown removes the repo it hangs off
        subprocess.run(["git", "worktree", "remove", "--force", str(self.wt)],
                       cwd=self.root, capture_output=True)
        super().tearDown()

    def test_at_base_records_once_then_fresh(self):
        code, out = self.run_cli("--at-base")
        self.assertEqual(code, 1, out)
        recs = self.records()
        self.assertEqual(len(recs), 1)
        r = recs[0]
        self.assertEqual((r["kind"], r["head"], r["at_base"], r["outcome"]), ("full", self.base, True, "fail"))
        self.assertEqual(r["stages"]["t1"]["failed_tests"], [{"binary": "b", "name": "n"}])
        self.assertEqual(self.stage_calls, [self.wt])
        self.assertIn(f"REPO-ULT-AT-BASE fail base={self.base[:12]}", out)
        code, out = self.run_cli("--at-base")
        self.assertEqual(code, 1)
        self.assertIn("REPO-ULT-FRESH fail", out)
        self.assertIn("at_base=1", out)
        self.assertEqual(len(self.records()), 1)
        self.assertEqual(len(self.stage_calls), 1)

    def test_no_base_refused(self):
        with mock.patch.object(repo_ult, "resolve_base", lambda repo, td: (None, "none")):
            code, out = self.run_cli("--at-base")
        self.assertEqual(code, 6)
        self.assertIn("REPO-ULT-REFUSED no-base", out)
        self.assertIsNone(self.rec_file())

    def test_worktree_failure_refused(self):
        self.wt_rc = 1
        code, out = self.run_cli("--at-base")
        self.assertEqual(code, 6)
        self.assertIn("REPO-ULT-REFUSED base-worktree", out)
        self.assertIn("boom", out)
        self.assertIsNone(self.rec_file())

    def test_at_base_with_partial_is_usage_error(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            repo_ult.main([str(self.task), "--at-base", "--partial"])
        self.assertEqual(cm.exception.code, 2)

    def _pr_task(self):
        (self.task / "task.json").write_text(json.dumps(
            {"base_branch": "main", "createdTs": CREATED, "meta": {"task_type": "pr-review"}}))
        # FIX21: a pr-review head run measures the intake worktree; here the review worktree is the main checkout
        (self.task / "pr-intake.json").write_text(json.dumps(
            {"worktree": str(self.root), "head_sha": self.head, "merge_base": self.base}))

    def _confirm(self, answer="confirm", head=None):
        write_confirm(self.task, head or self.head, answer)

    def test_pr_review_unconfirmed_refused(self):
        self._pr_task()
        code, out = self.run_cli()
        self.assertEqual(code, 6, out)
        self.assertIn("REPO-ULT-REFUSED run-unconfirmed", out)
        self._confirm("decline")
        code, out = self.run_cli()
        self.assertEqual(code, 6, out)
        self.assertIn("REPO-ULT-REFUSED run-unconfirmed", out)
        self.assertEqual(self.stage_calls, [])

    def test_pr_review_run_env_applied(self):
        self._pr_task()
        self._confirm()
        extra = str(self.root / "bin")
        (self.task / "pr-run-env.json").write_text(json.dumps(
            {"schema": "laiath.pr-run-env/v1", "env": {}, "path_prepend": [extra]}))
        seen = []

        def fake_stages(ws, logs, cb, **kw):
            seen.append(kw.get("base_env"))
            return result()

        with mock.patch.object(repo_ult_stages, "run_stages", fake_stages), \
                mock.patch.object(repo_ult, "_gate_ready", lambda td, repo: True):
            self.run_cli()
        self.assertEqual(len(seen), 1)
        path_key = next(k for k in seen[0] if k.upper() == "PATH")
        self.assertIn(os.path.normcase(extra), [os.path.normcase(p) for p in seen[0][path_key].split(os.pathsep)])

    def test_pr_review_head_skips_gate(self):
        self._pr_task()
        self._confirm()
        self.ready = False
        with mock.patch.object(repo_ult, "_gate_ready", lambda td, repo: self.ready):
            code, out = self.run_cli()
        self.assertIn("REPO-ULT-GATE skipped=pr-review", out)
        self.assertNotIn("REFUSED", out)
        self.assertEqual(self.records()[-1]["kind"], "full")

    def test_other_task_not_gate_ready_still_refused(self):
        self.ready = False
        with mock.patch.object(repo_ult, "_gate_ready", lambda td, repo: self.ready):
            code, out = self.run_cli()
        self.assertEqual(code, 6)
        self.assertIn("REPO-ULT-REFUSED not-gate-ready", out)

    def _docs_only_head(self):
        # base moves to the current HEAD so the diff base..HEAD has no laiath/** change (applicability exempt)
        head = self.head
        self._rb = mock.patch.object(repo_ult, "resolve_base", lambda repo, td: (head, "env"))
        self._rb.start()
        self.addCleanup(self._rb.stop)

    def test_pr_review_exempt_diff_runs_full(self):
        self._pr_task()
        self._confirm()
        self._docs_only_head()
        with mock.patch.object(repo_ult, "_gate_ready", lambda td, repo: True):
            code, out = self.run_cli()
        self.assertIn("REPO-ULT-EXEMPT skipped=pr-review", out)
        recs = self.records()
        self.assertEqual([r["kind"] for r in recs], ["full"])
        self.assertEqual(len(self.stage_calls), 1)

    def test_other_task_exempt_diff_stays_exempt(self):
        self._docs_only_head()
        with mock.patch.object(repo_ult, "_gate_ready", lambda td, repo: True):
            code, out = self.run_cli()
        self.assertEqual(code, 0, out)
        self.assertEqual([r["kind"] for r in self.records()], ["exempt"])
        self.assertEqual(self.stage_calls, [])

    def test_validation_status_forward_and_exclusivity(self):
        seen = []
        ns = types.SimpleNamespace(task_dir="T", partial=False, show_base=False, at_base=True)
        with mock.patch.object(repo_ult, "main", lambda argv: seen.append(list(argv)) or 0):
            validation_status.cmd_repo_ult(ns)
        self.assertEqual(seen, [["T", "--at-base"]])
        err = io.StringIO()
        with redirect_stderr(err):
            rc = validation_status.main(["repo-ult", str(self.task), "--at-base", "--show-base"])
        self.assertEqual(rc, 1)
        self.assertIn("--at-base", err.getvalue())


def write_confirm(task: Path, head: str, answer: str = "confirm") -> None:
    (task / "pr-run-confirm.json").write_text(json.dumps(
        {"schema": "laiath.pr-run-confirm/v1", "answer": answer, "quote": "t", "source": "ask",
         "head_sha": head, "ts": "t"}))


def _link_dir(link: Path, target: Path) -> None:
    if os.name == "nt":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)
    else:
        os.symlink(target, link, target_is_directory=True)


class PrReviewHeadTests(Base):
    """FIX21: the pr-review head run measures the review worktree (PR head), not the main checkout the task-dir junction resolves to."""

    def setUp(self):
        super().setUp()
        self.base = self.c2
        git(self.root, "checkout", "-q", "-b", "pr")
        self.pr_head = self.commit("laiath/pr.rs", "fn pr(){}", "pr")
        git(self.root, "checkout", "-q", "main")
        self.main_head = self.commit("laiath/m.rs", "fn m(){}", "third")
        self.wt = self.root.parent / (self.root.name + "-reviewwt")
        git(self.root, "worktree", "add", "-q", "--detach", str(self.wt), self.pr_head)
        shutil.rmtree(self.wt / ".laiath" / "tasks" / "t")
        self.link = self.wt / ".laiath" / "tasks" / "t"
        _link_dir(self.link, self.task)
        (self.task / "task.json").write_text(json.dumps(
            {"base_branch": "main", "createdTs": CREATED, "meta": {"task_type": "pr-review"}}))
        self.intake = {"worktree": str(self.wt), "head_sha": self.pr_head, "merge_base": self.base}
        (self.task / "pr-intake.json").write_text(json.dumps(self.intake))
        write_confirm(self.task, self.pr_head)
        self.stage_calls = []

        def fake_stages(ws, logs, cb, **kw):
            self.stage_calls.append(Path(ws))
            return result()

        self._q = mock.patch.object(repo_ult_stages, "run_stages", fake_stages)
        self._q.start()
        self.addCleanup(self._q.stop)

    def tearDown(self):
        if os.name == "nt":
            os.rmdir(self.link)  # remove the junction only, never the task dir it points at
        else:
            os.unlink(self.link)
        subprocess.run(["git", "worktree", "remove", "--force", str(self.wt)], cwd=self.root, capture_output=True)
        super().tearDown()

    def run_link(self, mod=repo_ult):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = mod.main([str(self.link)])
        return code, out.getvalue()

    def test_head_run_measures_review_worktree(self):
        code, out = self.run_link()
        self.assertNotIn("REFUSED", out)
        self.assertEqual([p.resolve() for p in self.stage_calls], [self.wt.resolve()])
        r = self.records()[-1]
        self.assertEqual((r["head"], r["tree"]), (self.pr_head, git(self.root, "rev-parse", f"{self.pr_head}^{{tree}}")))
        self.assertNotEqual(r["head"], self.main_head)

    def test_worktree_head_moved_refused(self):
        git(self.wt, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "--allow-empty", "-m", "moved")
        code, out = self.run_link()
        self.assertEqual(code, 6)
        self.assertIn("REPO-ULT-REFUSED head-mismatch", out)
        self.assertIsNone(self.rec_file())
        self.assertEqual(self.stage_calls, [])

    def test_no_intake_refused(self):
        (self.task / "pr-intake.json").unlink()
        code, out = self.run_link()
        self.assertEqual(code, 6)
        self.assertIn("REPO-ULT-REFUSED intake-missing", out)
        self.assertIsNone(self.rec_file())

    def test_negative_control_pre_fix_module_measures_main_checkout(self):
        scripts = Path(repo_ult.__file__).resolve().parent
        blob = None
        for rev in ("9c8f9ce5408d", "f32d47ebe"):
            r = subprocess.run(["git", "show", f"{rev}:.laiath/scripts/repo_ult.py"], cwd=scripts,
                               capture_output=True)
            if r.returncode == 0 and r.stdout:
                blob = r.stdout
                break
        if blob is None:
            self.skipTest("no pre-fix repo_ult.py blob reachable")
        old = types.ModuleType("_old_repo_ult_fix21")
        old.__file__ = str(scripts / "repo_ult.py")
        exec(compile(blob.decode("utf-8"), "old_repo_ult", "exec"), old.__dict__)
        old._gate_ready = lambda td, repo: True
        old._rebuild = lambda td: None
        code, out = self.run_link(old)
        self.assertEqual([p.resolve() for p in self.stage_calls], [self.root.resolve()],
                         "control: the pre-fix module must run the stages in the main checkout")


class AtBasePinTests(AtBaseTests):
    """FIX21: pr-review --at-base uses the intake merge-base (env override ignored) and reuses only a genuine at-base record of that tree."""

    def test_env_ancestor_does_not_move_pr_review_base(self):
        self._pr_task()
        os.environ["LAIATH_VALIDATION_BASE"] = self.c1
        code, out = self.run_cli("--at-base")
        self.assertEqual(self.records()[-1]["head"], self.base)
        self.assertNotEqual(self.records()[-1]["head"], self.c1)

    def test_pr_review_no_merge_base_refused(self):
        self._pr_task()
        (self.task / "pr-intake.json").write_text(json.dumps({"worktree": str(self.root), "head_sha": self.head}))
        code, out = self.run_cli("--at-base")
        self.assertEqual(code, 6)
        self.assertIn("REPO-ULT-REFUSED no-base", out)

    def test_non_at_base_record_does_not_short_circuit(self):
        self.write_rec("full", "green", head=self.base, tree=git(self.root, "rev-parse", f"{self.base}^{{tree}}"))
        code, out = self.run_cli("--at-base")
        self.assertNotIn("REPO-ULT-FRESH", out)
        self.assertEqual(len(self.stage_calls), 1)

    def test_wrong_tree_at_base_record_does_not_short_circuit(self):
        self.write_rec("full", "green", head=self.base, tree="0" * 40, at_base=True)
        code, out = self.run_cli("--at-base")
        self.assertNotIn("REPO-ULT-FRESH", out)
        self.assertEqual(len(self.stage_calls), 1)

    def test_genuine_at_base_record_short_circuits(self):
        self.write_rec("full", "green", head=self.base, tree=git(self.root, "rev-parse", f"{self.base}^{{tree}}"), at_base=True)
        code, out = self.run_cli("--at-base")
        self.assertIn("REPO-ULT-FRESH green", out)
        self.assertEqual(self.stage_calls, [])


class TaskWorktreeRoot(unittest.TestCase):
    """HG-004: a task dir that lives only in the main checkout measures the task.json `worktree_path` worktree when
    that worktree's HEAD is the head validation-status.json records; otherwise the task dir's own checkout."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "main"
        self.root.mkdir()
        git(self.root, "init", "-q", "-b", "main")
        git(self.root, "config", "user.email", "t@t")
        git(self.root, "config", "user.name", "t")
        (self.root / "a.txt").write_text("a")
        git(self.root, "add", "-A")
        git(self.root, "commit", "-qm", "c1")
        self.wt = Path(self.tmp.name) / "wt"
        git(self.root, "worktree", "add", "-q", "-b", "side", str(self.wt))
        (self.wt / "b.txt").write_text("b")
        git(self.wt, "add", "-A")
        git(self.wt, "commit", "-qm", "c2")
        self.wt_head = git(self.wt, "rev-parse", "HEAD")
        self.task = self.root / ".laiath" / "tasks" / "t"
        self.task.mkdir(parents=True)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, worktree_path, head):
        (self.task / "task.json").write_text(json.dumps({"worktree_path": worktree_path}), encoding="utf-8")
        (self.task / "validation-status.json").write_text(json.dumps({"head_commit": head}), encoding="utf-8")

    def root_of(self):
        return Path(repo_ult._repo_root(self.task)).resolve()

    def test_worktree_used_when_head_matches(self):
        self.write(str(self.wt), self.wt_head)
        self.assertEqual(self.root_of(), self.wt.resolve())

    def test_short_recorded_head_matches(self):
        self.write(str(self.wt), self.wt_head[:12])
        self.assertEqual(self.root_of(), self.wt.resolve())

    def test_head_mismatch_falls_back_to_task_checkout(self):
        self.write(str(self.wt), git(self.root, "rev-parse", "HEAD"))
        self.assertEqual(self.root_of(), self.root.resolve())

    def test_null_or_missing_worktree_falls_back(self):
        for wp in (None, "", str(Path(self.tmp.name) / "gone")):
            self.write(wp, self.wt_head)
            self.assertEqual(self.root_of(), self.root.resolve(), wp)

    def test_no_status_file_uses_worktree(self):
        self.write(str(self.wt), self.wt_head)
        (self.task / "validation-status.json").unlink()
        self.assertEqual(self.root_of(), self.wt.resolve())

    def test_fresh_worktree_commit_keeps_worktree(self):
        import contextlib
        import io
        self.write(str(self.wt), self.wt_head)  # head_commit stays c2
        (self.wt / "c.txt").write_text("c")
        git(self.wt, "add", "-A")
        git(self.wt, "commit", "-qm", "c3")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            got = self.root_of()
        self.assertEqual(got, self.wt.resolve())
        self.assertIn("REPO-ULT-ROOT", err.getvalue())
class RepoRootWorktreeTests(unittest.TestCase):
    """12-11 t234: a task dir in the main checkout, run from a git worktree of the same repository, measures the
    worktree (as every other validation_status subcommand does); an unrelated cwd repo is ignored."""

    def setUp(self):
        import laiath_tmp
        self.d = Path(laiath_tmp.mkdtemp(prefix="ru-wt-"))
        self.main = self.d / "main"
        self.main.mkdir()
        git(self.main, "init", "-q")
        git(self.main, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "--allow-empty", "-m", "a")
        self.task = self.main / ".laiath" / "tasks" / "t"
        self.task.mkdir(parents=True)
        self.wt = self.d / "wt"
        git(self.main, "worktree", "add", "-q", "--detach", str(self.wt))
        self.other = self.d / "other"
        self.other.mkdir()
        git(self.other, "init", "-q")
        self._cwd = os.getcwd()

    def tearDown(self):
        os.chdir(self._cwd)
        shutil.rmtree(self.d, ignore_errors=True)

    def test_worktree_cwd_wins_for_same_repository(self):
        os.chdir(self.wt)
        self.assertEqual(repo_ult._repo_root(self.task).resolve(), self.wt.resolve())

    def test_main_cwd_and_unrelated_cwd_keep_the_task_checkout(self):
        os.chdir(self.main)
        self.assertEqual(repo_ult._repo_root(self.task).resolve(), self.main.resolve())
        os.chdir(self.other)
        self.assertEqual(repo_ult._repo_root(self.task).resolve(), self.main.resolve())


GOLDEN_DIR = Path(__file__).resolve().parent / "fixtures" / "repo_ult_kult_golden"


def _golden(case, name, actual):
    """Regen (LAIATH_KULT_GOLDEN_REGEN=1) writes the fixture; otherwise compare to it (never creates it)."""
    path = GOLDEN_DIR / f"{name}.json"
    actual = json.loads(json.dumps(actual))
    if os.environ.get("LAIATH_KULT_GOLDEN_REGEN") == "1":
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(actual, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
        return
    if not path.exists():
        case.fail(f"golden missing: {name}; regen with LAIATH_KULT_GOLDEN_REGEN=1")
    case.assertEqual(json.loads(path.read_text(encoding="utf-8")), actual)


class RecordGoldenTests(Base):
    """G2: golden pins of the full-run repo-ult record and stdout (single box, LAIATH_KULT_BOXES unset)."""

    def _pin(self, name, res):
        import re
        self.need_full()
        os.environ.pop("LAIATH_KULT_BOXES", None)
        seen = {}

        def fake(ws, logs, cb, **kw):
            seen["args"], seen["kwargs"] = (ws, logs, cb), kw
            return res
        with mock.patch.object(repo_ult_stages, "run_stages", fake):
            code, out = self.run_cli()
        self.assertEqual(sorted(seen["kwargs"]), ["base_env", "gpu_probe", "kult_exempt", "pr_review"])
        rec = dict(self.records()[-1])
        rec_path = str(self.task / repo_ult.RECORD_FILE)
        hexre = re.compile(r"\b(?:[0-9a-f]{40}|[0-9a-f]{12})\b")

        def clean(line):
            for p in {rec_path, Path(rec_path).as_posix()}:
                line = line.replace(p, "<rec>")
            return hexre.sub("<sha>", line)
        rec["ts"] = "<ts>"
        rec["head"] = "<sha>"
        rec["tree"] = "<sha>"
        rec["logs_dir"] = "<logs>"
        if isinstance(rec.get("base"), str) and re.fullmatch(r"[0-9a-f]{40}", rec["base"]):
            rec["base"] = "<sha>"
        lines = [clean(l) for l in out.splitlines() if l.startswith("REPO-ULT")]
        _golden(self, name, {"exit": code, "stdout": lines, "record": rec, "kwargs_keys": sorted(seen["kwargs"])})

    def test_g2_pass(self):
        self._pin("g2_pass", {"stages": {"t1": stage("pass"), "kult": stage("pass")}, "gpu": "yes", "impl": "in-repo/1"})

    def test_g2_fail(self):
        k = stage("fail", exit_=101, failed_tests=["a_ult::t1"], failed=1)
        self._pin("g2_fail", {"stages": {"t1": stage("pass"), "kult": k}, "gpu": "yes", "impl": "in-repo/1"})


class KultBoxesSwitchTests(Base):
    """`_full` derives the kult seats from the registry; fewer than two usable boxes keeps the 4-kwarg call."""

    FOUR = {"base_env", "pr_review", "kult_exempt", "gpu_probe"}

    def setUp(self):
        super().setUp()
        self.need_full()
        os.environ.pop("LAIATH_KULT_BOXES", None)
        os.environ.pop("LAIATH_GPU_BOX", None)
        self.calls = []
        self.res = result()
        self.bx = {}

        def fake(ws, logs_dir, log_cb, **kw):
            self.calls.append(kw)
            return self.res

        import gpu_target
        self._p2 = [mock.patch.object(repo_ult_stages, "run_stages", fake),
                    mock.patch.object(gpu_target, "boxes", lambda td: self.bx)]
        for p in self._p2:
            p.start()

    def tearDown(self):
        for p in self._p2:
            p.stop()
        super().tearDown()

    @staticmethod
    def two():
        return {"primary": {"LAIATH_GPU_EXEC": "ssh a"}, "b2": {"LAIATH_GPU_EXEC": "ssh b"}}

    def test_unset_zero_and_one_box_keep_four_kwargs(self):
        for bx in ({}, {"primary": {"LAIATH_GPU_EXEC": "ssh a"}}):
            self.bx = bx
            self.calls.clear()
            code, out = self.run_cli()
            self.assertEqual(set(self.calls[0]), self.FOUR)
            self.assertNotIn("KULT-BOXES", out)
            (self.task / repo_ult.RECORD_FILE).unlink()

    def test_unset_two_boxes_passes_spec_with_costs(self):
        self.bx = self.two()
        logs = self.task / "runs" / "prev"
        logs.mkdir(parents=True)
        (logs / "kult.log").write_text("     Running tests/alpha.rs (x)\ntest result: ok. 1 passed; finished in 7.5s\n")
        self.write_rec(head="0" * 40, logs_dir="runs/prev/")
        code, out = self.run_cli()
        spec = self.calls[0]["kult_boxes"]
        self.assertEqual([b["name"] for b in spec["boxes"]], ["primary", "b2"])
        self.assertEqual(spec["boxes"][1]["env"], self.bx["b2"])
        self.assertEqual(spec["costs"], {"alpha": 7.5})
        self.assertNotIn("joinable", spec)
        self.assertEqual(spec["task_dir"], str(self.task))

    def test_off_keeps_four_kwargs(self):
        self.bx = self.two()
        os.environ["LAIATH_KULT_BOXES"] = "off"
        self.run_cli()
        self.assertEqual(set(self.calls[0]), self.FOUR)

    def test_local_primary_skip_note(self):
        self.bx = {"primary": {"LAIATH_GPU_EXEC": "local"}, "b2": {"LAIATH_GPU_EXEC": "ssh b"},
                   "b3": {"LAIATH_GPU_EXEC": "ssh c"}}
        code, out = self.run_cli()
        self.assertIn("REPO-ULT-KULT-BOXES skip reason=local-primary", out)
        self.assertEqual(set(self.calls[0]), self.FOUR)

    def test_derived_skip_note_for_same_host(self):
        self.bx = {"primary": {"LAIATH_GPU_EXEC": "ssh a"}, "b2": {"LAIATH_GPU_EXEC": "ssh b"},
                   "b3": {"LAIATH_GPU_EXEC": "ssh b"}}
        code, out = self.run_cli()
        self.assertIn("REPO-ULT-KULT-BOXES skip box=b3 reason=same-host:b2", out)
        self.assertEqual([b["name"] for b in self.calls[0]["kult_boxes"]["boxes"]], ["primary", "b2"])

    def test_explicit_errors_refuse_without_record(self):
        for raw, bx in (("primary", self.two()), ("all", {}), ("primary,zzz", self.two()),
                        ("primary,primary", self.two())):
            self.bx = bx
            os.environ["LAIATH_KULT_BOXES"] = raw
            before = self.rec_file()
            dirs = set((self.task / "runs").glob("repo-ult-*"))
            code, out = self.run_cli()
            self.assertEqual(code, 6, out)
            self.assertIn("REPO-ULT-REFUSED kult-boxes:", out)
            self.assertEqual(self.rec_file(), before)
            self.assertEqual(set((self.task / "runs").glob("repo-ult-*")), dirs)
            self.assertEqual(self.calls, [])

    def test_costs_skip_newer_full_record_without_kult_log(self):
        self.bx = self.two()
        prev = self.task / "runs" / "prev"
        prev.mkdir(parents=True)
        (prev / "kult.log").write_text("     Running tests/alpha.rs (x)\ntest result: ok. 1 passed; finished in 7.5s\n")
        (self.task / "runs" / "exempt").mkdir(parents=True)
        self.write_rec(head="0" * 40, logs_dir="runs/prev/")
        self.write_rec(head="1" * 40, logs_dir="runs/exempt/")
        self.run_cli()
        self.assertEqual(self.calls[0]["kult_boxes"]["costs"], {"alpha": 7.5})

    def test_at_base_and_exempt_print_ignored(self):
        self.bx = self.two()
        os.environ["LAIATH_KULT_BOXES"] = "all"
        out = io.StringIO()
        app = dict(repo_ult.applicability(self.root, self.task))
        with redirect_stdout(out):
            repo_ult._full(self.root, self.task, app, self.head, at_base=True)
        self.assertIn("REPO-ULT-KULT-BOXES ignored: at-base", out.getvalue())
        app["kult"] = "exempt"
        out = io.StringIO()
        with redirect_stdout(out):
            repo_ult._full(self.root, self.task, app, self.head)
        self.assertIn("REPO-ULT-KULT-BOXES ignored: kult exempt", out.getvalue())
        self.assertTrue(all(set(c) == self.FOUR for c in self.calls))

    def test_record_kult_boxes_first_seen_without_dash(self):
        self.bx = self.two()
        k = stage()
        k["shards"] = [{"box": "b2"}, {"box": "-"}, {"box": "primary"}, {"box": "b2"}]
        self.res = result(kult=k)
        self.run_cli()
        self.assertEqual(self.records()[-1]["kult_boxes"], ["b2", "primary"])

    def test_record_without_shards_has_no_key(self):
        self.run_cli()
        self.assertNotIn("kult_boxes", self.records()[-1])


if __name__ == "__main__":
    unittest.main()
