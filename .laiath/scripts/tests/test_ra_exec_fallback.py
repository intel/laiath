# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`_machine_facts_exec`: the RA runner falls back to the exec target recorded in `scope/machine-facts.json` (HG-012)."""
from __future__ import annotations

import atexit
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import validation_status as VS  # noqa: E402


class MachineFactsExec(unittest.TestCase):
    def _task(self, body):
        d = Path(tempfile.mkdtemp())
        atexit.register(shutil.rmtree, d, True)
        if body is not None:
            (d / "scope").mkdir()
            (d / "scope" / "machine-facts.json").write_text(body, encoding="utf-8")
        return d

    def test_reads_target_exec(self):
        self.assertEqual(VS._machine_facts_exec(self._task(json.dumps({"target": {"machine": "m", "exec": " local "}}))), "local")

    def test_absent_file_or_field_gives_empty(self):
        self.assertEqual(VS._machine_facts_exec(self._task(None)), "")
        self.assertEqual(VS._machine_facts_exec(self._task(json.dumps({"target": {"exec": None}}))), "")
        self.assertEqual(VS._machine_facts_exec(self._task("not json")), "")
        self.assertEqual(VS._machine_facts_exec(self._task(json.dumps({"target": 5}))), "")

    def test_ra_prepare_uses_the_recorded_target_when_the_env_is_unset(self):
        import os
        task = self._task(json.dumps({"target": {"exec": "local"}}))
        saved = os.environ.pop("LAIATH_GPU_EXEC", None)
        try:
            _run, why, _c = VS._ra_prepare({"machine": "gpu", "cmd": "true"}, task, task, "HEAD", [], sync=False)
            self.assertNotEqual(why, "no-exec-target")
            _run, why, _c = VS._ra_prepare({"machine": "gpu", "cmd": "true"}, self._task(None), task, "HEAD", [], sync=False)
            self.assertEqual(why, "no-exec-target")
        finally:
            if saved is not None:
                os.environ["LAIATH_GPU_EXEC"] = saved


class MultiLineExecOverride(unittest.TestCase):
    """HG-073: a multi-line RA command (python heredoc) prints on several lines after `EXEC cd '<tree>' && `, so the EXEC
    line holds only the command's first line; `_ra_prepare` must take the prefix from it, not refuse `exec-override`."""

    CMD = "P=python3; $P - <<'EOF'\nprint('RA-OK')\nEOF"

    def _prepare(self, cmd, exec_tail):
        import os
        from unittest import mock
        sync_out = f"SHIP-DIR /b\nSYNCED abc\nEXEC cd '/b' && {exec_tail}\nprint('RA-OK')\nEOF\nSTAMP /b/.synced_commit\n"
        calls = []
        env = {"LAIATH_GPU_EXEC": "ssh box", "LAIATH_GPU_SYNC": "sync"}
        with mock.patch.dict(os.environ, env), \
                mock.patch.object(VS, "_resolve_required_base", return_value="base"), \
                mock.patch.object(VS, "_run_git_command", return_value=(0, "abc\n", "")), \
                mock.patch.object(VS, "_gpu_sync", return_value=("ok", sync_out)), \
                mock.patch.object(VS, "_run_gpu_exec", side_effect=lambda w, a, r, timeout=None: (calls.append(a), (0, ""))[1]):
            lines, ctx = [], {}
            run, why, _c = VS._ra_prepare({"machine": "gpu", "cmd": cmd}, Path("."), Path("."), "HEAD", lines, ctx=ctx)
            if run is not None:
                run(cmd)
        return run, why, ctx, calls

    def test_heredoc_command_gets_the_tree_prefix(self):
        run, why, ctx, calls = self._prepare(self.CMD, "P=python3; $P - <<'EOF'")
        self.assertIsNotNone(run, why)
        self.assertEqual(ctx["exec_prefix"], "cd '/b' && ")
        self.assertTrue(calls and calls[0].endswith("cd '/b' && " + self.CMD), calls)

    def test_command_starting_on_a_new_line(self):
        run, why, ctx, _calls = self._prepare("\n" + self.CMD, "")
        self.assertIsNotNone(run, why)
        self.assertEqual(ctx["exec_prefix"], "cd '/b' && ")

    def test_foreign_exec_line_still_refused(self):
        run, why, _ctx, calls = self._prepare(self.CMD, "echo other-cmd")
        self.assertIsNone(run)
        self.assertEqual(why, "exec-override")
        self.assertEqual(calls, [])


class RaBoxKey(unittest.TestCase):
    """HG-036: the environment re-read uses the ra record of the box the case runs on; a box with no record syncs the
    base tree there and records under its own box key; the primary box keeps the sync-free path (legacy records are its own)."""

    WRAP = "python .laiath/scripts/remote_test.py --box ops@{b} --workdir /w --"
    LEGACY = {"outcome": "ok", "detail": "", "machine": "gpu", "commit": "abc", "ts": "2026-01-01T00:00:00Z",
              "log": "runs/ra/x.log", "exec_prefix": "cd '/home/user/laiath-s2q.base' && "}

    def _task(self, primary=None, with_record=True):
        d = Path(tempfile.mkdtemp())
        atexit.register(shutil.rmtree, d, True)
        row = {"id": "RA-1", "class": "environment", "claim": "claim file.py:1", "why": "why text",
               "consequence": "consequence text", "check": {"machine": "gpu", "cmd": "true", "expect": "OK", "timeout_s": 30}}
        (d / "plan.md").write_text("# Plan\n\n## 5. Runtime assumptions\n\nintro\n\n```yaml\n"
                                   + json.dumps({"ra": [row]}) + "\n```\n\n## 6. Design\n\nlater\n", encoding="utf-8")
        if with_record:
            rec = dict(self.LEGACY, key=VS._ra_key(row["check"]))
            (d / "ra-results.json").write_text(json.dumps({"schema": VS.RA_SCHEMA, "results": {"RA-1": rec}}), encoding="utf-8")
        if primary:
            (d / "gpu-target.json").write_text(json.dumps({"schema": "laiath.gpu-target/v1", "env": {
                "LAIATH_GPU_EXEC": self.WRAP.format(b=primary)}}), encoding="utf-8")
        return d, row

    def _env(self, box, selector=None):
        import os
        from unittest import mock
        env = {"LAIATH_GPU_EXEC": self.WRAP.format(b=box)}
        if selector:
            env["LAIATH_GPU_SELECTOR"] = selector
        p = mock.patch.dict(os.environ, env)
        p.start()
        if not selector:
            os.environ.pop("LAIATH_GPU_SELECTOR", None)
        self.addCleanup(p.stop)

    def test_box_key_from_env(self):
        task, _row = self._task(with_record=False)
        self._env("192.0.2.10")
        import os
        self.assertEqual(VS._ra_box_key(task), "ops@192.0.2.10")
        os.environ["LAIATH_GPU_SELECTOR"] = "level_zero:1"
        self.assertEqual(VS._ra_box_key(task), "ops@192.0.2.10#level_zero:1")

    def test_prior_lookup(self):
        task, _row = self._task(primary="b1", with_record=False)
        hit = {"outcome": "ok"}
        self.assertIs(VS._ra_prior_for_box(task, "RA-1", {}, {"ops@b2": {"RA-1": hit}}, "ops@b2"), hit)
        tagged = {"outcome": "ok", "box_key": "ops@b2"}
        self.assertIs(VS._ra_prior_for_box(task, "RA-1", {"RA-1": tagged}, {}, "ops@b2"), tagged)
        self.assertIsNone(VS._ra_prior_for_box(task, "RA-1", {"RA-1": tagged}, {}, "ops@b1"))
        legacy = {"outcome": "ok"}
        self.assertIs(VS._ra_prior_for_box(task, "RA-1", {"RA-1": legacy}, {}, "ops@b1"), legacy)
        self.assertIsNone(VS._ra_prior_for_box(task, "RA-1", {"RA-1": legacy}, {}, "ops@b2"))
        bare, _r = self._task(with_record=False)  # no primary recorded: any box owns legacy records
        self.assertIs(VS._ra_prior_for_box(bare, "RA-1", {"RA-1": legacy}, {}, "ops@b2"), legacy)

    def _recheck(self, box, run_row=None):
        from unittest import mock
        task, _row = self._task(primary="b1")
        self._env(box)
        calls = []

        def fake(row, td, rr, head, sync=True, prior=None, box_key=""):
            calls.append({"sync": sync, "prior": prior, "box_key": box_key})
            return {"outcome": "ok", "detail": "", "key": VS._ra_key(row["check"]), "machine": "gpu", "log": "runs/ra/y.log",
                    "box_key": box_key}
        with (mock.patch.object(VS, "_ra_run_row", side_effect=fake),
              mock.patch.object(VS, "_run_git_command", return_value=(0, "abc\n", ""))):
            refused = VS._ra_recheck_env(task, task, ["RA-1"])
        return task, calls, refused

    def test_recheck_primary_after_other_box_keeps_legacy(self):
        from unittest import mock
        task, _row = self._task(primary="b1")
        calls = []

        def fake(row, td, rr, head, sync=True, prior=None, box_key=""):
            calls.append({"sync": sync, "prior": prior, "box_key": box_key})
            return {"outcome": "ok", "detail": "", "key": VS._ra_key(row["check"]), "machine": "gpu",
                    "log": "runs/ra/y.log", "box_key": box_key}
        for box in ("b2", "b1"):
            self._env(box)
            with (mock.patch.object(VS, "_ra_run_row", side_effect=fake),
                  mock.patch.object(VS, "_run_git_command", return_value=(0, "abc\n", ""))):
                VS._ra_recheck_env(task, task, ["RA-1"])
        self.assertTrue(calls[0]["sync"])
        self.assertFalse(calls[1]["sync"])
        self.assertEqual(calls[1]["prior"]["exec_prefix"], self.LEGACY["exec_prefix"])
        doc = json.loads((task / "ra-results.json").read_text(encoding="utf-8"))
        self.assertIn("RA-1", doc["by_box"]["ops@b1"])
        self.assertIn("RA-1", doc["by_box"]["ops@b2"])

    def test_ra_command_primary_fresh_after_other_box(self):
        import argparse
        import contextlib
        import io
        from unittest import mock
        task, row = self._task(primary="b1")
        ok = {"outcome": "ok", "detail": "", "key": VS._ra_key(row["check"]), "machine": "gpu", "log": "runs/ra/y.log"}
        # b2 has no record, so cmd_ra runs it and overwrites results[RA-1]; b1 must still read its legacy record as FRESH
        outs = {}
        for box in ("b2", "b1"):
            self._env(box)
            buf = io.StringIO()
            with (mock.patch.object(VS, "_ra_run_row", return_value=ok),
                  mock.patch.object(VS, "_run_git_command", return_value=(0, "abc\n", "")),
                  mock.patch.object(VS, "_gpu_no_ship_env"),
                  mock.patch.object(VS, "get_repo_root", return_value=task),
                  mock.patch.object(VS, "_pr_enter", return_value=(task, None)),
                  mock.patch.object(VS, "_infra_refuse_if_abort", return_value=False),
                  contextlib.redirect_stdout(buf)):
                VS.cmd_ra(argparse.Namespace(task_dir=str(task), id=None))
            outs[box] = buf.getvalue()
        self.assertNotIn("RA RA-1 FRESH", outs["b2"])
        self.assertIn("RA RA-1 FRESH", outs["b1"], outs)

    def test_recheck_other_box_syncs_and_records(self):
        task, calls, refused = self._recheck("b2")
        self.assertEqual(refused, [])
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0]["sync"])
        self.assertEqual(calls[0]["box_key"], "ops@b2")
        doc = json.loads((task / "ra-results.json").read_text(encoding="utf-8"))
        self.assertIn("RA-1", doc["by_box"]["ops@b2"])
        self.assertEqual(doc["results"]["RA-1"]["box_key"], "ops@b2")

    def test_recheck_primary_box_unchanged(self):
        _task, calls, _refused = self._recheck("b1")
        self.assertEqual(len(calls), 1)
        self.assertFalse(calls[0]["sync"])
        self.assertEqual(calls[0]["prior"]["exec_prefix"], self.LEGACY["exec_prefix"])
        self.assertEqual(calls[0]["box_key"], "ops@b1")

    def _recheck_as(self, task, box_env, outcome):
        import os
        from unittest import mock
        reread: set = set()

        def fake(row, td, rr, head, sync=True, prior=None, box_key=""):
            return {"outcome": outcome, "detail": "" if outcome == "ok" else "expect-missing",
                    "key": VS._ra_key(row["check"]), "machine": "gpu", "log": "runs/ra/z.log", "box_key": box_key}
        env = {"LAIATH_GPU_BOX": box_env} if box_env else {}
        with (mock.patch.dict(os.environ, env),
              mock.patch.object(VS, "_ra_run_row", side_effect=fake),
              mock.patch.object(VS, "_run_git_command", return_value=(0, "abc\n", ""))):
            if not box_env:
                os.environ.pop("LAIATH_GPU_BOX", None)
            refused = VS._ra_recheck_env(task, task, ["RA-1"], reread=reread)
        return refused, reread

    def test_registered_box_recheck_never_overwrites_primary_results(self):
        """V21/V22 2026-12-18: a gpu0 sweep (LAIATH_GPU_BOX=gpu0) re-read RA-1 as fail at the same minute the primary
        re-read it ok; the gpu0 record replaced the primary's top-level record and the primary gate refused its case."""
        task, _row = self._task(primary="b1")
        self._env("b1")
        refused, reread = self._recheck_as(task, None, "ok")
        self.assertEqual((refused, reread), ([], {"RA-1"}))
        self._env("b1", selector="ZE_AFFINITY_MASK=0")  # the gpu0 box: same host, own card pin
        refused, reread = self._recheck_as(task, "gpu0", "fail")
        self.assertEqual(len(refused), 1)
        self.assertEqual(reread, {"RA-1"})
        doc = json.loads((task / "ra-results.json").read_text(encoding="utf-8"))
        self.assertEqual(doc["results"]["RA-1"]["outcome"], "ok")
        self.assertEqual(doc["results"]["RA-1"]["box_key"], "ops@b1")
        gk = [k for k in doc["by_box"] if k != "ops@b1"]
        self.assertEqual(len(gk), 1, doc["by_box"])
        self.assertEqual(doc["by_box"][gk[0]]["RA-1"]["outcome"], "fail")
        import os
        from unittest import mock
        with mock.patch.dict(os.environ, {}):
            os.environ.pop("LAIATH_GPU_BOX", None)
            self.assertEqual(VS._ra_unmet(task, ["RA-1"], box=VS._my_box()), [])

    def test_ra_command_fresh_per_box(self):
        import argparse
        import contextlib
        import io
        from unittest import mock
        for box, fresh in (("b1", True), ("b2", False)):
            task, row = self._task(primary="b1")
            self._env(box)
            ok = {"outcome": "ok", "detail": "", "key": VS._ra_key(row["check"]), "machine": "gpu", "log": "runs/ra/y.log"}
            buf = io.StringIO()
            with (mock.patch.object(VS, "_ra_run_row", return_value=ok),
                  mock.patch.object(VS, "_run_git_command", return_value=(0, "abc\n", "")),
                  mock.patch.object(VS, "_gpu_no_ship_env"),
                  mock.patch.object(VS, "get_repo_root", return_value=task),
                  mock.patch.object(VS, "_pr_enter", return_value=(task, None)),
                  mock.patch.object(VS, "_infra_refuse_if_abort", return_value=False),
                  contextlib.redirect_stdout(buf)):
                VS.cmd_ra(argparse.Namespace(task_dir=str(task), id=None))
            self.assertEqual("RA RA-1 FRESH" in buf.getvalue(), fresh, (box, buf.getvalue()))


if __name__ == "__main__":
    unittest.main()
