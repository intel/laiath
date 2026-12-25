# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import base64
import contextlib
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS))
import repo_ult_stages_local as m  # noqa: E402

CSV = ("id,tier,file\nrust/laiath-core,unit,x\nrust/laiath-api,integration,x\n"
       "other/foo,unit,x\nrust/laiath-engine-base,unit,x\n")
PASS_LOG = "PER-TEST a::b PASS\nPER-TEST-SUMMARY total=3 pass=3 fail=0 skip=0 self_skip=0 verdict=PASS failing=-\n"
FAIL_LOG = ("PER-TEST-SUMMARY total=3 pass=1 fail=2 skip=0 self_skip=0 verdict=FAIL "
            "failing=laiath_core::t_a,laiath_api::t_b\n")


def ws_with_catalog(tmp, csv_text=CSV):
    ws = Path(tmp)
    (ws / "workloads").mkdir()
    (ws / "workloads" / "tests_catalog.csv").write_text(csv_text, encoding="utf-8")
    (ws / "laiath").mkdir()
    return ws


class T(unittest.TestCase):
    def test_catalog_and_targets(self):
        with tempfile.TemporaryDirectory() as d:
            ws = ws_with_catalog(d)
            self.assertEqual(m.t1_crates(ws), ["laiath-core", "laiath-engine-base"])
            td = ws / "laiath/crates/laiath-kernels/tests"
            td.mkdir(parents=True)
            for n in ("b_ult.rs", "a_test.rs", "perf_bench.rs"):
                (td / n).write_text("")
            self.assertEqual(m.kult_targets(ws), ["a_test", "b_ult"])

    def test_real_catalog_runs_diag_lint(self):
        repo = SCRIPTS.parent.parent
        self.assertIn("laiath-diag", m.t1_crates(repo),
                      "workloads/tests_catalog.csv has no rust/laiath-diag unit row: removing it "
                      "stops the env-read lint running in the final gate")

    def test_parse_summary(self):
        c, v, f = m.parse_summary(FAIL_LOG)
        self.assertEqual((c["fail"], v, f), (2, "FAIL", ["laiath_core::t_a", "laiath_api::t_b"]))
        self.assertEqual(m.parse_summary(PASS_LOG)[1:], ("PASS", []))
        self.assertEqual(m.parse_summary("nothing")[0], None)

    def _run(self, ws, log_text, rc, **kw):
        def fake_child(argv, cwd, env, log_path, log_cb):
            self.fake_argv = list(argv)
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            Path(log_path).write_text(log_text)
            return rc
        args = dict(base_env={"PATH": "x", "NoDefaultCurrentDirectoryInExePath": "1"}, pr_review=False,
                    kult_exempt="exempt:none", gpu_probe=Path("g.py"))
        args.update(kw)
        with mock.patch.object(m, "_child", fake_child), mock.patch.object(m.shutil, "which", return_value="/bin/x"):
            return m.run_stages(ws, Path(ws) / "logs", lambda line: None, **args)

    def test_t1_pass_and_fail(self):
        with tempfile.TemporaryDirectory() as d:
            ws = ws_with_catalog(d)
            r = self._run(ws, PASS_LOG, 0)
            self.assertEqual(r["stages"]["t1"]["result"], "pass")
            self.assertEqual(r["impl"], m.IMPL)
            self.assertIn("--lib", self.fake_argv)
            self.assertEqual(self.fake_argv.count("-p"), 2)
            self.assertEqual(r["stages"]["kult"]["result"], "exempt")
            r = self._run(ws, FAIL_LOG, 1)
            self.assertEqual(r["stages"]["t1"]["result"], "fail")
            self.assertEqual(r["stages"]["t1"]["failed_tests"], ["laiath_core::t_a", "laiath_api::t_b"])
            self.assertEqual(r["stages"]["t1"]["quarantined_tests"], [])

    def test_absent_and_empty(self):
        with tempfile.TemporaryDirectory() as d:
            ws = ws_with_catalog(d)
            with mock.patch.object(m.shutil, "which", return_value=None):
                r = m.run_stages(ws, Path(d) / "l", lambda line: None, base_env={}, pr_review=True,
                                 kult_exempt="", gpu_probe=Path("g.py"))
            self.assertEqual(r["stages"]["t1"]["reason"], "toolchain-absent:cargo")
        with tempfile.TemporaryDirectory() as d:
            ws = ws_with_catalog(d, "id,tier\n")
            r = self._run(ws, PASS_LOG, 0)
            self.assertEqual(r["stages"]["t1"]["reason"], "catalog-empty")

    def test_kult_gpu_and_icpx(self):
        with tempfile.TemporaryDirectory() as d:
            ws = ws_with_catalog(d)
            with mock.patch.object(m, "_gpu_present", return_value=False):
                r = self._run(ws, PASS_LOG, 0, kult_exempt="")
            self.assertEqual((r["stages"]["kult"]["reason"], r["gpu"]), ("no-gpu", "no"))
            td = ws / "laiath/crates/laiath-kernels/tests"
            td.mkdir(parents=True)
            (td / "a_ult.rs").write_text("")
            with mock.patch.object(m, "_gpu_present", return_value=True):
                r = self._run(ws, PASS_LOG, 0, kult_exempt="")
                self.assertEqual((r["stages"]["kult"]["result"], r["gpu"]), ("pass", "yes"))
                self.assertIn("a_ult", self.fake_argv)
                # GPU kernel tests must run single-threaded (shared process-global SYCL runtime).
                self.assertEqual(self.fake_argv[-2:], ["--", "--test-threads=1"])

                def which(name, path=None):
                    return None if name == "icpx" else "/bin/x"
                with mock.patch.object(m.shutil, "which", which), mock.patch.object(m, "_child", lambda *a: 0):
                    r = m.run_stages(ws, Path(d) / "l", lambda line: None, base_env={}, pr_review=False,
                                     kult_exempt="", gpu_probe=Path("g.py"))
                self.assertEqual(r["stages"]["kult"]["reason"], "toolchain-absent:icpx")

    def test_pr_review_env(self):
        seen = {}
        with tempfile.TemporaryDirectory() as d:
            ws = ws_with_catalog(d)

            def fake_child(argv, cwd, env, log_path, log_cb):
                seen["env"] = env
                Path(log_path).parent.mkdir(parents=True, exist_ok=True)
                Path(log_path).write_text(PASS_LOG)
                return 0
            for pr, present in ((False, False), (True, True)):
                with mock.patch.object(m, "_child", fake_child), mock.patch.object(m.shutil, "which", return_value="x"):
                    m.run_stages(ws, Path(d) / "l", lambda line: None,
                                 base_env={"NoDefaultCurrentDirectoryInExePath": "1"}, pr_review=pr,
                                 kult_exempt="e", gpu_probe=Path("g.py"))
                self.assertEqual("NoDefaultCurrentDirectoryInExePath" in seen["env"], present)

    def test_partial_cmds_and_note(self):
        ws = Path("W")
        c = m.partial_cmds("t1", ["laiath_core::t_a", "laiath_core::t_c", "laiath_api::t_b"], ws)
        self.assertEqual([x["crate"] for x in c], ["laiath-core", "laiath-api"])
        self.assertEqual(c[0]["argv"], ["cargo", "test", "-p", "laiath-core", "--lib", "--", "t_a", "t_c", "--exact"])
        k = m.partial_cmds("kult", ["a_ult::t"], ws)[0]
        self.assertEqual(k["argv"][:7], ["cargo", "test", "-p", "laiath-kernels", "--features", "sycl", "--test"])
        self.assertEqual(k["crate"], "a_ult")
        self.assertEqual(k["argv"][-3:], ["t", "--exact", "--test-threads=1"])
        calls = []
        m.CHILD_NOTE = lambda p, ph: calls.append((p, ph))
        try:
            m.child_note(5, "x")
        finally:
            m.CHILD_NOTE = None
        self.assertEqual(calls, [(5, "x")])

    # ---- remote kult route (WP4): fake sync hook + fake exec callable, no ssh, no bash ----
    HEAD = "a" * 40

    def _fake_exec(self, stamp_before=None, stamp_after=None, gpu="1", probe_rc=0, tools="ok", targets=("a_ult",),
                   log=PASS_LOG, job_rc=0, ship_before="", ship_after=""):
        stamp_before = self.HEAD if stamp_before is None else stamp_before
        stamp_after = self.HEAD if stamp_after is None else stamp_after
        calls = self.calls = []
        timeouts = self.timeouts = []

        def factory(wrapper, runner=None, timeout_s=None):
            def run(line):
                calls.append(line)
                timeouts.append((("KULT-STAMP" in line and "echo \"KULT-GPU" in line), timeout_s))
                if "KULT-STAMP" in line:
                    if probe_rc:
                        return probe_rc, ""
                    body = [f"KULT-STAMP {stamp_before}", f"KULT-SHIP {ship_before}".rstrip(), f"KULT-GPU {gpu}", f"KULT-TOOL icpx {tools}",
                            "KULT-TOOL cargo ok"] + [f"KULT-TARGET {t}" for t in targets]
                    return 0, "wrapper banner\n" + "\n".join(body) + "\n"
                if "@@ALIVE" in line:
                    n = len(log.encode())
                    return 0, f"@@ALIVE 0\n@@HAVE 1\n@@RESULT rc={job_rc} log=/l \n@@NEXT {n}\n@@LOG {n}\n{log}"
                if "REMOTE-JOB" in line:
                    b64 = re.search(r"printf %s (\S+) \| base64 -d > \"\$D/job.sh\"", line)
                    self.job_cmd = base64.b64decode(b64.group(1)).decode() if b64 else ""
                    return 0, "REMOTE-JOB started id=x backend=nohup dir=/d\n"
                if ".synced_commit" in line:
                    return (255, "") if stamp_after == "255" else (0, f"{stamp_after}\nSHIP-ID {ship_after}\n")
                return 0, ""
            return run
        return factory

    def _fake_sync(self, rc=0, synced=None, tree="/r/t"):
        seen = self.sync_seen = []

        def hook(cmd, commit, case_cmd, cwd, env, task_rel="", base=False):
            seen.append((cmd, commit, case_cmd))
            sha = commit if synced is None else synced
            out = f"SYNCED {sha}\nEXEC cd '{tree}' && true\n"
            return {"rc": rc, "out": out, "synced": sha, "exec": f"cd '{tree}' && true", "stamp": None}
        return hook

    def _remote(self, ws, exec_factory, hook, env_extra=None):
        base = {"PATH": "x", "LAIATH_GPU_EXEC": "ssh w", "LAIATH_GPU_SYNC": "sync.sh"}
        base.update(env_extra or {})
        which_names = self.which_names = []

        def which(name, path=None):
            which_names.append(name)
            return "/bin/x"

        def boom(*a, **k):
            raise AssertionError("local GPU probe called on the remote route")
        lines = []
        with mock.patch.object(m.remote_job, "run_from_wrapper", exec_factory), \
                mock.patch.object(m.remote_guard, "run_sync", hook), \
                mock.patch.object(m, "_gpu_present", boom), \
                mock.patch.object(m, "_git_out", return_value=self.HEAD), \
                mock.patch.object(m.shutil, "which", which):
            r = m.run_stages(ws, Path(ws) / "logs", lines.append, base_env=base, pr_review=False,
                             kult_exempt="", gpu_probe=Path("g.py"))
        self.remote_lines = lines
        return r

    def test_kult_remote_route_pass(self):
        with tempfile.TemporaryDirectory() as d:
            ws = ws_with_catalog(d, "id,tier\n")
            r = self._remote(ws, self._fake_exec(), self._fake_sync())
            k = r["stages"]["kult"]
            self.assertEqual((k["result"], r["gpu"], k["exit"]), ("pass", "yes", 0))
            self.assertNotIn("icpx", self.which_names)
            self.assertEqual(self.sync_seen, [("sync.sh", self.HEAD, "true")])
            log = Path(k["log"]).read_text()
            self.assertIn(f"SYNCED {self.HEAD}", log)
            self.assertIn("KULT-GPU 1", log)
            self.assertIn("KULT-TARGET a_ult", log)
            self.assertIn("KULT-GPU 1", self.remote_lines)
            self.assertIn("--test a_ult", self.job_cmd)
            self.assertIn("per_test_run.py run --kind cargo -- cargo test --no-fail-fast", self.job_cmd)
            self.assertTrue(self.job_cmd.rstrip().endswith("-- --test-threads=1"))
            # fail verdict keeps the failing tests; no summary names the job exit
            r = self._remote(ws, self._fake_exec(log=FAIL_LOG, job_rc=101), self._fake_sync())
            self.assertEqual((r["stages"]["kult"]["result"], r["stages"]["kult"]["exit"]), ("fail", 101))
            self.assertEqual(r["stages"]["kult"]["failed_tests"], ["laiath_core::t_a", "laiath_api::t_b"])
            r = self._remote(ws, self._fake_exec(log="no summary here\n", job_rc=7), self._fake_sync())
            self.assertEqual(r["stages"]["kult"]["reason"], "no-summary:job-exit:7")

    def test_kult_remote_route_reship(self):
        def reason(exec_factory):
            with tempfile.TemporaryDirectory() as d:
                k = self._remote(ws_with_catalog(d, "id,tier\n"), exec_factory, self._fake_sync())["stages"]["kult"]
            return k["result"], k["reason"]
        # the id changes during the job while the stamp stays HEAD -> stamp-changed
        self.assertEqual(reason(self._fake_exec(ship_before="a", ship_after="b")), ("infra-interrupted", "stamp-changed"))
        self.assertEqual(reason(self._fake_exec(ship_before="a", ship_after="a"))[0], "pass")
        # no ship file before and none after -> pass; an id that appears after the run is a re-ship
        self.assertEqual(reason(self._fake_exec(ship_before="", ship_after=""))[0], "pass")
        self.assertEqual(reason(self._fake_exec(ship_before="", ship_after="b")), ("infra-interrupted", "stamp-changed"))
        # RT-48: KULT-STAMP is echoed before KULT-SHIP
        cmd = m._probe_cmd("/r/t", {})
        self.assertLess(cmd.index("KULT-STAMP"), cmd.index("KULT-SHIP"))
        # the step-5 stamp read uses the normal T_call run, not the probe's long-timeout one
        with tempfile.TemporaryDirectory() as d:
            factory = self._fake_exec()
            self._remote(ws_with_catalog(d, "id,tier\n"), factory, self._fake_sync(),
                         {"LAIATH_KULT_PROBE_TIMEOUT_S": "77"})
        probe_t = [t for is_probe, t in self.timeouts if is_probe]
        stamp_t = [t for is_probe, t in self.timeouts if not is_probe]
        self.assertTrue(probe_t and all(t == 77.0 for t in probe_t))
        self.assertTrue(stamp_t and all(t != 77.0 for t in stamp_t))

    def test_kult_remote_route_stamp_and_255(self):
        def reason(exec_factory, hook, extra=None):
            with tempfile.TemporaryDirectory() as d:
                k = self._remote(ws_with_catalog(d, "id,tier\n"), exec_factory, hook, extra)["stages"]["kult"]
            return k["result"], k["reason"]
        ok_sync = self._fake_sync()
        self.assertEqual(reason(self._fake_exec(), ok_sync, {"LAIATH_GPU_SYNC": ""}), ("not-run", "remote-no-sync"))
        self.assertEqual(reason(self._fake_exec(), self._fake_sync(rc=255)), ("infra-interrupted", "sync-255"))
        self.assertEqual(reason(self._fake_exec(), self._fake_sync(rc=1)), ("not-run", "remote-sync-failed"))
        self.assertEqual(reason(self._fake_exec(probe_rc=255), ok_sync), ("infra-interrupted", "probe-255"))
        self.assertEqual(reason(self._fake_exec(stamp_before="STAMP-MISSING"), ok_sync), ("not-run", "remote-no-stamp"))
        self.assertEqual(reason(self._fake_exec(stamp_before="b" * 40), ok_sync), ("not-run", "remote-stale"))
        self.assertEqual(reason(self._fake_exec(gpu="0"), ok_sync), ("not-run", "no-gpu"))
        self.assertEqual(reason(self._fake_exec(tools="absent"), ok_sync), ("not-run", "toolchain-absent:icpx"))
        self.assertEqual(reason(self._fake_exec(targets=()), ok_sync), ("not-run", "catalog-empty"))
        self.assertEqual(reason(self._fake_exec(stamp_after="b" * 40), ok_sync), ("infra-interrupted", "stamp-changed"))
        self.assertEqual(reason(self._fake_exec(stamp_after="255"), ok_sync), ("infra-interrupted", "stamp-changed"))

    def test_derived_sync_table(self):
        rt = "python tools/remote_test.py"
        self.assertEqual(m._derived_sync(f"{rt} --workdir /w --"), f"{rt} --workdir /w --sync")
        self.assertEqual(m._derived_sync(f"{rt} --workdir /w --container c --"), "")
        self.assertEqual(m._derived_sync(f"{rt} --workdir /w"), "")
        self.assertEqual(m._derived_sync(f"{rt} --workdir /w --sync"), "")
        self.assertEqual(m._derived_sync("ssh w --workdir /w --"), "")
        self.assertEqual(m._derived_sync(f"{rt} --workdir=/w --"), "")  # RT-146
        self.assertEqual(m._derived_sync(None), "")
        self.assertEqual(m._derived_sync(""), "")

    def test_kult_remote_derived_sync(self):
        exec_line = "python tools/remote_test.py --workdir /w --"
        with tempfile.TemporaryDirectory() as d:
            hook = self._fake_sync()
            self._remote(ws_with_catalog(d, "id,tier\n"), self._fake_exec(), hook,
                         {"LAIATH_GPU_EXEC": exec_line, "LAIATH_GPU_SYNC": ""})
            self.assertEqual(self.sync_seen[0][0], "python tools/remote_test.py --workdir /w --sync")  # C1 drops `--`
            self.assertEqual(sum(1 for ln in self.remote_lines if ln.startswith("KULT-SYNC derived ")), 1)
        with tempfile.TemporaryDirectory() as d:  # LAIATH_GPU_SYNC set always wins
            hook = self._fake_sync()
            self._remote(ws_with_catalog(d, "id,tier\n"), self._fake_exec(), hook,
                         {"LAIATH_GPU_EXEC": exec_line, "LAIATH_GPU_SYNC": "sync.sh"})
            self.assertEqual(self.sync_seen[0][0], "sync.sh")
            self.assertFalse(any(ln.startswith("KULT-SYNC derived") for ln in self.remote_lines))

    def test_kult_remote_probe_uses_local_env(self):
        with tempfile.TemporaryDirectory() as d:
            ws = ws_with_catalog(d, "id,tier\n")
            self._remote(ws, self._fake_exec(), self._fake_sync(),
                         {"LAIATH_GPU_PROBE": "mysl --list", "LAIATH_GPU_EXPECT": "a b;c"})
        probe = next(c for c in self.calls if "KULT-GPU" in c)
        # the probe line is `bash -lc <quoted script>`: check the script the box's bash receives, not the outer text
        argv = shlex.split(probe)
        self.assertEqual(argv[:2], ["bash", "-lc"])
        self.assertIn("$(mysl --list 2>/dev/null | grep -c -E 'a b;c')", argv[2])
        self.assertNotIn("LAIATH_GPU_PROBE", probe)
        with tempfile.TemporaryDirectory() as d:
            self._remote(ws_with_catalog(d, "id,tier\n"), self._fake_exec(), self._fake_sync())
        probe = next(c for c in self.calls if "KULT-GPU" in c)
        self.assertIn("sycl-ls 2>/dev/null | grep -c -E level_zero:gpu", probe)

    @unittest.skipIf(shutil.which("bash") is None, "needs bash")
    def test_kult_remote_probe_expect_reaches_grep_intact(self):
        """Real bash behind a fake ssh (joins its args, runs `bash -c`): LAIATH_GPU_EXPECT with a space, `;`, a quote
        and a backtick command reaches grep as one pattern and none of it runs. Negative control: unquoted, it runs."""
        with tempfile.TemporaryDirectory() as d:
            dp = Path(d).as_posix()
            (Path(d) / "tree").mkdir()
            (Path(d) / "tree" / ".synced_commit").write_text(self.HEAD + "\n")
            # literal as an ERE (no `$`/`(`), executable as shell text when unquoted
            expect = "a b;c x; touch '%s/PWNED'; echo `touch %s/PWNED2`" % (dp, dp)
            (Path(d) / "mysl").write_text("#!/bin/bash\nprintf '%s\\n' " + shlex.quote("hit " + expect)
                                          + " 'other line'\n")
            (Path(d) / "fakessh").write_text('#!/bin/bash\nshift\nexec bash -c "$*"\n')
            env = {"LAIATH_GPU_PROBE": "bash %s/mysl --list" % shlex.quote(dp), "LAIATH_GPU_EXPECT": expect}
            run = m.remote_job.run_from_wrapper("bash %s/fakessh w" % shlex.quote(dp), timeout_s=60)

            def gpu_line(probe):
                rc, out = run(probe)
                return rc, [ln.strip() for ln in out.splitlines() if ln.strip().startswith("KULT-GPU")]
            rc, got = gpu_line(m._probe_cmd(dp + "/tree", env))
            self.assertEqual((rc, got), (0, ["KULT-GPU 1"]))
            self.assertFalse((Path(d) / "PWNED").exists() or (Path(d) / "PWNED2").exists())
            orig = m.shlex.quote
            with mock.patch.object(m.shlex, "quote", lambda s: s if s == expect else orig(s)):
                gpu_line(m._probe_cmd(dp + "/tree", env))
            self.assertTrue((Path(d) / "PWNED").exists() or (Path(d) / "PWNED2").exists(),
                            "negative control: an unquoted expect value must run on the box")

    def test_kult_remote_probe_timeout(self):
        bad = [({"LAIATH_KULT_PROBE_TIMEOUT_S": v}, 180) for v in ("0", "-5", "nan", "inf")]
        for extra, want in (({}, 180), ({"LAIATH_KULT_PROBE_TIMEOUT_S": "77"}, 77), *bad):
            with tempfile.TemporaryDirectory() as d:
                self._remote(ws_with_catalog(d, "id,tier\n"), self._fake_exec(), self._fake_sync(), extra)
            probe = [t for is_probe, t in self.timeouts if is_probe]
            other = [t for is_probe, t in self.timeouts if not is_probe]
            self.assertEqual(probe, [want])
            self.assertTrue(other and all(t is None for t in other))

    def test_kult_remote_refuses_container_exec(self):
        def boom(*a, **k):
            raise AssertionError("sync/exec called")
        with tempfile.TemporaryDirectory() as d:
            ws = ws_with_catalog(d, "id,tier\n")
            r = self._remote(ws, boom, boom, {"LAIATH_GPU_EXEC": "python tools/remote_test.py --container --exec"})
        k = r["stages"]["kult"]
        self.assertEqual((k["result"], k["reason"], r["gpu"]), ("not-run", "remote-container-exec", "no"))
        with tempfile.TemporaryDirectory() as d:
            ws = ws_with_catalog(d, "id,tier\n")
            r = self._remote(ws, boom, boom, {"LAIATH_GPU_EXEC": "ssh box",
                                              "LAIATH_GPU_SYNC": "python .laiath/scripts/remote_test.py --container c --sync"})
        k = r["stages"]["kult"]
        self.assertEqual((k["result"], k["reason"], r["gpu"]), ("not-run", "remote-container-exec", "no"))

    CEX = "python .laiath/scripts/remote_test.py --box root@192.0.2.14 --container laiath-dflash2-c1 --"
    CSY = "python .laiath/scripts/remote_test.py --box root@192.0.2.14 --container laiath-dflash2-c1 --sync"

    def _recording(self, **kw):
        fx = self._fake_exec(**kw)
        wrappers = []

        def factory(wrapper, runner=None, timeout_s=None):
            wrappers.append(wrapper)
            return fx(wrapper, runner, timeout_s)
        return factory, wrappers

    def _kult(self, factory, hook, env):
        with tempfile.TemporaryDirectory() as d:
            r = self._remote(ws_with_catalog(d, "id,tier\n"), factory, hook, env)
        k = r["stages"]["kult"]
        return k["result"], k["reason"], r["gpu"]

    def test_kult_remote_container_exec_no_ship(self):
        for sync in ("bash .laiath/tmp/ra_sync.sh", self.CSY):
            factory, wrappers = self._recording()
            res = self._kult(factory, self._fake_sync(), {"LAIATH_GPU_EXEC": self.CEX, "LAIATH_GPU_SYNC": sync})
            self.assertEqual(res[0], "pass", sync)
            self.assertTrue(wrappers and all(w == "LAIATH_GPU_NO_SHIP=1 " + self.CEX for w in wrappers), wrappers)
            self.assertEqual(self.sync_seen, [(sync, self.HEAD, "true")])

    def test_kult_remote_container_shape_refused(self):
        def boom(*a, **k):
            raise AssertionError("sync/exec called")
        base = "python .laiath/scripts/remote_test.py"
        other = base + " --box root@192.0.2.14 --container laiath-ci-port --sync"
        rows = [
            (base + " --container c --", self.CSY),
            (base + " --box b --container c --sync --", self.CSY),
            (base + " --box b --container c", self.CSY),
            (base + " --box b --container --", self.CSY),
            ("ssh box", self.CSY),
            (self.CEX, other),
        ]
        for ex, sy in rows:
            self.assertEqual(self._kult(boom, boom, {"LAIATH_GPU_EXEC": ex, "LAIATH_GPU_SYNC": sy}),
                             ("not-run", "remote-container-exec", "no"), (ex, sy))
        # a valid container EXEC with SYNC unset derives nothing
        self.assertEqual(self._kult(boom, boom, {"LAIATH_GPU_EXEC": self.CEX, "LAIATH_GPU_SYNC": ""}),
                         ("not-run", "remote-no-sync", "no"))

    def test_kult_remote_container_stamp_changed_kept(self):
        env = {"LAIATH_GPU_EXEC": self.CEX, "LAIATH_GPU_SYNC": "bash .laiath/tmp/ra_sync.sh"}
        res = self._kult(self._fake_exec(stamp_after="b" * 40), self._fake_sync(), env)
        self.assertEqual(res[:2], ("infra-interrupted", "stamp-changed"))
        res = self._kult(self._fake_exec(stamp_before="STAMP-MISSING"), self._fake_sync(), env)
        self.assertEqual(res[:2], ("not-run", "remote-no-stamp"))

    def test_kult_non_container_bytes_pinned(self):
        # pre-change pins, base commit a16f336d4 (probe = m._probe_cmd("/r/t", {}); job = decoded job.sh command);
        # the probe / job bytes equal origin/main 39c9fc17b too, whose kult route prefixes LAIATH_GPU_NO_SHIP=1 on
        # every wrapper after the sync (45541c39d), so the bare wrapper reads "LAIATH_GPU_NO_SHIP=1 ssh w".
        probe_sha = "05119692bebfb36bbe13221a43db288fc63580f1b6b53d7fce48cf2f2dfb4e69"
        job_sha = "3d4430a42b02bb90cfcfe0562d6010e3cdaf09aca1cdbd50a40d80cd0c8708f6"
        factory, wrappers = self._recording()
        self._kult(factory, self._fake_sync(), {})
        self.assertTrue(wrappers and all(w == "LAIATH_GPU_NO_SHIP=1 ssh w" for w in wrappers), wrappers)
        self.assertEqual(hashlib.sha256(self.job_cmd.encode()).hexdigest(), job_sha)
        self.assertEqual(hashlib.sha256(m._probe_cmd("/r/t", {}).encode()).hexdigest(), probe_sha)
        wd = "python .laiath/scripts/remote_test.py --box u@h --workdir /home/u/w --"
        factory, wrappers = self._recording()
        self._kult(factory, self._fake_sync(), {"LAIATH_GPU_EXEC": wd, "LAIATH_GPU_SYNC": ""})
        self.assertTrue(wrappers and all(w == "LAIATH_GPU_NO_SHIP=1 " + wd for w in wrappers), wrappers)

    def test_kult_device_selector(self):
        sel = "export ONEAPI_DEVICE_SELECTOR=level_zero:0"
        env = {"LAIATH_KULT_DEVICE_SELECTOR": "level_zero:0"}
        probe = m._probe_cmd("/r/t", env)
        self.assertIn(sel, probe)
        self.assertLess(probe.index("ONEAPI_DEVICE_SELECTOR"), probe.index("sycl-ls"))
        self._kult(self._fake_exec(), self._fake_sync(), env)
        self.assertIn(sel + "; python3 ../.laiath/scripts/per_test_run.py", self.job_cmd)
        for blank in ({}, {"LAIATH_KULT_DEVICE_SELECTOR": "  "}):
            self.assertNotIn("ONEAPI_DEVICE_SELECTOR", m._probe_cmd("/r/t", blank))
            self._kult(self._fake_exec(), self._fake_sync(), blank)
            self.assertNotIn("ONEAPI_DEVICE_SELECTOR", self.job_cmd)

    def test_kult_remote_start_failed(self):
        def bad_start(*a, **k):
            raise RuntimeError("remote_job start failed rc=1")
        with tempfile.TemporaryDirectory() as d:
            ws = ws_with_catalog(d, "id,tier\n")
            with mock.patch.object(m.remote_job, "start", bad_start):
                r = self._remote(ws, self._fake_exec(), self._fake_sync())
        k = r["stages"]["kult"]
        self.assertEqual((k["result"], k["reason"], r["gpu"]), ("infra-interrupted", "start-failed", "yes"))

    def test_kult_remote_workdir_exec_derives_sync(self):
        # HG-025/HG-026: a `remote_test.py --workdir` LAIATH_GPU_EXEC with no LAIATH_GPU_SYNC syncs HEAD through the
        # same line with --sync; the exec calls then carry LAIATH_GPU_NO_SHIP=1; LAIATH_SYNC_TREE is not passed on
        wd = "python .laiath/scripts/remote_test.py --box u@h --workdir /home/u/w --"
        fx = self._fake_exec()
        wrappers, envs = [], []

        def factory(wrapper, runner=None, timeout_s=None):
            wrappers.append(wrapper)
            return fx(wrapper, runner, timeout_s)
        hook = self._fake_sync()

        def sync(cmd, commit, case_cmd, cwd, env, task_rel="", base=False):
            envs.append(dict(env))
            return hook(cmd, commit, case_cmd, cwd, env, task_rel, base)
        with tempfile.TemporaryDirectory() as d:
            r = self._remote(ws_with_catalog(d, "id,tier\n"), factory, sync,
                             {"LAIATH_GPU_EXEC": wd, "LAIATH_GPU_SYNC": "", "LAIATH_SYNC_TREE": "base"})
        self.assertEqual(r["stages"]["kult"]["result"], "pass")
        self.assertEqual(self.sync_seen, [(wd[:-2] + "--sync", self.HEAD, "true")])
        self.assertNotIn("LAIATH_SYNC_TREE", envs[0])
        self.assertTrue(wrappers and all(w == "LAIATH_GPU_NO_SHIP=1 " + wd for w in wrappers))
        # an explicit LAIATH_GPU_SYNC (the per-task gpu-target.json shape) also keeps every exec call from re-shipping:
        # a re-ship of the dirty working tree removed the stamp mid-run (s2q repo-ult 2026-12-13: kult stamp-changed)
        wrappers.clear()
        sync_line = wd[:-2] + "--sync"
        with tempfile.TemporaryDirectory() as d:
            r = self._remote(ws_with_catalog(d, "id,tier\n"), factory, sync,
                             {"LAIATH_GPU_EXEC": wd, "LAIATH_GPU_SYNC": sync_line})
        self.assertEqual(r["stages"]["kult"]["result"], "pass")
        self.assertFalse(any(ln.startswith("KULT-SYNC derived") for ln in self.remote_lines))
        self.assertTrue(wrappers and all(w == "LAIATH_GPU_NO_SHIP=1 " + wd for w in wrappers))
        # any other wrapper derives nothing (remote-no-sync stays); a --container line is refused before the sync
        self.assertEqual(m._workdir_sync_cmd("ssh box run"), "")
        self.assertEqual(m._workdir_sync_cmd("python remote_test.py --container c --"), "")

    def test_kult_local_route_unchanged(self):
        def boom(*a, **k):
            raise AssertionError("remote route used")
        for extra in ({}, {"LAIATH_GPU_EXEC": "local"}, {"LAIATH_GPU_EXEC": "  "}):
            with tempfile.TemporaryDirectory() as d:
                ws = ws_with_catalog(d, "id,tier\n")
                with mock.patch.object(m.remote_guard, "run_sync", boom), \
                        mock.patch.object(m.remote_job, "run_from_wrapper", boom), \
                        mock.patch.object(m, "_gpu_present", return_value=False), \
                        mock.patch.object(m.shutil, "which", return_value="/bin/x"):
                    r = m.run_stages(ws, Path(d) / "l", lambda line: None, base_env=dict(extra), pr_review=False,
                                     kult_exempt="", gpu_probe=Path("g.py"))
                self.assertEqual((r["stages"]["kult"]["reason"], r["gpu"]), ("no-gpu", "no"))
        with mock.patch.dict(m.os.environ, {"LAIATH_GPU_EXEC": "local"}):
            k = m.partial_cmds("kult", ["a_ult::t"], Path("W"))[0]
        self.assertEqual(k["argv"][0], "cargo")

    def test_kult_partial_cmds_remote_route(self):
        with mock.patch.dict(m.os.environ, {"LAIATH_GPU_EXEC": "ssh w"}):
            c = m.partial_cmds("kult", ["a_ult::t1", "a_ult::t2", "b_test::u"], Path("W"))
            self.assertEqual(m.partial_cmds("t1", ["laiath_core::t_a"], Path("W"))[0]["argv"][0], "cargo")
        self.assertEqual([x["crate"] for x in c], ["a_ult", "b_test"])
        self.assertEqual(c[0]["argv"], [sys.executable, ".laiath/scripts/repo_ult_stages_local.py", "kult-remote",
                                        "--test", "a_ult", "--", "t1", "t2", "--exact", "--test-threads=1"])
        self.assertEqual(c[0]["cwd"], str(Path("W")))
        # round 2 (RT-29): the CLI proves the working tree, not HEAD
        with tempfile.TemporaryDirectory() as d:
            repo = Path(d)
            genv = dict(m.os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@x", GIT_COMMITTER_NAME="t",
                        GIT_COMMITTER_EMAIL="t@x")

            def git(*a):
                return subprocess.run(["git", "-C", d, *a], env=genv, capture_output=True, text=True,
                                      check=True).stdout.strip()
            git("init", "-q")
            src = repo / "laiath/crates/laiath-kernels/src/k.rs"
            src.parent.mkdir(parents=True)
            src.write_text("fn a() {}\n")
            git("add", "-A")
            git("commit", "-q", "-m", "base")
            head = git("rev-parse", "HEAD")

            def cli(expect_source):
                hook, buf = self._fake_sync(), io.StringIO()
                env = {"LAIATH_GPU_EXEC": "ssh w", "LAIATH_GPU_SYNC": "sync.sh"}
                with mock.patch.dict(m.os.environ, env), mock.patch.object(m, "SCRIPTS", repo / ".laiath/scripts"), \
                        mock.patch.object(m.remote_job, "run_from_wrapper", self._fake_exec(stamp_before=self._want,
                                                                                            stamp_after=self._want)), \
                        mock.patch.object(m.remote_guard, "run_sync", hook), contextlib.redirect_stdout(buf):
                    rc = m.kult_remote_main(["--test", "a_ult", "--", "t1", "--exact", "--test-threads=1"])
                return rc, buf.getvalue()
            # clean tree -> HEAD
            self._want = head
            rc, text = cli("head")
            self.assertEqual(rc, 0)
            self.assertTrue(text.startswith(f"KULT-REMOTE commit={head} source=head"), text)
            self.assertEqual(self.sync_seen[0][1], head)
            # uncommitted edit -> deterministic snapshot commit, not HEAD
            src.write_text("fn a() { /* edited */ }\n")
            import validation_status as vs
            tree = vs._snapshot_one(repo, list(m.remote_test.CONTAINER_ROOTS))
            self._want = vs._snapshot_commit(repo, tree)
            self.assertNotEqual(self._want, head)
            rc, text = cli("working-tree")
            self.assertEqual(rc, 0)
            self.assertTrue(text.startswith(f"KULT-REMOTE commit={self._want} source=working-tree"), text)
            commit = self.sync_seen[0][1]
            self.assertNotEqual(commit, head)
            self.assertEqual(commit, self._want)
            self.assertEqual(git("show", f"{commit}:laiath/crates/laiath-kernels/src/k.rs"),
                             "fn a() { /* edited */ }")
            self.assertIn(f"kult-{commit[:12]}-a_ult", "".join(self.calls))


class KultSetvarsTests(unittest.TestCase):
    """12-11 t238: a box whose oneAPI is not at /opt/intel/oneapi gets its setup script from LAIATH_KULT_SETVARS
    (probe reported `KULT-TOOL icpx absent`); unset keeps the standard setvars.sh."""

    def test_default_sources_standard_setvars(self):
        self.assertIn(m.remote_test.SETVARS, m._probe_cmd("/r/t", {}))
        self.assertEqual(m._setvars_src({}), m._SETVARS_SRC)

    def test_override_is_sourced_in_probe_and_job_prefix(self):
        env = {"LAIATH_KULT_SETVARS": "/mnt/box setup/env.sh"}
        src = m._setvars_src(env)
        self.assertEqual(src, "[ -f '/mnt/box setup/env.sh' ] && . '/mnt/box setup/env.sh' >/dev/null 2>&1; ")
        script = shlex.split(m._probe_cmd("/r/t", env))[-1]
        self.assertTrue(script.startswith(src))
        self.assertNotIn(m.remote_test.SETVARS, script)

    @unittest.skipUnless(os.name == "nt" and shutil.which("cygpath"), "MSYS path conversion exists on Windows only")
    def test_msys_converted_value_is_sourced_as_box_path(self):
        # 12-11 t242: `export LAIATH_KULT_SETVARS=/mnt/x/env.sh` in Git Bash reaches python.exe as
        # `<git root>/mnt/x/env.sh`; the box got that path, `[ -f ]` failed and the probe said `icpx absent`.
        root = subprocess.run(["cygpath", "-m", "/"], capture_output=True, text=True).stdout.strip().rstrip("/")
        src = m._setvars_src({"LAIATH_KULT_SETVARS": root + "/mnt/x/env.sh"})
        self.assertEqual(src, "[ -f /mnt/x/env.sh ] && . /mnt/x/env.sh >/dev/null 2>&1; ")


def _kult_start_script(n_targets=152):
    """The detached-job start script the full kult stage hands remote_job.start (152 targets as on 2026-12-12)."""
    args = ["-p", "laiath-kernels", "--features", "sycl"]
    for i in range(n_targets):
        args += ["--test", "k%03d_some_kernel_name_ult" % i]
    args += ["--", "--test-threads=1"]
    cmd = (m._SETVARS_SRC + "python3 ../.laiath/scripts/per_test_run.py run --kind cargo -- "
           "cargo test --no-fail-fast " + shlex.join(args))
    return m.remote_job.start_script("kult-d6b9464df240", cmd, "/work/laiath", "auto", True)


class LongRemoteLine(unittest.TestCase):
    """t119: the kult start line (~11.5 KB) was cut at ~8186 chars by the msys ssh.exe argv on Windows
    (`bash: -c: line 64: unexpected EOF`); a long line now travels on the wrapper's stdin."""

    def _calls(self, platform, line):
        seen = []

        def fake(argv, timeout, stdin_text=None):
            seen.append((list(argv), stdin_text))
            return 0, "ok", ""
        with mock.patch.object(m.remote_job, "_bounded_call", fake), \
                mock.patch.object(m.remote_job.sys, "platform", platform):
            m.remote_job.run_from_wrapper("W --")(line)
        return seen

    def test_kult_start_line_goes_on_stdin_on_windows(self):
        script = _kult_start_script()
        self.assertGreater(len(script), 8186)
        (argv, stdin_text), = self._calls("win32", script)
        self.assertEqual(stdin_text, script)
        self.assertEqual(argv, ["bash", "-c", "W -- " + shlex.quote(m.remote_job.STDIN_RUN)])
        self.assertLess(len(argv[2]), 100)

    def test_short_line_and_non_windows_unchanged(self):
        short = "echo hi"
        want = ["bash", "-c", "W -- " + shlex.quote(shlex.join(["bash", "-c", short]))]
        self.assertEqual(self._calls("win32", short), [(want, None)])
        script = _kult_start_script()
        want = ["bash", "-c", "W -- " + shlex.quote(shlex.join(["bash", "-c", script]))]
        self.assertEqual(self._calls("linux", script), [(want, None)])

    @unittest.skipUnless(shutil.which("bash"), "bash absent")
    def test_long_quoted_line_runs_whole_through_a_wrapper(self):
        # the start script's `''` (line 64) after > 8 KB of text: runs whole through a real bash wrapper
        line = "# " + "x " * 6000 + "\ncase \"\" in ''|*[!0-9]*) echo QUOTE-OK ;; esac\necho END-$((1+1))\n"
        rc, out = m.remote_job.run_from_wrapper("bash -c")(line)
        self.assertEqual(rc, 0, out)
        self.assertEqual(out.split(), ["QUOTE-OK", "END-2"])

    def test_start_script_parses(self):
        if not shutil.which("bash"):
            self.skipTest("bash absent")
        p = subprocess.run(["bash", "-n"], input=_kult_start_script(), capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)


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


def _norm_ws(x, ws):
    """Replace the temp dir prefix by <ws> in every string of a JSON-like value."""
    prefixes = sorted({str(ws), Path(ws).as_posix()}, key=len, reverse=True)
    if isinstance(x, dict):
        return {k: _norm_ws(v, ws) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_norm_ws(v, ws) for v in x]
    if isinstance(x, str):
        for p in prefixes:
            x = x.replace(p, "<ws>")
        if "<ws>" in x:
            x = x.replace("\\", "/")
        return x
    return x


class KultGoldenTests(unittest.TestCase):
    """G1: golden pins of today's single-box remote kult route (behaviour-neutrality oracle)."""
    HEAD = T.HEAD
    _fake_exec = T._fake_exec
    _fake_sync = T._fake_sync
    _remote = T._remote

    def _pin(self, name, ws, r, k_log_stage, lines):
        log = Path(k_log_stage["log"]).read_bytes().decode("utf-8").replace("\r\n", "\n")
        actual = {
            "result": _norm_ws(r, ws),
            "kult_log": _norm_ws(log, ws),
            "log_cb": _norm_ws(lines, ws),
            "calls": _norm_ws(self.calls, ws),
            "timeouts": self.timeouts,
            "sync_seen": self.sync_seen,
            "job_cmd": getattr(self, "job_cmd", None),
        }
        _golden(self, name, actual)

    def _transcript(self, name, exec_kw=None):
        self.job_cmd = None
        with tempfile.TemporaryDirectory() as d:
            ws = ws_with_catalog(d, "id,tier\n")
            with mock.patch.object(m.time, "time", return_value=1000.0):
                r = self._remote(ws, self._fake_exec(**(exec_kw or {})), self._fake_sync())
            self._pin(name, ws, r, r["stages"]["kult"], self.remote_lines)

    def test_g1_pass(self):
        self._transcript("g1_pass")

    def test_g1_fail(self):
        self._transcript("g1_fail", dict(log=FAIL_LOG, job_rc=101))

    def test_g1_no_summary(self):
        self._transcript("g1_no_summary", dict(log="no summary here\n", job_rc=3))

    def test_g1_stamp_changed(self):
        self._transcript("g1_stamp_changed", dict(ship_before="s1", ship_after="s2"))

    def test_g1_probe_255(self):
        self._transcript("g1_probe_255", dict(probe_rc=255))

    def test_g1_cli_args(self):
        self.job_cmd = None
        env = {"PATH": "x", "LAIATH_GPU_EXEC": "ssh w", "LAIATH_GPU_SYNC": "sync.sh"}
        args = ["-p", "laiath-kernels", "--features", "sycl", "--test", "a_ult", "--", "t1", "--exact", "--test-threads=1"]
        lines = []

        def boom(*a, **k):
            raise AssertionError("local GPU probe called on the remote route")
        with tempfile.TemporaryDirectory() as d:
            ws = ws_with_catalog(d, "id,tier\n")
            with mock.patch.object(m.remote_job, "run_from_wrapper", self._fake_exec()), \
                    mock.patch.object(m.remote_guard, "run_sync", self._fake_sync()), \
                    mock.patch.object(m, "_gpu_present", boom), \
                    mock.patch.object(m, "_git_out", return_value=self.HEAD), \
                    mock.patch.object(m.shutil, "which", return_value="/bin/x"), \
                    mock.patch.object(m.time, "time", return_value=1000.0):
                stage, gpu = m._kult_remote(ws, ws / "logs", lines.append, env, self.HEAD, "kult-aaaaaaaaaaaa-a_ult", args)
            self._pin("g1_cli_args", ws, {"kult": stage, "gpu": gpu}, stage, lines)


class KultMultiTests(unittest.TestCase):
    """F1-F6: two fake boxes (`ssh w`, `ssh v`) through run_stages(kult_boxes=...); no ssh, no bash."""
    HEAD = T.HEAD
    SPEC = {"boxes": [{"name": "w", "env": {"LAIATH_GPU_EXEC": "ssh w", "LAIATH_GPU_SYNC": "sync.sh"}},
                      {"name": "v", "env": {"LAIATH_GPU_EXEC": "ssh v", "LAIATH_GPU_SYNC": "sync.sh"}}],
            "costs": {"a_ult": 10.0, "b_ult": 5.0}}
    TARGETS = ("a_ult", "b_ult")

    def _go(self, w_kw=None, v_kw=None, spec=None, raise_on=None):
        import threading
        import types
        import time as _time
        ns = {"w": types.SimpleNamespace(HEAD=self.HEAD), "v": types.SimpleNamespace(HEAD=self.HEAD)}
        kws = {"w": {"targets": self.TARGETS, **(w_kw or {})}, "v": {"targets": self.TARGETS, **(v_kw or {})}}
        facs = {k: T._fake_exec(ns[k], **kws[k]) for k in ns}
        hooks = {k: T._fake_sync(ns[k]) for k in ns}
        cnt = {"now": 0, "max": 0, "calls": 0}
        lk = threading.Lock()

        def pick(line):
            return "w" if "ssh w" in line else "v"

        def factory(wrapper, runner=None, timeout_s=None):
            if raise_on and pick(wrapper) == raise_on:
                raise RuntimeError("boom")
            return facs[pick(wrapper)](wrapper, runner, timeout_s)

        def hook(cmd, commit, case_cmd, cwd, env, task_rel="", base=False):
            with lk:
                cnt["now"] += 1
                cnt["calls"] += 1
                cnt["max"] = max(cnt["max"], cnt["now"])
            _time.sleep(0.05)
            try:
                return hooks[pick(env["LAIATH_GPU_EXEC"])](cmd, commit, case_cmd, cwd, env, task_rel, base)
            finally:
                with lk:
                    cnt["now"] -= 1
        self.cnt, self.ns = cnt, ns
        lines = []
        base = {"PATH": "x", "LAIATH_GPU_EXEC": "ssh primary", "LAIATH_GPU_SYNC": "primary.sh"}
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(m.remote_job, "run_from_wrapper", factory), \
                mock.patch.object(m.remote_guard, "run_sync", hook), \
                mock.patch.object(m, "_gpu_present", side_effect=AssertionError("local probe")), \
                mock.patch.object(m, "_git_out", return_value=self.HEAD), \
                mock.patch.object(m.shutil, "which", return_value="/bin/x"):
            ws = ws_with_catalog(d, "id,tier\n")
            r = m.run_stages(ws, ws / "logs", lines.append, base_env=base, pr_review=False, kult_exempt="",
                             gpu_probe=Path("g.py"), kult_boxes=spec or self.SPEC)
            self.log = (ws / "logs" / "kult.log").read_text(encoding="utf-8")
        self.lines = lines
        return r["stages"]["kult"], r

    def _common(self):
        self.assertTrue(self.log.startswith("KULT-MULTI boxes=w,v commit=" + self.HEAD[:12]))
        self.assertIn("KULT-SHARD box=w stems=1", self.log)
        self.assertIn("KULT-SHARD-STEMS box=v b_ult", self.log)
        self.assertIn("===== KULT-SHARD-LOG box=w =====", self.log)
        self.assertIn("===== KULT-SHARD-LOG box=v =====", self.log)
        self.assertTrue(self.lines and all(l.startswith(("[w] ", "[v] ")) for l in self.lines), self.lines)

    def test_f1_both_pass(self):
        k, r = self._go()
        self.assertEqual((k["result"], r["gpu"], k["exit"]), ("pass", "yes", 0))
        self.assertEqual([s["box"] for s in k["shards"]], ["w", "v"])
        self.assertEqual(sorted(sum((s["stems"] for s in k["shards"]), [])), ["a_ult", "b_ult"])
        self.assertEqual(self.cnt["calls"], 2)
        self.assertLessEqual(self.cnt["max"], 1)
        self._common()

    def test_f2_one_box_fails(self):
        k, r = self._go(v_kw=dict(log=FAIL_LOG, job_rc=101))
        self.assertEqual(k["result"], "fail")
        self.assertEqual(k["reason"], "v:verdict=FAIL")
        self.assertEqual(k["failed_tests"], ["laiath_core::t_a", "laiath_api::t_b"])
        self._common()

    def test_f3_probe_255_not_reassigned(self):
        k, r = self._go(v_kw=dict(probe_rc=255))
        self.assertEqual((k["result"], k["reason"]), ("infra-interrupted", "v:probe-255"))
        self.assertIn("KULT-SHARD box=v stems=1", self.log)
        w = next(s for s in k["shards"] if s["box"] == "w")
        self.assertEqual((w["result"], w["stems"]), ("pass", ["a_ult"]))
        self.assertIn("--test a_ult", self.ns["w"].job_cmd)
        self.assertNotIn("b_ult", self.ns["w"].job_cmd)
        self._common()

    def test_f4_targets_differ(self):
        spec_v = dict(targets=("a_ult",))
        k, r = self._go(v_kw=spec_v)
        self.assertEqual((k["result"], k["reason"]), ("not-run", "shard-targets-differ:v"))
        self._common()

    def test_f5_stamp_changed_drops_failures(self):
        k, r = self._go(v_kw=dict(ship_before="s1", ship_after="s2", log=FAIL_LOG, job_rc=101))
        self.assertEqual((k["result"], k["reason"]), ("infra-interrupted", "v:stamp-changed"))
        self.assertEqual(k["failed_tests"], [])
        self._common()

    def test_f6_shard_raises(self):
        k, r = self._go(raise_on="v")
        self.assertEqual((k["result"], k["reason"]), ("not-run", "shard-harness-error:RuntimeError"))
        # kult.v.log is gone once _go's temp dir closes; the merged log carries it under the box v section.
        self.assertIn("RuntimeError", self.log.split("===== KULT-SHARD-LOG box=v =====", 1)[1])
        self._common()

    def test_f7_catalog_empty_goes_through_merge(self):
        k, r = self._go(w_kw=dict(targets=()), v_kw=dict(targets=()))
        self.assertEqual((k["result"], k["reason"]), ("not-run", "catalog-empty"))
        self.assertEqual([s["box"] for s in k["shards"]], ["w", "v"])
        self.assertEqual(r["gpu"], "yes")
        self.assertIn("KULT-SHARD box=w stems=0", self.log)
        self.assertIn("===== KULT-SHARD-LOG box=w =====", self.log)
        self.assertIn("===== KULT-SHARD-LOG box=v =====", self.log)

    def test_l1_phase_a_stop_keeps_box_reason(self):
        k, r = self._go(w_kw=dict(probe_rc=255), v_kw=dict(targets=()))
        self.assertEqual((k["result"], k["reason"]), ("infra-interrupted", "w:probe-255"))

    def test_single_box_never_calls_multi(self):
        with mock.patch.object(m, "_run_kult_multi", side_effect=AssertionError("multi on single box")):
            for boxes in (None, {}):
                with tempfile.TemporaryDirectory() as d:
                    ws = ws_with_catalog(d, "id,tier\n")
                    with mock.patch.object(m.remote_job, "run_from_wrapper", T._fake_exec(self)), \
                            mock.patch.object(m.remote_guard, "run_sync", T._fake_sync(self)), \
                            mock.patch.object(m, "_git_out", return_value=self.HEAD), \
                            mock.patch.object(m.shutil, "which", return_value="/bin/x"):
                        r = m.run_stages(ws, ws / "logs", lambda l: None,
                                         base_env={"PATH": "x", "LAIATH_GPU_EXEC": "ssh w", "LAIATH_GPU_SYNC": "s.sh"},
                                         pr_review=False, kult_exempt="", gpu_probe=Path("g.py"), kult_boxes=boxes)
                self.assertEqual(r["stages"]["kult"]["result"], "pass")


if __name__ == "__main__":
    unittest.main()
