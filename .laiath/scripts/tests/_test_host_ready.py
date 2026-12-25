#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Selftest for host_ready.py: injected fake ExecTarget, no ssh, no network. Prints `host_ready <row> ok`."""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str((HERE / "..").resolve()))
import exec_adapter as ea  # noqa: E402
import exec_target as et  # noqa: E402
import host_ready as hr  # noqa: E402

PROBE = """PROBE python3 ok /usr/bin/python3
PROBE python ok python3
PROBE cargo ok /usr/bin/cargo
PROBE cargo-fetch fail error: failed | fix: run 'cargo fetch --locked' online once
PROBE host:rust-pin ok 1.90 installed
PROBE host:oneapi fail icpx not on PATH | fix: source setvars.sh
PROBE host:dnnl ok pkg-config dnnl
PROBE host:cmake ok both
PROBE host:kernel-optimizer ok tools non-empty
PROBE host:gpu-runtime ok sycl-ls
PROBE host:gpu-groups fail not in group: video | fix: ask the host owner
PROBE host:proxy ok proxy variable set
PROBE host:disk ok 100 GB free
PROBE host:weird ok surprise
"""
EXTRA = """X ram 64
X disk repo 120
X disk weights 500
X tool cargo /usr/bin/cargo
X tool icpx
X tool cmake /usr/bin/cmake
X dpkg intel-opencl-icd=1 libze-intel-gpu1=2 libze1:amd64=3
X groups render video
X dri ok
"""


class Fake(et.ExecTarget):
    def __init__(self, os_name="Linux"):
        self.os_name, self.is_local = os_name, False

    def run(self, cmd, timeout=None, cwd=None):
        return 0, "", ""

    def spec(self):
        return {"kind": "remote", "ref": "box1"}


def row(n):
    print("host_ready %s ok" % n)


def by(rec):
    return {i["id"]: i for i in rec["items"]}


def test_parse():
    p = hr.parse_probe(PROBE)
    assert p["cargo-fetch"]["status"] == "fail" and p["cargo-fetch"]["fix"].startswith("run 'cargo fetch")
    assert p["cargo-fetch"]["detail"] == "error: failed"
    assert p["oneapi"]["fix"] == "source setvars.sh" and p["dnnl"]["fix"] == ""
    assert p["weird"]["needed_for"] == "other"
    row("parse")


def test_needed_for():
    rec = hr.build_record(Fake(), "--exec", "Linux", PROBE, EXTRA, True, have_ssh=True, have_git=True,
                          weights_dir="/w")
    b = by(rec)
    exp = {"python": "platform-measure", "ssh": "platform-measure", "git": "platform-measure",
           "kernel-optimizer": "platform-measure", "cargo": "build", "cargo-fetch": "build", "rust-pin": "build",
           "oneapi": "build", "dnnl": "build", "cmake": "build", "disk": "build",
           "tmp-inodes": "build", "gpu-runtime": "run", "gpu-groups": "run", "proxy": "download", "weird": "other"}
    for k, v in exp.items():
        assert b[k]["needed_for"] == v, (k, b[k])
    assert b["gpu-packages"]["status"] == "ok" and b["gpu-dri"]["status"] == "ok"
    assert "llguidance-pin" not in b and "submodules" not in b
    assert b["ssh"]["status"] == "ok" and b["git"]["status"] == "ok"
    assert rec["ram_gb"] == 64 and rec["free_disk_gb"] == {"repo": 120, "weights_dir": 500}
    assert rec["toolchain"] == {"cargo": "/usr/bin/cargo", "icpx": "", "cmake": "/usr/bin/cmake"}
    assert rec["submodules"] == {"kernel_optimizer": "ok"}
    rec = hr.build_record(Fake(), "--exec", "Linux", PROBE, EXTRA, True, have_ssh=True, have_git=True)
    assert "weights_dir" not in rec["free_disk_gb"]
    rec = hr.build_record(Fake(), "--exec", "Linux", PROBE, EXTRA.replace(" libze1:amd64=3", ""), True,
                          have_ssh=True, have_git=True)
    assert by(rec)["gpu-packages"]["status"] == "fail" and by(rec)["gpu-packages"]["detail"] == "missing: libze1"
    row("needed-for")


def test_windows_unknown():
    rec = hr.build_record(Fake(), "--exec", "Windows", PROBE, "", True, have_ssh=True, have_git=True)
    b = by(rec)
    for i in hr.LINUX_ONLY:
        assert b[i]["status"] == "unknown", i
        assert b[i]["detail"] == "Linux-only check on a Windows target", b[i]
    assert all(i["detail"] for i in rec["items"] if i["status"] == "unknown")
    row("windows-unknown")


WIN_EXTRA = """X ram 32
X disk repo 100
X tool cargo C:/cargo.exe
X winoneapi ok C:/Program Files (x86)/Intel/oneAPI
X windnnl missing C:/Program Files (x86)/Intel/oneAPI
X wingpu Intel(R) Arc(TM) Graphics;Microsoft Basic Display;
"""


def test_windows_target_probe():
    probe = PROBE.replace("host:cmake ok both", "host:cmake fail missing: pkg-config | fix: install")
    rec = hr.build_record(Fake("MINGW64_NT-10.0"), "--exec", "MINGW64_NT-10.0-26200", probe, WIN_EXTRA, False,
                          have_git=True)
    b = by(rec)
    want = "check depends on pkg-config, not applicable on a MINGW64_NT-10.0-26200 target"
    assert b["cmake"]["status"] == "unknown" and b["cmake"]["detail"] == want, b["cmake"]
    assert b["oneapi"]["status"] == "ok" and "PATH not checked" in b["oneapi"]["detail"], b["oneapi"]
    assert b["dnnl"]["status"] == "fail" and "dnnl.dll" in b["dnnl"]["detail"] and b["dnnl"]["fix"], b["dnnl"]
    assert b["gpu-runtime"]["status"] == "ok" and "Intel" in b["gpu-runtime"]["detail"], b["gpu-runtime"]
    assert b["gpu-groups"]["status"] == "unknown" and b["gpu-packages"]["status"] == "unknown"
    assert [i["id"] for i in rec["items"]].count("gpu-runtime") == 1
    rec = hr.build_record(Fake("MINGW64_NT"), "--exec", "MINGW64_NT", PROBE,
                          "X winoneapi missing C:/o\nX windnnl ok C:/o\nX wingpu Microsoft Basic Display;\n", False,
                          have_git=True)
    b = by(rec)
    assert b["oneapi"]["status"] == "fail" and b["dnnl"]["status"] == "ok"
    assert b["gpu-runtime"]["status"] == "unknown", b["gpu-runtime"]
    row("windows-target-probe")


def test_linux_target_unchanged():
    rec = hr.build_record(Fake(), "--exec", "Linux", PROBE, EXTRA + WIN_EXTRA, True, have_ssh=True, have_git=True)
    b = by(rec)
    assert b["cmake"]["status"] == "ok" and b["dnnl"]["status"] == "ok" and b["oneapi"]["status"] == "fail"
    assert b["gpu-runtime"]["detail"] == "sycl-ls"
    row("linux-unchanged")


def test_dpkg_arch_suffix_is_not_missing():
    """dpkg prints name:arch on a multiarch host; a package with an arch suffix is installed, not missing."""
    arch = EXTRA.replace("libze1=3", "libze1:amd64=3").replace("intel-opencl-icd=1", "intel-opencl-icd:amd64=1")
    rec = hr.build_record(Fake(), "--exec", "Linux", PROBE, arch, True, have_ssh=True, have_git=True)
    b = by(rec)
    assert b["gpu-packages"]["status"] == "ok", b["gpu-packages"]
    gone = EXTRA.replace(" libze1:amd64=3", "")
    assert by(hr.build_record(Fake(), "--exec", "Linux", PROBE, gone, True, have_ssh=True,
                              have_git=True))["gpu-packages"]["status"] == "fail"
    row("dpkg-arch-suffix")


def test_pending_relogin_is_named():
    """User in group render in the group database but not in this session: say re-login is pending, give sg render."""
    pend = EXTRA.replace("X groups render video\nX dri ok", "X groups users\nX groupdb users render video\nX dri fail")
    d = by(hr.build_record(Fake(), "--exec", "Linux", PROBE, pend, True, have_ssh=True, have_git=True))["gpu-dri"]
    assert d["status"] == "fail" and "pending re-login" in d["detail"] and "sg render" in d["fix"], d
    plain = EXTRA.replace("X groups render video\nX dri ok", "X groups users\nX groupdb users\nX dri fail")
    d = by(hr.build_record(Fake(), "--exec", "Linux", PROBE, plain, True, have_ssh=True, have_git=True))["gpu-dri"]
    assert "PREFLIGHT_GUIDE.md" in d["fix"] and "pending" not in d["detail"], d
    row("pending-relogin")


def test_unnamed_and_cli():
    with tempfile.TemporaryDirectory() as td:
        old = os.environ.pop("LAIATH_GPU_EXEC", None)
        try:
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                assert hr.main(["check", "--task", td]) == 0
        finally:
            if old is not None:
                os.environ["LAIATH_GPU_EXEC"] = old
        rec = json.loads((Path(td) / "host-ready.json").read_text(encoding="utf-8"))
        assert rec["schema"] == "laiath.host-ready/v1" and rec["target"]["ref"] == "unnamed", rec["target"]
        assert rec["items"] and all(i["status"] == "unknown" and i["detail"] == "target box: unnamed"
                                    for i in rec["items"])
        assert "fail: none" not in out.getvalue(), out.getvalue()
        assert "no target" in out.getvalue() and "--exec" in err.getvalue() and "WARNING" in err.getvalue(), (out.getvalue(), err.getvalue())
        assert hr.main(["check", "--task", td + "/nope"]) == 2
    row("unnamed")


def test_rerun_with_fewer_passes_warns():
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "host-ready.json").write_text(json.dumps({"items": [{"id": "a", "status": "ok"}, {"id": "b", "status": "ok"}]}))
        old = os.environ.pop("LAIATH_GPU_EXEC", None)
        try:
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                hr.main(["check", "--task", td])
        finally:
            if old is not None:
                os.environ["LAIATH_GPU_EXEC"] = old
        assert "passes 0 items" in err.getvalue() and "passed 2" in err.getvalue(), err.getvalue()
    row("rerun-fewer-passes")


class LocalFake(Fake):
    def __init__(self, probe, extra):
        super().__init__("Linux")
        self.is_local, self.probe, self.extra = True, probe, extra

    def run(self, cmd, timeout=None, cwd=None):
        if cmd[0] == "uname":
            return 0, "Linux\n", ""
        return 0, (self.probe if cmd[-1].endswith(" sh -s gpu_env_probe.sh") else self.extra), ""

    def spec(self):
        return {"kind": "local", "ref": "local"}


def _default_local(task_type, probe, extra, api):
    """Run `check` with no --exec and nothing naming a box; returns (record, stdout)."""
    with tempfile.TemporaryDirectory() as td:
        if task_type:
            (Path(td) / "task.json").write_text(json.dumps({"meta": {"task_type": task_type}}), encoding="utf-8")
        saved = (hr.resolve_target, hr.make_target, hr._api_present)
        hr.resolve_target = lambda d: (None, "unnamed")
        hr.make_target = lambda s: LocalFake(probe, extra)
        hr._api_present = lambda: api
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                assert hr.main(["check", "--task", td]) == 0
        finally:
            hr.resolve_target, hr.make_target, hr._api_present = saved
        return json.loads((Path(td) / "host-ready.json").read_text(encoding="utf-8")), out.getvalue()


def test_default_local():
    rec, out = _default_local("pr-review", PROBE, EXTRA, False)
    assert rec["target"]["exec"] == "local" and rec["target"]["source"].startswith("default-local: cargo=ok"), rec["target"]
    assert "laiath-api=absent" in rec["target"]["source"]
    assert "host_ready: default target local (" in out, out
    row("default-local-capable")
    bad_probe = PROBE.replace("PROBE cargo ok /usr/bin/cargo", "PROBE cargo fail missing").replace(
        "host:gpu-runtime ok sycl-ls", "host:gpu-runtime fail none")
    bad_extra = EXTRA.replace("X tool cargo /usr/bin/cargo", "X tool cargo")
    rec, out = _default_local("pr-review", bad_probe, bad_extra, False)
    assert rec["target"]["ref"] == "unnamed" and rec["target"].get("default_local_rejected"), rec["target"]
    assert all(i["detail"] == "target box: unnamed" for i in rec["items"])
    assert "local box not capable (" in out and "target unnamed" in out, out
    row("default-local-incapable")
    rec, out = _default_local("feature-enable", PROBE, EXTRA, True)
    assert rec["target"]["ref"] == "unnamed" and "default_local_rejected" not in rec["target"], rec["target"]
    assert "default target local" not in out, out
    row("default-local-non-pr")


def test_schema_and_wrapper():
    with tempfile.TemporaryDirectory() as td:
        calls = []

        def runner(argv, timeout=None):
            calls.append(argv)
            line = argv[2]
            if line.endswith("'uname -s'"):  # the OS probe only; EXTRA_SCRIPT also mentions uname
                return 0, "Linux\n", ""
            if "gpu_env_probe.sh" in line:
                return 0, PROBE, ""
            return 0, EXTRA, ""

        t = ea.WrapperExec("ssh -o BatchMode=yes box1", runner)
        orig = hr.resolve_target
        hr.resolve_target = lambda d: (t, "LAIATH_GPU_EXEC")
        try:
            assert hr.main(["check", "--task", td, "--weights-dir", "/w"]) == 0
        finally:
            hr.resolve_target = orig
        rec = json.loads((Path(td) / "host-ready.json").read_text(encoding="utf-8"))
        for k in ("schema", "target", "checked_at", "items", "ram_gb", "free_disk_gb", "toolchain", "submodules"):
            assert k in rec, k
        assert set(rec["target"]) == {"os", "exec", "ref", "source"} and rec["target"]["exec"] == "wrapper"
        assert rec["free_disk_gb"]["weights_dir"] == 500 and rec["target"]["os"] == "Linux"
        for it in rec["items"]:
            assert set(it) == {"id", "status", "detail", "fix", "needed_for"}
            assert it["status"] in ("ok", "fail", "unknown")
        # uname, probe, extra, plus the WP2b clock-skew read (remote target only)
        assert len(calls) == 4, len(calls)
        assert sum("date" in c[2] and "gpu_env_probe.sh" not in c[2] for c in calls) == 1, calls
        assert "clock-skew" in {i["id"] for i in rec["items"]}
    row("schema-wrapper")


def _extra_from_real_sh(env_extra):
    """Run EXTRA_SCRIPT with the real sh and the given LAIATH_* variables; return its stdout."""
    import shutil
    import subprocess
    if not shutil.which("sh"):
        return None
    env = {k: v for k, v in os.environ.items() if not k.startswith("LAIATH_")}
    env.update(env_extra)
    r = subprocess.run(["sh", "-c", hr.EXTRA_SCRIPT, "host_ready", ""], capture_output=True, text=True, timeout=60,
                       env=env, cwd=str(HERE))
    return r.stdout


def test_model_dir_missing_is_fail():
    """Row model-dir-missing-is-fail: LAIATH_MODEL_DIR unset, absent or empty is a failing item, a filled one is ok."""
    with tempfile.TemporaryDirectory() as td:
        empty = Path(td, "empty")
        empty.mkdir()
        filled = Path(td, "filled")
        filled.mkdir()
        Path(filled, "m.gguf").write_text("x", encoding="utf-8")
        for env, want in (({}, "fail"), ({"LAIATH_MODEL_DIR": str(empty)}, "fail"),
                          ({"LAIATH_MODEL_DIR": str(Path(td, "nope"))}, "fail"),
                          ({"LAIATH_MODEL_DIR": str(filled)}, "ok")):
            out = _extra_from_real_sh(env)
            if out is None:
                return
            rec = hr.build_record(Fake(), "--exec", "Linux", PROBE, out, True, have_ssh=True, have_git=True)
            it = by(rec).get("model-dir")
            assert it is not None, (env, [i["id"] for i in rec["items"]])
            assert it["status"] == want and it["needed_for"] == "model", (env, it)
            assert it["status"] != "fail" or (it["fix"] and "LAIATH_MODEL_DIR" in it["fix"]), it
    row("model-dir-missing-is-fail")


def test_path_items_without_a_probe_line_are_unknown():
    rec = hr.build_record(Fake(), "--exec", "Linux", PROBE, EXTRA, True, have_ssh=True, have_git=True)
    b = by(rec)
    for i in ("model-dir",):
        assert b[i]["status"] == "unknown" and b[i]["detail"], b[i]
    assert "weights-dir" not in b
    row("path-items-unknown-without-line")


def test_weights_dir_item():
    """Row weights-dir-item: absent dir and too little free space fail; enough space is ok; no flag adds no item."""
    rec = hr.build_record(Fake(), "--exec", "Linux", PROBE, EXTRA, True, have_ssh=True, have_git=True,
                          weights_dir="/w", weights_need_gb=100)
    it = by(rec)["weights-dir"]
    assert it["status"] == "ok" and it["needed_for"] == "weights" and "500" in it["detail"], it
    rec = hr.build_record(Fake(), "--exec", "Linux", PROBE, EXTRA, True, have_ssh=True, have_git=True,
                          weights_dir="/w", weights_need_gb=600)
    it = by(rec)["weights-dir"]
    assert it["status"] == "fail" and "600" in it["detail"] and it["fix"], it
    rec = hr.build_record(Fake(), "--exec", "Linux", PROBE, EXTRA.replace("X disk weights 500\n", ""), True,
                          have_ssh=True, have_git=True, weights_dir="/w")
    it = by(rec)["weights-dir"]
    assert it["status"] == "fail" and "/w" in it["detail"] and it["fix"], it
    row("weights-dir-item")


def test_verdict_line_names_the_blocked_work():
    """G5 (telemetry 20261110): a record with failures printed only `fail: <ids>`; the verdict says what each failure blocks."""
    rec = hr.build_record(Fake(), "--exec", "Linux", PROBE, EXTRA, True, have_ssh=True, have_git=True)
    v = hr.verdict_line(rec)
    assert v.startswith("verdict: S0b is satisfied") and "build (" in v and "oneapi" in v and "cargo-fetch" in v, v
    assert "run (" in v and "gpu-groups" in v and "S9" in v, v
    assert hr.verdict_line({"items": [{"id": "x", "status": "ok"}]}) == "verdict: no check failed; no stage is blocked by this box"
    row("verdict-line")


def test_host_ready_inode_check():
    """G17: table over stubbed /tmp free-inode counts, default threshold (200000), and LAIATH_MIN_FREE_INODES override."""
    cases = [
        ("0", None, "fail"),
        ("199999", None, "fail"),
        ("200000", None, "ok"),
        ("350000", None, "ok"),
        ("250000", "300000", "fail"),
        ("50000", "10000", "ok"),
        ("50000", "not-an-int", "fail"),
        ("", None, "unknown"),
        ("-", None, "unknown"),
    ]
    old = os.environ.get("LAIATH_MIN_FREE_INODES")
    try:
        for val, env_thresh, want in cases:
            if env_thresh is None:
                os.environ.pop("LAIATH_MIN_FREE_INODES", None)
            else:
                os.environ["LAIATH_MIN_FREE_INODES"] = env_thresh
            extra = EXTRA + ("X tmp_inodes %s\n" % val)
            rec = hr.build_record(Fake(), "--exec", "Linux", PROBE, extra, True, have_ssh=True, have_git=True)
            it = by(rec).get("tmp-inodes")
            assert it is not None, (val, env_thresh)
            assert it["status"] == want and it["needed_for"] == "build", (val, env_thresh, it)
            assert it["detail"], (val, env_thresh, it)
            if want == "fail":
                assert "user/main action" in it["fix"] and "df -i /tmp" in it["fix"] and "/tmp" in it["fix"], it
                assert "clean up" in it["fix"] and "LAIATH_MIN_FREE_INODES" in it["fix"], it
            else:
                assert it["fix"] == "", it
        os.environ.pop("LAIATH_MIN_FREE_INODES", None)
        out = _extra_from_real_sh({})
        if out is not None:
            assert any(line.startswith("X tmp_inodes ") for line in out.splitlines()), out
            rec = hr.build_record(Fake(), "--exec", "Linux", PROBE, out, True, have_ssh=True, have_git=True)
            it = by(rec)["tmp-inodes"]
            assert it["status"] in ("ok", "fail", "unknown") and it["detail"], it
    finally:
        if old is None:
            os.environ.pop("LAIATH_MIN_FREE_INODES", None)
        else:
            os.environ["LAIATH_MIN_FREE_INODES"] = old
    row("inode-check")


def test_clock_skew_item():
    import contextlib
    import io

    def rec_for(skew, remote=True):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rec = hr.build_record(Fake(), "--exec", "Linux", PROBE, EXTRA, remote, have_ssh=True, have_git=True,
                                  skew=skew)
        return by(rec), err.getvalue()

    b, err = rec_for((90.0, 0.2))
    it = b["clock-skew"]
    assert it["status"] == "ok" and it["detail"].startswith("warn:") and "skew_s=+90.0" in it["detail"], it
    assert "WARNING clock skew +90.0 s on box1 (threshold 60 s)" in err, err
    b, err = rec_for((-90.0, 0.2))
    assert b["clock-skew"]["detail"].startswith("warn:") and "WARNING" in err, (b["clock-skew"], err)
    b, err = rec_for((5.0, 0.1))
    it = b["clock-skew"]
    assert it["status"] == "ok" and "skew_s=+5.0" in it["detail"] and "warn" not in it["detail"], it
    assert "WARNING" not in err, err
    b, err = rec_for(None, remote=False)
    assert "clock-skew" not in b and "WARNING" not in err, b.keys()
    b, err = rec_for("clock read failed: boom")
    assert b["clock-skew"]["status"] == "unknown" and "boom" in b["clock-skew"]["detail"], b["clock-skew"]
    assert "WARNING" not in err, err
    # _probe_record wiring: a fake target whose date is 90 s ahead, and one whose run raises
    import time

    class Skewed(Fake):
        def __init__(self, ahead, boom=False):
            super().__init__()
            self.ahead, self.boom = ahead, boom

        def run(self, cmd, timeout=None, cwd=None):
            if self.boom:
                raise OSError("ssh down")
            if cmd[:2] == ["bash", "-c"] and cmd[2].startswith("date "):
                return 0, "%.3f\n" % (time.time() + self.ahead), ""
            return 0, "", ""

    class A:
        repo_dir, weights_dir, weights_need_gb = None, None, None

    with contextlib.redirect_stderr(io.StringIO()) as e2:
        rec = hr._probe_record(Skewed(90.0), "--exec", A())
    it = by(rec)["clock-skew"]
    assert it["detail"].startswith("warn:") and "WARNING" in e2.getvalue(), (it, e2.getvalue())
    with contextlib.redirect_stderr(io.StringIO()):
        rec = hr._probe_record(Skewed(0.0, boom=True), "--exec", A())
    assert by(rec)["clock-skew"]["status"] == "unknown", by(rec)["clock-skew"]
    row("clock-skew-item")


def main():
    test_clock_skew_item()
    test_verdict_line_names_the_blocked_work()
    test_parse()
    test_needed_for()
    test_windows_unknown()
    test_pending_relogin_is_named()
    test_unnamed_and_cli()
    test_rerun_with_fewer_passes_warns()
    test_schema_and_wrapper()
    test_default_local()
    test_probe_transport_crlf_checkout()
    test_probe_transport_survives_remote_shell_quoting()
    test_path_items_missing_key_is_unknown()
    test_windows_target_probe()
    test_linux_target_unchanged()
    test_dpkg_arch_suffix_is_not_missing()
    test_model_dir_missing_is_fail()
    test_path_items_without_a_probe_line_are_unknown()
    test_weights_dir_item()
    test_host_ready_inode_check()
    print("host_ready selftest ok")
    return 0


def test_probe_transport_crlf_checkout():
    """Real sh transport with a CRLF-checked-out probe script (Windows autocrlf) must still print PROBE lines."""
    import shutil
    import subprocess
    if not shutil.which("sh") or not shutil.which("base64"):
        return
    with tempfile.TemporaryDirectory() as d:
        src = (hr.HERE / "gpu_env_probe.sh").read_bytes().replace(b"\r\n", b"\n")
        Path(d, "gpu_env_probe.sh").write_bytes(src.replace(b"\n", b"\r\n"))
        old, hr.HERE = hr.HERE, Path(d)
        try:
            argv = hr._probe_argv()
        finally:
            hr.HERE = old
    r = subprocess.run(argv, capture_output=True, text=True, timeout=120)
    assert "PROBE " in r.stdout, (r.returncode, r.stdout[:300], r.stderr[:300])


def test_probe_transport_survives_remote_shell_quoting():
    """Regression (task 11-30 host_ready remote probe): main on Windows, SshExec joins the argv with list2cmdline and
    the remote POSIX login shell re-parses it. The old nested-quoted `eval "$(...)"` probe and the raw `sh -c
    EXTRA_SCRIPT` both died there with a syntax error near `(`. Re-parse both argvs as the remote shell does
    (list2cmdline for SshExec, shlex for SshPosixExec / WrapperExec) and require their output lines; the weights
    dir (with a space) must arrive as $1."""
    import shlex
    import shutil
    import subprocess
    for tool in ("sh", "bash", "base64", "gzip"):
        if not shutil.which(tool):
            return
    for argv in (hr._probe_argv(), hr._extra_argv("/no such/dir")):
        assert not any(c in argv[2] for c in "\"'$\\()"), argv[2][-80:]
    for join in (subprocess.list2cmdline, shlex.join):
        r = subprocess.run(["bash", "-c", join(hr._probe_argv())], capture_output=True, text=True, timeout=120,
                           cwd=str(HERE))
        assert "PROBE " in r.stdout, (join.__name__, r.returncode, r.stderr[:300])
        r = subprocess.run(["bash", "-c", join(hr._extra_argv("/no such/dir"))], capture_output=True, text=True,
                           timeout=60, cwd=str(HERE))
        assert "X ram" in r.stdout and "X model " in r.stdout, (join.__name__, r.returncode, r.stderr[:300])
        assert "X disk weights" in r.stdout, (join.__name__, r.stdout)  # $1 set: the line is printed
    rec = hr.build_record(Fake(), "--exec", "Linux", PROBE, r.stdout, True, have_ssh=True, have_git=True)
    assert by(rec)["model-dir"]["status"] in ("ok", "fail"), by(rec)["model-dir"]
    row("probe-transport-remote-shell-quoting")


def test_path_items_missing_key_is_unknown():
    """Regression: the model loop was a bare 5-tuple (no trailing comma), so `x[key]` ran with key 'm' -> KeyError."""
    x = hr.parse_extra("")
    items = {i["id"]: i for i in hr._path_items(x, None, None)}
    assert items["model-dir"]["status"] == "unknown" and items["model-dir"]["detail"], items
    x.pop("model")
    items = {i["id"]: i for i in hr._path_items(x, None, None)}
    assert items["model-dir"]["status"] == "unknown", items
    row("path-items-missing-key-unknown")


if __name__ == "__main__":
    sys.exit(main())
