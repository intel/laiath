# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Opt-in live tests for `proc_snapshot.py probe` against the real debugger (cdb on Windows, gdb on Linux).

Run only with LAIATH_PROBE_LIVE=1 (otherwise every row is skipped):
  Windows: LAIATH_PROBE_LIVE=1 python -m pytest -q -rA -p no:cacheprovider test_probe_live.py -k windows
  Linux:   LAIATH_PROBE_LIVE=1 python -m pytest -q -rA -p no:cacheprovider test_probe_live.py -k linux
           (the lst-ai container run of scenarios/lnx_probe.sh does this)

Target: targets/stuck.rs `tick N`, built here with `-O -C debuginfo=line-tables-only` so `probe_tick` resolves by
name. Every target is this test's own child (or started by `proc_snapshot.py launch`), so the probe's ownership
check accepts it. Termination: each target is bounded by its `tick N` argument and is killed in a finally; every
subprocess call carries a timeout. Isolation: LAIATH_DBG_AUTOINSTALL=0 (no install attempt, no marker dir) and
_NT_SYMBOL_PATH = the target exe dir (no symbol server, no symcache write); the tests never write the user's real
tool dirs or profile.
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

WIN = sys.platform == "win32"
SKILL_DIR = Path(__file__).resolve().parent.parent
TARGET_SRC = Path(__file__).resolve().parent / "targets" / "stuck.rs"
CLI = str(SKILL_DIR / "proc_snapshot.py")
EXE = ".exe" if WIN else ""
TICKS = 600  # 60 s of ticking; the target is killed by the test long before that

pytestmark = pytest.mark.skipif(os.environ.get("LAIATH_PROBE_LIVE") != "1",
                                reason="live probe tests are opt-in: set LAIATH_PROBE_LIVE=1")
windows_only = pytest.mark.skipif(not WIN, reason="Windows (cdb) row")
linux_only = pytest.mark.skipif(WIN or not sys.platform.startswith("linux"), reason="Linux (gdb) row")


@pytest.fixture(scope="module")
def stuck_exe(tmp_path_factory):
    out = tmp_path_factory.mktemp("stuck_probe") / ("stuck_probe" + EXE)
    r = subprocess.run(["rustc", "--edition", "2021", "-O", "-C", "debuginfo=line-tables-only",
                        "-o", str(out), str(TARGET_SRC)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and out.exists(), "rustc failed: %s" % r.stderr[-400:]
    return out


def _env(exe):
    env = dict(os.environ)
    env["LAIATH_DBG_AUTOINSTALL"] = "0"
    env["_NT_SYMBOL_PATH"] = str(Path(exe).parent)
    return env


class Tick:
    """A stuck tick target that is our own child; ticks go to a log file."""

    def __init__(self, exe, tmp_path, n=TICKS):
        self.log = tmp_path / "tick.log"
        self.fh = open(self.log, "wb")
        self.proc = subprocess.Popen([str(exe), "tick", str(n)], stdout=self.fh, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL)
        self.pid = self.proc.pid

    def last_tick(self):
        nums = re.findall(rb"^tick (\d+)", self.log.read_bytes(), re.M)
        return int(nums[-1]) if nums else -1

    def wait_ticks(self, count=1, secs=10):
        """True once `count` more ticks than now appear (bounded poll)."""
        start = self.last_tick()
        end = time.time() + secs
        while time.time() < end:
            if self.last_tick() >= start + count:
                return True
            time.sleep(0.1)
        return False

    def alive(self):
        return self.proc.poll() is None

    def close(self):
        if self.alive():
            self.proc.kill()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        self.fh.close()


def _probe(args, exe, timeout):
    """Run `proc_snapshot.py probe ...` -> (rc, text, line_keys, summary_or_None)."""
    r = subprocess.run([sys.executable, CLI, "probe"] + args, capture_output=True, text=True, env=_env(exe),
                       timeout=timeout, stdin=subprocess.DEVNULL)
    text = (r.stdout or "") + (r.stderr or "")
    lines = [ln for ln in text.splitlines() if ln.startswith("LIVE-CAPTURE kind=probe")]
    keys = dict(re.findall(r"(\w+)=(\S+)", lines[-1])) if lines else {}
    summary = None
    if "--out" in args:
        sp = Path(args[args.index("--out") + 1]) / "summary.json"
        if sp.is_file():
            summary = json.loads(sp.read_text(encoding="utf-8"))
    return r.returncode, text, keys, summary


def _hits(out_dir):
    hp = Path(out_dir) / "hits.jsonl"
    if not hp.is_file():
        return []
    return [json.loads(ln) for ln in hp.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _count(v):
    return len(v) if isinstance(v, (list, tuple)) else v


def _hit_limit_case(exe, tmp_path):
    t = Tick(exe, tmp_path)
    try:
        assert t.wait_ticks(2), "target is not ticking before the probe"
        out = tmp_path / "out-hits"
        rc, text, keys, summary = _probe(["--tree", str(t.pid), "--at", "probe_tick", "--max-hits", "5",
                                          "--duration", "40", "--out", str(out)], exe, timeout=240)
        assert keys.get("end") == "hit-limit", text[-600:]
        assert keys.get("status") == "ok", text[-600:]
        assert keys.get("hits") == "5", text[-600:]
        hits = _hits(out)
        assert len(hits) == 5, hits
        assert all("probe_tick" in str(h["loc"]) for h in hits), hits
        tids = {h["tid"] for h in hits}
        assert len(tids) == 1 and None not in tids and "" not in tids, hits  # one ticking thread, never the break thread
        assert summary is not None and _count(summary["hits"]) == 5, summary
        assert summary["detached"] is True and summary["resumed"] is True, summary
        assert t.alive(), "target died with the probe"
        assert t.wait_ticks(2), "target stopped ticking after the probe returned"
    finally:
        t.close()


def _duration_case(exe, tmp_path):
    t = Tick(exe, tmp_path)
    try:
        assert t.wait_ticks(2), "target is not ticking before the probe"
        out = tmp_path / "out-duration"
        rc, text, keys, summary = _probe(["--tree", str(t.pid), "--at", "probe_never", "--max-hits", "5",
                                          "--duration", "5", "--out", str(out)], exe, timeout=240)
        assert keys.get("end") == "duration", text[-600:]
        assert keys.get("status") == "ok", text[-600:]
        assert not any(("stuck" in k or "hang" in k) for k in keys), keys  # a bounded probe is never a hang verdict
        assert summary is not None and not any(("stuck" in k or "hang" in k) for k in summary), summary
        assert _count(summary["hits"]) == 0 and _hits(out) == [], summary
        assert summary.get("debugger_outlived") is False, summary
        assert t.alive(), "target died with the probe"
        assert t.wait_ticks(2), "target stopped ticking after the probe returned"
    finally:
        t.close()


def _listing(path):
    p = Path(path)
    if not p.exists():
        return None
    rows = []
    for root, dirs, files in os.walk(p):
        for name in sorted(dirs + files):
            full = os.path.join(root, name)
            st = os.stat(full)
            rows.append((os.path.relpath(full, p), st.st_mtime_ns, st.st_size))
    return sorted(rows)


# ---------------------------------------------------------------- Windows (cdb)

@windows_only
def test_probe_live_windows_hits(stuck_exe, tmp_path):
    _hit_limit_case(stuck_exe, tmp_path)


@windows_only
def test_probe_live_windows_duration(stuck_exe, tmp_path):
    _duration_case(stuck_exe, tmp_path)


@windows_only
def test_probe_live_windows_no_profile_write(stuck_exe, tmp_path):
    tool_dir = Path(os.environ.get("LOCALAPPDATA", "")) / "laiath-dbgtools"
    symcache = Path(os.environ.get("USERPROFILE", "")) / "symcache"
    before = (_listing(tool_dir), _listing(symcache))
    for sub, case in (("a", _hit_limit_case), ("b", _duration_case)):
        (tmp_path / sub).mkdir()
        case(stuck_exe, tmp_path / sub)
    after = (_listing(tool_dir), _listing(symcache))
    assert before == after, "probe wrote into the user's tool dir or symbol cache: %r -> %r" % (before, after)


# ---------------------------------------------------------------- Linux (gdb)

@linux_only
def test_probe_live_linux_hits(stuck_exe, tmp_path):
    _hit_limit_case(stuck_exe, tmp_path)


@linux_only
def test_probe_live_linux_duration(stuck_exe, tmp_path):
    _duration_case(stuck_exe, tmp_path)


def _proc_state(pid):
    stat = Path("/proc/%d/stat" % pid).read_text()
    return stat[stat.rindex(")") + 2:].split()[0]  # field 3, after the ")" that ends the comm


@linux_only
def test_probe_live_linux_error_resumes(stuck_exe, tmp_path):
    t = Tick(stuck_exe, tmp_path)
    try:
        assert t.wait_ticks(2), "target is not ticking before the probe"
        out = tmp_path / "out-error"
        # `*(int*)0` parses when gdb creates the dprintf and fails only when it is evaluated at the hit
        # (memory error), so the error path under test is the one that stops the target at a hit.
        rc, text, keys, summary = _probe(["--tree", str(t.pid), "--at", "probe_tick", "--expr",
                                          "*(int*)0", "--max-hits", "5", "--duration", "20",
                                          "--out", str(out)], stuck_exe, timeout=240)
        assert keys.get("status") == "partial", text[-600:]
        assert t.alive(), "target died with the probe"
        assert _proc_state(t.pid) != "T", "target is left stopped"
        assert t.wait_ticks(2), "target stopped ticking after the probe returned"
    finally:
        t.close()


@linux_only
def test_probe_live_linux_target_exit(stuck_exe, tmp_path):
    # tick 50 = 5 s of ticking: long enough for gdb to attach, short enough to exit inside the probe.
    tag = "probe-live-%d-%d" % (os.getpid(), int(time.time()))
    tmp = Path(os.environ.get("LAIATH_CASE_PID_DIR") or Path(__file__).resolve().parents[4] / ".laiath" / "tmp" / "run")
    pidfile = tmp / ("laiath-case-%s.pid" % tag)
    marker = tmp / ("probe-died-%s.json" % tag)
    log = tmp_path / "tick.log"
    try:
        r = subprocess.run([sys.executable, CLI, "launch", "--case-tag", tag, "--log", str(log), "--",
                            str(stuck_exe), "tick", "50"], capture_output=True, text=True, env=_env(stuck_exe),
                           timeout=60, stdin=subprocess.DEVNULL)
        assert r.returncode == 0, r.stdout + r.stderr
        rc, text, keys, summary = _probe(["--case-tag", tag, "--at", "probe_tick", "--max-hits", "1000",
                                          "--duration", "30", "--out", str(tmp_path / "out-exit")],
                                         stuck_exe, timeout=240)
        assert keys.get("end") == "target-exit", text[-600:]
        assert marker.is_file(), "no probe-died marker at %s" % marker
        t0 = time.time()
        rc2, text2, keys2, _ = _probe(["--case-tag", tag, "--at", "probe_tick", "--out", str(tmp_path / "out-again")],
                                      stuck_exe, timeout=120)
        assert keys2.get("status") == "refused" and keys2.get("reason") == "probe-died-before", text2[-600:]
        assert rc2 == 4, text2[-600:]
        assert time.time() - t0 < 15, "a refused probe must not start a debugger session"
    finally:
        if pidfile.is_file():
            for ln in pidfile.read_text().splitlines():
                parts = ln.split()
                if parts and parts[0].isdigit():
                    try:
                        os.kill(int(parts[0]), 9)
                    except OSError:
                        pass
        for f in (pidfile, marker):
            try:
                f.unlink()
            except OSError:
                pass
