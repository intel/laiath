#!/usr/bin/env python
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Live acceptance runner for skills/debug/live_capture (V08 Windows, V14 Linux containers).

Usage: live_check.py <suite>... | --list
Suites: hang-native hang-python crash throw failed-attach timeout-leaves-running gpu-none nonroot
        ai-canary autoinstall autoinstall-offline autoinstall-disabled autoinstall-slow
        autoinstall-nonroot autoinstall-default   (task dbg-tools-autoinstall; see the section below)
        provision moment   (task harness-live-capture-hang: V10-V12 self-provisioned capture; D39 bt-all probe)
Every target is launched through `proc_snapshot.py launch --case-tag <tag>` and selected by that tag.
Every target is killed in `finally`; every wait below is bounded by a deadline or a subprocess timeout.
"""
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
TARGETS = HERE / "targets"
PROC_SNAPSHOT = HERE.parent / "proc_snapshot.py"
WIN = os.name == "nt"
EXE = ".exe" if WIN else ""
PY = sys.executable
SUITES = ["hang-native", "hang-python", "crash", "throw", "failed-attach",
          "timeout-leaves-running", "gpu-none", "nonroot",
          "ai-canary", "autoinstall", "autoinstall-offline", "autoinstall-disabled", "autoinstall-slow",
          "autoinstall-nonroot", "autoinstall-default", "provision", "moment"]
LINUX_ONLY = {"gpu-none", "nonroot", "autoinstall-nonroot", "autoinstall-default", "provision", "moment"}
WIN_ONLY = {"ai-canary", "autoinstall-slow"}

# PASS text per suite and platform (the testset V08 / V14 evidence messages).
MSG_WIN = {
    "hang-native": "hang-native: grouped stacks with hang_worker",
    "hang-python": "hang-python: py-spy stack with busy_loop",
    "crash": "crash: access violation and abort dumps analyzed",
    "throw": "throw: E06D7363 dump at the throw site",
    "failed-attach": "failed-attach: reported failed despite tool rc",
    "timeout-leaves-running": "timeout-leaves-running: target alive and not suspended",
}
MSG_LNX = {
    "hang-native": "hang-native: grouped stacks with hang_worker",
    "hang-python": "hang-python: py-spy stack with busy_loop",
    "crash": "crash: gdb stack at the fault, once",
    "throw": "throw: catch throw names the thrower",
    "timeout-leaves-running": "timeout-leaves-running: target alive and not stopped",
    "gpu-none": "gpu-none: no dump reported without error",
    "failed-attach": "failed-attach: reported failed despite gdb rc 0",
    "nonroot": "nonroot: cap copies attach under --user 1000:1000",
}
MSG = MSG_WIN if WIN else MSG_LNX


def expect(cond, msg):
    if not cond:
        print(f"FAIL: {msg}", file=sys.stderr)
        sys.exit(1)
    print(f"PASS: {msg}")


class Ctx:
    """Temp dir, built targets and launched pids (all cleaned in close())."""

    def __init__(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="live_check_"))
        self.built = {}
        self.launched = []  # (pid, tag)
        self.n = 0

    def path(self, name):
        self.n += 1
        return self.tmp / f"{self.n}-{name}"

    def build(self, key):
        if key in self.built:
            return self.built[key]
        out = self.tmp / (key + EXE)
        if key == "hang":
            cmd = ["rustc", "-C", "debuginfo=line-tables-only", "-C", "opt-level=1", "-o", str(out),
                   str(TARGETS / "hang.rs")]
        elif key == "crash":
            # debug-assertions=off: rustc >= 1.78 aborts (134) on the null write_volatile UB precondition check before it faults.
            cmd = ["rustc", "-C", "debuginfo=line-tables-only", "-C", "debug-assertions=off", "-o", str(out),
                   str(TARGETS / "crash.rs")]
        elif key == "crash_abort":
            cmd = ["rustc", "-C", "debuginfo=line-tables-only", "-C", "panic=abort", "-o", str(out),
                   str(TARGETS / "crash.rs")]
        elif key == "thrower":
            cmd = ["g++", "-g", "-O0", "-o", str(out), str(TARGETS / "thrower.cpp")]
        else:
            raise ValueError(key)
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        expect(r.returncode == 0 and out.exists(), f"build {key}: {(r.stderr or '')[-300:]}")
        self.built[key] = out
        return out

    def close(self):
        for pid, tag in self.launched:
            kill_pid(pid)
            try:
                (Path(os.environ.get("LAIATH_CASE_PID_DIR") or Path(__file__).resolve().parents[4] / ".laiath" / "tmp" / "run") / f"laiath-case-{tag}.pid").unlink()
            except OSError:
                pass
        shutil.rmtree(self.tmp, ignore_errors=True)


def kill_pid(pid):
    """Kill a target we launched (never a debugger)."""
    try:
        if WIN:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True, timeout=30)
        else:
            try:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                os.kill(pid, signal.SIGKILL)
    except (OSError, subprocess.SubprocessError):
        pass


def pid_alive(pid):
    if WIN:
        r = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True,
                           timeout=30)
        return re.search(rf"\b{pid}\b", r.stdout) is not None
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return False
    return state != "Z"


def wait_dead(pid, secs=15):
    deadline = time.time() + secs
    while time.time() < deadline:
        if not pid_alive(pid):
            return True
        time.sleep(0.2)
    return False


def parse_last(stdout):
    """Last LIVE-CAPTURE line -> dict of key=value."""
    last = None
    for line in stdout.splitlines():
        if line.startswith("LIVE-CAPTURE "):
            last = line
    if last is None:
        return {}
    return dict(kv.split("=", 1) for kv in last[len("LIVE-CAPTURE "):].split() if "=" in kv)


def ps(*args, timeout=240, env=None):
    """Run proc_snapshot.py as a subprocess -> (rc, stdout, stderr, last-line dict); `env` None = inherit."""
    r = subprocess.run([PY, str(PROC_SNAPSHOT), *map(str, args)], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=timeout, stdin=subprocess.DEVNULL,
                       env=env)
    return r.returncode, r.stdout, r.stderr, parse_last(r.stdout)


def launch(ctx, suite, cmd):
    """Start a long-running target through `launch --case-tag`; returns (tag, pid)."""
    tag = f"livechk-{suite}-{os.getpid()}"
    log = ctx.path(suite + ".log")
    rc, out, err, kv = ps("launch", "--case-tag", tag, "--log", log, "--", *map(str, cmd), timeout=60)
    expect(rc == 0 and kv.get("pid", "").isdigit(), f"{suite}: launch failed rc={rc} {out[-200:]} {err[-200:]}")
    pid = int(kv["pid"])
    ctx.launched.append((pid, tag))
    return tag, pid


def wait_heartbeat(hb, secs=15):
    deadline = time.time() + secs
    while time.time() < deadline:
        v = read_hb(hb)
        if v is not None:
            return v
        time.sleep(0.2)
    return None


def read_hb(hb):
    try:
        return int(Path(hb).read_text().strip())
    except (OSError, ValueError):
        return None


def heartbeat_advances(hb, secs):
    """True when the heartbeat counter rises over `secs` seconds."""
    first = wait_heartbeat(hb, 5)
    if first is None:
        return False
    time.sleep(secs)
    deadline = time.time() + 3
    while time.time() < deadline:
        v = read_hb(hb)
        if v is not None:
            return v > first
        time.sleep(0.1)
    return False


def decode(b):
    if b[:2] in (b"\xff\xfe", b"\xfe\xff") or b[:200].count(b"\x00") > 20:
        return b.decode("utf-16", errors="replace")
    return b.decode("utf-8", errors="replace")


def read_text_files(d, exclude_suffix=(".dmp",)):
    """Concatenate every artifact of a capture dir that is text (raw tool output + summary)."""
    parts = []
    for p in sorted(Path(d).rglob("*")):
        if p.is_file() and p.suffix.lower() not in exclude_suffix and p.stat().st_size < 20_000_000:
            parts.append(decode(p.read_bytes()))
    return "\n".join(parts)


def load_summary(d):
    try:
        return json.loads((Path(d) / "summary.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def all_groups(summary):
    gs = list(summary.get("groups") or [])
    for t in summary.get("targets") or []:
        gs.extend(t.get("groups") or [])
    return gs


def hang_capture(ctx, suite, exe_cmd, extra=()):
    """Launch `exe_cmd` (heartbeat arg appended), wait for it, run `hang --case-tag`; returns (tag, pid, out, rc, kv)."""
    hb = ctx.path(suite + ".hb")
    tag, pid = launch(ctx, suite, [*exe_cmd, hb])
    expect(wait_heartbeat(hb) is not None, f"{suite}: target never wrote its heartbeat")
    out = ctx.path(suite + "-out")
    rc, stdout, stderr, kv = ps("hang", "--case-tag", tag, "--out", out, *extra)
    return tag, pid, out, rc, kv, hb


# ---------------------------------------------------------------- suites

def suite_hang_native(ctx):
    exe = ctx.build("hang")
    _, _, out, rc, kv, _ = hang_capture(ctx, "hang-native", [exe], ["--samples", 3, "--interval", 1])
    expect(rc == 0 and kv.get("status") == "ok", f"hang-native: hang exit {rc} status {kv.get('status')} reason {kv.get('reason')}")
    summary = load_summary(out)
    groups = [g for g in all_groups(summary)
              if g.get("count", 0) >= 4 and "hang_worker" in json.dumps(g.get("top"))]
    expect(groups, f"hang-native: no group of >= 4 threads with hang_worker in {out}")
    blob = read_text_files(out)
    expect(re.search(r"hang\.rs\W{1,3}\d+", blob), "hang-native: no hang.rs file:line frame in the artifacts")
    if WIN:
        dumps = list(Path(out).glob("s*.dmp"))
        expect(len(dumps) >= 3, f"hang-native: expected 3 dumps, found {len(dumps)}")
    else:
        expect(len(list(Path(out).glob("s*"))) >= 3, "hang-native: fewer than 3 sample artifacts")
    print(f"PASS: {MSG['hang-native']}")


def suite_hang_python(ctx):
    py = os.environ.get("LAIATH_PYSPY_TEST_PY") or PY
    _, _, out, rc, kv, _ = hang_capture(ctx, "hang-python", [py, TARGETS / "pyhang.py"],
                                        ["--samples", 2, "--interval", 1])
    expect(rc == 0, f"hang-python: hang exit {rc} status {kv.get('status')} reason {kv.get('reason')}")
    summary = load_summary(out)
    methods = [t.get("method") for t in summary.get("targets") or []]
    expect("py-spy" in methods, f"hang-python: no py-spy target, methods {methods}")
    expect("busy_loop" in read_text_files(out), "hang-python: busy_loop not in the captured stacks")
    print(f"PASS: {MSG['hang-python']}")


def _crash_run(ctx, name, cmd, throw=False):
    out = ctx.path(name + "-out")
    args = ["crash", "--out", out]
    if throw:
        args.append("--throw")
    rc, stdout, stderr, kv = ps(*args, "--", *map(str, cmd))
    return out, rc, kv


def suite_crash(ctx):
    if WIN:
        for key, func in (("crash", "fault_here"), ("crash_abort", "panic_here")):
            mode = "av" if key == "crash" else "abort"
            exe = ctx.build(key)
            out, rc, kv = _crash_run(ctx, mode, [exe, mode])
            expect(rc == 0 and kv.get("status") == "ok", f"crash {mode}: exit {rc} status {kv.get('status')} reason {kv.get('reason')}")
            expect(len(list(Path(out).glob("*.dmp"))) == 1, f"crash {mode}: expected exactly one dump in {out}")
            expect(func in read_text_files(out), f"crash {mode}: analysis does not name {func}")
            if key == "crash":
                rc2, _, _, kv2 = ps("crash", "--out", out, "--", exe, mode)
                expect(rc2 == 4, f"crash: second run on the same --out exited {rc2}, want 4")
    else:
        exe = ctx.build("crash")
        out, rc, kv = _crash_run(ctx, "av", [exe, "av"])
        expect(rc == 0 and kv.get("status") == "ok", f"crash av: exit {rc} status {kv.get('status')} reason {kv.get('reason')}")
        blob = read_text_files(out)
        expect("fault_here" in blob and "SIGSEGV" in blob, "crash av: gdb bt does not name fault_here at SIGSEGV")
        rc2, _, _, _ = ps("crash", "--out", out, "--", exe, "av")
        expect(rc2 == 4, f"crash: second run on the same --out exited {rc2}, want 4")
    print(f"PASS: {MSG['crash']}")


def suite_throw(ctx):
    if WIN:
        exe = ctx.build("crash")
        out, rc, kv = _crash_run(ctx, "throw", [exe, "throw"], throw=True)
        expect(rc == 0 and kv.get("status") == "ok", f"throw: exit {rc} status {kv.get('status')} reason {kv.get('reason')}")
        expect(len(list(Path(out).glob("*.dmp"))) == 1, f"throw: expected exactly one dump in {out}")
        expect("raise_cxx_like" in read_text_files(out), "throw: analysis does not name raise_cxx_like")
    else:
        exe = ctx.build("thrower")
        out, rc, kv = _crash_run(ctx, "throw", [exe])
        expect(rc == 0 and kv.get("status") == "ok", f"throw: exit {rc} status {kv.get('status')} reason {kv.get('reason')}")
        blob = read_text_files(out)
        expect("__cxa_throw" in blob and "fake_gpu_free" in blob, "throw: bt lacks __cxa_throw or fake_gpu_free")
    print(f"PASS: {MSG['throw']}")


def suite_failed_attach(ctx):
    exe = ctx.build("hang")
    if WIN:
        hb = ctx.path("fa.hb")
        _, pid = launch(ctx, "failed-attach", [exe, hb])
        expect(wait_heartbeat(hb) is not None, "failed-attach: target never wrote its heartbeat")
        kill_pid(pid)
        expect(wait_dead(pid), "failed-attach: target did not exit")
        out = ctx.path("fa-out")
        rc, _, _, kv = ps("hang", "--tree", pid, "--out", out)
        expect(rc in (3, 4) and kv.get("status") not in (None, "ok"),
               f"failed-attach: exit {rc} status {kv.get('status')} for a dead pid")
    else:
        tag, pid, out, rc, kv, _ = hang_capture(ctx, "failed-attach", [exe],
                                                ["--samples", 1, "--attach-timeout", 5])
        expect(rc == 3 and kv.get("status") in ("partial", "failed"),
               f"failed-attach: exit {rc} status {kv.get('status')}, want 3 (no SYS_PTRACE)")
        targets = load_summary(out).get("targets") or []
        expect(targets and all(t.get("attach") == "failed" and t.get("attach_reason") for t in targets),
               f"failed-attach: targets not reported attach failed with a reason: {targets}")
        pre_rc, pre_out, _, _ = ps("preflight", "--json", timeout=60)
        expect("no-cap-sys-ptrace" in pre_out, "failed-attach: preflight did not say no-cap-sys-ptrace")
        files = [p for p in Path(out).rglob("*") if p.is_file() and not p.name.startswith("summary.")]
        expect(files, "failed-attach: no /proc evidence kept")
    print(f"PASS: {MSG['failed-attach']}")


def suite_timeout_leaves_running(ctx):
    exe = ctx.build("hang")
    if WIN:
        extra = ["--win-method", "live", "--attach-timeout", 1, "--samples", 1]
        secs = 3
    else:
        extra = ["--attach-timeout", 0.2, "--samples", 1]
        secs = 2
    _, pid, out, rc, kv, hb = hang_capture(ctx, "timeout-leaves-running", [exe], extra)
    expect(rc in (0, 3), f"timeout-leaves-running: hang exit {rc} reason {kv.get('reason')}")
    expect(pid_alive(pid), "timeout-leaves-running: target died")
    if not WIN:
        time.sleep(secs)
        states = []
        for st in Path(f"/proc/{pid}/task").glob("*/stat"):
            try:
                states.append(st.read_text().rsplit(")", 1)[1].split()[0])
            except (OSError, IndexError):
                pass
        expect(states and not any(s in ("t", "T") for s in states),
               f"timeout-leaves-running: thread states {states}")
        secs = 1
    expect(heartbeat_advances(hb, secs), "timeout-leaves-running: heartbeat did not advance")
    print(f"PASS: {MSG['timeout-leaves-running']}")


def suite_gpu_none(ctx):
    out = ctx.path("gpu-out")
    rc, stdout, stderr, kv = ps("gpu", "--since", int(time.time()), "--out", out)
    expect(rc == 0 and kv.get("kind") == "gpu" and kv.get("status") == "none" and "Traceback" not in stderr,
           f"gpu-none: exit {rc} status {kv.get('status')} stderr {stderr[-200:]}")
    print(f"PASS: {MSG['gpu-none']}")


def suite_nonroot(ctx):
    expect(os.getuid() != 0, "nonroot: runner is root, start the container with --user 1000:1000")
    pre_rc, pre_out, _, _ = ps("preflight", "--json", timeout=60)
    expect("/opt/harness-ptrace/bin" in pre_out, "nonroot: preflight did not pick /opt/harness-ptrace/bin")
    exe = ctx.build("hang")
    _, _, out, rc, kv, _ = hang_capture(ctx, "nonroot", [exe], ["--samples", 1, "--interval", 1])
    expect(rc == 0 and kv.get("status") == "ok", f"nonroot: hang exit {rc} status {kv.get('status')} reason {kv.get('reason')}")
    expect("hang_worker" in read_text_files(out), "nonroot: no hang_worker stacks")
    print(f"PASS: {MSG['nonroot']}")


# ------------------------------------------------ autoinstall suites (task dbg-tools-autoinstall)
# Every suite below runs proc_snapshot.py with a CHILD ENV whose user dirs point at a fresh temp root under
# ctx.tmp, so the installers (procdump download, pip --user, apt marker) never touch the user's real tool dirs or
# profile. Linux suites are meant for the throwaway lst-ai-* containers of scenarios/lnx_autoinstall.sh.
# Nothing here loops: each suite makes a fixed, small number of proc_snapshot.py runs, each with a hard timeout.

AI_WIN_TOOLS = ["procdump", "py-spy"]
AI_LNX_TOOLS = ["gdb", "eu-stack", "ps", "py-spy"]
AI_TOOLS = AI_WIN_TOOLS if WIN else AI_LNX_TOOLS
AI_FIRST = AI_TOOLS[0]  # procdump (Windows) / gdb (Linux): the tool the offline/slow rows watch
AI_BUDGET = None if WIN else 240  # Linux: the first apt-get update may exceed the default 60 s cap
AI_PROXY_NAMES = ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy")
AI_STRIP = ("LAIATH_PROCDUMP", "LAIATH_PYSPY", "LAIATH_CDB", "LAIATH_PYSPY_TEST_PY", "LAIATH_DBG_AUTOINSTALL",
            "LAIATH_DBG_INSTALL_CAP", "NO_PROXY", "no_proxy")
_AI_LINE = re.compile(r"^AUTOINSTALL tool=(\S+) result=(\S+) reason=(\S+) secs=(\S+)", re.M)
_CHILD_RESOLVE = (
    "import sys, json, shutil\n"
    "sys.path.insert(0, sys.argv[1])\n"
    "names = sys.argv[2:]\n"
    "if sys.platform == 'win32':\n"
    "    import capture_windows as m\n"
    "    out = {n: m.resolve_tool(n) for n in names}\n"
    "else:\n"
    "    import capture_linux as m\n"
    "    w = getattr(m, '_which', shutil.which)\n"
    "    out = {n: w(n) for n in names}\n"
    "print(json.dumps(out))\n")


def check(cond, ok, fail):
    """expect() with separate PASS and FAIL texts."""
    if not cond:
        print(f"FAIL: {fail}", file=sys.stderr)
        sys.exit(1)
    print(f"PASS: {ok}")


def ai_echo(label, stdout="", **vals):
    """Decision echo: the raw AUTOINSTALL / LIVE-CAPTURE lines of a capture run and the values a verdict reads,
    printed before the check() that judges them."""
    for ln in (stdout or "").splitlines():
        if ln.startswith(("AUTOINSTALL tool=", "LIVE-CAPTURE")):
            print(f"AI-RAW {label} {ln}")
    for k, v in vals.items():
        print(f"AI-VAL {label} {k}={v}")


def ai_env(ctx, suite, proxy=None, switch=None, home_userbase=False):
    """Child env for an autoinstall suite -> (env, info) with the user dirs redirected under a fresh temp root.

    Windows: LOCALAPPDATA=<root>/la, APPDATA=<root>/ad. Linux: HOME / XDG_CACHE_HOME / PYTHONUSERBASE under the
    root (`home_userbase`: PYTHONUSERBASE unset, so the user base is <HOME>/.local). The tool-location overrides
    and the autoinstall switch are removed; then `proxy` (all four names) and `switch` are applied."""
    root = ctx.tmp / f"airoot-{suite}"
    root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    for k in AI_STRIP:
        env.pop(k, None)
    if WIN:
        la, ad = root / "la", root / "ad"
        la.mkdir(exist_ok=True)
        ad.mkdir(exist_ok=True)
        env["LOCALAPPDATA"], env["APPDATA"] = str(la), str(ad)
        info = {"root": root, "appdata": ad, "tooldir": la / "laiath-dbgtools",
                "marker_dir": la / "laiath-dbgtools" / "autoinstall"}
    else:
        home, cache = root / "home", root / "cache"
        home.mkdir(exist_ok=True)
        cache.mkdir(exist_ok=True)
        env["HOME"], env["XDG_CACHE_HOME"] = str(home), str(cache)
        if home_userbase:
            env.pop("PYTHONUSERBASE", None)
        else:
            env["PYTHONUSERBASE"] = str(root / "ub")
        info = {"root": root, "home": home, "marker_dir": cache / "laiath-dbgtools" / "autoinstall"}
    if proxy:
        for k in AI_PROXY_NAMES:
            env[k] = proxy
    if switch is not None:
        env["LAIATH_DBG_AUTOINSTALL"] = switch
    return env, info


def child_resolve(env, names):
    """{name: path|None} as capture_windows.resolve_tool / capture_linux._which resolve it inside `env`."""
    r = subprocess.run([PY, "-c", _CHILD_RESOLVE, str(HERE.parent), *names], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=120, stdin=subprocess.DEVNULL, env=env)
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        expect(False, f"child resolve failed rc={r.returncode}: {(r.stdout + r.stderr)[-300:]}")


def ai_prestate(env, suite, tools=None):
    """Step 1: the tools are hidden in the child env. Windows: cdb must resolve and is pinned via LAIATH_CDB
    (RT-04: unresolved -> SKIP + exit 75 before any hang run, so winget never starts)."""
    tools = tools or AI_TOOLS
    if WIN:
        cdb = child_resolve(env, ["cdb"]).get("cdb")
        if not cdb:
            print(f"SKIP: {suite} cdb unresolved")
            sys.exit(75)
        env["LAIATH_CDB"] = cdb
    got = child_resolve(env, tools)
    shown = {k: v for k, v in got.items() if v}
    check(not shown, f"{suite}: pre-state hidden", f"{suite}: pre-state not hidden: {shown}")


def ai_parse(stdout):
    """{tool: {result, reason, secs}} from the AUTOINSTALL lines (the last line of a tool wins)."""
    return {m.group(1): {"result": m.group(2), "reason": m.group(3), "secs": m.group(4)}
            for m in _AI_LINE.finditer(stdout)}


def ai_launch(ctx, suite, native=True, python=False):
    """Launch hang.rs and/or pyhang.py under ONE case tag (pidfile lists both) -> tag."""
    tag = None
    if native:
        hb = ctx.path(suite + ".hb")
        tag, _ = launch(ctx, suite, [ctx.build("hang"), hb])
        expect(wait_heartbeat(hb) is not None, f"{suite}: hang target never wrote its heartbeat")
    if python:
        hb = ctx.path(suite + "py.hb")
        tag, _ = launch(ctx, suite, [PY, TARGETS / "pyhang.py", hb])
        expect(wait_heartbeat(hb) is not None, f"{suite}: pyhang target never wrote its heartbeat")
    return tag


def ai_run(ctx, suite, tag, env, name, budget=None, attach=None, samples=3, interval=1):
    """One `proc_snapshot.py hang` in the child env, stdout kept (RT-11); timeout = budget + 60 s.
    -> (rc, stdout, kv, out dir, wall seconds)."""
    out = ctx.path(f"{suite}-{name}-out")
    args = ["hang", "--case-tag", tag, "--out", out, "--samples", samples, "--interval", interval]
    eff = budget if budget else 90
    if budget:
        args += ["--budget", budget]
    if attach is not None:
        args += ["--attach-timeout", attach]
    t0 = time.monotonic()
    try:
        rc, stdout, _stderr, kv = ps(*args, env=env, timeout=eff + 60)
    except subprocess.TimeoutExpired:
        expect(False, f"{suite}: hang {name} exceeded its {eff + 60} s hard timeout")
    return rc, stdout, kv, out, time.monotonic() - t0


def ai_marker(a, tool):
    return Path(a["marker_dir"]) / f"{tool}.json"


def _marker_result(path):
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("result")
    except (OSError, ValueError):
        return None


def native_groups(out):
    return [g for g in all_groups(load_summary(out))
            if g.get("count", 0) >= 4 and "hang_worker" in json.dumps(g.get("top"))]


def suite_ai_canary(ctx):
    r = subprocess.run(["rustc", "--version"], capture_output=True, text=True, timeout=60,
                       stdin=subprocess.DEVNULL)
    expect(r.returncode == 0 and r.stdout.split()[1:2] != [], f"ai-canary: rustc --version rc={r.returncode} {r.stderr[-200:]}")
    rustc = r.stdout.split()[1]
    sys.path.insert(0, str(HERE.parent))
    import capture_windows
    cdb = capture_windows.resolve_tool("cdb")
    expect(cdb and re.match(r"[A-Za-z]:", cdb), f"ai-canary: cdb does not resolve ({cdb})")
    w = subprocess.run(["winget", "--version"], capture_output=True, text=True, timeout=60,
                       stdin=subprocess.DEVNULL)
    expect(w.returncode == 0 and w.stdout.strip(), f"ai-canary: winget --version rc={w.returncode} {w.stderr[-200:]}")
    winget = w.stdout.strip().splitlines()[0]
    codes = {}
    for key, url, method in (("sysinternals", "https://download.sysinternals.com/files/Procdump.zip", "HEAD"),
                             ("pypi", "https://pypi.org/simple/py-spy/", "GET")):
        req = urllib.request.Request(url, method=method, headers={"User-Agent": "laiath-live-check"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                codes[key] = resp.status
                resp.read(1024)
        except Exception as e:  # network down / proxy refusal: report, do not guess
            expect(False, f"ai-canary: {method} {url} through the env proxy failed: {e}")
    expect(codes["sysinternals"] == 200 and codes["pypi"] == 200, f"ai-canary: status codes {codes}")
    print(f"AI-CANARY ok rustc={rustc} cdb={cdb} winget={winget} sysinternals={codes['sysinternals']} pypi={codes['pypi']}")


def suite_autoinstall(ctx):
    env, a = ai_env(ctx, "autoinstall")
    ai_prestate(env, "autoinstall")
    tag = ai_launch(ctx, "autoinstall", native=True, python=True)
    rc, stdout, kv, out, wall = ai_run(ctx, "autoinstall", tag, env, "hang", budget=AI_BUDGET)
    lines = ai_parse(stdout)
    summary = load_summary(out)
    all_methods = [t.get("method") for t in summary.get("targets") or []]
    state = f"rc={rc} kv={kv} lines={lines}"
    if WIN:
        pd = list(Path(a["tooldir"]).glob("procdump*.exe"))
        ai_echo("autoinstall procdump", stdout, procdump_line=lines.get("procdump"), cdb_line=lines.get("cdb"),
                procdump_files=pd)
        check(lines.get("procdump", {}).get("result") == "installed" and "cdb" not in lines and pd,
              "autoinstall: procdump installed",
              f"autoinstall: procdump not installed or cdb line present ({state}; files {pd})")
        py = list(Path(a["appdata"]).glob("Python/Python*/Scripts/py-spy.exe"))
        ai_echo("autoinstall py-spy", stdout, py_spy_line=lines.get("py-spy"), py_spy_files=py)
        check(lines.get("py-spy", {}).get("result") == "installed" and py,
              "autoinstall: py-spy installed", f"autoinstall: py-spy not installed ({state}; files {py})")
    else:
        ai_echo("autoinstall gdb", stdout, gdb=lines.get("gdb"), eu_stack=lines.get("eu-stack"), ps=lines.get("ps"))
        check(all(lines.get(t, {}).get("result") == "installed" for t in ("gdb", "eu-stack", "ps")),
              "autoinstall: gdb installed", f"autoinstall: gdb/eu-stack/ps not all installed ({state})")
        ai_echo("autoinstall py-spy", stdout, py_spy_line=lines.get("py-spy"))
        check(lines.get("py-spy", {}).get("result") == "installed",
              "autoinstall: py-spy installed", f"autoinstall: py-spy not installed ({state})")
    native_ok = (("dump" in all_methods) if WIN else any(m in ("gdb", "eu-stack") for m in all_methods))
    ai_echo("autoinstall capture", stdout, rc=rc, kv=kv, methods=all_methods, native_groups=len(native_groups(out)),
            native_ok=native_ok, busy_loop_in_output="busy_loop" in read_text_files(out), wall=f"{wall:.1f}s")
    check(rc == 0 and kv.get("kind") == "hang" and kv.get("status") == "ok" and native_groups(out)
          and native_ok and "py-spy" in all_methods and "busy_loop" in read_text_files(out),
          "autoinstall: capture used installed tools",
          f"autoinstall: capture did not use the installed tools (rc {rc}, {kv}, methods {all_methods}, "
          f"hang_worker groups {len(native_groups(out))}, wall {wall:.0f}s)")
    rc2, stdout2, _e, kv2 = ps("preflight", env=env, timeout=180)
    again = ai_parse(stdout2)
    ai_echo("autoinstall preflight2", stdout2, rc=rc2, again=again)
    check(not [t for t in AI_TOOLS if t in again], "autoinstall: second preflight no install",
          f"autoinstall: second preflight printed AUTOINSTALL lines {again}")


def suite_autoinstall_offline(ctx):
    # Windows: a dead proxy; Linux: the driver runs this suite in a --network none container (no proxy env passed)
    env, a = ai_env(ctx, "autoinstall-offline", proxy="http://127.0.0.1:9" if WIN else None)
    ai_prestate(env, "autoinstall-offline")
    tag = ai_launch(ctx, "autoinstall-offline", native=True)
    first = AI_FIRST
    rc1, out1, kv1, _d1, _w1 = ai_run(ctx, "autoinstall-offline", tag, env, "run1", budget=AI_BUDGET)
    marker = ai_marker(a, first)
    mtime = marker.stat().st_mtime_ns if marker.is_file() else None
    rc2, out2, kv2, _d2, _w2 = ai_run(ctx, "autoinstall-offline", tag, env, "run2", budget=AI_BUDGET)
    mtime2 = marker.stat().st_mtime_ns if marker.is_file() else None
    off_env = dict(env)
    off_env["LAIATH_DBG_AUTOINSTALL"] = "0"
    rc3, out3, kv3, _d3, _w3 = ai_run(ctx, "autoinstall-offline", tag, off_env, "off", budget=AI_BUDGET)
    l1, l2 = ai_parse(out1).get(first, {}), ai_parse(out2).get(first, {})
    ai_echo("autoinstall-offline run1", out1, first_tool=first, line=l1, kv=kv1, rc=rc1)
    check(l1.get("result") == "failed" and l1.get("reason") == "network" and kv1.get("kind") == "hang",
          "autoinstall-offline: failed network",
          f"autoinstall-offline: first run line {l1}, LIVE-CAPTURE {kv1}")
    ai_echo("autoinstall-offline off", out3, rc_run1=rc1, rc_off=rc3, kv_run1=kv1, kv_off=kv3)
    check(rc1 == rc3 and kv3.get("kind") == "hang",
          "autoinstall-offline: capture not failed by install",
          f"autoinstall-offline: exit {rc1} with install vs {rc3} with the switch off ({kv1} / {kv3})")
    ai_echo("autoinstall-offline run2", out2, first_tool=first, line=l2, kv=kv2, rc=rc2, marker=marker,
            marker_mtime_run1=mtime, marker_mtime_run2=mtime2)
    check(l2.get("result") == "skipped" and l2.get("reason") == "marker" and l2.get("secs") == "0.0"
          and mtime is not None and mtime == mtime2,
          "autoinstall-offline: marker skip",
          f"autoinstall-offline: second run line {l2}, marker mtime {mtime} -> {mtime2}")


def suite_autoinstall_disabled(ctx):
    env, a = ai_env(ctx, "autoinstall-disabled", switch="0")
    ai_prestate(env, "autoinstall-disabled")
    tag = ai_launch(ctx, "autoinstall-disabled", native=True)
    rc, stdout, kv, _out, _w = ai_run(ctx, "autoinstall-disabled", tag, env, "hang")
    lines = ai_parse(stdout)
    bad = {t: lines.get(t) for t in AI_TOOLS
           if lines.get(t, {}).get("result") != "disabled" or lines.get(t, {}).get("reason") != "disabled"}
    after = {k: v for k, v in child_resolve(env, AI_TOOLS).items() if v}
    ai_echo("autoinstall-disabled", stdout, rc=rc, kv=kv, lines=lines, bad=bad,
            marker_dir_exists=Path(a["marker_dir"]).exists(), resolved_after=after)
    check(not bad and not Path(a["marker_dir"]).exists() and not after and kv.get("kind") == "hang",
          "autoinstall-disabled: disabled",
          f"autoinstall-disabled: not disabled for {bad}; marker dir exists {Path(a['marker_dir']).exists()}; "
          f"resolved after {after}; LIVE-CAPTURE {kv}")


class _SilentProxy:
    """Local TCP listener that accepts connections and never answers (the proxy of autoinstall-slow)."""

    def __init__(self):
        self.srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.srv.bind(("127.0.0.1", 0))
        self.srv.listen(16)
        self.srv.settimeout(0.5)
        self.port = self.srv.getsockname()[1]
        self.conns = []
        self.stop = False
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _loop(self):
        while not self.stop:  # bounded by close(): the flag is set and the loop wakes every 0.5 s
            try:
                conn, _ = self.srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            self.conns.append(conn)

    def close(self):
        self.stop = True
        self.th.join(5)
        for c in self.conns:
            try:
                c.close()
            except OSError:
                pass
        self.srv.close()


def suite_autoinstall_slow(ctx):
    proxy = _SilentProxy()
    try:
        env, a = ai_env(ctx, "autoinstall-slow", proxy=f"http://127.0.0.1:{proxy.port}")
        ai_prestate(env, "autoinstall-slow")
        tag = ai_launch(ctx, "autoinstall-slow", native=True)
        rc, stdout, kv, _out, wall = ai_run(ctx, "autoinstall-slow", tag, env, "hang", budget=30, attach=5)
    finally:
        proxy.close()
    line = ai_parse(stdout).get("procdump", {})
    try:
        secs = float(line.get("secs", "nan"))
    except ValueError:
        secs = float("nan")
    ai_echo("autoinstall-slow", stdout, rc=rc, kv=kv, procdump_line=line, line_secs=secs, wall=f"{wall:.1f}s")
    check(wall <= 35 and line.get("result") == "failed" and line.get("reason") in ("timeout", "budget")
          and secs <= 20 and kv.get("kind") == "hang",
          "autoinstall-slow: install cut inside budget",
          f"autoinstall-slow: wall {wall:.1f}s (want <= 35), procdump line {line}, LIVE-CAPTURE {kv}")


def suite_autoinstall_nonroot(ctx):
    expect(os.getuid() != 0, "autoinstall-nonroot: runner is root, start the container with --user 1000:1000")
    env, a = ai_env(ctx, "autoinstall-nonroot", home_userbase=True)
    ai_prestate(env, "autoinstall-nonroot")
    tag = ai_launch(ctx, "autoinstall-nonroot", native=True)
    rc, stdout, kv, out, wall = ai_run(ctx, "autoinstall-nonroot", tag, env, "hang", budget=AI_BUDGET)
    lines = ai_parse(stdout)
    tools = ((load_summary(out).get("preflight") or {}).get("autoinstall") or {}).get("tools") or {}
    details = " ".join(str(t.get("detail", "")) for t in tools.values())
    py = child_resolve(env, ["py-spy"]).get("py-spy")
    want_dir = str(a["home"] / ".local" / "bin")
    on_path = want_dir in env.get("PATH", "").split(os.pathsep)
    gdb = lines.get("gdb", {})
    ai_echo("autoinstall-nonroot", stdout, rc=rc, kv=kv, gdb_line=gdb, py_spy_line=lines.get("py-spy"),
            py_spy_resolved=py, want_dir=want_dir, want_dir_on_path=on_path, details=details[:300],
            apt_get_in_details="apt-get" in details, sudo_in_details="sudo" in details)
    check(gdb.get("result") == "failed" and gdb.get("reason") == "no-root"
          and lines.get("py-spy", {}).get("result") == "installed"
          and py and os.path.dirname(py) == want_dir and not on_path
          and "apt-get" not in details and "sudo" not in details and kv.get("kind") == "hang",
          "autoinstall-nonroot: no-root and py-spy",
          f"autoinstall-nonroot: lines {lines}, py-spy resolves to {py} (want dir {want_dir}, on PATH {on_path}), "
          f"details {details[:300]!r}, LIVE-CAPTURE {kv}")


def _procs_with(needle):
    """pids whose /proc/<pid>/cmdline (NULs as spaces) contains `needle` (procps is absent in the image)."""
    hits = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            cl = (d / "cmdline").read_bytes().replace(b"\0", b" ")
        except OSError:
            continue
        if needle in cl:
            hits.append(d.name)
    return hits


def _marker_consistent(a, lines):
    """K3: installed -> file result installed; failed/budget -> no file; other failed -> file result failed;
    never a started-only file. -> list of problems."""
    bad = []
    for t, l in lines.items():
        f = ai_marker(a, t)
        res = _marker_result(f) if f.is_file() else None
        if l["result"] == "installed":
            ok = res == "installed"
        elif l["result"] == "failed" and l["reason"] == "budget":
            ok = not f.exists()
        elif l["result"] == "failed":
            ok = res == "failed"
        else:
            ok = False
        if not ok:
            bad.append(f"{t}: line {l} marker {res if f.exists() else 'absent'}")
    mdir = Path(a["marker_dir"])
    if mdir.is_dir():
        bad += [f"{p.name}: started-only marker left" for p in mdir.glob("*.json") if _marker_result(p) == "started"]
    return bad


def suite_autoinstall_default(ctx):
    expect(os.getuid() == 0, "autoinstall-default: runner must be root (root-default container)")
    # step 1: a fake apt-get that sleeps first on PATH; default --budget 90 / --attach-timeout 20 (cap 60)
    fake = ctx.tmp / "fakebin"
    fake.mkdir(exist_ok=True)
    (fake / "apt-get").write_text("#!/bin/sh\nsleep 1000\n", encoding="utf-8")
    (fake / "apt-get").chmod(0o755)
    env1, a1 = ai_env(ctx, "autoinstall-default-stalled")
    env1["PATH"] = str(fake) + os.pathsep + env1.get("PATH", "")
    ai_prestate(env1, "autoinstall-default", tools=["gdb", "eu-stack", "ps"])
    tag = ai_launch(ctx, "autoinstall-default", native=True)
    rc1, out1, kv1, _d1, wall1 = ai_run(ctx, "autoinstall-default", tag, env1, "stalled")
    l1 = ai_parse(out1).get("gdb", {})
    gdb_marker = _marker_result(ai_marker(a1, "gdb")) if ai_marker(a1, "gdb").is_file() else None
    started = [p.name for p in Path(a1["marker_dir"]).glob("*.json") if _marker_result(p) == "started"] \
        if Path(a1["marker_dir"]).is_dir() else []
    left = _procs_with(b"sleep 1000")
    ai_echo("autoinstall-default stalled", out1, rc=rc1, kv=kv1, wall=f"{wall1:.1f}s", gdb_line=l1,
            gdb_marker=gdb_marker, started_only=started, leftover_sleep_pids=left)
    check(wall1 <= 95 and l1.get("result") == "failed" and l1.get("reason") == "timeout"
          and gdb_marker == "failed" and not started and kv1.get("kind") == "hang" and not left,
          "autoinstall-default: stalled apt cut at cap",
          f"autoinstall-default: stalled run wall {wall1:.1f}s (want <= 95), gdb line {l1}, gdb marker {gdb_marker}, "
          f"started-only {started}, LIVE-CAPTURE {kv1}, leftover sleep 1000 pids {left}")
    # step 2: the real apt-get with a fresh XDG_CACHE_HOME, same default args
    env2, a2 = ai_env(ctx, "autoinstall-default-real")
    rc2, out2, kv2, _d2, wall2 = ai_run(ctx, "autoinstall-default", tag, env2, "real")
    lines2 = ai_parse(out2)
    g2 = lines2.get("gdb", {})
    gdb_ok = g2.get("result") == "installed" or (g2.get("result") == "failed" and g2.get("reason") in ("timeout", "budget"))
    bad = _marker_consistent(a2, lines2)
    ai_echo("autoinstall-default real", out2, rc=rc2, kv=kv2, wall=f"{wall2:.1f}s", gdb_line=g2, gdb_ok=gdb_ok,
            marker_problems=bad)
    check(wall2 <= 95 and kv2.get("kind") == "hang" and gdb_ok and not bad,
          "autoinstall-default: real apt within default budget",
          f"autoinstall-default: real run wall {wall2:.1f}s (want <= 95), gdb line {g2}, LIVE-CAPTURE {kv2}, "
          f"marker problems {bad}")


# ---------------------------------------------------------------- provision / moment (task harness-live-capture-hang)

def suite_provision(ctx):
    """D20/D21/D22 on whatever host state the case shell prepared: capture a hung python target, judge the result.
    Env: LAIATH_PROVISION_EXPECT_MODE (preflight.mode), LAIATH_PROVISION_EXPECT_INSTALL (<tool>:<result>)."""
    want_mode = os.environ.get("LAIATH_PROVISION_EXPECT_MODE") or None
    want_install = os.environ.get("LAIATH_PROVISION_EXPECT_INSTALL") or None
    entry, want_result = "cap-copies", None
    if want_install:
        entry, _, want_result = want_install.partition(":")
        want_result = want_result or None
    # LAIATH_DBG_AUTOINSTALL stays as the case shell set it (unset = on, autoinstall.py _enabled).
    _, pid_target, out, rc, kv, _ = hang_capture(ctx, "provision", [PY, TARGETS / "pyhang.py"],
                                                 ["--samples", 2, "--interval", 1])
    summary = load_summary(out)
    pf = summary.get("preflight") or {}
    mode = pf.get("mode")
    tools = (pf.get("autoinstall") or {}).get("tools") or {}
    result = (tools.get(entry) or {}).get("result", "absent")
    frames = sum(len(th.get("top") or [])
                 for t in summary.get("targets") or [] if t.get("pid") == pid_target
                 for th in t.get("threads") or [])
    ai_echo("provision", "", rc=rc, status=kv.get("status"), reason=kv.get("reason"), mode=mode,
            preflight_reason=pf.get("reason"), install=f"{entry}:{result}", frames=frames)
    why = []
    if kv.get("status") != "ok":
        why.append(f"LIVE-CAPTURE status={kv.get('status')} reason={kv.get('reason')}")
    if frames == 0:
        why.append("no frames for the hung target")
    if want_mode and mode != want_mode:
        why.append(f"preflight.mode={mode} (want {want_mode}; preflight reason {pf.get('reason')})")
    if want_result and result != want_result:
        why.append(f"install {entry}:{result} (want {entry}:{want_result}; reason {(tools.get(entry) or {}).get('reason')})")
    check(not why, f"provision: mode={mode} install={entry}:{result} frames={frames}",
          f"provision: mode={mode} install={entry}:{result} frames={frames}: " + "; ".join(why))


def _load_deadline_target():
    import importlib.util
    spec = importlib.util.spec_from_file_location("lc_deadline_target", TARGETS / "deadline.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def suite_moment(ctx):
    """D39 optional attach: a bt-all probe armed at the failure handler dumps every thread after the miss."""
    loc = _load_deadline_target().MOMENT_LOC
    tag = f"lc-moment-{time.strftime('%Y%m%dT%H%M%S')}-{os.getpid()}"
    log = ctx.path("moment.log")
    # arm-after 20 s: the probe below attaches during that sleep (bounded: the target exits itself after the miss).
    rc, out_l, err_l, kv_l = ps("launch", "--case-tag", tag, "--log", log, "--", PY, TARGETS / "deadline.py",
                                "--arm-after", 20, timeout=60)
    expect(rc == 0 and kv_l.get("pid", "").isdigit(), f"moment: launch failed rc={rc} {out_l[-200:]} {err_l[-200:]}")
    ctx.launched.append((int(kv_l["pid"]), tag))
    out = ctx.path("moment-out")
    rc, stdout, stderr, kv = ps("probe", "--case-tag", tag, "--at", loc, "--bt-all", "--max-hits", 1,
                                "--duration", 60, "--out", out)
    summary = load_summary(out)
    hits = summary.get("hits")
    moments = summary.get("moments") or []
    threads = (moments[0].get("threads") if moments else None) or 0
    try:
        text = (Path(out) / "moment-1.txt").read_text(encoding="utf-8", errors="replace")
    except OSError:
        text = ""
    sleepers = ("SleepEx", "NtDelayExecution") if WIN else ("usleep", "nanosleep", "clock_nanosleep")
    worker = any(s in text for s in sleepers)
    ai_echo("moment", stdout, rc=rc, loc=loc, hits=hits, threads=threads, moment_file_bytes=len(text),
            probe_hit="PROBE-HIT" in text, worker_frame=worker)
    why = []
    if hits != 1:
        why.append(f"hits={hits} (want 1; probe status={kv.get('status')} reason={kv.get('reason')} end={kv.get('end')})")
    if "PROBE-HIT" not in text:
        why.append("moment-1.txt holds no PROBE-HIT line")
    if threads < 2:
        why.append(f"threads={threads} (want >= 2)")
    if not worker:
        why.append(f"no worker sleep frame {sleepers} in moment-1.txt")
    check(not why, f"moment: hits=1 threads={threads} worker_frame=yes",
          f"moment: hits={hits} threads={threads} worker_frame={'yes' if worker else 'no'}: " + "; ".join(why))


RUN = {
    "provision": suite_provision,
    "moment": suite_moment,
    "hang-native": suite_hang_native,
    "hang-python": suite_hang_python,
    "crash": suite_crash,
    "throw": suite_throw,
    "failed-attach": suite_failed_attach,
    "timeout-leaves-running": suite_timeout_leaves_running,
    "gpu-none": suite_gpu_none,
    "nonroot": suite_nonroot,
    "ai-canary": suite_ai_canary,
    "autoinstall": suite_autoinstall,
    "autoinstall-offline": suite_autoinstall_offline,
    "autoinstall-disabled": suite_autoinstall_disabled,
    "autoinstall-slow": suite_autoinstall_slow,
    "autoinstall-nonroot": suite_autoinstall_nonroot,
    "autoinstall-default": suite_autoinstall_default,
}


def main():
    args = sys.argv[1:]
    if args == ["--list"]:
        print("\n".join(SUITES))
        return
    suites = args
    bad = [s for s in suites if s not in RUN]
    if not suites or bad:
        print(f"usage: live_check.py {'|'.join(SUITES)} | --list  (unknown: {bad})", file=sys.stderr)
        sys.exit(2)
    ctx = Ctx()
    ran = []
    try:
        for s in suites:
            if WIN and s in LINUX_ONLY:
                print(f"SKIP: {s} linux-only")
                continue
            if not WIN and s in WIN_ONLY:
                print(f"SKIP: {s} windows-only")
                continue
            RUN[s](ctx)
            ran.append(s)
    finally:
        ctx.close()
    print(f"ALL LIVE OK: {' '.join(ran)}")


if __name__ == "__main__":
    main()
