# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Windows live-process capture: hang (procdump dumps + offline cdb, live cdb -pv fallback,
py-spy for Python targets) and crash (procdump -e under the launched exe + cdb !analyze).

Safety rules (plan.md C2, DA-4, DA-5):
  * attach success is decided from the tool output text via stacks.attach_failed, never from rc alone;
  * a live `cdb -pv` that outlives --attach-timeout is only terminate()d and is ALWAYS followed by
    `cdb -pv -p PID -c "~*m;q"` (resume every thread of the target), recorded as `resumed: true`;
  * only read-only registry/elevation probes here; no admin call, no registry write.

Every external call goes through `runner(argv, timeout) -> (rc, out_bytes)` (rc None = outlived the
timeout); tests replace it.  Stdlib only; flat imports (`import stacks`).
"""
import ctypes
import functools
import glob
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import stacks

DEFAULT_ATTACH_TIMEOUT = 20.0
_SYM_CACHE = r"srv*%USERPROFILE%\symcache*https://msdl.microsoft.com/download/symbols"
_ANALYSIS_TIMEOUT = 120

# name -> (env var, executable names)
_TOOLS = {
    "cdb": ("LAIATH_CDB", ["cdb.exe"]),
    "procdump": ("LAIATH_PROCDUMP", ["procdump64.exe", "procdump.exe"]),
    "py-spy": ("LAIATH_PYSPY", ["py-spy.exe"]),
}


# ------------------------------------------------------------- tool lookup

def _which(name):
    return shutil.which(name)


@functools.lru_cache(maxsize=1)
def _appx_windbg_dirs():
    """WinDbg package dirs from the appx database (WindowsApps itself is often unreadable)."""
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-AppxPackage Microsoft.WinDbg* | Select-Object -ExpandProperty InstallLocation)"],
            capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL).stdout
    except (OSError, subprocess.SubprocessError):
        return ()
    dirs = []
    for line in out.splitlines():
        line = line.strip()
        if line:
            dirs += [os.path.join(line, "amd64"), line]
    return tuple(dirs)


def resolve_tool(name):
    """Path of cdb / procdump / py-spy or None (plan.md C3 order: env, PATH, laiath-dbgtools, WinDbg package dir)."""
    name = {"procdump64": "procdump", "pyspy": "py-spy"}.get(name, name)
    env_var, exes = _TOOLS[name]
    env = os.environ.get(env_var)
    if env and os.path.isfile(env):
        return env
    cands = []
    for exe in exes:
        found = _which(exe) or _which(exe[:-4])
        if found:
            cands.append(found)
    local = os.environ.get("LOCALAPPDATA", "")
    if local:
        cands += [os.path.join(local, "laiath-dbgtools", exe) for exe in exes]
    if name == "cdb":
        for root in (os.environ.get("ProgramFiles"), r"C:\Program Files"):
            if root:
                cands += glob.glob(os.path.join(root, "WindowsApps", "Microsoft.WinDbg_*", "amd64", "cdb.exe"))
        if local:
            cands += sorted(glob.glob(os.path.join(local, "Microsoft", "WindowsApps", "Microsoft.WinDbg_*", "cdb.exe")))
            cands.append(os.path.join(local, "Microsoft", "WindowsApps", "cdb.exe"))
        for root in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles")):
            if root:
                cands.append(os.path.join(root, "Windows Kits", "10", "Debuggers", "x64", "cdb.exe"))
    if name == "py-spy":
        cands.append(os.path.join(os.path.dirname(sys.executable), "Scripts", "py-spy.exe"))
        cands += glob.glob(os.path.join(os.environ.get("APPDATA", ""), "Python", "Python*", "Scripts", "py-spy.exe"))
    for c in cands:
        if os.path.isfile(c):
            return c
    if name == "cdb":
        for d in _appx_windbg_dirs():
            c = os.path.join(d, "cdb.exe")
            if os.path.isfile(c):
                return c
    return None


def _sym(exe_dir=""):
    """Symbol path: env `_NT_SYMBOL_PATH`, else `<exe dir>;srv*<cache>*msdl` (cdb always gets -y)."""
    env = os.environ.get("_NT_SYMBOL_PATH")
    if env:
        return env
    srv = os.path.expandvars(_SYM_CACHE)
    return "%s;%s" % (exe_dir, srv) if exe_dir else srv


# ------------------------------------------------------------------ runners

def _drain(proc, timeout):
    try:
        return proc.communicate(timeout=timeout)[0] or b""
    except subprocess.TimeoutExpired:
        return b""


def _run(argv, timeout):
    """Default runner: stdin NUL, stdout+stderr captured; (None, out) when it outlived `timeout`."""
    proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        out = proc.communicate(timeout=timeout)[0]
        return proc.returncode, out or b""
    except subprocess.TimeoutExpired:
        proc.terminate()
        return None, _drain(proc, 10)


def _taskkill_tree(pid):
    """End `pid` and every process it launched (crash path only: procdump launched the target)."""
    try:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], stdin=subprocess.DEVNULL,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
        return True
    except (OSError, subprocess.SubprocessError):
        return False


def _run_tree(argv, timeout):
    """Runner for a tool that LAUNCHED the target (procdump -x): on timeout the whole tree it started is ended,
    so the launched server is not left running; (None, out) when it outlived `timeout`."""
    proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        out = proc.communicate(timeout=timeout)[0]
        return proc.returncode, out or b""
    except subprocess.TimeoutExpired:
        if not _taskkill_tree(proc.pid):
            proc.terminate()
        return None, _drain(proc, 10)


# The live `cdb -pv` shares the outlived-timeout contract: TerminateProcess leaves the noninvasively
# attached target running; the caller then runs the `~*m` resume call.
_live = _run


def _save(out, name, data):
    p = Path(out) / name
    if isinstance(data, str):
        data = data.encode("utf-8", "replace")
    p.write_bytes(data)
    return p


# --------------------------------------------------------- output parsing

_RUNAWAY_ROW = re.compile(r"^\s*\d+:([0-9a-fA-F]+)\s+(\d+) days (\d+):(\d+):(\d+)\.(\d+)\s*$")


def _runaway(text):
    """{tid hex (lower): cpu ms} summed over the user and kernel sections of `!runaway 3`."""
    cpu = {}
    for line in text.splitlines():
        m = _RUNAWAY_ROW.match(line.rstrip("\r"))
        if m:
            d, h, mi, s, ms = (int(x) for x in m.groups()[1:])
            tid = m.group(1).lower()
            cpu[tid] = cpu.get(tid, 0) + (((d * 24 + h) * 60 + mi) * 60 + s) * 1000 + ms
    return cpu


def _threads_from_cdb(texts):
    """Threads of one pid from the cdb texts of its samples (oldest first)."""
    series, prev = {}, {}
    for text in texts:
        cpu = _runaway(text)
        for t in stacks.parse_cdb(text):
            tidhex = str(t["tid"]).split(".")[-1].lower()
            if tidhex in cpu and tidhex in prev:
                state = "R" if cpu[tidhex] > prev[tidhex] else "S"
            else:
                state = "?"
            series.setdefault(t["tid"], {"name": t.get("name"), "samples": []})["samples"].append(
                {"state": state, "frames": t["frames"]})
        if cpu:
            prev = cpu
    return _finish_threads(series)


_PYSPY_STATE = re.compile(r"^Thread\s+(\S+)\s+\((\w+)", re.M)


def _threads_from_pyspy(texts):
    series = {}
    for text in texts:
        states = {m.group(1): ("R" if m.group(2) == "active" else "S" if m.group(2) == "idle" else "?")
                  for m in _PYSPY_STATE.finditer(text)}
        for t in stacks.parse_pyspy(text):
            series.setdefault(t["tid"], {"name": t.get("name"), "samples": []})["samples"].append(
                {"state": states.get(t["tid"], "?"), "frames": t["frames"]})
    return _finish_threads(series)


def _finish_threads(series):
    threads, flat = [], []
    for tid, s in series.items():
        cls = stacks.classify(s["samples"])
        last = s["samples"][-1]
        threads.append({"tid": tid, "state": last["state"], "class": cls, "top": last["frames"][:8]})
        flat.append({"tid": tid, "state": last["state"], "class": cls, "frames": last["frames"]})
    return threads, stacks.group(flat)


def _new_result(t):
    return {"pid": t.pid, "image": t.image, "method": "dump", "attach": "failed", "attach_reason": "-",
            "threads": [], "groups": [], "resumed": False, "budget_hit": False, "artifacts": []}


def _fail(res, reason):
    res["attach"], res["attach_reason"] = "failed", reason
    return res


# --------------------------------------------------------------------- hang

def hang(targets, out, samples=3, interval=2.0, budget=90, native=False, *,
         attach_timeout=DEFAULT_ATTACH_TIMEOUT, win_method="auto", runner=None,
         sleep=time.sleep, sym=None, clock=time.monotonic):
    """Capture `samples` all-thread stacks of every target; returns one summary dict per target."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    run = runner or _run
    live = runner or _live
    deadline = clock() + budget
    cdb, procdump, pyspy = resolve_tool("cdb"), resolve_tool("procdump"), resolve_tool("py-spy")
    results = []
    for t in targets:
        res = _new_result(t)
        results.append(res)
        if t.is_python:
            _hang_pyspy(t, res, out, samples, interval, native, attach_timeout, pyspy, run, sleep, clock, deadline)
            continue
        t_sym = sym or _sym(os.path.dirname(t.exe) if t.exe else "")
        if win_method == "live":
            _hang_live(t, res, out, samples, interval, attach_timeout, cdb, t_sym, run, live, sleep, clock, deadline)
            continue
        if procdump is None:
            if win_method == "auto":
                _hang_live(t, res, out, samples, interval, attach_timeout, cdb, t_sym, run, live, sleep, clock, deadline)
            else:
                _fail(res, "tool-missing")
            continue
        got = _hang_dump(t, res, out, samples, interval, procdump, cdb, run, sleep, clock, deadline)
        if got or win_method == "dump":
            _analyse_dumps(t, res, out, got, cdb, t_sym, run, clock, deadline)
        else:
            # every dump failed: fall back to the live noninvasive attach
            _hang_live(t, res, out, samples, interval, attach_timeout, cdb, t_sym, run, live, sleep, clock, deadline)
    for res in results:
        res["artifacts"] = sorted(p.name for p in out.iterdir() if "-%d." % res["pid"] in p.name)
    return results


def _hang_dump(t, res, out, samples, interval, procdump, cdb, run, sleep, clock, deadline):
    """procdump -mm x N; returns the successful dump paths, fills res on failure."""
    res["method"] = "dump"
    got = []
    for k in range(1, samples + 1):
        if k > 1:
            if clock() > deadline:
                res["budget_hit"] = True
                break
            sleep(interval)
        dmp = out / ("s%d-%d.dmp" % (k, t.pid))
        rc, raw = run([procdump, "-accepteula", "-mm", str(t.pid), str(dmp)], max(30.0, deadline - clock()))
        text = stacks.decode_tool_output(raw)
        _save(out, "s%d-%d.procdump.txt" % (k, t.pid), text)
        if rc is None:
            # procdump outlived its timeout (terminated mid-dump, target possibly left suspended): resume it
            if cdb is not None:
                _, raw2 = run([cdb, "-pv", "-p", str(t.pid), "-c", "~*m;q"], 30)
                _save(out, "s%d-%d.cdb-resume.txt" % (k, t.pid), stacks.decode_tool_output(raw2))
                res["resumed"] = True
            _fail(res, "attach-timeout")
            break
        failed, reason = stacks.attach_failed("procdump", rc, text)
        if failed:
            _fail(res, reason)
            break
        got.append((k, dmp))
    return got


def _analysis_timeout(clock, deadline):
    return min(_ANALYSIS_TIMEOUT, max(15.0, deadline - clock() + 5))


def _analyse_dumps(t, res, out, got, cdb, sym, run, clock, deadline):
    if not got:
        return
    if cdb is None:
        _fail(res, "no-cdb")
        return
    texts = []
    for k, dmp in got:
        rc, raw = run([cdb, "-lines", "-y", sym, "-z", str(dmp), "-c", "!runaway 3; ~*k 40; q"],
                      _analysis_timeout(clock, deadline))
        text = stacks.decode_tool_output(raw)
        _save(out, "s%d-%d.cdb.txt" % (k, t.pid), text)
        texts.append(text)
    res["threads"], res["groups"] = _threads_from_cdb(texts)
    if res["threads"]:
        res["attach"], res["attach_reason"] = "ok", "-"
    else:
        _fail(res, "no-stack")


def _hang_live(t, res, out, samples, interval, attach_timeout, cdb, sym, run, live, sleep, clock, deadline):
    res["method"] = "live"
    if cdb is None:
        _fail(res, "no-cdb")
        return
    texts = []
    for k in range(1, samples + 1):
        if k > 1:
            if clock() > deadline:
                res["budget_hit"] = True
                break
            sleep(interval)
        argv = [cdb, "-pv", "-p", str(t.pid), "-y", sym, "-c", "!runaway 3; ~*k 40; qd"]
        rc, raw = live(argv, attach_timeout)
        text = stacks.decode_tool_output(raw)
        _save(out, "s%d-%d.cdb.txt" % (k, t.pid), text)
        if rc is None:
            # cdb outlived --attach-timeout (the runner terminated it): resume every target thread
            _, raw2 = run([cdb, "-pv", "-p", str(t.pid), "-c", "~*m;q"], 30)
            _save(out, "s%d-%d.cdb-resume.txt" % (k, t.pid), stacks.decode_tool_output(raw2))
            res["resumed"] = True
            _fail(res, "attach-timeout")
            break
        failed, reason = stacks.attach_failed("cdb", rc, text)
        if failed:
            _fail(res, reason)
            break
        texts.append(text)
    res["threads"], res["groups"] = _threads_from_cdb(texts)
    if res["threads"]:
        res["attach"], res["attach_reason"] = "ok", "-"
    elif res["attach_reason"] == "-":
        _fail(res, "no-stack")


def _hang_pyspy(t, res, out, samples, interval, native, attach_timeout, pyspy, run, sleep, clock, deadline):
    res["method"] = "py-spy"
    if pyspy is None:
        _fail(res, "tool-missing")
        return
    texts = []
    for k in range(1, samples + 1):
        if k > 1:
            if clock() > deadline:
                res["budget_hit"] = True
                break
            sleep(interval)
        argv = [pyspy, "dump", "--pid", str(t.pid)] + (["--native"] if native else [])
        rc, raw = run(argv, attach_timeout)
        text = stacks.decode_tool_output(raw)
        _save(out, "s%d-%d.py-spy.txt" % (k, t.pid), text)
        failed, reason = stacks.attach_failed("py-spy", rc, text)
        if failed:
            _fail(res, reason)
            break
        texts.append(text)
    res["threads"], res["groups"] = _threads_from_pyspy(texts)
    if res["threads"]:
        res["attach"], res["attach_reason"] = "ok", "-"
    elif res["attach_reason"] == "-":
        _fail(res, "no-stack")


# -------------------------------------------------------------------- crash

_PROC_EXIT = re.compile(r"Process\s+exit", re.I)


def crash(cmd, out, *, throw=False, attach_timeout=DEFAULT_ATTACH_TIMEOUT, runner=None, sym=None, budget=90):
    """Run `cmd` once under procdump -e, analyse every dump with cdb !analyze -v.

    Returns {status: ok|none|failed, reason, dumps, analyses, exit_code, killed_tree, artifacts}.
    killed_tree: the budget expired and the launch runner ended procdump and the target it launched.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    run = runner or _run
    launch = runner or _run_tree  # procdump launches the target: on timeout its whole tree is ended
    res = {"status": "failed", "reason": "-", "dumps": [], "analyses": [], "exit_code": None,
           "killed_tree": False, "artifacts": []}
    procdump, cdb = resolve_tool("procdump"), resolve_tool("cdb")
    if procdump is None:
        res["reason"] = "no-procdump"
        return res
    exe = shutil.which(cmd[0]) or cmd[0]
    before = {p.name for p in out.glob("*.dmp")}
    opts = ["-e", "1", "-f", "E06D7363"] if throw else ["-e"]
    argv = [procdump, "-accepteula"] + opts + ["-ma", "-x", str(out), exe] + list(cmd[1:])
    rc, raw = launch(argv, budget)
    text = stacks.decode_tool_output(raw)
    _save(out, "crash.procdump.txt", text)
    res["exit_code"] = rc
    res["killed_tree"] = rc is None
    dumps = sorted(p for p in out.glob("*.dmp") if p.name not in before)
    res["dumps"] = [str(p) for p in dumps]
    if not dumps:
        if rc is None:
            res["reason"] = "crash-timeout"
        elif _PROC_EXIT.search(text):
            res["status"], res["reason"] = "none", "no-crash"
        else:
            res["reason"] = "no-dump"
    elif cdb is None:
        res["reason"] = "no-cdb"
    else:
        c_sym = sym or _sym(os.path.dirname(exe))
        for i, dmp in enumerate(dumps, 1):
            rc2, raw2 = run([cdb, "-y", c_sym, "-z", str(dmp), "-c", "!analyze -v;.ecxr;kn 30;~*k;q"],
                            _ANALYSIS_TIMEOUT)
            atext = stacks.decode_tool_output(raw2)
            name = "crash-%d.cdb.txt" % i
            _save(out, name, atext)
            res["analyses"].append({"dump": str(dmp), "text": name, "threads": len(stacks.parse_cdb(atext))})
        res["status"] = "ok"
    res["artifacts"] = sorted(p.name for p in out.iterdir())
    return res


# ------------------------------------------------------------------- probe

_PROBE_BAD_LOC = re.compile(r'["%\\;\r\n]')
_PROBE_BAD_EXPR = re.compile(r'["\\;\r\n]')
# PROCESS_CREATE_THREAD | QUERY_INFORMATION | VM_OPERATION | VM_READ | VM_WRITE (what DebugBreakProcess needs)
_BREAK_ACCESS = 0x0002 | 0x0400 | 0x0008 | 0x0010 | 0x0020


def _debug_break_process(pid):
    """Break into the running target: DebugBreakProcess injects one break thread; the caller's debugger stops."""
    k32 = ctypes.windll.kernel32
    k32.OpenProcess.restype = ctypes.c_void_p
    k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    k32.DebugBreakProcess.argtypes = [ctypes.c_void_p]
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = k32.OpenProcess(_BREAK_ACCESS, 0, int(pid))
    if not handle:
        raise OSError("OpenProcess failed for pid %d" % int(pid))
    try:
        if not k32.DebugBreakProcess(handle):
            raise OSError("DebugBreakProcess failed for pid %d" % int(pid))
    finally:
        k32.CloseHandle(handle)


def _probe_bp_line(loc, exprs, bt_all=False):
    """`bp LOC ".printf ...; gc"`: print the PROBE-HIT line (tid from @$tid, vals = JSON array of integers), continue.
    bt_all (D39 moment): `~*k 40` and `.echo PROBE-BT-END` before the `gc`."""
    if _PROBE_BAD_LOC.search(loc):
        raise ValueError("unsupported character in LOC %r" % loc)
    for e in exprs:
        if _PROBE_BAD_EXPR.search(e):
            raise ValueError("unsupported character in expression %r" % e)
    vals = "[%s]" % ",".join("%I64d" for _ in exprs)
    args = "".join(", %s" % e for e in exprs)
    bt = "; ~*k 40; .echo PROBE-BT-END" if bt_all else ""
    return ('bp %s ".printf \\"PROBE-HIT loc=%s tid=%%d vals=%s\\\\n\\", @$tid%s%s; gc"'
            % (loc, loc, vals, args, bt))


def probe_session(ctx, pid, locs, exprs, *, bt_all=False):
    """Start `cdb -pd -p PID`, set one printing auto-continue breakpoint per LOC, `g`.

    Returns (proc, interrupt, finish): proc streams cdb output (the loop counts PROBE-HIT lines);
    interrupt(proc) = DebugBreakProcess(pid) (the break thread is no hit: no breakpoint is set on it);
    finish(proc) = `bc *` then `qd` (detach, the target keeps running).  The debugger is never ended by force.
    bt_all (given by the CLI only for `probe --bt-all`): each hit also prints every thread's stack.
    ctx keys (all optional): cdb, sym, exe_dir, image, popen, debug_break, runner, out.  A failure while starting the
    session runs probe_resume (once per ctx) and re-raises.
    """
    cdb = ctx.get("cdb") or resolve_tool("cdb")
    if cdb is None:
        raise FileNotFoundError("cdb")
    argv = [cdb, "-pd", "-p", str(pid), "-y", ctx.get("sym") or _sym(ctx.get("exe_dir", ""))]
    lines = [_probe_bp_line(loc, list(exprs or []), bt_all) for loc in locs] + ["g"]
    image = ctx.get("image") or ""
    if image and not _PROBE_BAD_LOC.search(image) and not re.search(r"\s", image):
        # cdb loads symbols lazily: an unqualified `bp NAME` in the already-loaded main image stays an
        # unresolved deferred bp (never hits) until that image's symbols are loaded; load them first.
        lines.insert(0, ".reload /f %s" % image)
    popen = ctx.get("popen") or subprocess.Popen
    try:
        proc = popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        proc.stdin.write(("\n".join(lines) + "\n").encode("ascii"))
        proc.stdin.flush()
    except BaseException:
        probe_resume(ctx, pid)
        raise
    debug_break = ctx.get("debug_break") or _debug_break_process

    def interrupt(_proc):
        debug_break(pid)

    def finish(p):
        try:
            p.stdin.write(b"bc *\nqd\n")
            p.stdin.flush()
        except (OSError, ValueError):
            pass  # cdb already ended (target exit); the caller's resume step still runs

    return proc, interrupt, finish


def probe_resume(ctx, pid):
    """Resume every thread of the target (`cdb -pv -p PID -c "~*m;q"`); runs once per ctx. True when it ran."""
    if ctx.get("_probe_resumed"):
        return False
    cdb = ctx.get("cdb") or resolve_tool("cdb")
    if cdb is None:
        return False
    ctx["_probe_resumed"] = True
    _, raw = (ctx.get("runner") or _run)([cdb, "-pv", "-p", str(pid), "-c", "~*m;q"], 30)
    if ctx.get("out"):
        _save(ctx["out"], "probe-%d.cdb-resume.txt" % int(pid), stacks.decode_tool_output(raw))
    return True


# ---------------------------------------------------------------- preflight

def _import_check_registry():
    d = Path(__file__).resolve().parent.parent / "gather_tdr_info_skill"
    if not d.is_dir():  # closed-source overlay, same relative path (<embargo>/README.md, internal only)
        d = Path(__file__).resolve().parents[3] / "embargo" / "skills" / "debug" / "gather_tdr_info_skill"
    d = str(d)
    if d not in sys.path:
        sys.path.insert(0, d)
    import check_registry  # noqa: PLC0415
    return check_registry


def _elevated():
    try:
        return ctypes.windll.shell32.IsUserAnAdmin() != 0
    except (AttributeError, OSError):
        return False


def preflight(*, runner=None):
    """{status: ok|partial, tools: {name: {path, version} | {missing}}, symbol_path, elevation}.

    Read-only: reuses gather_tdr_info_skill/check_registry (check_debuggers, check_symbol_path); `partial`
    when that import or a tool is missing.  `runner` is accepted for signature symmetry and unused.
    """
    partial = False
    tools, symbol_path = {}, os.environ.get("_NT_SYMBOL_PATH", "")
    try:
        reg = _import_check_registry()
        check_debuggers = getattr(reg, "check_debuggers", None)
        check_symbol_path = getattr(reg, "check_symbol_path", None)
    except ImportError:
        check_debuggers = check_symbol_path = None
    if check_debuggers is not None:
        tools = check_debuggers()
    else:
        partial = True
        for name in _TOOLS:
            p = resolve_tool(name)
            tools[name] = {"path": p, "version": ""} if p else {"missing": "not found"}
    if check_symbol_path is not None:
        symbol_path = check_symbol_path().get("value", symbol_path)
    else:
        partial = True
    if any("missing" in v for v in tools.values()):
        partial = True
    return {"status": "partial" if partial else "ok", "tools": tools, "symbol_path": symbol_path,
            "elevation": _elevated()}
