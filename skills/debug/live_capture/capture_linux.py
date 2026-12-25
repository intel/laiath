# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Linux bodies of the live-capture skill: preflight, hang sampling, crash capture, probe session.

Every external tool runs through a `runner(argv, env, timeout) -> (rc, out_bytes)` seam so the
tests use a fake runner and a fake /proc tree (env `LAIATH_PROC_ROOT`, default `/proc`; env
`LAIATH_CAP_DIR`, default `/opt/harness-ptrace/bin`, both read at call time).

Safety (plan C2): a debugger is only ever interrupted through the external
`timeout -s INT <t>` wrapper.  A debugger that outlives that is left alone and recorded as
`debugger-stuck`; no signal that kills it is ever sent.  After every attempt a target thread in
`t`/`T` state gets `kill -CONT`.  Attach success is judged from the tool text by
`stacks.attach_failed`, never from the exit code alone.  Pure stdlib.
"""
import os
import re
import shutil
import signal
import site
import subprocess
import tempfile
import time

import stacks

PROC_ROOT = "/proc"
CAP_DIR = "/opt/harness-ptrace/bin"
PTRACE_CAP_BIT = 19
INIT_COMMS = ("docker-init", "tini", "init", "systemd")
GDB_ENV = {"INTELGT_AUTO_ATTACH_DISABLE": "1"}


def _proc_root():
    return os.environ.get("LAIATH_PROC_ROOT") or PROC_ROOT


def _cap_dir():
    return os.environ.get("LAIATH_CAP_DIR") or CAP_DIR


def _run_tmp():
    """`<checkout>/.laiath/tmp/run` when this file sits in a checkout, else None (a copy of the skill elsewhere)."""
    d = os.path.dirname(os.path.abspath(__file__))
    while not os.path.isdir(os.path.join(d, ".laiath")) and os.path.dirname(d) != d:
        d = os.path.dirname(d)
    if not os.path.isdir(os.path.join(d, ".laiath")):
        return None
    r = os.path.join(d, ".laiath", "tmp", "run")
    os.makedirs(r, exist_ok=True)
    return r


def _which(name):
    """`shutil.which`, then `<site.getuserbase()>/bin/<name>` (where `pip install --user` puts tools,
    so an auto-installed py-spy resolves without a PATH edit)."""
    p = shutil.which(name)
    if p:
        return p
    try:
        cand = os.path.join(site.getuserbase(), "bin", name)
    except Exception:
        return None
    return cand if os.path.isfile(cand) and os.access(cand, os.X_OK) else None


def _read(path):
    try:
        with open(path, "r", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def _default_runner(argv, env, timeout):
    """Run argv with stdin closed; output goes to a temp file so a debugger that outlives the
    wait keeps running untouched.  rc None = still running after `timeout`."""
    with tempfile.TemporaryFile(dir=_run_tmp()) as f:
        p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, env=env)
        try:
            rc = p.wait(timeout)
        except subprocess.TimeoutExpired:
            rc = None
        f.seek(0)
        return rc, f.read()


def _env():
    return dict(os.environ, **GDB_ENV)


# --------------------------------------------------------------- preflight

def _status_fields(text):
    fields = {}
    for line in (text or "").splitlines():
        k, sep, v = line.partition(":")
        if sep:
            fields[k.strip()] = v.strip()
    return fields


def _cap_bit(value):
    try:
        return bool((int(value, 16) >> PTRACE_CAP_BIT) & 1)
    except (TypeError, ValueError):
        return False


def proc_status():
    """(cap_eff, cap_bnd, no_new_privs) of this process from `<proc root>/self/status`: CAP_SYS_PTRACE in the
    effective / bounding set, and NoNewPrivs. All False when the file is unreadable."""
    st = _status_fields(_read(os.path.join(_proc_root(), "self", "status")))
    return _cap_bit(st.get("CapEff")), _cap_bit(st.get("CapBnd")), st.get("NoNewPrivs") == "1"


def preflight(*, attach_timeout=20.0, runner=None, sleep=time.sleep, which=None):
    which = which or _which
    root = _proc_root()
    cap_eff, cap_bnd, nnp = proc_status()
    pid1 = (_read(os.path.join(root, "1", "comm")) or "").strip()
    scope = (_read(os.path.join(root, "sys", "kernel", "yama", "ptrace_scope")) or "").strip() or None
    tools = {n: which(n) for n in ("gdb", "gdb-oneapi", "eu-stack", "py-spy", "ps", "timeout")}
    cap_dir = _cap_dir()
    copies = {}
    for n in ("gdb", "eu-stack", "py-spy"):
        p = os.path.join(cap_dir, n)
        copies[n] = p if os.path.isfile(p) else None

    reason = "-"
    if cap_eff:
        mode = "plain"
        gdb, eu, pyspy = tools["gdb"] or copies["gdb"], tools["eu-stack"] or copies["eu-stack"], \
            tools["py-spy"] or copies["py-spy"]
    elif cap_bnd and any(copies.values()) and not nnp:
        mode = "cap-copies"
        gdb, eu, pyspy = copies["gdb"], copies["eu-stack"], copies["py-spy"] or tools["py-spy"]
    else:
        mode = "proc-only"
        reason = "no-new-privs" if (cap_bnd and nnp and any(copies.values())) else "no-cap-sys-ptrace"
        gdb = eu = pyspy = None
    chain = []
    if mode != "proc-only":
        chain = [(n, p) for n, p in (("gdb", gdb), ("gdb-oneapi", tools["gdb-oneapi"]),
                                     ("eu-stack", eu)) if p]
        if not chain and not pyspy:
            reason = "no-tool"
    warnings = []
    if pid1 not in INIT_COMMS:
        warnings.append("init=missing")
    return {
        "status": "ok" if (mode != "proc-only" and (chain or pyspy)) else "partial",
        "reason": reason, "mode": mode, "cap_eff": cap_eff, "cap_bnd": cap_bnd, "no_new_privs": nnp,
        "pid1_comm": pid1, "init": "missing" if pid1 not in INIT_COMMS else "ok",
        "ptrace_scope": scope, "tools": tools, "cap_dir": cap_dir, "cap_copies": copies,
        "chain": [list(c) for c in chain], "pyspy": pyspy, "warnings": warnings,
    }


# ------------------------------------------------------------ /proc view

def _stat_state(text):
    tail = (text or "").rsplit(")", 1)
    parts = tail[-1].split() if len(tail) == 2 else []
    return parts[0] if parts else "?"


def _tids(root, pid):
    tdir = os.path.join(root, str(pid), "task")
    try:
        return sorted((n for n in os.listdir(tdir) if n.isdigit()), key=int)
    except OSError:
        return []


def _snapshot(root, pid, dest):
    """Copy stat / wchan / comm (and stack when readable) of every thread into `dest`."""
    snap = {}
    blocks = []
    tids = _tids(root, pid) or [str(pid)]
    for tid in tids:
        base = os.path.join(root, str(pid), "task", tid)
        if not os.path.isdir(base):
            base = os.path.join(root, str(pid))
        stat = _read(os.path.join(base, "stat"))
        comm = (_read(os.path.join(base, "comm")) or "").strip()
        wchan = (_read(os.path.join(base, "wchan")) or "").strip()
        stack = _read(os.path.join(base, "stack"))
        snap[tid] = {"state": _stat_state(stat), "comm": comm, "wchan": wchan}
        blocks.append("== tid %s ==\nstat: %s\ncomm: %s\nwchan: %s\n" % (tid, (stat or "").strip(), comm, wchan))
        if stack:
            blocks.append("stack:\n%s\n" % stack.rstrip())
    with open(dest, "w", encoding="utf-8") as f:
        f.write("".join(blocks))
    return snap


def _resume_if_stopped(ctx, pid):
    """After a debugger attempt: a thread left in t/T state gets `kill -CONT`."""
    stopped = False
    for tid in _tids(ctx["root"], pid):
        text = _read(os.path.join(ctx["root"], str(pid), "task", tid, "stat"))
        if _stat_state(text) in ("t", "T"):
            stopped = True
            break
    if not stopped:
        return False
    try:
        ctx["runner"](["kill", "-CONT", str(pid)], ctx["env"], 10)
    except OSError:
        return False
    return True


# ------------------------------------------------------------------- hang

def _tool_argv(name, path, pid, attach_timeout, native):
    wrap = ["timeout", "-s", "INT", "%g" % attach_timeout, path]
    if name == "py-spy":
        return wrap + ["dump", "--pid", str(pid)] + (["--native"] if native else [])
    if name == "eu-stack":
        return wrap + ["-p", str(pid)]
    return wrap + ["-nx", "-batch", "-p", str(pid), "-ex", "thread apply all bt"]


_PARSERS = {"gdb": stacks.parse_gdb, "gdb-oneapi": stacks.parse_gdb,
            "eu-stack": stacks.parse_eustack, "py-spy": stacks.parse_pyspy}


def _attempt(ctx, st, k, name, path):
    """One stack-tool run -> (frames_by_tid | None, reason, stuck)."""
    pid = st["target"].pid
    argv = _tool_argv(name, path, pid, ctx["attach_timeout"], ctx["native"])
    try:
        rc, data = ctx["runner"](argv, ctx["env"], ctx["attach_timeout"] + 10)
    except OSError:
        return None, "tool-error", False
    with open(os.path.join(ctx["out"], "s%d-%d.%s.txt" % (k, pid, name)), "wb") as f:
        f.write(data or b"")
    if _resume_if_stopped(ctx, pid):
        st["resumed"] = True
    if rc is None:
        return None, "debugger-stuck", True
    text = stacks.decode_tool_output(data or b"")
    failed, reason = stacks.attach_failed("gdb" if name.startswith("gdb") else name, rc, text)
    if failed:
        return None, ("attach-timeout" if rc == 124 else reason), False
    return {str(th["tid"]): th["frames"] for th in _PARSERS[name](text)}, "-", False


def _sample(ctx, st, k):
    t = st["target"]
    if not os.path.isdir(os.path.join(ctx["root"], str(t.pid))):
        if st["taken"] == 0:
            st["reason"] = "gone"
        st["done"] = True
        return
    snap = _snapshot(ctx["root"], t.pid, os.path.join(ctx["out"], "s%d-%d.proc.txt" % (k, t.pid)))
    st["taken"] += 1
    if t.is_python:
        tools = [("py-spy", ctx["pyspy"])] if ctx["pyspy"] else []
    else:
        tools = list(ctx["chain"])
    frames = {}
    if not tools:
        st["reason"] = ctx["no_tool_reason"]
        st["method"] = st["method"] or "proc"
    for name, path in tools:
        got, reason, stuck = _attempt(ctx, st, k, name, path)
        if got is not None:
            frames, st["method"], st["ok"] = got, name, True
            break
        st["reason"] = reason
        st["method"] = name
        if stuck:
            st["done"] = True
            break
    for tid in set(snap) | set(frames):
        st["samples"].setdefault(tid, []).append(
            {"state": snap.get(tid, {}).get("state", "?"), "frames": frames.get(tid, [])})


def _tid_key(tid):
    return (0, int(tid), "") if tid.isdigit() else (1, 0, tid)


def build_threads(samples_by_tid):
    """-> (threads, groups) from {tid: [{state, frames}]} (summary.json schema)."""
    threads, for_group = [], []
    for tid in sorted(samples_by_tid, key=_tid_key):
        samples = samples_by_tid[tid]
        frames = next((s["frames"] for s in reversed(samples) if s["frames"]), [])
        cls = stacks.classify(samples)
        threads.append({"tid": tid, "state": samples[-1]["state"], "class": cls, "top": frames[:8]})
        for_group.append({"tid": tid, "class": cls, "frames": frames})
    return threads, stacks.group(for_group)


def _result(st, budget_hit, samples):
    threads, groups = build_threads(st["samples"])
    t = st["target"]
    res = {"pid": t.pid, "image": t.image, "method": st["method"] or "proc",
           "attach": "ok" if st["ok"] else "failed",
           "attach_reason": "-" if st["ok"] else st["reason"],
           "samples_taken": st["taken"], "budget_hit": bool(budget_hit and st["taken"] < samples),
           "threads": threads, "groups": groups}
    if st["resumed"]:
        res["resumed"] = True
    return res


def hang(targets, out, samples=3, interval=2, budget=90, native=False, *, attach_timeout=20.0,
         runner=None, sleep=time.sleep, which=None, pf=None):
    """N samples of every target; returns one summary.json target dict per target."""
    which = which or _which
    if pf is None:
        pf = preflight(which=which)
    os.makedirs(out, exist_ok=True)
    ctx = {"root": _proc_root(), "out": out, "runner": runner or _default_runner, "env": _env(),
           "attach_timeout": attach_timeout, "native": native,
           "chain": [tuple(c) for c in pf.get("chain", [])], "pyspy": pf.get("pyspy"),
           "no_tool_reason": pf["reason"] if pf.get("mode") == "proc-only" else "no-tool"}
    states = [{"target": t, "samples": {}, "ok": False, "reason": "-", "method": None, "resumed": False,
               "done": False, "taken": 0} for t in targets]
    start = time.monotonic()
    budget_hit = False
    for k in range(samples):
        if k:
            sleep(interval)
            # the first sample is always taken; later ones only while a full attach still fits
            if time.monotonic() - start + attach_timeout > budget:
                budget_hit = True
                break
        for st in states:
            if not st["done"]:
                _sample(ctx, st, k)
        if all(st["done"] for st in states):
            break
    return [_result(st, budget_hit, samples) for st in states]


# ------------------------------------------------------------------ crash

def _find_gdb(which=None):
    """The gdb a probe / crash run starts.  When preflight would pick mode cap-copies (no CAP_SYS_PTRACE in
    effect, in the bounding set, NoNewPrivs off, a copy in the cap dir), the cap copy comes first: a PATH gdb
    without the file capability cannot attach to a non-child under ptrace_scope 1 (V10 moment: session-error)."""
    which = which or _which
    copy = os.path.join(_cap_dir(), "gdb")
    copy = copy if os.path.isfile(copy) else None
    if copy:
        cap_eff, cap_bnd, nnp = proc_status()
        if not cap_eff and cap_bnd and not nnp:
            return copy
    for n in ("gdb", "gdb-oneapi"):
        p = which(n)
        if p:
            return p
    return copy


_SIGNAL = re.compile(r"^Program (?:received|terminated with) signal (\w+)", re.M)


def crash(cmd, out, *, budget=90, attach_timeout=20.0, runner=None, sleep=time.sleep, which=None):
    """Run `cmd` under gdb (`catch throw`, RUST_BACKTRACE=1, core files off) and keep the stacks."""
    which = which or _which
    runner = runner or _default_runner
    os.makedirs(out, exist_ok=True)
    gdb = _find_gdb(which)
    if not gdb:
        return {"status": "failed", "reason": "no-gdb", "targets": []}
    argv = ["timeout", "-s", "INT", "%g" % budget, "bash", "-c", 'ulimit -c 0; exec "$@"', "_", gdb,
            "-nx", "-batch", "-ex", "catch throw", "-ex", "run", "-ex", "bt",
            "-ex", "thread apply all bt 30", "--args"] + list(cmd)
    env = dict(_env(), RUST_BACKTRACE="1")
    try:
        rc, data = runner(argv, env, budget + 10)
    except OSError:
        return {"status": "failed", "reason": "tool-error", "targets": []}
    raw = "crash.gdb.txt"
    with open(os.path.join(out, raw), "wb") as f:
        f.write(data or b"")
    if rc is None:
        return {"status": "failed", "reason": "debugger-stuck", "raw": raw, "targets": []}
    text = stacks.decode_tool_output(data or b"")
    m = _SIGNAL.search(text)
    sig = m.group(1) if m else None
    thrown = "exception thrown" in text
    res = {"raw": raw, "signal": sig, "tool": os.path.basename(gdb)}
    if thrown or (sig and sig != "SIGINT"):
        res.update(status="ok", reason="throw" if thrown else "signal-" + sig)
    elif sig == "SIGINT":
        res.update(status="failed", reason="crash-timeout")
    elif re.search(r"exited (?:normally|with code)", text):
        res.update(status="none", reason="no-crash")
    else:
        res.update(status="failed", reason="gdb-failed")
    threads = {}
    for th in stacks.parse_gdb(text):
        threads[str(th["tid"])] = [{"state": "?", "frames": th["frames"]}]
    tl, groups = build_threads(threads)
    res["targets"] = [{"pid": None, "image": os.path.basename(cmd[0]) if cmd else "", "method": "gdb-run",
                       "attach": "ok", "attach_reason": "-", "threads": tl, "groups": groups}]
    return res


# ------------------------------------------------------------------ probe

def probe_script(locs, exprs, bt_all=False):
    """The gdb script of one probe: a dprintf per LOC printing `PROBE-HIT loc=<LOC> tid=<n> vals=[<ints>]`
    through gdb's own printf, `continue` until the loop interrupts gdb, then detach and quit (the target
    keeps running).  Integer expressions only (`%ld`).  bt_all (D39 moment): a `break` per LOC whose commands
    print the same PROBE-HIT line, `thread apply all bt`, a `PROBE-BT-END` line and `continue`."""
    vals = "[" + ",".join(["%ld"] * len(exprs)) + "]"
    lines = ["set pagination off", "set confirm off", "set dprintf-style gdb", "handle SIGINT nopass"]
    for loc in locs:
        shown = loc.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%")
        fmt = "PROBE-HIT loc=%s tid=%%d vals=%s\\n" % (shown, vals)  # gdb reads the backslash-n escape itself
        tail = "".join("," + e for e in exprs)
        if bt_all:
            lines += ["break %s" % loc, "commands", "silent", 'printf "%s",$_thread%s' % (fmt, tail),
                      "thread apply all bt", 'printf "PROBE-BT-END\\n"', "continue", "end"]
        else:
            lines.append('dprintf %s,"%s",$_thread%s' % (loc, fmt, tail))
    return "\n".join(lines + ["continue", "detach", "quit"]) + "\n"


def probe_session(ctx, pid, locs, exprs, *, which=None, popen=None, bt_all=False):
    """Start `gdb -nx -batch -p PID -x <out>/probe.gdb` as its own process (stdout piped for the shared loop)
    -> (proc, interrupt, finish).  interrupt = SIGINT to gdb (it stops the target, the script goes on to
    detach and quit); finish = `detach` / `quit` on stdin, then close it.  Raises FileNotFoundError when no
    gdb is found, ValueError for a LOC or expression gdb could not take literally (nothing started).
    bt_all: see probe_script (given by the CLI only when `probe --bt-all` is set)."""
    bad = [x for x in list(locs) + list(exprs) if any(c in x for c in "\r\n")]
    if bad:
        raise ValueError("unsupported character in %r" % bad[0])
    gdb = _find_gdb(which)
    if not gdb:
        raise FileNotFoundError("no-debugger")
    os.makedirs(ctx["out"], exist_ok=True)
    script = os.path.join(ctx["out"], "probe.gdb")
    with open(script, "w", encoding="utf-8") as f:
        f.write(probe_script(locs, exprs, bt_all))
    argv = [gdb, "-nx", "-batch", "-p", str(pid), "-x", script]
    proc = (popen or subprocess.Popen)(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, env=_env(), text=True, errors="replace",
                                       bufsize=1)

    def interrupt(p):
        if p.poll() is None:
            p.send_signal(signal.SIGINT)

    def finish(p):
        try:
            p.stdin.write("detach\nquit\n")
            p.stdin.close()
        except (OSError, ValueError):
            pass

    return proc, interrupt, finish


def moment_proc_state(ctx, pid, dest):
    """`probe --bt-all` hit (RT-R6-10): the per-thread run state / wchan / stat (majflt, processor) of the target,
    through the hang snapshot's reader.  The debugger holds every thread at the hit, so the state column reads
    `t`; wchan, majflt and the stat counters are the evidence.  -> the snapshot dict (see _snapshot)."""
    return _snapshot(ctx.get("root") or _proc_root(), pid, dest)


def probe_resume(ctx, pid):
    """After a probe on every path: a target thread left in t/T state gets `kill -CONT`."""
    full = {"root": ctx.get("root") or _proc_root(), "runner": ctx.get("runner") or _default_runner,
            "env": ctx.get("env") or _env()}
    return _resume_if_stopped(full, pid)
