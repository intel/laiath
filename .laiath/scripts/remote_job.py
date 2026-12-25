#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Ssh-decoupled remote jobs: start a long command detached on the remote box, poll its result file.

  start(run, job_id, cmd, cwd, backend=None, login=False, key=None) -> dict(state, backend, dir, superseded, key)
  poll(run, job_id, on_log, interval_s=10, sleep=time.sleep)        -> dict(state, rc, log, reason)
  status(run, job_id)                                               -> dict(state, rc, alive, backend, key, log)
  run_from_wrapper(wrapper)                                         -> run(shell_line) -> (rc, stdout+stderr)
  KILL_FRAGMENT                                                     shell function `laiath_kill_job <dir> <id>`

`run(shell_line) -> (rc, out)` runs ONE shell text on the remote box (rc 255 = ssh failure). Remote layout:
`${LAIATH_REMOTE_JOB_ROOT:-$HOME/.cache/laiath-jobs}/<id>/` = job.sh run.sh env key backend pid started log
result (`rc=<n>`, `log=<abs>`, `end=<epoch>`, written last by tmp + mv). `poll` renames `result` to
`result.consumed` in the same remote call that prints it. The remote job is never killed by `poll`.
  stop(run, job_id)                                                 -> dict(state, rc)   (done | stopped | none | infra-interrupted)

CLI: `remote_job.py start|poll|status|run|stop --exec "<wrapper>" --id <id> [--cwd D] [--deadline-s N] [-- <cmd>]`.
No `--cwd`: the job runs in the remote login dir ($HOME), as a foreground ssh call does.
"""
from __future__ import annotations

import base64
import hashlib
import os
import re
import shlex
import sys
import time

ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
BACKENDS = ("auto", "systemd", "tmux", "nohup")
BACKOFF_S = (10, 20, 40, 80, 120, 120)
ROOT_SH = '"${LAIATH_REMOTE_JOB_ROOT:-$HOME/.cache/laiath-jobs}"'

# Shell function shared with WP3b `stop`: $1 = job dir, $2 = job id. TERM (5 s grace) then KILL.
# The job's descendants are listed (ps -ef: PID PPID columns 2, 3) before the parent dies and signalled too: without
# setsid (the nohup fallback) run.sh leads no process group, so the group kill alone would leave job.sh's children
# running (and, on Windows, holding the job dir's log open).
# laiath_pid_is_job <pid> <job dir>: the pid is the job's only when it is alive AND (when /proc/<pid>/cmdline is
# readable) its command line names the job dir's run.sh: a reused pid is not the job. Unreadable /proc = kill -0 only.
PID_FRAGMENT = r'''laiath_pid_is_job() {
  kill -0 "$1" 2>/dev/null || return 1
  if [ -r "/proc/$1/cmdline" ]; then
    tr '\0' ' ' < "/proc/$1/cmdline" 2>/dev/null | grep -qF -- "$2/run.sh" || return 1
  fi
  return 0
}
'''

KILL_FRAGMENT = PID_FRAGMENT + r'''laiath_desc() {
  ps -ef 2>/dev/null | awk -v r="$1" 'NR>1{pp[$2]=$3} END{f[r]=1; c=1; while(c){c=0; for(p in pp) if(!(p in f) && (pp[p] in f)){f[p]=1; c=1}} for(p in f) if(p!=r) print p}'
}
laiath_kill_job() {
  _d="$1"; _id="$2"
  _b=$(cat "$_d/backend" 2>/dev/null); _p=$(cat "$_d/pid" 2>/dev/null)
  case "$_b" in
    systemd) systemctl --user stop "laiath-job-$_id" >/dev/null 2>&1 ;;
    tmux) tmux kill-session -t "laiath-job-$_id" >/dev/null 2>&1 ;;
  esac
  if [ -n "$_p" ] && laiath_pid_is_job "$_p" "$_d"; then
    _k=$(laiath_desc "$_p")
    kill -TERM -- "-$_p" 2>/dev/null || kill -TERM "$_p" 2>/dev/null
    for _c in $_k; do kill -TERM "$_c" 2>/dev/null; done
    _i=0
    while [ "$_i" -lt 50 ]; do
      _a=0
      for _c in "$_p" $_k; do kill -0 "$_c" 2>/dev/null && _a=1; done
      [ "$_a" = 0 ] && break
      sleep 0.1; _i=$((_i+1))
    done
    if kill -0 "$_p" 2>/dev/null; then
      kill -KILL -- "-$_p" 2>/dev/null || kill -KILL "$_p" 2>/dev/null
    fi
    for _c in $_k; do kill -0 "$_c" 2>/dev/null && kill -KILL "$_c" 2>/dev/null; done
  fi
  return 0
}
'''


def _check_id(job_id):
    if not isinstance(job_id, str) or not ID_RE.match(job_id) or job_id in (".", ".."):
        raise ValueError("bad job id %r (want [A-Za-z0-9._-]+)" % (job_id,))
    return job_id


def default_key(cwd, cmd):
    # None cwd runs in $HOME; "<home>" is not a path an absolute cwd can equal and differs from a literal "~" dir.
    return hashlib.sha256(((cwd if cwd is not None else "<home>") + "\n" + cmd).encode("utf-8")).hexdigest()


def call_timeout_s():
    try:
        return float(os.environ.get("LAIATH_REMOTE_JOB_CALL_TIMEOUT_S", "20"))
    except ValueError:
        return 20.0


def call_timeout_line(timeout_s, line):
    return "REMOTE-JOB call-timeout timeout_s=%g cmd=%s" % (timeout_s, " ".join((line or "").split())[:80])


def _win_job_start(p):
    """Put the CREATE_SUSPENDED child p in a new Job Object, then resume it. -> job handle or None.
    msys/Cygwin fork+exec breaks the Windows parent-pid chain (a grandchild's parent pid is a dead fork process),
    so `taskkill /T` misses it; every process the child creates inherits the job, so TerminateJobObject reaches it."""
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    job = None
    try:
        job = k32.CreateJobObjectW(None, None)
        if job and not k32.AssignProcessToJobObject(job, int(p._handle)):
            k32.CloseHandle(job)
            job = None
    finally:
        nt = ctypes.WinDLL("ntdll")
        nt.NtResumeProcess.argtypes = [wintypes.HANDLE]
        nt.NtResumeProcess.restype = ctypes.c_long
        status = nt.NtResumeProcess(int(p._handle))
    if status != 0:
        _kill_tree(p, job)
        raise OSError("remote_job: resume-failed status=0x%08x" % (status & 0xFFFFFFFF))
    return job


def _win_job_close(job, terminate):
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32")
    k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    if terminate:
        k32.TerminateJobObject(job, 1)
    k32.CloseHandle(job)


def _kill_tree(p, job=None):
    import signal
    import subprocess
    import sys
    try:
        if sys.platform == "win32":
            if job:
                _win_job_close(job, True)
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True, timeout=10)
        else:
            os.killpg(p.pid, signal.SIGKILL)
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        p.kill()
    except OSError:
        pass
    try:
        p.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def _bounded_call(argv, timeout, stdin_text=None):
    """Run argv with output in temp files (never pipes: a surviving grandchild would hold them) in its own process
    group; on expiry kill the whole tree and raise subprocess.TimeoutExpired. -> (rc, stdout, stderr).
    `stdin_text` (None = DEVNULL) is fed from a temp file as the child's stdin."""
    import shutil
    import subprocess
    import sys
    from pathlib import Path
    import laiath_tmp
    d = Path(laiath_tmp.mkdtemp("rjcall-"))
    try:
        stdin = subprocess.DEVNULL
        if stdin_text is not None:
            (d / "in").write_bytes(stdin_text.encode("utf-8"))
            stdin = open(d / "in", "rb")
        if sys.platform == "win32" and len(argv[2]) > 8000:
            script = d / "call.sh"
            with open(script, "w", encoding="utf-8", newline="\n") as f:
                f.write(argv[2] + "\n")
            argv = ["bash", script.as_posix()]
        kw = {}
        if sys.platform == "win32":
            kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | 0x4  # | CREATE_SUSPENDED until in the job
        else:
            kw["start_new_session"] = True
        job = None
        with open(d / "out", "wb") as fo, open(d / "err", "wb") as fe:
            p = subprocess.Popen(argv, stdin=stdin, stdout=fo, stderr=fe, **kw)
            if sys.platform == "win32":
                try:
                    job = _win_job_start(p)
                except OSError as e:
                    if "resume-failed" not in str(e):
                        raise
                    return (255, "", str(e))
            try:
                rc = p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                _kill_tree(p, job)
                raise
            if job:
                _win_job_close(job, False)
        return (rc, (d / "out").read_bytes().decode("utf-8", "replace"),
                (d / "err").read_bytes().decode("utf-8", "replace"))
    finally:
        if stdin is not subprocess.DEVNULL:
            stdin.close()
        shutil.rmtree(d, ignore_errors=True)


# Windows: a native process (python) passing an argv entry that needs quoting (spaces, quotes) to an msys program
# (Git's ssh.exe, bash.exe) gets it cut at ~8186 chars; the wrapper's quoting layers grow the line several-fold, so a
# remote line longer than STDIN_LINE_MIN travels on stdin and the argv carries only STDIN_RUN.
STDIN_LINE_MIN = 2000
STDIN_RUN = 'bash -c "$(cat)"'


def run_from_wrapper(wrapper, runner=None, timeout_s=None):
    """run(line) -> (rc, stdout + stderr) through the gpu-exec wrapper (WrapperExec.run's argv shape, merged).

    Every call has a timeout (T_call, `LAIATH_REMOTE_JOB_CALL_TIMEOUT_S`, default 20 s) enforced on every host by
    killing the process tree (`_bounded_call`); its expiry is rc 255 plus the moment line
    `REMOTE-JOB call-timeout ...` (site remote_job.call_timeout). A `runner` callable (tests; not the runner or executor agent) goes through exec_adapter."""
    import subprocess
    t = call_timeout_s() if timeout_s is None else timeout_s
    if runner is not None:
        import exec_adapter
        target = exec_adapter.from_gpu_exec(wrapper, runner)

        def call(line):
            return target.run(["bash", "-c", line], timeout=t)
    else:
        def call(line):
            inner = shlex.join(["bash", "-c", line])
            if sys.platform == "win32" and len(inner) > STDIN_LINE_MIN:
                return _bounded_call(["bash", "-c", "%s %s" % (wrapper, shlex.quote(STDIN_RUN))], t, stdin_text=line)
            return _bounded_call(["bash", "-c", "%s %s" % (wrapper, shlex.quote(inner))], t)

    def run(line):
        try:
            rc, out, err = call(line)
        except subprocess.TimeoutExpired:
            print(call_timeout_line(t, line), flush=True)
            return 255, ""
        return rc, (out or "") + (err or "")
    return run


def _b64(text):
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def _run_sh(cwd, login):
    # cwd None = the box's login dir ($HOME), where a foreground ssh call starts (CLI without --cwd).
    q = '"$HOME"' if cwd is None else shlex.quote(cwd)
    cwd = "~" if cwd is None else re.sub(r'["$`\\\r\n]', "", cwd)
    bash = "bash -l" if login else "bash"
    return (
        '#!/bin/bash\n'
        'D="$(cd "$(dirname "$0")" && pwd)"\n'
        'cd "$D" || exit 1\n'
        'echo $$ > pid\n'
        'date +%s > started\n'
        '. ./env 2>/dev/null\n'
        'if cd ' + q + ' 2>/dev/null; then\n'
        '  ' + bash + ' "$D/job.sh" > "$D/log" 2>&1 < /dev/null\n'
        '  rc=$?\n'
        'else\n'
        '  echo "remote_job: cd failed: ' + cwd + '" > "$D/log"\n'
        '  rc=1\n'
        'fi\n'
        'printf \'rc=%s\\nlog=%s\\nend=%s\\n\' "$rc" "$D/log" "$(date +%s)" > "$D/result.tmp" '
        '&& mv "$D/result.tmp" "$D/result"\n'
    )


def start_script(job_id, cmd, cwd, backend="auto", login=False, key=None):
    _check_id(job_id)
    if backend not in BACKENDS:
        raise ValueError("bad backend %r" % (backend,))
    key = key or default_key(cwd, cmd)
    return (
        'ROOT=' + ROOT_SH + '\n'
        'ID=' + shlex.quote(job_id) + '\n'
        'KEY=' + shlex.quote(key) + '\n'
        'REQ=' + shlex.quote(backend) + '\n'
        'mkdir -p "$ROOT" || exit 1\n'
        'D="$ROOT/$ID"\n'
        + KILL_FRAGMENT +
        'alive() { _p=$(cat "$1/pid" 2>/dev/null); [ -n "$_p" ] && laiath_pid_is_job "$_p" "$1"; }\n'
        'move_aside() {\n'
        '  _e=$(date +%s); _n=0; _t="$ROOT/$ID.prev-$_e"\n'
        '  while [ -e "$_t" ]; do _n=$((_n+1)); _t="$ROOT/$ID.prev-$_e-$_n"; done\n'
        '  mv "$D" "$_t" || { echo "REMOTE-JOB start-failed id=$ID backend=none reason=move-aside"; exit 1; }\n'
        '}\n'
        'STATE=new\n'
        'if [ -d "$D" ]; then\n'
        '  OLDKEY=$(cat "$D/key" 2>/dev/null)\n'
        '  if [ "$OLDKEY" != "$KEY" ]; then\n'
        '    if alive "$D" && [ ! -e "$D/result" ]; then laiath_kill_job "$D" "$ID"; fi\n'
        '    OLD12=$(printf %s "$OLDKEY" | cut -c1-12)\n'
        '    move_aside\n'
        '    echo "REMOTE-JOB superseded id=$ID old_key=${OLD12:-none} new_key=$(printf %s "$KEY" | cut -c1-12)"\n'
        '  elif [ -e "$D/result" ]; then STATE=finished\n'
        '  elif alive "$D"; then STATE=attached\n'
        '  else move_aside\n'
        '  fi\n'
        'fi\n'
        'if [ "$STATE" != new ]; then\n'
        '  EL=\n'
        '  if [ "$STATE" = attached ]; then\n'
        '    S0=$(cat "$D/started" 2>/dev/null); case "$S0" in \'\'|*[!0-9]*) S0=$(date +%s) ;; esac; S0=$((10#$S0))\n'
        '    E=$(( $(date +%s) - S0 )); [ "$E" -lt 0 ] && E=0\n'
        '    EL=" elapsed=$E"\n'
        '  fi\n'
        '  echo "REMOTE-JOB $STATE id=$ID backend=$(cat "$D/backend" 2>/dev/null)$EL dir=$D"\n'
        '  exit 0\n'
        'fi\n'
        'mkdir -p "$D" || exit 1\n'
        'printf %s "$KEY" > "$D/key"\n'
        'printf %s ' + _b64(cmd + "\n") + ' | base64 -d > "$D/job.sh"\n'
        'printf %s ' + _b64(_run_sh(cwd, login)) + ' | base64 -d > "$D/run.sh"\n'
        'export -p > "$D/env"\n'
        ': > "$D/log"\n'
        'B="$REQ"\n'
        'if [ "$B" = auto ]; then B="${LAIATH_REMOTE_JOB_BACKEND:-auto}"; fi\n'
        'if [ "$B" = auto ]; then\n'
        # systemd-run --user first: it fails at once without a user manager, while loginctl on a box with no
        # running logind blocks ~25 s on D-Bus activation (longer than the per-call timeout).
        '  if systemd-run --user --quiet true >/dev/null 2>&1 '
        '&& [ "$(loginctl show-user "${USER:-$(id -un)}" -p Linger --value 2>/dev/null)" = yes ]; then B=systemd\n'
        '  elif command -v tmux >/dev/null 2>&1 && tmux -V >/dev/null 2>&1; then B=tmux\n'
        '  else B=nohup\n'
        '  fi\n'
        'fi\n'
        'printf %s "$B" > "$D/backend"\n'
        'case "$B" in\n'
        '  systemd)\n'
        '    systemd-run --user --collect --quiet --unit="laiath-job-$ID" bash "$D/run.sh" '
        '</dev/null >/dev/null 2>&1 || { echo "REMOTE-JOB start-failed id=$ID backend=$B"; exit 1; } ;;\n'
        '  tmux)\n'
        '    tmux new-session -d -s "laiath-job-$ID" "bash $(printf %q "$D/run.sh")" '
        '</dev/null >/dev/null 2>&1 || { echo "REMOTE-JOB start-failed id=$ID backend=$B"; exit 1; } ;;\n'
        '  *)\n'
        '    B=nohup\n'
        '    if command -v setsid >/dev/null 2>&1; then\n'
        '      nohup setsid bash "$D/run.sh" </dev/null >/dev/null 2>&1 &\n'
        '    else\n'
        '      nohup bash "$D/run.sh" </dev/null >/dev/null 2>&1 &\n'
        '    fi ;;\n'
        'esac\n'
        '_i=0\n'
        'while [ "$_i" -lt 50 ] && [ ! -s "$D/pid" ]; do sleep 0.1; _i=$((_i+1)); done\n'
        'echo "REMOTE-JOB started id=$ID backend=$B dir=$D"\n'
    )


def _remote_lines(out):
    return [ln.rstrip("\r") for ln in (out or "").splitlines() if ln.startswith("REMOTE-JOB ")]


def start(run, job_id, cmd, cwd, backend=None, login=False, key=None):
    key = key or default_key(cwd, cmd)
    script = start_script(job_id, cmd, cwd, backend or "auto", login, key)
    rc, out = run(script)
    lines = _remote_lines(out)
    if rc == 255:
        print("REMOTE-JOB infra-interrupted id=%s reason=ssh-255 last_rc=255 last_out=%s" % (job_id, _tail(out)))
        return {"state": "infra-interrupted", "backend": "", "dir": "", "superseded": False, "key": key}
    final = None
    for ln in lines:
        print(ln)
        m = re.match(r"REMOTE-JOB (started|attached|finished) id=\S+ backend=(\S*)(?: elapsed=(\S*))? dir=(.*)$", ln)
        if m:
            final = m
    if rc != 0 or final is None:
        raise RuntimeError("remote_job start failed rc=%s out=%s" % (rc, _tail(out)))
    try:
        elapsed = max(0, int(final.group(3) or 0))
    except ValueError:
        elapsed = 0
    return {"state": final.group(1), "backend": final.group(2), "dir": final.group(4),
            "elapsed": elapsed,
            "superseded": any(ln.startswith("REMOTE-JOB superseded ") for ln in lines),
            "key": key}


def _tail(out, n=200):
    return " ".join((out or "").split())[-n:]


def _dir_sh(job_id):
    return 'D=' + ROOT_SH + '/' + shlex.quote(_check_id(job_id)) + '\n'


def poll_script(job_id, offset):
    return (
        _dir_sh(job_id) + PID_FRAGMENT +
        'OFF=' + str(int(offset)) + '\n'
        'if [ ! -d "$D" ]; then echo "@@NODIR"; exit 0; fi\n'
        'P=$(cat "$D/pid" 2>/dev/null); ALIVE=0\n'
        'if [ -n "$P" ] && laiath_pid_is_job "$P" "$D"; then ALIVE=1; fi\n'
        'HAVE=0; RES=\n'
        'if [ -f "$D/result" ]; then HAVE=1; RES=$(tr \'\\n\' \' \' < "$D/result"); fi\n'
        'SIZE=$(wc -c < "$D/log" 2>/dev/null | tr -d \' \'); SIZE=${SIZE:-0}\n'
        'N=0; if [ "$SIZE" -gt "$OFF" ]; then N=$((SIZE-OFF)); fi\n'
        'echo "@@ALIVE $ALIVE"\n'
        'echo "@@HAVE $HAVE"\n'
        'if [ "$HAVE" = 1 ]; then echo "@@RESULT $RES"; fi\n'
        'echo "@@NEXT $((OFF+N))"\n'
        'echo "@@LOG $N"\n'
        'if [ "$N" -gt 0 ]; then tail -c +$((OFF+1)) "$D/log" | head -c "$N"; fi\n'
        'if [ "$HAVE" = 1 ]; then mv "$D/result" "$D/result.consumed"; fi\n'
    )


def _parse_poll(out):
    """-> dict(nodir, alive, have, result, next, log) or None when the header is missing."""
    text = (out or "").replace("\r\n", "\n")
    if "@@NODIR" in text.split("\n", 50)[:50]:
        return {"nodir": True}
    m = re.search(r"^@@LOG (\d+)\n", text, re.M)
    if not m:
        return None
    head = text[:m.start()]
    n = int(m.group(1))
    body = text[m.end():]
    raw = body.encode("utf-8", "replace")
    if len(raw) > n:
        body = raw[:n].decode("utf-8", "replace")
    g = {}
    for ln in head.splitlines():
        if ln.startswith("@@"):
            k, _, v = ln[2:].partition(" ")
            g[k] = v
    if "ALIVE" not in g or "NEXT" not in g:
        return None
    return {"nodir": False, "alive": g["ALIVE"] == "1", "have": g.get("HAVE") == "1",
            "result": g.get("RESULT", ""), "next": int(g["NEXT"]), "log": body}


def _parse_result(res):
    d = {}
    for tok in (res or "").split():
        k, _, v = tok.partition("=")
        d[k] = v
    return d


def poll(run, job_id, on_log, interval_s=10, sleep=time.sleep):
    _check_id(job_id)
    try:
        limit = max(1, int(os.environ.get("LAIATH_REMOTE_JOB_SSH_FAILS", "6")))
    except ValueError:
        limit = 6
    offset = 0
    fails = 0
    while True:
        rc, out = run(poll_script(job_id, offset))
        p = _parse_poll(out) if rc != 255 else None
        if p is None:
            fails += 1
            if fails >= limit:
                reason = ("ssh-255x%d" % fails) if rc == 255 else ("poll-rc%sx%d" % (rc, fails))
                print("REMOTE-JOB infra-interrupted id=%s reason=%s last_rc=%s last_out=%s"
                      % (job_id, reason, rc, _tail(out)))
                return {"state": "infra-interrupted", "rc": None, "log": "", "reason": reason}
            sleep(BACKOFF_S[min(fails - 1, len(BACKOFF_S) - 1)])
            continue
        fails = 0
        if p["nodir"]:
            print("REMOTE-JOB infra-interrupted id=%s reason=job-lost" % job_id)
            return {"state": "infra-interrupted", "rc": None, "log": "", "reason": "job-lost"}
        if p["log"] and on_log is not None:
            on_log(p["log"])
        offset = p["next"]
        if p["have"]:
            r = _parse_result(p["result"])
            try:
                rcv = int(r.get("rc", ""))
            except ValueError:
                rcv = None
            print("REMOTE-JOB done id=%s rc=%s log=%s" % (job_id, r.get("rc", ""), r.get("log", "")))
            return {"state": "done", "rc": rcv, "log": r.get("log", ""), "reason": ""}
        if not p["alive"]:
            print("REMOTE-JOB infra-interrupted id=%s reason=job-lost" % job_id)
            return {"state": "infra-interrupted", "rc": None, "log": "", "reason": "job-lost"}
        sleep(interval_s)


def status(run, job_id):
    script = (
        _dir_sh(job_id) + PID_FRAGMENT +
        'if [ ! -d "$D" ]; then echo "@@STATE none"; exit 0; fi\n'
        'P=$(cat "$D/pid" 2>/dev/null); ALIVE=0\n'
        'if [ -n "$P" ] && laiath_pid_is_job "$P" "$D"; then ALIVE=1; fi\n'
        'F=; S=lost\n'
        'if [ -f "$D/result" ]; then S=finished; F="$D/result"\n'
        'elif [ -f "$D/result.consumed" ]; then S=consumed; F="$D/result.consumed"\n'
        'elif [ "$ALIVE" = 1 ]; then S=running; fi\n'
        'echo "@@STATE $S"; echo "@@ALIVE $ALIVE"\n'
        'echo "@@BACKEND $(cat "$D/backend" 2>/dev/null)"\n'
        'echo "@@KEY $(cat "$D/key" 2>/dev/null)"\n'
        'if [ -n "$F" ]; then echo "@@RESULT $(tr \'\\n\' \' \' < "$F")"; fi\n'
    )
    rc, out = run(script)
    if rc == 255:
        return {"state": "infra-interrupted", "rc": None, "alive": False, "backend": "", "key": "", "log": ""}
    g = {}
    for ln in (out or "").splitlines():
        if ln.startswith("@@"):
            k, _, v = ln[2:].partition(" ")
            g[k] = v.strip()
    r = _parse_result(g.get("RESULT", ""))
    try:
        rcv = int(r["rc"])
    except (KeyError, ValueError):
        rcv = None
    return {"state": g.get("STATE", "unknown"), "rc": rcv, "alive": g.get("ALIVE") == "1",
            "backend": g.get("BACKEND", ""), "key": g.get("KEY", ""), "log": r.get("log", "")}


def stop(run, job_id):
    """Kill the job (the only kill path besides `superseded`) and never leave a bare `result`."""
    script = (
        _dir_sh(job_id) +
        'ID=' + shlex.quote(job_id) + '\n'
        'if [ ! -d "$D" ]; then echo "@@STOP none"; exit 0; fi\n'
        + KILL_FRAGMENT +
        'laiath_kill_job "$D" "$ID"\n'
        'if [ -f "$D/result" ]; then\n'
        '  mv "$D/result" "$D/result.consumed"; S=done\n'
        'elif [ -f "$D/result.consumed" ]; then S=done\n'
        'else\n'
        '  printf \'rc=124\nreason=deadline\nend=%s\n\' "$(date +%s)" > "$D/result.tmp" '
        '&& mv "$D/result.tmp" "$D/result.consumed"; S=stopped\n'
        'fi\n'
        'echo "@@STOP $S"\n'
        'echo "@@RESULT $(tr \'\n\' \' \' < "$D/result.consumed" 2>/dev/null)"\n'
    )
    rc, out = run(script)
    if rc == 255:
        return {"state": "infra-interrupted", "rc": None}
    g = {}
    for ln in (out or "").splitlines():
        if ln.startswith("@@"):
            k, _, v = ln[2:].partition(" ")
            g[k] = v.strip()
    try:
        rcv = int(_parse_result(g.get("RESULT", ""))["rc"])
    except (KeyError, ValueError):
        rcv = None
    if "STOP" not in g:
        return {"state": "infra-interrupted", "rc": None}
    return {"state": g["STOP"], "rc": rcv}


def deadline_line(job_id, deadline_s, elapsed_s, backend, last_log):
    return "REMOTE-JOB deadline id=%s deadline_s=%g elapsed_s=%.1f backend=%s last_log=%s" % (
        job_id, deadline_s, elapsed_s, backend, _tail(last_log))


class _DeadlineHit(Exception):
    pass


def _infra(reason):
    print("INFRA infra-interrupted %s" % reason, flush=True)
    return 255


def _emit(text):
    import sys
    sys.stdout.write(text)
    sys.stdout.flush()


def _cmd_run(args, run):
    import sys
    cmd, cwd = args.cmd[0], args.cwd
    t0 = time.monotonic()
    try:
        st = start(run, args.id, cmd, cwd, backend=args.backend, login=args.login, key=args.key)
    except RuntimeError as e:
        print(str(e), flush=True)
        return _infra("start-failed")
    if st["state"] == "infra-interrupted":
        return _infra("ssh-255")
    # An attached job already ran for st["elapsed"] s (box clock): the deadline counts from the job's start.
    t0 -= max(0, st.get("elapsed", 0))
    deadline = args.deadline_s
    tail = []

    def on_log(text):
        _emit(text)
        tail.append(text)
        del tail[:-20]

    def sleeper(s):
        if deadline is not None:
            remaining = deadline - (time.monotonic() - t0)
            if remaining <= 0:
                raise _DeadlineHit()
            s = min(s, remaining)
        time.sleep(s)
        if deadline is not None and deadline - (time.monotonic() - t0) <= 0:
            raise _DeadlineHit()
    try:
        r = poll(run, args.id, on_log, interval_s=args.interval_s, sleep=sleeper)
    except _DeadlineHit:
        print(deadline_line(args.id, deadline, time.monotonic() - t0, st["backend"], "".join(tail)), flush=True)
        s = stop(run, args.id)
        if s["state"] == "infra-interrupted":
            return _infra("stop-unreachable")
        return s["rc"] if s["rc"] is not None else 1
    if r["state"] == "infra-interrupted":
        return _infra(r["reason"])
    return r["rc"] if r["rc"] is not None else 1


def main(argv=None):
    import argparse
    import json
    import sys
    try:
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass
    ap = argparse.ArgumentParser(prog="remote_job")
    ap.add_argument("sub", choices=("start", "poll", "status", "run", "stop"))
    ap.add_argument("--exec", dest="wrapper", required=True)
    ap.add_argument("--id", required=True)
    # No --cwd: the job runs in the box's login dir ($HOME), never this host's cwd (a remote box lacks that path).
    ap.add_argument("--cwd", default=None)
    ap.add_argument("--deadline-s", type=float, default=None)
    ap.add_argument("--key", default=None)
    ap.add_argument("--backend", default=None)
    ap.add_argument("--login", action="store_true")
    ap.add_argument("--interval-s", type=float,
                    default=float(os.environ.get("LAIATH_REMOTE_JOB_POLL_S", "10") or 10))
    ap.add_argument("cmd", nargs="*")
    args = ap.parse_args(argv)
    if args.cwd:
        # The box dir arrives through `bash -c` (validation_status REMOTE-DETACH), so Git Bash may have rewritten
        # `/home/u/x` to `C:/Program Files/Git/home/u/x`: undo it as remote_test does for --workdir.
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import remote_test
        args.cwd = remote_test.posix_workdir(args.cwd, os.environ)
    if args.sub in ("run", "start") and len(args.cmd) != 1:
        print("remote_job: one command string after --", file=sys.stderr)
        return 2
    run = run_from_wrapper(args.wrapper)
    if args.sub == "run":
        return _cmd_run(args, run)
    if args.sub == "start":
        try:
            st = start(run, args.id, args.cmd[0], args.cwd, backend=args.backend, login=args.login, key=args.key)
        except RuntimeError as e:
            print(str(e), flush=True)
            return _infra("start-failed")
        return _infra("ssh-255") if st["state"] == "infra-interrupted" else 0
    if args.sub == "poll":
        r = poll(run, args.id, _emit, interval_s=args.interval_s)
        if r["state"] == "infra-interrupted":
            return _infra(r["reason"])
        return r["rc"] if r["rc"] is not None else 1
    if args.sub == "status":
        s = status(run, args.id)
        print(json.dumps(s, sort_keys=True))
        return _infra("ssh-255") if s["state"] == "infra-interrupted" else 0
    s = stop(run, args.id)
    print(json.dumps(s, sort_keys=True))
    if s["state"] == "infra-interrupted":
        return _infra("stop-unreachable")
    return s["rc"] if s["rc"] is not None else 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
